// Scope: Live CUDA full-graph oracle parity tests for Qwen-Image 2.1, v1,
//        Qwen-VL text encoder, Textual Inversion, multi-LoRA, ControlNet,
//        Qwen 2.1 VAE, and end-to-end runtime load/generate/unload VRAM safety.
// Targets: gpu_qwen_dit_forward, gpu_qwen_dit_build_prefix_kv,
//          gpu_qwen_encode_prompt_device, gpu_qwen_vae_encode/decode,
//          load_gpu_qwen_runtime, generate_gpu, denoise_and_decode_gpu, unload.
// Invariants: GPU vs CPU rel_l2 < 0.02 and bounded max_abs across all paths;
//             prefix KV cache parity; fail-fast guards; 0 leaked VRAM bytes.
module diffusion

import crypto.sha256
import cuda
import encoding.binary
import encoding.hex
import math
import os
import tokenizer

struct QpgTensor {
	name  string
	dtype string
	shape []i64
	bytes []u8
}

fn qpg_u16_le(vals []u16) []u8 {
	mut out := []u8{len: vals.len * 2}
	for i, v in vals {
		out[i * 2] = u8(v & 0xff)
		out[i * 2 + 1] = u8((v >> 8) & 0xff)
	}
	return out
}

fn qpg_f32_to_bf16(x f32) u16 {
	u := math.f32_bits(x)
	if (u & 0x7f800000) == 0x7f800000 && (u & 0x007fffff) != 0 {
		return u16((u >> 16) | 0x0040)
	}
	bias := u32(0x00007fff) + ((u >> 16) & 1)
	return u16((u + bias) >> 16)
}

fn qpg_bf16_to_f32(b u16) f32 {
	return math.f32_from_bits(u32(b) << 16)
}

fn qpg_f32_arr_to_bf16_bytes(vals []f32) []u8 {
	mut words := []u16{len: vals.len}
	for i, v in vals {
		words[i] = qpg_f32_to_bf16(v)
	}
	return qpg_u16_le(words)
}

fn qpg_det_f32(n int, seed u64, amp f32) []f32 {
	raw := philox_randn_f32(seed, n)
	mut out := []f32{len: n}
	for i, v in raw {
		out[i] = v * amp
	}
	return out
}

fn qpg_rel_l2_and_max_abs(got []f32, want []f32) (f64, f64) {
	assert got.len == want.len, 'length mismatch: got=${got.len} want=${want.len}'
	mut num := 0.0
	mut den := 0.0
	mut max_abs := 0.0
	for i := 0; i < got.len; i++ {
		g := f64(got[i])
		w := f64(want[i])
		diff := g - w
		num += diff * diff
		den += w * w
		ad := math.abs(diff)
		if ad > max_abs {
			max_abs = ad
		}
	}
	rel := if den > 1e-24 { math.sqrt(num / den) } else { math.sqrt(num) }
	return rel, max_abs
}

fn qpg_upload_bf16_tensor(mut w GpuModelWeights, name string, vals []f32, shape []i64, stream cuda.Stream) {
	bytes_arr := qpg_f32_arr_to_bf16_bytes(vals)
	nbytes := u64(bytes_arr.len)
	dev_ptr := cuda.malloc_device(nbytes) or { panic('malloc failed for ${name}: ${err}') }
	rc := cuda.memcpy_async(dev_ptr, unsafe { voidptr(bytes_arr.data) }, nbytes,
		cuda.cuda_memcpy_host_to_device, stream)
	assert rc == 0, 'H2D failed for ${name}: rc=${rc}'
	w.dense_tensors[name] = GpuTensorBuf{
		name:    name
		dev_ptr: dev_ptr
		bytes:   nbytes
		dtype:   'BF16'
		shape:   shape
	}
	w.total_vram_bytes += nbytes
}

fn qpg_upload_f32_raw(vals []f32, stream cuda.Stream) voidptr {
	nbytes := u64(vals.len * 4)
	ptr := cuda.malloc_device(nbytes) or { panic(err) }
	assert cuda.memcpy_async(ptr, unsafe { voidptr(vals.data) }, nbytes,
		cuda.cuda_memcpy_host_to_device, stream) == 0
	return ptr
}

fn qpg_upload_bf16_raw(vals []f32, stream cuda.Stream) voidptr {
	raw := qpg_f32_arr_to_bf16_bytes(vals)
	nbytes := u64(raw.len)
	ptr := cuda.malloc_device(nbytes) or { panic(err) }
	assert cuda.memcpy_async(ptr, unsafe { voidptr(raw.data) }, nbytes,
		cuda.cuda_memcpy_host_to_device, stream) == 0
	return ptr
}

fn qpg_d2h_f32(ptr voidptr, n int, stream cuda.Stream) []f32 {
	assert cuda.stream_synchronize(stream) == 0
	mut out := []f32{len: n}
	assert cuda.memcpy_sync(unsafe { voidptr(out.data) }, ptr, u64(n * 4),
		cuda.cuda_memcpy_device_to_host) == 0
	return out
}

fn qpg_d2h_bf16_f32(ptr voidptr, n int, stream cuda.Stream) []f32 {
	assert cuda.stream_synchronize(stream) == 0
	mut words := []u16{len: n}
	assert cuda.memcpy_sync(unsafe { voidptr(words.data) }, ptr, u64(n * 2),
		cuda.cuda_memcpy_device_to_host) == 0
	mut out := []f32{len: n}
	for i, w in words {
		out[i] = qpg_bf16_to_f32(w)
	}
	return out
}

fn qpg_vram_free() u64 {
	free_b, _ := cuda.mem_info_bytes() or { panic('mem_info_bytes failed: ${err}') }
	return free_b
}

fn qpg_write_safetensors(path string, tensors []QpgTensor) string {
	parent := os.dir(path)
	os.mkdir_all(parent) or { panic(err) }
	mut parts := []string{cap: tensors.len}
	mut offset := u64(0)
	for t in tensors {
		mut dims := []string{cap: t.shape.len}
		for d in t.shape {
			dims << d.str()
		}
		end := offset + u64(t.bytes.len)
		parts << '"${t.name}":{"dtype":"${t.dtype}","shape":[${dims.join(',')}],"data_offsets":[${offset},${end}]}'
		offset = end
	}
	hdr_bytes := '{${parts.join(',')}}'.bytes()
	mut buf := []u8{len: 8 + hdr_bytes.len + int(offset)}
	binary.little_endian_put_u64(mut buf[..8], u64(hdr_bytes.len))
	for i, b in hdr_bytes {
		buf[8 + i] = b
	}
	mut pos := 8 + hdr_bytes.len
	for t in tensors {
		for b in t.bytes {
			buf[pos] = b
			pos++
		}
	}
	os.write_file_array(path, buf) or { panic(err) }
	return hex.encode(sha256.sum(buf))
}

fn qpg_dir_snapshot(dir string) []string {
	mut out := []string{}
	entries := os.ls(dir) or { return out }
	for e in entries {
		full := os.join_path(dir, e)
		if os.is_dir(full) {
			for child in qpg_dir_snapshot(full) {
				out << child
			}
		} else {
			out << full
		}
	}
	out.sort()
	return out
}

fn qpg_tiny_dit_cfg(arch DiffusionArch) QwenDitConfig {
	p := if arch == .qwen_image_v1 { 2 } else { 1 }
	return QwenDitConfig{
		arch:                arch
		num_layers:          2
		hidden_size:         16
		num_attention_heads: 2
		attention_head_dim:  8
		mlp_ratio:           2
		intermediate_size:   32
		axes_dims_rope:      [2, 2, 4]!
		causal_condition:    arch == .qwen_image_21
		context_in_dim:      16
		in_channels:         4
		out_channels:        4
		patch_size:          p
		eps:                 1e-6
		rope_theta:          10000.0
		weight_format:       .bf16
	}
}

fn qpg_init_dit_weights(cfg &QwenDitConfig, seed u64) QwenDitWeights {
	h := cfg.hidden_size
	inter := cfg.intermediate_size
	in_p := cfg.in_channels * cfg.patch_size * cfg.patch_size
	out_p := cfg.out_channels * cfg.patch_size * cfg.patch_size
	mut blocks := []QwenDitBlockWeights{cap: cfg.num_layers}
	for l := 0; l < cfg.num_layers; l++ {
		base := seed + u64(l * 100 + 10)
		mut nq := []f32{len: cfg.attention_head_dim}
		mut nk := []f32{len: cfg.attention_head_dim}
		nq_d := qpg_det_f32(cfg.attention_head_dim, base + 1, 0.1)
		nk_d := qpg_det_f32(cfg.attention_head_dim, base + 2, 0.1)
		for i := 0; i < cfg.attention_head_dim; i++ {
			nq[i] = f32(1.0) + nq_d[i]
			nk[i] = f32(1.0) + nk_d[i]
		}
		blocks << QwenDitBlockWeights{
			norm_q:       nq
			norm_k:       nk
			to_q:         qpg_det_f32(h * h, base + 3, 0.25)
			to_k:         qpg_det_f32(h * h, base + 4, 0.25)
			to_v:         qpg_det_f32(h * h, base + 5, 0.25)
			to_out:       qpg_det_f32(h * h, base + 6, 0.25)
			mlp_gate:     qpg_det_f32(inter * h, base + 7, 0.2)
			mlp_proj:     qpg_det_f32(inter * h, base + 8, 0.2)
			mlp_out:      qpg_det_f32(h * inter, base + 9, 0.2)
			pre_norm_eps: cfg.eps
		}
	}
	mut tn := []f32{len: cfg.context_in_dim}
	tn_d := qpg_det_f32(cfg.context_in_dim, seed + 9, 0.1)
	for i := 0; i < cfg.context_in_dim; i++ {
		tn[i] = f32(1.0) + tn_d[i]
	}
	return QwenDitWeights{
		img_in:        qpg_det_f32(h * in_p, seed + 1, 0.25)
		modulation_w:  qpg_det_f32(4 * h * h, seed + 2, 0.18)
		norm_out_w:    qpg_det_f32(h * h, seed + 3, 0.25)
		proj_out_w:    qpg_det_f32(out_p * h, seed + 4, 0.25)
		time_lin1:     qpg_det_f32(h * h, seed + 5, 0.2)
		time_lin2:     qpg_det_f32(h * h, seed + 6, 0.2)
		txt_in_layer:  qpg_det_f32(h * cfg.context_in_dim, seed + 7, 0.2)
		txt_out_layer: qpg_det_f32(h * h, seed + 8, 0.2)
		txt_norm:      tn
		blocks:        blocks
	}
}

fn qpg_upload_dit_weights(cfg &QwenDitConfig, w &QwenDitWeights, stream cuda.Stream) GpuModelWeights {
	h := cfg.hidden_size
	inter := cfg.intermediate_size
	in_p := cfg.in_channels * cfg.patch_size * cfg.patch_size
	out_p := cfg.out_channels * cfg.patch_size * cfg.patch_size
	mut gw := GpuModelWeights{
		arch: cfg.arch
	}
	qpg_upload_bf16_tensor(mut gw, 'img_in.weight', w.img_in, [i64(h), i64(in_p)], stream)
	qpg_upload_bf16_tensor(mut gw, 'modulation.1.weight', w.modulation_w, [i64(4 * h), i64(h)], stream)
	qpg_upload_bf16_tensor(mut gw, 'norm_out.linear.weight', w.norm_out_w, [i64(h), i64(h)], stream)
	qpg_upload_bf16_tensor(mut gw, 'proj_out.weight', w.proj_out_w, [i64(out_p), i64(h)],
		stream)
	qpg_upload_bf16_tensor(mut gw, 'time_text_embed.timestep_embedder.linear_1.weight',
		w.time_lin1, [i64(h), i64(h)], stream)
	qpg_upload_bf16_tensor(mut gw, 'time_text_embed.timestep_embedder.linear_2.weight',
		w.time_lin2, [i64(h), i64(h)], stream)
	qpg_upload_bf16_tensor(mut gw, 'txt_in.in_layer.weight', w.txt_in_layer, [i64(h),
		i64(cfg.context_in_dim)], stream)
	qpg_upload_bf16_tensor(mut gw, 'txt_in.out_layer.weight', w.txt_out_layer, [
		i64(h),
		i64(h),
	], stream)
	qpg_upload_bf16_tensor(mut gw, 'txt_in.text_norm.weight', w.txt_norm, [
		i64(cfg.context_in_dim),
	], stream)
	for l, blk in w.blocks {
		p := 'transformer_blocks.${l}'
		qpg_upload_bf16_tensor(mut gw, '${p}.attn.norm_q.weight', blk.norm_q, [
			i64(cfg.attention_head_dim),
		], stream)
		qpg_upload_bf16_tensor(mut gw, '${p}.attn.norm_k.weight', blk.norm_k, [
			i64(cfg.attention_head_dim),
		], stream)
		qpg_upload_bf16_tensor(mut gw, '${p}.attn.to_q.weight', blk.to_q, [i64(h), i64(h)],
			stream)
		qpg_upload_bf16_tensor(mut gw, '${p}.attn.to_k.weight', blk.to_k, [i64(h), i64(h)],
			stream)
		qpg_upload_bf16_tensor(mut gw, '${p}.attn.to_v.weight', blk.to_v, [i64(h), i64(h)],
			stream)
		qpg_upload_bf16_tensor(mut gw, '${p}.attn.to_out.0.weight', blk.to_out, [
			i64(h),
			i64(h),
		], stream)
		qpg_upload_bf16_tensor(mut gw, '${p}.img_mlp.gate_layer.weight', blk.mlp_gate, [
			i64(inter),
			i64(h),
		], stream)
		qpg_upload_bf16_tensor(mut gw, '${p}.img_mlp.proj.weight', blk.mlp_proj, [
			i64(inter),
			i64(h),
		], stream)
		qpg_upload_bf16_tensor(mut gw, '${p}.img_mlp.out.weight', blk.mlp_out, [
			i64(h),
			i64(inter),
		], stream)
	}
	return gw
}

fn qpg_dit_weights_to_safetensors(cfg &QwenDitConfig, w &QwenDitWeights) []QpgTensor {
	h := cfg.hidden_size
	inter := cfg.intermediate_size
	in_p := cfg.in_channels * cfg.patch_size * cfg.patch_size
	out_p := cfg.out_channels * cfg.patch_size * cfg.patch_size
	mut ts := [
		QpgTensor{'img_in.weight', 'BF16', [i64(h), i64(in_p)], qpg_f32_arr_to_bf16_bytes(w.img_in)},
		QpgTensor{'modulation.1.weight', 'BF16', [i64(4 * h), i64(h)], qpg_f32_arr_to_bf16_bytes(w.modulation_w)},
		QpgTensor{'norm_out.linear.weight', 'BF16', [i64(h), i64(h)], qpg_f32_arr_to_bf16_bytes(w.norm_out_w)},
		QpgTensor{'proj_out.weight', 'BF16', [i64(out_p), i64(h)], qpg_f32_arr_to_bf16_bytes(w.proj_out_w)},
		QpgTensor{'time_text_embed.timestep_embedder.linear_1.weight', 'BF16', [i64(h), i64(h)], qpg_f32_arr_to_bf16_bytes(w.time_lin1)},
		QpgTensor{'time_text_embed.timestep_embedder.linear_2.weight', 'BF16', [i64(h), i64(h)], qpg_f32_arr_to_bf16_bytes(w.time_lin2)},
		QpgTensor{'txt_in.in_layer.weight', 'BF16', [i64(h), i64(cfg.context_in_dim)], qpg_f32_arr_to_bf16_bytes(w.txt_in_layer)},
		QpgTensor{'txt_in.out_layer.weight', 'BF16', [i64(h), i64(h)], qpg_f32_arr_to_bf16_bytes(w.txt_out_layer)},
		QpgTensor{'txt_in.text_norm.weight', 'BF16', [i64(cfg.context_in_dim)], qpg_f32_arr_to_bf16_bytes(w.txt_norm)},
	]
	for l, blk in w.blocks {
		p := 'transformer_blocks.${l}'
		ts << QpgTensor{'${p}.attn.norm_q.weight', 'BF16', [i64(cfg.attention_head_dim)], qpg_f32_arr_to_bf16_bytes(blk.norm_q)}
		ts << QpgTensor{'${p}.attn.norm_k.weight', 'BF16', [i64(cfg.attention_head_dim)], qpg_f32_arr_to_bf16_bytes(blk.norm_k)}
		ts << QpgTensor{'${p}.attn.to_q.weight', 'BF16', [i64(h), i64(h)], qpg_f32_arr_to_bf16_bytes(blk.to_q)}
		ts << QpgTensor{'${p}.attn.to_k.weight', 'BF16', [i64(h), i64(h)], qpg_f32_arr_to_bf16_bytes(blk.to_k)}
		ts << QpgTensor{'${p}.attn.to_v.weight', 'BF16', [i64(h), i64(h)], qpg_f32_arr_to_bf16_bytes(blk.to_v)}
		ts << QpgTensor{'${p}.attn.to_out.0.weight', 'BF16', [i64(h), i64(h)], qpg_f32_arr_to_bf16_bytes(blk.to_out)}
		ts << QpgTensor{'${p}.img_mlp.gate_layer.weight', 'BF16', [i64(inter), i64(h)], qpg_f32_arr_to_bf16_bytes(blk.mlp_gate)}
		ts << QpgTensor{'${p}.img_mlp.proj.weight', 'BF16', [i64(inter), i64(h)], qpg_f32_arr_to_bf16_bytes(blk.mlp_proj)}
		ts << QpgTensor{'${p}.img_mlp.out.weight', 'BF16', [i64(h), i64(inter)], qpg_f32_arr_to_bf16_bytes(blk.mlp_out)}
	}
	return ts
}

fn qpg_tiny_te_cfg() QwenTextEncoderConfig {
	return QwenTextEncoderConfig{
		preset:              .qwen3_vl_8b
		num_hidden_layers:   2
		hidden_size:         16
		intermediate_size:   32
		num_attention_heads: 2
		num_key_value_heads: 1
		head_dim:            8
		vocab_size:          256
		rope_theta:          10000.0
		rms_norm_eps:        1e-6
		mrope_section:       [2, 1, 1]!
		interleaved_mrope:   true
		has_vision:          false
		weight_format:       .bf16
	}
}

fn qpg_init_te_weights(cfg &QwenTextEncoderConfig, seed u64) QwenTextEncoderWeights {
	h := cfg.hidden_size
	inter := cfg.intermediate_size
	kv := cfg.num_key_value_heads * cfg.head_dim
	mut fn_w := []f32{len: h}
	fn_d := qpg_det_f32(h, seed + 2, 0.1)
	for i := 0; i < h; i++ {
		fn_w[i] = f32(1.0) + fn_d[i]
	}
	mut layers := []QwenEncoderLayerWeights{cap: cfg.num_hidden_layers}
	for l := 0; l < cfg.num_hidden_layers; l++ {
		b := seed + u64(l * 50 + 10)
		mut in_n := []f32{len: h}
		mut po_n := []f32{len: h}
		in_d := qpg_det_f32(h, b + 1, 0.1)
		po_d := qpg_det_f32(h, b + 2, 0.1)
		for i := 0; i < h; i++ {
			in_n[i] = f32(1.0) + in_d[i]
			po_n[i] = f32(1.0) + po_d[i]
		}
		layers << QwenEncoderLayerWeights{
			input_norm: in_n
			post_norm:  po_n
			wq:         qpg_det_f32(h * h, b + 3, 0.2)
			wk:         qpg_det_f32(kv * h, b + 4, 0.2)
			wv:         qpg_det_f32(kv * h, b + 5, 0.2)
			wo:         qpg_det_f32(h * h, b + 6, 0.2)
			w_gate:     qpg_det_f32(inter * h, b + 7, 0.2)
			w_up:       qpg_det_f32(inter * h, b + 8, 0.2)
			w_down:     qpg_det_f32(h * inter, b + 9, 0.2)
		}
	}
	return QwenTextEncoderWeights{
		embed_tokens: qpg_det_f32(cfg.vocab_size * h, seed + 1, 0.35)
		final_norm:   fn_w
		layers:       layers
	}
}

fn qpg_te_weights_to_safetensors(cfg &QwenTextEncoderConfig, w &QwenTextEncoderWeights) []QpgTensor {
	h := cfg.hidden_size
	inter := cfg.intermediate_size
	kv := cfg.num_key_value_heads * cfg.head_dim
	prefix := 'model.language_model'
	mut ts := [
		QpgTensor{'${prefix}.embed_tokens.weight', 'BF16', [i64(cfg.vocab_size), i64(h)], qpg_f32_arr_to_bf16_bytes(w.embed_tokens)},
		QpgTensor{'${prefix}.norm.weight', 'BF16', [i64(h)], qpg_f32_arr_to_bf16_bytes(w.final_norm)},
	]
	for l, ly in w.layers {
		b := '${prefix}.layers.${l}'
		ts << QpgTensor{'${b}.input_layernorm.weight', 'BF16', [i64(h)], qpg_f32_arr_to_bf16_bytes(ly.input_norm)}
		ts << QpgTensor{'${b}.post_attention_layernorm.weight', 'BF16', [i64(h)], qpg_f32_arr_to_bf16_bytes(ly.post_norm)}
		ts << QpgTensor{'${b}.self_attn.q_proj.weight', 'BF16', [i64(h), i64(h)], qpg_f32_arr_to_bf16_bytes(ly.wq)}
		ts << QpgTensor{'${b}.self_attn.k_proj.weight', 'BF16', [i64(kv), i64(h)], qpg_f32_arr_to_bf16_bytes(ly.wk)}
		ts << QpgTensor{'${b}.self_attn.v_proj.weight', 'BF16', [i64(kv), i64(h)], qpg_f32_arr_to_bf16_bytes(ly.wv)}
		ts << QpgTensor{'${b}.self_attn.o_proj.weight', 'BF16', [i64(h), i64(h)], qpg_f32_arr_to_bf16_bytes(ly.wo)}
		ts << QpgTensor{'${b}.mlp.gate_proj.weight', 'BF16', [i64(inter), i64(h)], qpg_f32_arr_to_bf16_bytes(ly.w_gate)}
		ts << QpgTensor{'${b}.mlp.up_proj.weight', 'BF16', [i64(inter), i64(h)], qpg_f32_arr_to_bf16_bytes(ly.w_up)}
		ts << QpgTensor{'${b}.mlp.down_proj.weight', 'BF16', [i64(h), i64(inter)], qpg_f32_arr_to_bf16_bytes(ly.w_down)}
	}
	return ts
}

fn qpg_upload_te_weights(cfg &QwenTextEncoderConfig, w &QwenTextEncoderWeights, stream cuda.Stream) GpuModelWeights {
	h := cfg.hidden_size
	inter := cfg.intermediate_size
	kv := cfg.num_key_value_heads * cfg.head_dim
	prefix := 'model.language_model'
	mut gw := GpuModelWeights{
		arch: .qwen_image_21
	}
	qpg_upload_bf16_tensor(mut gw, '${prefix}.embed_tokens.weight', w.embed_tokens, [
		i64(cfg.vocab_size),
		i64(h),
	], stream)
	qpg_upload_bf16_tensor(mut gw, '${prefix}.norm.weight', w.final_norm, [i64(h)], stream)
	for l, ly in w.layers {
		b := '${prefix}.layers.${l}'
		qpg_upload_bf16_tensor(mut gw, '${b}.input_layernorm.weight', ly.input_norm, [
			i64(h),
		], stream)
		qpg_upload_bf16_tensor(mut gw, '${b}.post_attention_layernorm.weight', ly.post_norm,
			[i64(h)], stream)
		qpg_upload_bf16_tensor(mut gw, '${b}.self_attn.q_proj.weight', ly.wq, [i64(h), i64(h)], stream)
		qpg_upload_bf16_tensor(mut gw, '${b}.self_attn.k_proj.weight', ly.wk, [
			i64(kv),
			i64(h),
		], stream)
		qpg_upload_bf16_tensor(mut gw, '${b}.self_attn.v_proj.weight', ly.wv, [
			i64(kv),
			i64(h),
		], stream)
		qpg_upload_bf16_tensor(mut gw, '${b}.self_attn.o_proj.weight', ly.wo, [i64(h), i64(h)], stream)
		qpg_upload_bf16_tensor(mut gw, '${b}.mlp.gate_proj.weight', ly.w_gate, [
			i64(inter),
			i64(h),
		], stream)
		qpg_upload_bf16_tensor(mut gw, '${b}.mlp.up_proj.weight', ly.w_up, [
			i64(inter),
			i64(h),
		], stream)
		qpg_upload_bf16_tensor(mut gw, '${b}.mlp.down_proj.weight', ly.w_down, [
			i64(h),
			i64(inter),
		], stream)
	}
	return gw
}

fn qpg_make_conv(c_out int, c_in int, k int, seed u64, amp f32) QwenVaeConv2d {
	return QwenVaeConv2d{
		weight: qpg_det_f32(c_out * c_in * k * k, seed, amp)
		bias:   qpg_det_f32(c_out, seed + 1, 0.05)
		c_out:  c_out
		c_in:   c_in
		kh:     k
		kw:     k
	}
}

fn qpg_make_gamma(c int, seed u64) []f32 {
	d := qpg_det_f32(c, seed, 0.1)
	mut out := []f32{len: c}
	for i := 0; i < c; i++ {
		out[i] = f32(1.0) + d[i]
	}
	return out
}

fn qpg_tiny_vae_cfg(spatial_factor int) QwenVaeConfig {
	z := 4
	return QwenVaeConfig{
		preset:               .qwen_image_21
		base_dim:             4
		decoder_base_dim:     4
		dim_mult:             [1]
		in_channels:          4
		out_channels:         4
		z_dim:                z
		scale_factor_spatial: spatial_factor
		num_res_blocks:       1
		use_channel_rmsnorm:  true
		time_conv_2d:         false
		expected_2d_keys:     0
		eps:                  1e-6
		latents_mean:         [f32(-0.1), 0.05, 0.2, -0.15]
		latents_std:          [f32(1.1), 0.9, 1.25, 0.85]
		has_calibrated_stats: true
	}
}

fn qpg_init_vae_weights(cfg &QwenVaeConfig, seed u64) QwenVaeWeights {
	bd := cfg.base_dim
	dd := cfg.decoder_base_dim
	z := cfg.z_dim
	make_rb := fn [seed] (c int, off u64) QwenVaeResBlock {
		return QwenVaeResBlock{
			norm1_gamma: qpg_make_gamma(c, seed + off + 1)
			conv1:       qpg_make_conv(c, c, 3, seed + off + 2, 0.15)
			norm2_gamma: qpg_make_gamma(c, seed + off + 4)
			conv2:       qpg_make_conv(c, c, 3, seed + off + 5, 0.15)
		}
	}
	make_attn := fn [seed] (c int, off u64) QwenVaeMidAttn {
		return QwenVaeMidAttn{
			norm_gamma: qpg_make_gamma(c, seed + off + 1)
			to_q:       qpg_make_conv(c, c, 1, seed + off + 2, 0.2)
			to_k:       qpg_make_conv(c, c, 1, seed + off + 4, 0.2)
			to_v:       qpg_make_conv(c, c, 1, seed + off + 6, 0.2)
			to_out:     qpg_make_conv(c, c, 1, seed + off + 8, 0.2)
		}
	}
	return QwenVaeWeights{
		enc_conv_in:     qpg_make_conv(bd, cfg.in_channels, 3, seed + 1, 0.2)
		enc_blocks:      [make_rb(bd, 10)]
		enc_mid_attn:    make_attn(bd, 30)
		enc_norm_out:    qpg_make_gamma(bd, seed + 45)
		enc_conv_out:    qpg_make_conv(2 * z, bd, 3, seed + 46, 0.15)
		quant_conv:      qpg_make_conv(2 * z, 2 * z, 1, seed + 50, 0.15)
		post_quant_conv: qpg_make_conv(z, z, 1, seed + 55, 0.15)
		dec_conv_in:     qpg_make_conv(dd, z, 3, seed + 60, 0.15)
		dec_mid_attn:    make_attn(dd, 70)
		dec_blocks:      [make_rb(dd, 90)]
		dec_norm_out:    qpg_make_gamma(dd, seed + 110)
		dec_conv_out:    qpg_make_conv(cfg.out_channels, dd, 3, seed + 111, 0.15)
	}
}

fn qpg_push_conv_tensor(mut ts []QpgTensor, prefix string, c &QwenVaeConv2d) {
	ts << QpgTensor{'${prefix}.weight', 'BF16', [i64(c.c_out), i64(c.c_in), i64(c.kh), i64(c.kw)], qpg_f32_arr_to_bf16_bytes(c.weight)}
	if c.bias.len > 0 {
		ts << QpgTensor{'${prefix}.bias', 'BF16', [i64(c.c_out)], qpg_f32_arr_to_bf16_bytes(c.bias)}
	}
}

fn qpg_vae_weights_to_safetensors(w &QwenVaeWeights) []QpgTensor {
	mut ts := []QpgTensor{}
	qpg_push_conv_tensor(mut ts, 'encoder.conv_in', &w.enc_conv_in)
	rb_e := w.enc_blocks[0]
	ts << QpgTensor{'encoder.down_blocks.0.resnets.0.norm1.gamma', 'BF16', [
		i64(rb_e.norm1_gamma.len),
	], qpg_f32_arr_to_bf16_bytes(rb_e.norm1_gamma)}
	qpg_push_conv_tensor(mut ts, 'encoder.down_blocks.0.resnets.0.conv1', &rb_e.conv1)
	ts << QpgTensor{'encoder.down_blocks.0.resnets.0.norm2.gamma', 'BF16', [
		i64(rb_e.norm2_gamma.len),
	], qpg_f32_arr_to_bf16_bytes(rb_e.norm2_gamma)}
	qpg_push_conv_tensor(mut ts, 'encoder.down_blocks.0.resnets.0.conv2', &rb_e.conv2)
	ts << QpgTensor{'encoder.mid_block.attentions.0.norm.gamma', 'BF16', [
		i64(w.enc_mid_attn.norm_gamma.len),
	], qpg_f32_arr_to_bf16_bytes(w.enc_mid_attn.norm_gamma)}
	qpg_push_conv_tensor(mut ts, 'encoder.mid_block.attentions.0.to_q', &w.enc_mid_attn.to_q)
	qpg_push_conv_tensor(mut ts, 'encoder.mid_block.attentions.0.to_k', &w.enc_mid_attn.to_k)
	qpg_push_conv_tensor(mut ts, 'encoder.mid_block.attentions.0.to_v', &w.enc_mid_attn.to_v)
	qpg_push_conv_tensor(mut ts, 'encoder.mid_block.attentions.0.to_out', &w.enc_mid_attn.to_out)
	ts << QpgTensor{'encoder.norm_out.gamma', 'BF16', [i64(w.enc_norm_out.len)], qpg_f32_arr_to_bf16_bytes(w.enc_norm_out)}
	qpg_push_conv_tensor(mut ts, 'encoder.conv_out', &w.enc_conv_out)
	qpg_push_conv_tensor(mut ts, 'quant_conv', &w.quant_conv)
	qpg_push_conv_tensor(mut ts, 'post_quant_conv', &w.post_quant_conv)
	qpg_push_conv_tensor(mut ts, 'decoder.conv_in', &w.dec_conv_in)
	ts << QpgTensor{'decoder.mid_block.attentions.0.norm.gamma', 'BF16', [
		i64(w.dec_mid_attn.norm_gamma.len),
	], qpg_f32_arr_to_bf16_bytes(w.dec_mid_attn.norm_gamma)}
	qpg_push_conv_tensor(mut ts, 'decoder.mid_block.attentions.0.to_q', &w.dec_mid_attn.to_q)
	qpg_push_conv_tensor(mut ts, 'decoder.mid_block.attentions.0.to_k', &w.dec_mid_attn.to_k)
	qpg_push_conv_tensor(mut ts, 'decoder.mid_block.attentions.0.to_v', &w.dec_mid_attn.to_v)
	qpg_push_conv_tensor(mut ts, 'decoder.mid_block.attentions.0.to_out', &w.dec_mid_attn.to_out)
	rb_d := w.dec_blocks[0]
	ts << QpgTensor{'decoder.up_blocks.0.resnets.0.norm1.gamma', 'BF16', [
		i64(rb_d.norm1_gamma.len),
	], qpg_f32_arr_to_bf16_bytes(rb_d.norm1_gamma)}
	qpg_push_conv_tensor(mut ts, 'decoder.up_blocks.0.resnets.0.conv1', &rb_d.conv1)
	ts << QpgTensor{'decoder.up_blocks.0.resnets.0.norm2.gamma', 'BF16', [
		i64(rb_d.norm2_gamma.len),
	], qpg_f32_arr_to_bf16_bytes(rb_d.norm2_gamma)}
	qpg_push_conv_tensor(mut ts, 'decoder.up_blocks.0.resnets.0.conv2', &rb_d.conv2)
	ts << QpgTensor{'decoder.norm_out.gamma', 'BF16', [i64(w.dec_norm_out.len)], qpg_f32_arr_to_bf16_bytes(w.dec_norm_out)}
	qpg_push_conv_tensor(mut ts, 'decoder.conv_out', &w.dec_conv_out)
	return ts
}

fn qpg_upload_vae_weights(w &QwenVaeWeights, stream cuda.Stream) GpuModelWeights {
	mut gw := GpuModelWeights{
		arch: .qwen_image_21
	}
	up_conv := fn [mut gw, stream] (prefix string, c &QwenVaeConv2d) {
		qpg_upload_bf16_tensor(mut gw, '${prefix}.weight', c.weight, [i64(c.c_out), i64(c.c_in),
			i64(c.kh), i64(c.kw)], stream)
		if c.bias.len > 0 {
			qpg_upload_bf16_tensor(mut gw, '${prefix}.bias', c.bias, [i64(c.c_out)], stream)
		}
	}
	up_conv('encoder.conv_in', &w.enc_conv_in)
	rb_e := w.enc_blocks[0]
	qpg_upload_bf16_tensor(mut gw, 'encoder.down_blocks.0.resnets.0.norm1.gamma', rb_e.norm1_gamma,
		[i64(rb_e.norm1_gamma.len)], stream)
	up_conv('encoder.down_blocks.0.resnets.0.conv1', &rb_e.conv1)
	qpg_upload_bf16_tensor(mut gw, 'encoder.down_blocks.0.resnets.0.norm2.gamma', rb_e.norm2_gamma,
		[i64(rb_e.norm2_gamma.len)], stream)
	up_conv('encoder.down_blocks.0.resnets.0.conv2', &rb_e.conv2)
	qpg_upload_bf16_tensor(mut gw, 'encoder.mid_block.attentions.0.norm.gamma', w.enc_mid_attn.norm_gamma,
		[i64(w.enc_mid_attn.norm_gamma.len)], stream)
	up_conv('encoder.mid_block.attentions.0.to_q', &w.enc_mid_attn.to_q)
	up_conv('encoder.mid_block.attentions.0.to_k', &w.enc_mid_attn.to_k)
	up_conv('encoder.mid_block.attentions.0.to_v', &w.enc_mid_attn.to_v)
	up_conv('encoder.mid_block.attentions.0.to_out', &w.enc_mid_attn.to_out)
	qpg_upload_bf16_tensor(mut gw, 'encoder.norm_out.gamma', w.enc_norm_out, [
		i64(w.enc_norm_out.len),
	], stream)
	up_conv('encoder.conv_out', &w.enc_conv_out)
	up_conv('quant_conv', &w.quant_conv)
	up_conv('post_quant_conv', &w.post_quant_conv)
	up_conv('decoder.conv_in', &w.dec_conv_in)
	qpg_upload_bf16_tensor(mut gw, 'decoder.mid_block.attentions.0.norm.gamma', w.dec_mid_attn.norm_gamma,
		[i64(w.dec_mid_attn.norm_gamma.len)], stream)
	up_conv('decoder.mid_block.attentions.0.to_q', &w.dec_mid_attn.to_q)
	up_conv('decoder.mid_block.attentions.0.to_k', &w.dec_mid_attn.to_k)
	up_conv('decoder.mid_block.attentions.0.to_v', &w.dec_mid_attn.to_v)
	up_conv('decoder.mid_block.attentions.0.to_out', &w.dec_mid_attn.to_out)
	rb_d := w.dec_blocks[0]
	qpg_upload_bf16_tensor(mut gw, 'decoder.up_blocks.0.resnets.0.norm1.gamma', rb_d.norm1_gamma,
		[i64(rb_d.norm1_gamma.len)], stream)
	up_conv('decoder.up_blocks.0.resnets.0.conv1', &rb_d.conv1)
	qpg_upload_bf16_tensor(mut gw, 'decoder.up_blocks.0.resnets.0.norm2.gamma', rb_d.norm2_gamma,
		[i64(rb_d.norm2_gamma.len)], stream)
	up_conv('decoder.up_blocks.0.resnets.0.conv2', &rb_d.conv2)
	qpg_upload_bf16_tensor(mut gw, 'decoder.norm_out.gamma', w.dec_norm_out, [
		i64(w.dec_norm_out.len),
	], stream)
	up_conv('decoder.conv_out', &w.dec_conv_out)
	return gw
}

// Verifies 2-layer Qwen-Image 2.1 GPU DiT matches CPU dit_qwen21.v oracle
// (rel_l2 < 0.02, max_abs < 0.05), verifies prefix KV cache parity across
// denoising steps (rel_l2 < 1e-5), and verifies ControlNet residual injection.
fn test_gpu_qwen21_dit_vs_cpu_and_prefix_kv_parity() {
	assert cuda.is_cuda_enabled() && cuda.device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	stream := cuda.stream_create_non_blocking()
	assert stream != unsafe { nil }
	defer { cuda.stream_destroy(stream) }
	d_nf := cuda.malloc_device(u64(sizeof(int))) or { panic(err) }
	defer { cuda.free_device(d_nf) }

	cfg := qpg_tiny_dit_cfg(.qwen_image_21)
	w := qpg_init_dit_weights(&cfg, 42)
	cpu_dit := new_qwen21_dit(cfg, w) or { panic(err) }
	mut gpu_w := qpg_upload_dit_weights(&cfg, &w, stream)
	defer { free_gpu_weights(mut gpu_w) }

	lat := qpg_det_f32(cfg.in_channels * 2 * 2, 7, 0.8)
	cond := qpg_det_f32(3 * cfg.context_in_dim, 13, 0.7)
	cpu_out := cpu_dit.predict(lat, f32(0.75), cond, 3, 2, 2, [][]f32{}) or { panic(err) }

	d_lat := qpg_upload_f32_raw(lat, stream)
	defer { cuda.free_device(d_lat) }
	d_cond := qpg_upload_bf16_raw(cond, stream)
	defer { cuda.free_device(d_cond) }
	d_vel_nocache := cuda.malloc_device(u64(cpu_out.len * 4)) or { panic(err) }
	defer { cuda.free_device(d_vel_nocache) }
	d_vel_cached := cuda.malloc_device(u64(cpu_out.len * 4)) or { panic(err) }
	defer { cuda.free_device(d_vel_cached) }

	mut kv_cache := GpuQwenPrefixKvCache{}
	defer { kv_cache.free() }
	empty_loras := map[string][]GpuLoraAdapter{}
	empty_ctrl := GpuQwenDitControlInput{}
	cond_bytes_p := u64(3 * cfg.context_in_dim * 2)
	cond_hash_p := qwen_dit_hash_bf16_device(d_cond, cond_bytes_p, stream) or { panic(err) }

	qwen_dit_forward_with_hash(mut gpu_w, &cfg, d_lat, 2, 2, f32(0.75), d_cond, 3, cond_hash_p,
		mut kv_cache, false, false, empty_loras, 0, &empty_ctrl, d_vel_nocache,
		unsafe { &int(d_nf) }, stream) or {
		panic('qwen_dit_forward_with_hash nocache failed: ${err}')
	}
	got_nocache := qpg_d2h_f32(d_vel_nocache, cpu_out.len, stream)
	rel, max_a := qpg_rel_l2_and_max_abs(got_nocache, cpu_out)
	eprintln('PARITY qwen_image_21: rel_l2=${rel:.6f} max_abs=${max_a:.6f} (n=${cpu_out.len})')
	assert rel < 0.02, 'qwen21 DiT rel_l2=${rel} >= 0.02 (max_abs=${max_a})'
	assert max_a < 0.05, 'qwen21 DiT max_abs=${max_a} >= 0.05'

	// Prefix KV cache miss (populate) then hit on step 2 must match non-cached exactly.
	qwen_dit_forward_with_hash(mut gpu_w, &cfg, d_lat, 2, 2, f32(0.75), d_cond, 3, cond_hash_p,
		mut kv_cache, true, false, empty_loras, 0, &empty_ctrl, d_vel_cached,
		unsafe { &int(d_nf) }, stream) or {
		panic('qwen_dit_forward_with_hash cache populate failed: ${err}')
	}
	assert kv_cache.valid && kv_cache.k_prefix.len == cfg.num_layers
	got_c1 := qpg_d2h_f32(d_vel_cached, cpu_out.len, stream)
	rel_c1, max_c1 := qpg_rel_l2_and_max_abs(got_c1, got_nocache)
	assert rel_c1 < 1e-5 && max_c1 < 1e-5, 'prefix KV populate mismatch rel_l2=${rel_c1} max_abs=${max_c1}'

	lat2 := qpg_det_f32(cfg.in_channels * 2 * 2, 99, 0.8)
	cpu_out2 := cpu_dit.predict(lat2, f32(0.35), cond, 3, 2, 2, [][]f32{}) or { panic(err) }
	d_lat2 := qpg_upload_f32_raw(lat2, stream)
	defer { cuda.free_device(d_lat2) }
	qwen_dit_forward_with_hash(mut gpu_w, &cfg, d_lat2, 2, 2, f32(0.35), d_cond, 3, cond_hash_p,
		mut kv_cache, true, false, empty_loras, 0, &empty_ctrl, d_vel_cached,
		unsafe { &int(d_nf) }, stream) or {
		panic('qwen_dit_forward_with_hash cache hit failed: ${err}')
	}
	got_c2 := qpg_d2h_f32(d_vel_cached, cpu_out2.len, stream)
	rel_c2, max_c2 := qpg_rel_l2_and_max_abs(got_c2, cpu_out2)
	assert rel_c2 < 0.02 && max_c2 < 0.05, 'prefix KV hit vs CPU rel_l2=${rel_c2} max_abs=${max_c2}'

	// ControlNet block-residual injection: w=0.0 identity, w=0.5 matches CPU oracle.
	res0 := qpg_det_f32(4 * cfg.hidden_size, 333, 0.4)
	d_res0 := qpg_upload_bf16_raw(res0, stream)
	defer { cuda.free_device(d_res0) }
	ctrl_zero := GpuQwenDitControlInput{
		block_residuals: [d_res0]
		block_weights:   [f32(0.0)]
	}
	qwen_dit_forward_with_hash(mut gpu_w, &cfg, d_lat, 2, 2, f32(0.75), d_cond, 3, cond_hash_p,
		mut kv_cache, true, false, empty_loras, 0, &ctrl_zero, d_vel_cached,
		unsafe { &int(d_nf) }, stream) or {
		panic(err)
	}
	got_cz := qpg_d2h_f32(d_vel_cached, cpu_out.len, stream)
	rel_cz, _ := qpg_rel_l2_and_max_abs(got_cz, got_nocache)
	assert rel_cz < 1e-5, 'ControlNet w=0 must be exact identity, got rel_l2=${rel_cz}'

	mut cpu_mut := new_qwen21_dit(cfg, w) or { panic(err) }
	cpu_cn, _ := cpu_mut.predict_with_prefix_cache(lat, f32(0.75), cond, 3, 2, 2, [res0],
		[f32(0.5)]) or { panic(err) }
	ctrl_half := GpuQwenDitControlInput{
		block_residuals: [d_res0]
		block_weights:   [f32(0.5)]
	}
	qwen_dit_forward_with_hash(mut gpu_w, &cfg, d_lat, 2, 2, f32(0.75), d_cond, 3, cond_hash_p,
		mut kv_cache, true, false, empty_loras, 0, &ctrl_half, d_vel_cached,
		unsafe { &int(d_nf) }, stream) or {
		panic(err)
	}
	got_ch := qpg_d2h_f32(d_vel_cached, cpu_cn.len, stream)
	rel_ch, max_ch := qpg_rel_l2_and_max_abs(got_ch, cpu_cn)
	assert rel_ch < 0.02 && max_ch < 0.05, 'ControlNet w=0.5 parity failed rel_l2=${rel_ch} max_abs=${max_ch}'
}

// Verifies 2-layer Qwen-Image v1 GPU DiT (patch_size=2 device batch-DMA
// patchify/unpatchify) matches CPU dit_qwen21.v v1 oracle (rel_l2 < 0.02).
fn test_gpu_qwen_v1_dit_vs_cpu_parity() {
	assert cuda.is_cuda_enabled() && cuda.device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	stream := cuda.stream_create_non_blocking()
	assert stream != unsafe { nil }
	defer { cuda.stream_destroy(stream) }
	d_nf := cuda.malloc_device(u64(sizeof(int))) or { panic(err) }
	defer { cuda.free_device(d_nf) }

	cfg := qpg_tiny_dit_cfg(.qwen_image_v1)
	w := qpg_init_dit_weights(&cfg, 142)
	cpu_dit := new_qwen21_dit(cfg, w) or { panic(err) }
	mut gpu_w := qpg_upload_dit_weights(&cfg, &w, stream)
	defer { free_gpu_weights(mut gpu_w) }

	lat := qpg_det_f32(cfg.in_channels * 4 * 4, 21, 0.7)
	cond := qpg_det_f32(3 * cfg.context_in_dim, 22, 0.6)
	cpu_out := cpu_dit.predict(lat, f32(0.6), cond, 3, 4, 4, [][]f32{}) or { panic(err) }

	d_lat := qpg_upload_f32_raw(lat, stream)
	defer { cuda.free_device(d_lat) }
	d_cond := qpg_upload_bf16_raw(cond, stream)
	defer { cuda.free_device(d_cond) }
	d_vel := cuda.malloc_device(u64(cpu_out.len * 4)) or { panic(err) }
	defer { cuda.free_device(d_vel) }

	mut kv_cache := GpuQwenPrefixKvCache{}
	defer { kv_cache.free() }
	empty_ctrl := GpuQwenDitControlInput{}
	ch_v1 := qwen_dit_hash_bf16_device(d_cond, u64(3 * cfg.context_in_dim * 2), stream) or {
		panic(err)
	}
	qwen_dit_forward_with_hash(mut gpu_w, &cfg, d_lat, 4, 4, f32(0.6), d_cond, 3, ch_v1,
		mut kv_cache, true, false, map[string][]GpuLoraAdapter{}, 0, &empty_ctrl, d_vel,
		unsafe { &int(d_nf) }, stream) or { panic('qwen_v1 DiT failed: ${err}') }
	got := qpg_d2h_f32(d_vel, cpu_out.len, stream)
	rel, max_a := qpg_rel_l2_and_max_abs(got, cpu_out)
	eprintln('PARITY qwen_image_v1: rel_l2=${rel:.6f} max_abs=${max_a:.6f} (n=${cpu_out.len})')
	assert rel < 0.02, 'qwen_v1 DiT rel_l2=${rel} >= 0.02 (max_abs=${max_a})'
	assert max_a < 0.05, 'qwen_v1 DiT max_abs=${max_a} >= 0.05'
}

// Verifies multi-LoRA stacking on multiple exact DiT layer keys matches CPU
// dit_qwen21.v oracle (rel_l2 < 0.02) and clearing restores exact baseline.
fn test_gpu_qwen_dit_multi_lora_vs_cpu_parity() {
	assert cuda.is_cuda_enabled() && cuda.device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	stream := cuda.stream_create_non_blocking()
	assert stream != unsafe { nil }
	defer { cuda.stream_destroy(stream) }
	d_nf := cuda.malloc_device(u64(sizeof(int))) or { panic(err) }
	defer { cuda.free_device(d_nf) }

	cfg := qpg_tiny_dit_cfg(.qwen_image_21)
	w := qpg_init_dit_weights(&cfg, 77)
	mut cpu_dit := new_qwen21_dit(cfg, w) or { panic(err) }
	mut gpu_w := qpg_upload_dit_weights(&cfg, &w, stream)
	defer { free_gpu_weights(mut gpu_w) }

	h := cfg.hidden_size
	inter := cfg.intermediate_size
	r := 4
	a1 := qpg_det_f32(r * h, 501, 0.35)
	b1 := qpg_det_f32(h * r, 502, 0.35)
	a2 := qpg_det_f32(r * h, 503, 0.35)
	b2 := qpg_det_f32(h * r, 504, 0.35)
	a3 := qpg_det_f32(r * inter, 505, 0.3)
	b3 := qpg_det_f32(h * r, 506, 0.3)

	cpu_loras := {
		'transformer_blocks.0.attn.to_q':   [
			RuntimeLoraLayer{ a_weights: a1, b_weights: b1, rank: r, in_dim: h, out_dim: h, scale: 1.2 },
			RuntimeLoraLayer{ a_weights: a2, b_weights: b2, rank: r, in_dim: h, out_dim: h, scale: -0.7 },
		]
		'transformer_blocks.1.img_mlp.out': [
			RuntimeLoraLayer{ a_weights: a3, b_weights: b3, rank: r, in_dim: inter, out_dim: h, scale: 0.9 },
		]
	}
	lat := qpg_det_f32(cfg.in_channels * 2 * 2, 11, 0.8)
	cond := qpg_det_f32(3 * cfg.context_in_dim, 12, 0.7)
	cpu_base := cpu_dit.predict(lat, f32(0.5), cond, 3, 2, 2, [][]f32{}) or { panic(err) }
	cpu_dit.set_active_loras(cpu_loras)
	cpu_lora_out := cpu_dit.predict(lat, f32(0.5), cond, 3, 2, 2, [][]f32{}) or { panic(err) }

	d_a1 := qpg_upload_bf16_raw(a1, stream)
	d_b1 := qpg_upload_bf16_raw(b1, stream)
	d_a2 := qpg_upload_bf16_raw(a2, stream)
	d_b2 := qpg_upload_bf16_raw(b2, stream)
	d_a3 := qpg_upload_bf16_raw(a3, stream)
	d_b3 := qpg_upload_bf16_raw(b3, stream)
	d_tmp := cuda.malloc_device(u64(16 * r * 4)) or { panic(err) }
	defer {
		cuda.free_device(d_a1)
		cuda.free_device(d_b1)
		cuda.free_device(d_a2)
		cuda.free_device(d_b2)
		cuda.free_device(d_a3)
		cuda.free_device(d_b3)
		cuda.free_device(d_tmp)
	}
	gpu_loras := {
		'transformer_blocks.0.attn.to_q':   [
			GpuLoraAdapter{ a_mat: d_a1, b_mat: d_b1, in_dim: h, out_dim: h, rank: r, scale: 1.2, tmp_rank: unsafe { &f32(d_tmp) } },
			GpuLoraAdapter{ a_mat: d_a2, b_mat: d_b2, in_dim: h, out_dim: h, rank: r, scale: -0.7, tmp_rank: unsafe { &f32(d_tmp) } },
		]
		'transformer_blocks.1.img_mlp.out': [
			GpuLoraAdapter{ a_mat: d_a3, b_mat: d_b3, in_dim: inter, out_dim: h, rank: r, scale: 0.9, tmp_rank: unsafe { &f32(d_tmp) } },
		]
	}

	d_lat := qpg_upload_f32_raw(lat, stream)
	defer { cuda.free_device(d_lat) }
	d_cond := qpg_upload_bf16_raw(cond, stream)
	defer { cuda.free_device(d_cond) }
	d_vel := cuda.malloc_device(u64(cpu_base.len * 4)) or { panic(err) }
	defer { cuda.free_device(d_vel) }
	mut kv_cache := GpuQwenPrefixKvCache{}
	defer { kv_cache.free() }
	empty_ctrl := GpuQwenDitControlInput{}
	ch_ml := qwen_dit_hash_bf16_device(d_cond, u64(3 * cfg.context_in_dim * 2), stream) or {
		panic(err)
	}

	qwen_dit_forward_with_hash(mut gpu_w, &cfg, d_lat, 2, 2, f32(0.5), d_cond, 3, ch_ml,
		mut kv_cache, true, false, map[string][]GpuLoraAdapter{}, 0, &empty_ctrl, d_vel,
		unsafe { &int(d_nf) }, stream) or { panic(err) }
	got_base := qpg_d2h_f32(d_vel, cpu_base.len, stream)

	qwen_dit_forward_with_hash(mut gpu_w, &cfg, d_lat, 2, 2, f32(0.5), d_cond, 3, ch_ml,
		mut kv_cache, true, false, gpu_loras, 1, &empty_ctrl, d_vel, unsafe { &int(d_nf) },
		stream) or { panic(err) }
	got_lora := qpg_d2h_f32(d_vel, cpu_lora_out.len, stream)

	rel_diff, _ := qpg_rel_l2_and_max_abs(got_lora, got_base)
	assert rel_diff > 1e-3, 'multi-LoRA must alter output, got rel_l2=${rel_diff}'
	rel_l, max_l := qpg_rel_l2_and_max_abs(got_lora, cpu_lora_out)
	eprintln('PARITY qwen_dit_multi_lora: rel_l2=${rel_l:.6f} max_abs=${max_l:.6f} (n=${cpu_lora_out.len})')
	assert rel_l < 0.02 && max_l < 0.05, 'multi-LoRA GPU vs CPU failed rel_l2=${rel_l} max_abs=${max_l}'

	qwen_dit_forward_with_hash(mut gpu_w, &cfg, d_lat, 2, 2, f32(0.5), d_cond, 3, ch_ml,
		mut kv_cache, true, false, map[string][]GpuLoraAdapter{}, 2, &empty_ctrl, d_vel,
		unsafe { &int(d_nf) }, stream) or { panic(err) }
	got_restored := qpg_d2h_f32(d_vel, cpu_base.len, stream)
	rel_r, _ := qpg_rel_l2_and_max_abs(got_restored, got_base)
	assert rel_r < 1e-5, 'clearing multi-LoRA must restore exact baseline, got rel_l2=${rel_r}'
}

// Verifies 2-layer Qwen3-VL GPU text encoder (text_encoder_qwen, including Textual Inversion
// splicing) matches CPU text_encoder_qwen.v oracle (rel_l2 < 0.02).
fn test_gpu_text_encoder_qwen_and_ti_vs_cpu_parity() {
	assert cuda.is_cuda_enabled() && cuda.device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	stream := cuda.stream_create_non_blocking()
	assert stream != unsafe { nil }
	defer { cuda.stream_destroy(stream) }
	d_nf := cuda.malloc_device(u64(sizeof(int))) or { panic(err) }
	defer { cuda.free_device(d_nf) }

	cfg := qpg_tiny_te_cfg()
	w := qpg_init_te_weights(&cfg, 91)
	cpu_te := new_qwen_text_encoder(cfg, w) or { panic(err) }
	mut gpu_w := qpg_upload_te_weights(&cfg, &w, stream)
	defer { free_gpu_weights(mut gpu_w) }

	prompt := 'studio lamp'
	ids := [12, 45, 78, 102, 13]
	cpu_plain, cpu_len := cpu_te.encode_tokens_f32(ids, []QwenPos3D{}, none, []f32{}, 0) or {
		panic(err)
	}
	g_buf, g_len, _ := gpu_qwen_encode_tokens_device_ex(mut gpu_w, &cfg, ids, unsafe { nil },
		[]int{}, 0, unsafe { &int(d_nf) }, stream) or { panic('TE GPU failed: ${err}') }
	defer { cuda.free_device(g_buf.dev_ptr) }
	assert g_len == cpu_len
	got_plain := qpg_d2h_bf16_f32(g_buf.dev_ptr, cpu_plain.len, stream)
	rel_p, max_p := qpg_rel_l2_and_max_abs(got_plain, cpu_plain)
	eprintln('PARITY text_encoder_qwen: rel_l2=${rel_p:.6f} max_abs=${max_p:.6f} (n=${cpu_plain.len})')
	assert rel_p < 0.02 && max_p < 0.05, 'TE GPU vs CPU failed rel_l2=${rel_p} max_abs=${max_p}'

	// Textual Inversion splice parity against CPU reference.
	ti_vecs := qpg_det_f32(2 * cfg.hidden_size, 707, 0.5)
	patch := PromptEmbeddingPatch{
		embedding_names: ['test_ti']
		cleaned_prompt:  prompt
		hidden_dim:      cfg.hidden_size
		slices:          [
			EmbeddingPatchSlice{
				token_pos:  2
				trigger:    'test_ti'
				weight:     1.0
				vectors:    ti_vecs
				num_tokens: 2
				hidden_dim: cfg.hidden_size
			},
		]
	}
	cpu_ti, cpu_ti_len := cpu_te.encode_tokens_f32(ids, []QwenPos3D{}, patch, []f32{}, 0) or {
		panic(err)
	}
	g_ti_buf, g_ti_len, _ := gpu_qwen_encode_tokens_device_ex(mut gpu_w, &cfg, ids, &patch,
		[]int{}, 0, unsafe { &int(d_nf) }, stream) or { panic('TE TI GPU failed: ${err}') }
	defer { cuda.free_device(g_ti_buf.dev_ptr) }
	assert g_ti_len == cpu_ti_len && g_ti_len == cpu_len + 2
	got_ti := qpg_d2h_bf16_f32(g_ti_buf.dev_ptr, cpu_ti.len, stream)
	rel_ti, max_ti := qpg_rel_l2_and_max_abs(got_ti, cpu_ti)
	eprintln('PARITY text_encoder_qwen_ti: rel_l2=${rel_ti:.6f} max_abs=${max_ti:.6f} (n=${cpu_ti.len})')
	assert rel_ti < 0.02 && max_ti < 0.05, 'TE TI GPU vs CPU failed rel_l2=${rel_ti} max_abs=${max_ti}'
}

// Verifies Qwen 2.1 GPU VAE (vae_qwen21) encode and decode match CPU vae_qwen21.v oracle
// (rel_l2 < 0.02, max_abs < 0.05) across resblock, mid-attn, and channel norm.
fn test_gpu_vae_qwen21_encode_decode_vs_cpu_parity() {
	assert cuda.is_cuda_enabled() && cuda.device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	stream := cuda.stream_create_non_blocking()
	assert stream != unsafe { nil }
	defer { cuda.stream_destroy(stream) }
	d_nf := cuda.malloc_device(u64(sizeof(int))) or { panic(err) }
	defer { cuda.free_device(d_nf) }

	cfg := qpg_tiny_vae_cfg(1)
	w := qpg_init_vae_weights(&cfg, 202)
	cpu_vae := new_qwen21_vae(cfg, w, 0, 0, .cosine, true) or { panic(err) }
	mut gpu_w := qpg_upload_vae_weights(&w, stream)
	defer { free_gpu_weights(mut gpu_w) }

	// Decode parity: [1, z_dim, 2, 2] -> [1, 4, 2, 2].
	lat := qpg_det_f32(cfg.z_dim * 4, 303, 0.7)
	cpu_dec, _, _ := vae_decode_nchw_single(&cpu_vae, lat, 2, 2) or { panic(err) }
	d_lat_bf16 := qpg_upload_bf16_raw(lat, stream)
	defer { cuda.free_device(d_lat_bf16) }
	got_dec, dc, dh, dw := gpu_qwen_vae_decode(mut gpu_w, &cfg, d_lat_bf16, 2, 2,
		unsafe { &int(d_nf) }, stream) or { panic('VAE GPU decode failed: ${err}') }
	assert dc == 4 && dh == 2 && dw == 2
	rel_d, max_d := qpg_rel_l2_and_max_abs(got_dec, cpu_dec)
	eprintln('PARITY vae_qwen21_decode: rel_l2=${rel_d:.6f} max_abs=${max_d:.6f} (n=${cpu_dec.len})')
	assert rel_d < 0.02 && max_d < 0.05, 'VAE decode GPU vs CPU failed rel_l2=${rel_d} max_abs=${max_d}'

	// Encode parity: 2x2 RGBA image -> [1, z_dim, 2, 2].
	px := [u8(32), 128, 220, 255, u8(200), 64, 90, 180, u8(10), 240, 110, 200, u8(150), 140, 50,
		255]
	img := DecodedPixels{
		pixels:   px
		width:    2
		height:   2
		channels: 4
		mime:     'image/png'
	}
	cpu_enc, _, _ := cpu_vae.encode(px, 2, 2, 4) or { panic(err) }
	got_enc, eh, ew := gpu_qwen_vae_encode(mut gpu_w, &cfg, &img, unsafe { &int(d_nf) },
		stream) or { panic('VAE GPU encode failed: ${err}') }
	assert eh == 2 && ew == 2
	rel_e, max_e := qpg_rel_l2_and_max_abs(got_enc, cpu_enc)
	eprintln('PARITY vae_qwen21_encode: rel_l2=${rel_e:.6f} max_abs=${max_e:.6f} (n=${cpu_enc.len})')
	assert rel_e < 0.02 && max_e < 0.05, 'VAE encode GPU vs CPU failed rel_l2=${rel_e} max_abs=${max_e}'
}

// Verifies full-graph load_gpu_qwen_runtime -> generate_gpu -> unload cycle:
// RGB/RGBA output, seed determinism, CFG, img2img/inpaint, fail-fast ControlNet
// and unkeyed LoRA guards, zero disk writes, and exact 0 leaked VRAM bytes.
fn test_gpu_qwen21_e2e_pipeline_parity_guards_and_vram_leaks() {
	assert cuda.is_cuda_enabled() && cuda.device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	tmp := os.join_path(os.temp_dir(), 'esv_qwen21_fullgraph_e2e_${os.getpid()}')
	os.rmdir_all(tmp) or {}
	os.mkdir_all(tmp) or { panic(err) }
	defer { os.rmdir_all(tmp) or {} }

	qpg_write_tiny_qwen21_ckpt(tmp, 1001)

	make_plan := fn (bg BackgroundMode, cfg_scale f32, denoise f32, steps int) WorkflowPlan {
		return WorkflowPlan{
			model:              'qwen21-tiny-oracle'
			arch:               .qwen_image_21
			prompt:             'sunlit ceramic vase'
			negative_prompt:    'dark blurry'
			seed:               77
			output_format:      .png
			output_compression: 95
			background:         bg
			response_format:    'b64_json'
			stages:             [WorkflowStage{ kind: .txt2img, width: 2, height: 2, steps: steps, cfg_scale: cfg_scale, denoise: denoise, sampler: .euler, scheduler: .flow_match, upscale_factor: 1.0 }]
		}
	}

	// Warm context across the exact generate+encode+CFG+graph paths before strict 0-byte VRAM leak check.
	warm_init := DecodedPixels{ pixels: []u8{len: 2 * 2 * 3, init: u8(12)}, width: 2, height: 2, channels: 3, mime: 'image/png' }
	warm_mask := DecodedPixels{ pixels: []u8{len: 2 * 2 * 3, init: u8(255)}, width: 2, height: 2, channels: 3, mime: 'image/png' }
	mut warm := load_gpu_qwen_runtime(tmp, '', .qwen_image_21) or { panic(err) }
	_ = warm.generate_gpu(make_plan(.opaque, 2.0, 1.0, 2), 1, none, none, []EncodedImage{}, map[string][]GpuLoraAdapter{}, 0, unsafe { nil }, true) or {
		warm.free()
		panic(err)
	}
	_ = warm.generate_gpu(make_plan(.opaque, 1.0, 1.0, 2), 1, none, none, []EncodedImage{}, map[string][]GpuLoraAdapter{}, 0, unsafe { nil }, true) or {
		warm.free()
		panic(err)
	}
	_ = warm.generate_gpu(make_plan(.opaque, 1.0, 0.5, 2), 1, warm_init, warm_mask, []EncodedImage{}, map[string][]GpuLoraAdapter{}, 0, unsafe { nil }, true) or {
		warm.free()
		panic(err)
	}
	warm.free()

	free_before := qpg_vram_free()
	files_before := qpg_dir_snapshot(tmp)

	mut rt := load_gpu_qwen_runtime(tmp, '', .qwen_image_21) or { panic(err) }
	loaded_bytes := rt.resident_bytes()
	// Avoid racing device-global cudaMemGetInfo against sibling GPU processes;
	// assert exact component VRAM accounting and non-nil live device pointers.
	assert loaded_bytes > 0
	assert rt.has_stream && rt.stream != unsafe { nil } && rt.d_nonfinite != unsafe { nil }
	assert rt.te_weights.total_vram_bytes > 0 && rt.dit_weights.total_vram_bytes > 0
		&& rt.vae_weights.total_vram_bytes > 0
	assert loaded_bytes == rt.te_weights.total_vram_bytes + rt.dit_weights.total_vram_bytes +
		rt.vae_weights.total_vram_bytes + rt.controlnet_weights.total_vram_bytes
	assert rt.te_weights.dense_tensors.len > 0 && rt.dit_weights.dense_tensors.len > 0
		&& rt.vae_weights.dense_tensors.len > 0
	for _, b in rt.te_weights.dense_tensors {
		assert b.dev_ptr != unsafe { nil }
	}
	for _, b in rt.dit_weights.dense_tensors {
		assert b.dev_ptr != unsafe { nil }
	}
	for _, b in rt.vae_weights.dense_tensors {
		assert b.dev_ptr != unsafe { nil }
	}

	// Fail-fast: ControlNet maps without loaded ControlNet weights must error.
	cn_px := []u8{len: 2 * 2 * 3, init: u8(255)}
	cn_img := encode_image(cn_px, 2, 2, 3, .png, 90, 0) or { panic(err) }
	if _ := rt.generate_gpu(make_plan(.opaque, 1.0, 1.0, 2), 42, none, none, [cn_img],
		map[string][]GpuLoraAdapter{}, 0, unsafe { nil }, true)
	{
		rt.free()
		assert false, 'control_maps without loaded ControlNet weights must fail fast'
	}

	// Deterministic RGB + CFG + RGBA + img2img/inpaint.
	p_rgb := make_plan(.opaque, 2.0, 1.0, 2)
	img1 := rt.generate_gpu(p_rgb, 42, none, none, []EncodedImage{},
		map[string][]GpuLoraAdapter{}, 0, unsafe { nil }, true) or {
		rt.free()
		panic(err)
	}
	img2 := rt.generate_gpu(p_rgb, 42, none, none, []EncodedImage{},
		map[string][]GpuLoraAdapter{}, 0, unsafe { nil }, true) or {
		rt.free()
		panic(err)
	}
	assert img1.data == img2.data, 'same seed must yield identical PNG'
	dec1 := decode_image(img1.data) or { panic(err) }
	assert dec1.width == 2 && dec1.height == 2 && dec1.channels == 3

	img_rgba := rt.generate_gpu(make_plan(.transparent, 1.0, 1.0, 2), 42, none, none,
		[]EncodedImage{}, map[string][]GpuLoraAdapter{}, 0, unsafe { nil }, true) or {
		rt.free()
		panic(err)
	}
	dec_rgba := decode_image(img_rgba.data) or { panic(err) }
	assert dec_rgba.channels == 4

	init_px := [u8(12), 44, 188, u8(12), 44, 188, u8(12), 44, 188, u8(12), 44, 188]
	mask_px := [u8(0), 0, 0, u8(255), 255, 255, u8(0), 0, 0, u8(255), 255, 255]
	init_dec := DecodedPixels{ pixels: init_px, width: 2, height: 2, channels: 3, mime: 'image/png' }
	mask_dec := DecodedPixels{ pixels: mask_px, width: 2, height: 2, channels: 3, mime: 'image/png' }
	img_inp := rt.generate_gpu(make_plan(.opaque, 1.0, 0.5, 2), 42, init_dec, mask_dec,
		[]EncodedImage{}, map[string][]GpuLoraAdapter{}, 0, unsafe { nil }, true) or {
		rt.free()
		panic(err)
	}
	dec_inp := decode_image(img_inp.data) or { panic(err) }
	assert dec_inp.pixels[0] == 12 && dec_inp.pixels[1] == 44 && dec_inp.pixels[2] == 188

	// Verify zero files written inside checkpoint directory.
	assert qpg_dir_snapshot(tmp) == files_before

	// Idempotent free, exact process-local teardown invariants, and jitter-proof VRAM leak check.
	rt.free()
	rt.free()
	assert rt.resident_bytes() == 0 && loaded_bytes > 0
	assert !rt.has_stream && rt.stream == unsafe { nil } && rt.d_nonfinite == unsafe { nil }
	assert rt.te_weights.dense_tensors.len == 0 && rt.dit_weights.dense_tensors.len == 0
		&& rt.vae_weights.dense_tensors.len == 0
	assert rt.te_weights.bf16_cache.len == 0 && rt.dit_weights.bf16_cache.len == 0
		&& rt.vae_weights.bf16_cache.len == 0
	assert rt.te_weights.fp8_stream == unsafe { nil } && rt.dit_weights.fp8_stream == unsafe { nil }
		&& rt.vae_weights.fp8_stream == unsafe { nil }
	free_after := qpg_vram_free()
	if free_after < free_before {
		mut prev := free_after
		mut ds := []i64{cap: 2}
		for _ in 0 .. 2 {
			mut rtp := load_gpu_qwen_runtime(tmp, '', .qwen_image_21) or { panic(err) }
			_ = rtp.generate_gpu(p_rgb, 42, none, none, []EncodedImage{}, map[string][]GpuLoraAdapter{}, 0, unsafe { nil }, true) or {
				rtp.free()
				panic(err)
			}
			rtp.free()
			cur := qpg_vram_free()
			ds << i64(cur) - i64(prev)
			prev = cur
		}
		assert !(ds[0] < 0 && ds[1] < 0), 'VRAM leaked across load->generate->free: before=${free_before} after=${free_after} confirm_deltas=${ds}'
	}
}

fn test_qwen_dit_batched_cfg_and_graph_capture_parity_gpu() {
	assert cuda.is_cuda_enabled() && cuda.device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	stream := cuda.stream_create_non_blocking()
	assert stream != unsafe { nil }
	d_nf := cuda.malloc_device(u64(sizeof(int))) or { panic(err) }
	defer {
		cuda.free_device(d_nf)
		cuda.stream_destroy(stream)
	}

	cfg := qpg_tiny_dit_cfg(.qwen_image_21)
	dit_w := qpg_init_dit_weights(&cfg, 9101)
	mut gpu_w := qpg_upload_dit_weights(&cfg, &dit_w, stream)
	defer {
		free_gpu_weights(mut gpu_w)
	}

	lat_h := 2
	lat_w := 2
	cond_len := 3
	lat_elems := cfg.in_channels * lat_h * lat_w
	lat0 := qpg_det_f32(lat_elems, 9201, 0.35)
	lat1 := qpg_det_f32(lat_elems, 9202, 0.35)
	lat2 := qpg_det_f32(lat_elems, 9203, 0.35)
	cond := qpg_det_f32(cond_len * cfg.context_in_dim, 9210, 0.35)
	uncond := qpg_det_f32(cond_len * cfg.context_in_dim, 9211, 0.35)

	d_lat0 := qpg_upload_f32_raw(lat0, stream)
	d_lat1 := qpg_upload_f32_raw(lat1, stream)
	d_lat2 := qpg_upload_f32_raw(lat2, stream)
	d_cond := qpg_upload_bf16_raw(cond, stream)
	d_uncond := qpg_upload_bf16_raw(uncond, stream)
	d_seq_c := cuda.malloc_device(u64(lat_elems * 4)) or { panic(err) }
	d_seq_u := cuda.malloc_device(u64(lat_elems * 4)) or { panic(err) }
	d_bat_c := cuda.malloc_device(u64(lat_elems * 4)) or { panic(err) }
	d_bat_u := cuda.malloc_device(u64(lat_elems * 4)) or { panic(err) }
	d_grp_c := cuda.malloc_device(u64(lat_elems * 4)) or { panic(err) }
	d_grp_u := cuda.malloc_device(u64(lat_elems * 4)) or { panic(err) }
	defer {
		cuda.free_device(d_lat0)
		cuda.free_device(d_lat1)
		cuda.free_device(d_lat2)
		cuda.free_device(d_cond)
		cuda.free_device(d_uncond)
		cuda.free_device(d_seq_c)
		cuda.free_device(d_seq_u)
		cuda.free_device(d_bat_c)
		cuda.free_device(d_bat_u)
		cuda.free_device(d_grp_c)
		cuda.free_device(d_grp_u)
	}

	empty_loras := map[string][]GpuLoraAdapter{}
	empty_ctrl := GpuQwenDitControlInput{}
	nf_ptr := unsafe { &int(d_nf) }

	// Warm CUDA / cuBLAS handles and one-time driver graph pool slabs (bsz=1 and bsz=2) before strict 0-byte leak check.
	cond_b_bytes := u64(cond_len * cfg.context_in_dim * 2)
	cond_h_b := qwen_dit_hash_bf16_device(d_cond, cond_b_bytes, stream) or { panic(err) }
	uncond_h_b := qwen_dit_hash_bf16_device(d_uncond, cond_b_bytes, stream) or { panic(err) }
	mut warm_kv := GpuQwenPrefixKvCache{}
	mut warm_kvu := GpuQwenPrefixKvCache{}
	qwen_dit_forward_with_hash(mut gpu_w, &cfg, d_lat0, lat_h, lat_w, f32(0.8), d_cond, cond_len, cond_h_b, mut warm_kv, true, false, empty_loras, 0, &empty_ctrl, d_seq_c, nf_ptr, stream) or { panic(err) }
	mut warm_g := GpuQwenStepGraph{}
	mut warm_nil_kv := unsafe { &GpuQwenPrefixKvCache(nil) }
	gpu_qwen_dit_graph_step(mut warm_g, mut gpu_w, &cfg, d_lat0, lat_h, lat_w, f32(0.8), cond_len, mut warm_kv, mut warm_nil_kv, 1, empty_loras, 0, &empty_ctrl, d_grp_c, unsafe { nil }, nf_ptr, stream) or { panic(err) }
	qwen_dit_forward_cfg_batched_with_hash(mut gpu_w, &cfg, d_lat0, lat_h, lat_w, f32(0.8), d_cond, cond_len, cond_h_b, d_uncond, uncond_h_b, mut warm_kv, mut warm_kvu, true, false, empty_loras, 0, &empty_ctrl, d_bat_c, d_bat_u, nf_ptr, stream) or { panic(err) }
	mut warm_kvu_ptr := &warm_kvu
	gpu_qwen_dit_graph_step(mut warm_g, mut gpu_w, &cfg, d_lat0, lat_h, lat_w, f32(0.8), cond_len, mut warm_kv, mut warm_kvu_ptr, 2, empty_loras, 0, &empty_ctrl, d_grp_c, d_grp_u, nf_ptr, stream) or { panic(err) }
	warm_g.free()
	warm_kvu.free()
	warm_kv.free()
	assert cuda.stream_synchronize(stream) == 0

	free_before := qpg_vram_free()

	// --- Part 1: Batched CFG (bsz=2) vs Sequential (bsz=1 x 2) parity (Rule 27) ---
	mut kv_seq_c := GpuQwenPrefixKvCache{}
	mut kv_seq_u := GpuQwenPrefixKvCache{}
	mut kv_bat_c := GpuQwenPrefixKvCache{}
	mut kv_bat_u := GpuQwenPrefixKvCache{}
	defer {
		kv_seq_c.free()
		kv_seq_u.free()
		kv_bat_c.free()
		kv_bat_u.free()
	}

	qwen_dit_forward_with_hash(mut gpu_w, &cfg, d_lat0, lat_h, lat_w, f32(0.85), d_cond, cond_len,
		cond_h_b, mut kv_seq_c, true, false, empty_loras, 0, &empty_ctrl, d_seq_c, nf_ptr, stream) or {
		panic(err)
	}
	qwen_dit_forward_with_hash(mut gpu_w, &cfg, d_lat0, lat_h, lat_w, f32(0.85), d_uncond,
		cond_len, uncond_h_b, mut kv_seq_u, true, false, empty_loras, 0, &empty_ctrl, d_seq_u,
		nf_ptr, stream) or {
		panic(err)
	}
	seq_c := qpg_d2h_f32(d_seq_c, lat_elems, stream)
	seq_u := qpg_d2h_f32(d_seq_u, lat_elems, stream)

	qwen_dit_forward_cfg_batched_with_hash(mut gpu_w, &cfg, d_lat0, lat_h, lat_w, f32(0.85),
		d_cond, cond_len, cond_h_b, d_uncond, uncond_h_b, mut kv_bat_c, mut kv_bat_u, true, false,
		empty_loras, 0, &empty_ctrl, d_bat_c, d_bat_u, nf_ptr, stream) or { panic(err) }
	bat_c := qpg_d2h_f32(d_bat_c, lat_elems, stream)
	bat_u := qpg_d2h_f32(d_bat_u, lat_elems, stream)

	rel_bc, max_bc := qpg_rel_l2_and_max_abs(bat_c, seq_c)
	rel_bu, max_bu := qpg_rel_l2_and_max_abs(bat_u, seq_u)
	println('PARITY qwen_dit_batched_cfg cond rel_l2=${rel_bc:.6e} max_abs=${max_bc:.6e} uncond rel_l2=${rel_bu:.6e} max_abs=${max_bu:.6e}')
	assert rel_bc < 0.005, 'batched CFG cond rel_l2=${rel_bc}'
	assert rel_bu < 0.005, 'batched CFG uncond rel_l2=${rel_bu}'
	rel_cu_diff, _ := qpg_rel_l2_and_max_abs(bat_c, bat_u)
	assert rel_cu_diff > 1e-3, 'positive control: cond and uncond outputs must differ'

	// --- Part 2: CUDA Graph capture vs eager parity for bsz=2 (CFG) ---
	mut g_b2 := GpuQwenStepGraph{}
	defer { g_b2.free() }
	mut kv_bat_u_ptr := &kv_bat_u
	mut prev_sig := []f32{}
	step_lats := [d_lat1, d_lat2]
	step_sigmas := [f32(0.65), f32(0.25)]
	for si, dl in step_lats {
		sg := step_sigmas[si]
		qwen_dit_forward_cfg_batched_with_hash(mut gpu_w, &cfg, dl, lat_h, lat_w, sg, d_cond,
			cond_len, cond_h_b, d_uncond, uncond_h_b, mut kv_bat_c, mut kv_bat_u, true, false,
			empty_loras, 0, &empty_ctrl, d_bat_c, d_bat_u, nf_ptr, stream) or { panic(err) }
		eager_c := qpg_d2h_f32(d_bat_c, lat_elems, stream)
		eager_u := qpg_d2h_f32(d_bat_u, lat_elems, stream)

		gpu_qwen_dit_graph_step(mut g_b2, mut gpu_w, &cfg, dl, lat_h, lat_w, sg, cond_len,
			mut kv_bat_c, mut kv_bat_u_ptr, 2, empty_loras, 0, &empty_ctrl, d_grp_c, d_grp_u,
			nf_ptr, stream) or { panic(err) }
		grp_c := qpg_d2h_f32(d_grp_c, lat_elems, stream)
		grp_u := qpg_d2h_f32(d_grp_u, lat_elems, stream)

		rel_gc, max_gc := qpg_rel_l2_and_max_abs(grp_c, eager_c)
		rel_gu, max_gu := qpg_rel_l2_and_max_abs(grp_u, eager_u)
		println('PARITY qwen_dit_graph_b2 step=${si} sigma=${sg} cond rel_l2=${rel_gc:.6e} max_abs=${max_gc:.6e} uncond rel_l2=${rel_gu:.6e} max_abs=${max_gu:.6e} replays=${g_b2.replays}')
		assert rel_gc < 1e-4, 'graph bsz=2 cond mismatch step=${si}: rel_l2=${rel_gc}'
		assert rel_gu < 1e-4, 'graph bsz=2 uncond mismatch step=${si}: rel_l2=${rel_gu}'
		if prev_sig.len > 0 {
			step_delta, _ := qpg_rel_l2_and_max_abs(grp_c, prev_sig)
			assert step_delta > 1e-3, 'graph must reflect updated sigma/latent across replays'
		}
		prev_sig = grp_c.clone()
	}
	assert g_b2.captured && g_b2.replays == 2

	// --- Part 3: CUDA Graph capture vs eager parity for bsz=1 (Turbo) ---
	mut g_b1 := GpuQwenStepGraph{}
	defer { g_b1.free() }
	mut nil_kv := unsafe { &GpuQwenPrefixKvCache(nil) }
	for si, dl in step_lats {
		sg := step_sigmas[si]
		qwen_dit_forward_with_hash(mut gpu_w, &cfg, dl, lat_h, lat_w, sg, d_cond, cond_len,
			cond_h_b, mut kv_seq_c, true, false, empty_loras, 0, &empty_ctrl, d_seq_c, nf_ptr,
			stream) or {
			panic(err)
		}
		eager_1 := qpg_d2h_f32(d_seq_c, lat_elems, stream)

		gpu_qwen_dit_graph_step(mut g_b1, mut gpu_w, &cfg, dl, lat_h, lat_w, sg, cond_len,
			mut kv_seq_c, mut nil_kv, 1, empty_loras, 0, &empty_ctrl, d_grp_c, unsafe { nil },
			nf_ptr, stream) or { panic(err) }
		grp_1 := qpg_d2h_f32(d_grp_c, lat_elems, stream)
		rel_g1, max_g1 := qpg_rel_l2_and_max_abs(grp_1, eager_1)
		println('PARITY qwen_dit_graph_b1 step=${si} sigma=${sg} rel_l2=${rel_g1:.6e} max_abs=${max_g1:.6e} replays=${g_b1.replays}')
		assert rel_g1 < 1e-4, 'graph bsz=1 mismatch step=${si}: rel_l2=${rel_g1}'
	}
	assert g_b1.captured && g_b1.replays == 2

	// Clean up request-local graphs & KV caches; verify teardown invariants and zero monotonic leak.
	g_b2.free()
	g_b2.free()
	g_b1.free()
	kv_seq_c.free()
	kv_seq_u.free()
	kv_bat_c.free()
	kv_bat_u.free()
	for gp in [&g_b2, &g_b1] {
		assert !gp.captured && gp.graph == unsafe { nil } && gp.exec == unsafe { nil }
		assert gp.d_lat_in == unsafe { nil } && gp.d_cond_out == unsafe { nil } && gp.d_uncond_out == unsafe { nil }
	}
	for kp in [&kv_seq_c, &kv_seq_u, &kv_bat_c, &kv_bat_u] {
		assert !kp.valid && kp.k_prefix.len == 0 && kp.v_prefix.len == 0
		assert kp.kv_all_arena.blocks.len == 0 && kp.kv_b2_arena.blocks.len == 0
		assert kp.d_k_all == unsafe { nil } && kp.d_v_all == unsafe { nil }
			&& kp.d_k_b2_all == unsafe { nil } && kp.d_v_b2_all == unsafe { nil }
	}
	assert cuda.stream_synchronize(stream) == 0
	free_after := qpg_vram_free()
	if free_after < free_before {
		mut prev := free_after
		mut ds := []i64{cap: 2}
		for _ in 0 .. 2 {
			mut kbc := GpuQwenPrefixKvCache{}
			mut kbu := GpuQwenPrefixKvCache{}
			mut kbu_p := &kbu
			mut gb2 := GpuQwenStepGraph{}
			qwen_dit_forward_cfg_batched_with_hash(mut gpu_w, &cfg, d_lat0, lat_h, lat_w, f32(0.85), d_cond, cond_len, cond_h_b, d_uncond, uncond_h_b, mut kbc, mut kbu, true, false, empty_loras, 0, &empty_ctrl, d_bat_c, d_bat_u, nf_ptr, stream) or { panic(err) }
			gpu_qwen_dit_graph_step(mut gb2, mut gpu_w, &cfg, d_lat1, lat_h, lat_w, f32(0.65), cond_len, mut kbc, mut kbu_p, 2, empty_loras, 0, &empty_ctrl, d_grp_c, d_grp_u, nf_ptr, stream) or { panic(err) }
			gb2.free()
			kbc.free()
			kbu.free()
			assert cuda.stream_synchronize(stream) == 0
			cur := qpg_vram_free()
			ds << i64(cur) - i64(prev)
			prev = cur
		}
		assert !(ds[0] < 0 && ds[1] < 0), 'VRAM leak in batched CFG / graph capture: before=${free_before} after=${free_after} confirm_deltas=${ds}'
	}
}

fn test_qwen21_ext_features_gpu_and_zero_leak() {
	assert cuda.is_cuda_enabled() && cuda.device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	tmp := os.join_path(os.temp_dir(), 'esv_qwen21_ext_gpu_${os.getpid()}')
	os.rmdir_all(tmp) or {}
	os.mkdir_all(tmp) or { panic(err) }
	defer { os.rmdir_all(tmp) or {} }
	qpg_write_tiny_qwen21_ckpt(tmp, 2101)
	mut rt := load_gpu_qwen_runtime(tmp, '', .qwen_image_21) or { panic(err) }
	defer { rt.free() }
	mut previews := &QpgPreviewBox{}
	rt.set_preview_callback(fn [mut previews] (b64 string) {
		previews.items << b64
	}, 2)
	empty_patch := PromptEmbeddingPatch{}
	stage := WorkflowStage{ kind: .txt2img, width: 2, height: 2, steps: 4, cfg_scale: 1.0, denoise: 1.0, sampler: .euler, scheduler: .flow_match, upscale_factor: 1.0 }
	base_plan := WorkflowPlan{ model: 'qwen21-ext', arch: .qwen_image_21, prompt: 'red vase', output_format: .png, output_compression: 95, background: .opaque, response_format: 'b64_json', stages: [stage] }
	base_img := rt.generate_gpu(base_plan, 17, none, none, []EncodedImage{}, map[string][]GpuLoraAdapter{}, 0, &empty_patch, true) or { panic(err) }
	assert previews.items.len == 2
	// prompt_schedule + ToMe + regional_zones + reference_guide + attribute_cutoff + Control-LoRA hint all execute cleanly and alter output.
	init_px := DecodedPixels{ pixels: []u8{len: 12, init: u8(90)}, width: 2, height: 2, channels: 3, mime: 'image/png' }
	ext_plan := WorkflowPlan{
		...base_plan
		prompt_schedule:   [
			StepPromptEntry{ step: 0, prompt: 'red vase' },
			StepPromptEntry{ step: 2, prompt: 'blue lamp' },
		]
		token_merge_ratio: 0.25
		attribute_cutoff:  AttributeCutoff{ targets: ['red'], weight: 0.8 }
		regional_zones:    [PromptZone{ x1: 0.0, y1: 0.0, x2: 0.5, y2: 1.0, prompt: 'gold sky', weight: 1.0, feather: 0.0 }]
		reference_guide:   ReferenceGuideConfig{ weight: 0.6, style_fidelity: 0.5 }
	}
	ext_img := rt.generate_gpu(ext_plan, 17, init_px, none, []EncodedImage{}, map[string][]GpuLoraAdapter{}, 0, &empty_patch, true) or { panic(err) }
	assert ext_img.data != base_img.data
	// Control-LoRA hint + unbound control_lora fail-fast guard.
	if _ := rt.generate_gpu(WorkflowPlan{ ...base_plan, control_lora: [AdapterSpec{ name: 'c1', path: 'c1.safetensors', scale: 1.0 }] }, 17, none, none, []EncodedImage{}, map[string][]GpuLoraAdapter{}, 0, &empty_patch, true) {
		assert false, 'unbound control_lora must fail fast'
	}
	rt.set_control_lora(map[string][]GpuLoraAdapter{}, []f32{len: 4 * 2 * 2, init: f32(0.4)}, f32(0.75)) or { panic(err) }
	ctrl_img := rt.generate_gpu(base_plan, 17, none, none, []EncodedImage{}, map[string][]GpuLoraAdapter{}, 0, &empty_patch, true) or { panic(err) }
	assert ctrl_img.data != base_img.data
	rt.clear_control_lora()
	// Device ToMe helper shrinks cond_len directly.
	cb := rt.encode_prompt_gpu('red red red vase', &empty_patch) or { panic(err) }
	orig_l := int(cb.shape[0])
	tb, did_tome := qp_apply_prompt_cutoff_and_tome_buf('red red red vase', cb, rt.dit_cfg.context_in_dim, &AttributeCutoff{ targets: ['red'], weight: 0.5 }, f32(0.5), rt.stream) or { panic(err) }
	defer { cuda.free_device(tb.dev_ptr) }
	assert did_tome && int(tb.shape[0]) < orig_l
}

struct QpgPreviewBox {
mut:
	items []string
}

fn qpg_write_tiny_qwen21_ckpt(tmp string, seed_base u64) {
	te_cfg := qpg_tiny_te_cfg()
	te_w := qpg_init_te_weights(&te_cfg, seed_base)
	dit_cfg := qpg_tiny_dit_cfg(.qwen_image_21)
	dit_w := qpg_init_dit_weights(&dit_cfg, seed_base + 1)
	vae_cfg := qpg_tiny_vae_cfg(1)
	vae_w := qpg_init_vae_weights(&vae_cfg, seed_base + 2)
	os.mkdir_all(os.join_path(tmp, 'text_encoder')) or { panic(err) }
	os.write_file(os.join_path(tmp, 'text_encoder', 'config.json'), '{"model_type":"qwen3_vl","text_config":{"num_hidden_layers":2,"hidden_size":16,"intermediate_size":32,"num_attention_heads":2,"num_key_value_heads":1,"head_dim":8,"vocab_size":256,"rope_theta":10000.0,"rms_norm_eps":1e-6,"rope_scaling":{"mrope_section":[2,1,1],"mrope_interleaved":true}},"vision_config":{"out_hidden_size":16}}') or { panic(err) }
	os.write_file(os.join_path(tmp, 'text_encoder', 'tokenizer.json'), qpg_byte_bpe_tokenizer_json()) or { panic(err) }
	qpg_write_safetensors(os.join_path(tmp, 'text_encoder', 'model.safetensors'), qpg_te_weights_to_safetensors(&te_cfg, &te_w))
	os.mkdir_all(os.join_path(tmp, 'transformer')) or { panic(err) }
	os.write_file(os.join_path(tmp, 'transformer', 'config.json'), '{"num_layers":2,"hidden_size":16,"num_attention_heads":2,"attention_head_dim":8,"mlp_ratio":2,"intermediate_size":32,"axes_dims_rope":[2,2,4],"causal_condition":true,"context_in_dim":16,"in_channels":4,"out_channels":4,"patch_size":1,"eps":1e-6,"rope_theta":10000.0}') or { panic(err) }
	qpg_write_safetensors(os.join_path(tmp, 'transformer', 'diffusion_pytorch_model.safetensors'), qpg_dit_weights_to_safetensors(&dit_cfg, &dit_w))
	os.mkdir_all(os.join_path(tmp, 'vae')) or { panic(err) }
	os.write_file(os.join_path(tmp, 'vae', 'config.json'), '{"z_dim":4,"in_channels":4,"out_channels":4,"base_dim":4,"decoder_base_dim":4,"dim_mult":[1],"scale_factor_spatial":1,"num_res_blocks":1,"eps":1e-6,"latents_mean":[-0.1,0.05,0.2,-0.15],"latents_std":[1.1,0.9,1.25,0.85]}') or { panic(err) }
	qpg_write_safetensors(os.join_path(tmp, 'vae', 'diffusion_pytorch_model.safetensors'), qpg_vae_weights_to_safetensors(&vae_w))
}

fn qpg_byte_bpe_tokenizer_json() string {
	mut vocab_entries := []string{cap: 256}
	for bi := 0; bi < 256; bi++ {
		rs := tokenizer.gpt2_byte_to_rune[bi].str()
		key := if rs == '"' {
			'\\"'
		} else if rs == '\\' {
			'\\\\'
		} else {
			rs
		}
		vocab_entries << '"${key}":${bi}'
	}
	return '{"model":{"type":"BPE","vocab":{${vocab_entries.join(',')}},"merges":[]},"added_tokens":[]}'
}
