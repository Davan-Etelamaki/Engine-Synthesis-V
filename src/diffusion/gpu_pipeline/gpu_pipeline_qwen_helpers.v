// Scope: Qwen-Image GPU pipeline test-support builders (deterministic weight
//        generators, safetensors writers, BF16 upload helpers, tiny checkpoint
//        fixtures) shared by gpu_pipeline_qwen_gpu_test.v and the CPU unit tests.
// Targets: cuda.malloc_device, cuda.memcpy_async, cuda.memcpy_sync, cuda.mem_info_bytes.
// Invariants: helpers are private to the diffusion module; no production
//             pipeline paths call them; all generated tensors are deterministic.
module gpu_pipeline

import crypto.sha256
import cuda
import encoding.binary
import encoding.hex
import math
import os
import tokenizer
import diffusion.core
import diffusion.cpu_arch
import diffusion.cpu_arch_te
import diffusion.gpu_weights

$if test && cuda ? {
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
	raw := core.philox_randn_f32(seed, n)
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

// Callers must invoke stage.sync_all() before consuming uploaded weights or returning.
fn qpg_upload_bf16_tensor_staged(mut stage QpPinnedH2dStage, mut w gpu_weights.GpuModelWeights, name string, vals []f32, shape []i64, stream cuda.Stream) {
	bytes_arr := qpg_f32_arr_to_bf16_bytes(vals)
	nbytes := u64(bytes_arr.len)
	dev_ptr := cuda.malloc_device(nbytes) or { panic('malloc failed for ${name}: ${err}') }
	if nbytes > 0 {
		stage.upload_bytes(dev_ptr, unsafe { voidptr(bytes_arr.data) }, nbytes, stream,
			'qpg_upload_bf16_tensor.${name}') or {
			core.sync_stream_log(stream, 'qpg_upload_bf16_tensor.err_cleanup')
			cuda.free_device(dev_ptr)
			panic('H2D failed for ${name}: ${err}')
		}
	}
	w.dense_tensors[name] = gpu_weights.GpuTensorBuf{
		name:    name
		dev_ptr: dev_ptr
		bytes:   nbytes
		dtype:   'BF16'
		shape:   shape
	}
	w.total_vram_bytes += nbytes
}

fn qpg_upload_bf16_tensor(mut w gpu_weights.GpuModelWeights, name string, vals []f32, shape []i64, stream cuda.Stream) {
	mut stage := new_qp_pinned_h2d_stage()
	defer {
		stage.free()
	}
	qpg_upload_bf16_tensor_staged(mut stage, mut w, name, vals, shape, stream)
	stage.sync_all() or { panic('H2D sync failed for ${name}: ${err}') }
}

fn qpg_upload_f32_raw(vals []f32, stream cuda.Stream) voidptr {
	nbytes := core.checked_mul_u64(u64(vals.len), u64(4)) or { panic(err) }
	ptr := cuda.malloc_device(nbytes) or { panic(err) }
	if nbytes > 0 {
		qp_h2d_bytes_pinned_sync(ptr, unsafe { voidptr(vals.data) }, nbytes, stream,
			'qpg_upload_f32_raw') or {
			core.sync_stream_log(stream, 'qpg_upload_f32_raw.err_cleanup')
			cuda.free_device(ptr)
			panic(err)
		}
	}
	return ptr
}

fn qpg_upload_bf16_raw(vals []f32, stream cuda.Stream) voidptr {
	raw := qpg_f32_arr_to_bf16_bytes(vals)
	nbytes := u64(raw.len)
	ptr := cuda.malloc_device(nbytes) or { panic(err) }
	if nbytes > 0 {
		qp_h2d_bytes_pinned_sync(ptr, unsafe { voidptr(raw.data) }, nbytes, stream,
			'qpg_upload_bf16_raw') or {
			core.sync_stream_log(stream, 'qpg_upload_bf16_raw.err_cleanup')
			cuda.free_device(ptr)
			panic(err)
		}
	}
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

fn qpg_tiny_dit_cfg(arch core.DiffusionArch) cpu_arch.QwenDitConfig {
	p := if arch == .qwen_image_v1 { 2 } else { 1 }
	return cpu_arch.QwenDitConfig{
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

fn qpg_init_dit_weights(cfg &cpu_arch.QwenDitConfig, seed u64) cpu_arch.QwenDitWeights {
	h := cfg.hidden_size
	inter := cfg.intermediate_size
	in_p := cfg.in_channels * cfg.patch_size * cfg.patch_size
	out_p := cfg.out_channels * cfg.patch_size * cfg.patch_size
	mut blocks := []cpu_arch.QwenDitBlockWeights{cap: cfg.num_layers}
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
		blocks << cpu_arch.QwenDitBlockWeights{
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
	return cpu_arch.QwenDitWeights{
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

fn qpg_upload_dit_weights(cfg &cpu_arch.QwenDitConfig, w &cpu_arch.QwenDitWeights, stream cuda.Stream) gpu_weights.GpuModelWeights {
	h := cfg.hidden_size
	inter := cfg.intermediate_size
	in_p := cfg.in_channels * cfg.patch_size * cfg.patch_size
	out_p := cfg.out_channels * cfg.patch_size * cfg.patch_size
	mut gw := gpu_weights.GpuModelWeights{
		arch: cfg.arch
	}
	mut stage := new_qp_pinned_h2d_stage()
	defer {
		stage.free()
	}
	qpg_upload_bf16_tensor_staged(mut stage, mut gw, 'img_in.weight', w.img_in, [i64(h), i64(in_p)], stream)
	qpg_upload_bf16_tensor_staged(mut stage, mut gw, 'modulation.1.weight', w.modulation_w, [i64(4 * h), i64(h)], stream)
	qpg_upload_bf16_tensor_staged(mut stage, mut gw, 'norm_out.linear.weight', w.norm_out_w, [i64(h), i64(h)], stream)
	qpg_upload_bf16_tensor_staged(mut stage, mut gw, 'proj_out.weight', w.proj_out_w, [i64(out_p), i64(h)],
		stream)
	qpg_upload_bf16_tensor_staged(mut stage, mut gw, 'time_text_embed.timestep_embedder.linear_1.weight',
		w.time_lin1, [i64(h), i64(h)], stream)
	qpg_upload_bf16_tensor_staged(mut stage, mut gw, 'time_text_embed.timestep_embedder.linear_2.weight',
		w.time_lin2, [i64(h), i64(h)], stream)
	qpg_upload_bf16_tensor_staged(mut stage, mut gw, 'txt_in.in_layer.weight', w.txt_in_layer, [i64(h),
		i64(cfg.context_in_dim)], stream)
	qpg_upload_bf16_tensor_staged(mut stage, mut gw, 'txt_in.out_layer.weight', w.txt_out_layer, [
		i64(h),
		i64(h),
	], stream)
	qpg_upload_bf16_tensor_staged(mut stage, mut gw, 'txt_in.text_norm.weight', w.txt_norm, [
		i64(cfg.context_in_dim),
	], stream)
	for l, blk in w.blocks {
		p := 'transformer_blocks.${l}'
		qpg_upload_bf16_tensor_staged(mut stage, mut gw, '${p}.attn.norm_q.weight', blk.norm_q, [
			i64(cfg.attention_head_dim),
		], stream)
		qpg_upload_bf16_tensor_staged(mut stage, mut gw, '${p}.attn.norm_k.weight', blk.norm_k, [
			i64(cfg.attention_head_dim),
		], stream)
		qpg_upload_bf16_tensor_staged(mut stage, mut gw, '${p}.attn.to_q.weight', blk.to_q, [i64(h), i64(h)],
			stream)
		qpg_upload_bf16_tensor_staged(mut stage, mut gw, '${p}.attn.to_k.weight', blk.to_k, [i64(h), i64(h)],
			stream)
		qpg_upload_bf16_tensor_staged(mut stage, mut gw, '${p}.attn.to_v.weight', blk.to_v, [i64(h), i64(h)],
			stream)
		qpg_upload_bf16_tensor_staged(mut stage, mut gw, '${p}.attn.to_out.0.weight', blk.to_out, [
			i64(h),
			i64(h),
		], stream)
		qpg_upload_bf16_tensor_staged(mut stage, mut gw, '${p}.img_mlp.gate_layer.weight', blk.mlp_gate, [
			i64(inter),
			i64(h),
		], stream)
		qpg_upload_bf16_tensor_staged(mut stage, mut gw, '${p}.img_mlp.proj.weight', blk.mlp_proj, [
			i64(inter),
			i64(h),
		], stream)
		qpg_upload_bf16_tensor_staged(mut stage, mut gw, '${p}.img_mlp.out.weight', blk.mlp_out, [
			i64(h),
			i64(inter),
		], stream)
	}
	stage.sync_all() or { panic('qpg_upload_dit_weights sync failed: ${err}') }
	return gw
}

fn qpg_dit_weights_to_safetensors(cfg &cpu_arch.QwenDitConfig, w &cpu_arch.QwenDitWeights) []QpgTensor {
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

fn qpg_tiny_te_cfg() cpu_arch_te.QwenTextEncoderConfig {
	return cpu_arch_te.QwenTextEncoderConfig{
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

fn qpg_init_te_weights(cfg &cpu_arch_te.QwenTextEncoderConfig, seed u64) cpu_arch_te.QwenTextEncoderWeights {
	h := cfg.hidden_size
	inter := cfg.intermediate_size
	kv := cfg.num_key_value_heads * cfg.head_dim
	mut fn_w := []f32{len: h}
	fn_d := qpg_det_f32(h, seed + 2, 0.1)
	for i := 0; i < h; i++ {
		fn_w[i] = f32(1.0) + fn_d[i]
	}
	mut layers := []cpu_arch_te.QwenEncoderLayerWeights{cap: cfg.num_hidden_layers}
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
		layers << cpu_arch_te.QwenEncoderLayerWeights{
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
	return cpu_arch_te.QwenTextEncoderWeights{
		embed_tokens: qpg_det_f32(cfg.vocab_size * h, seed + 1, 0.35)
		final_norm:   fn_w
		layers:       layers
	}
}

fn qpg_te_weights_to_safetensors(cfg &cpu_arch_te.QwenTextEncoderConfig, w &cpu_arch_te.QwenTextEncoderWeights) []QpgTensor {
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

fn qpg_upload_te_weights(cfg &cpu_arch_te.QwenTextEncoderConfig, w &cpu_arch_te.QwenTextEncoderWeights, stream cuda.Stream) gpu_weights.GpuModelWeights {
	h := cfg.hidden_size
	inter := cfg.intermediate_size
	kv := cfg.num_key_value_heads * cfg.head_dim
	prefix := 'model.language_model'
	mut gw := gpu_weights.GpuModelWeights{
		arch: .qwen_image_21
	}
	mut stage := new_qp_pinned_h2d_stage()
	defer {
		stage.free()
	}
	qpg_upload_bf16_tensor_staged(mut stage, mut gw, '${prefix}.embed_tokens.weight', w.embed_tokens, [
		i64(cfg.vocab_size),
		i64(h),
	], stream)
	qpg_upload_bf16_tensor_staged(mut stage, mut gw, '${prefix}.norm.weight', w.final_norm, [i64(h)], stream)
	for l, ly in w.layers {
		b := '${prefix}.layers.${l}'
		qpg_upload_bf16_tensor_staged(mut stage, mut gw, '${b}.input_layernorm.weight', ly.input_norm, [
			i64(h),
		], stream)
		qpg_upload_bf16_tensor_staged(mut stage, mut gw, '${b}.post_attention_layernorm.weight', ly.post_norm,
			[i64(h)], stream)
		qpg_upload_bf16_tensor_staged(mut stage, mut gw, '${b}.self_attn.q_proj.weight', ly.wq, [i64(h), i64(h)], stream)
		qpg_upload_bf16_tensor_staged(mut stage, mut gw, '${b}.self_attn.k_proj.weight', ly.wk, [
			i64(kv),
			i64(h),
		], stream)
		qpg_upload_bf16_tensor_staged(mut stage, mut gw, '${b}.self_attn.v_proj.weight', ly.wv, [
			i64(kv),
			i64(h),
		], stream)
		qpg_upload_bf16_tensor_staged(mut stage, mut gw, '${b}.self_attn.o_proj.weight', ly.wo, [i64(h), i64(h)], stream)
		qpg_upload_bf16_tensor_staged(mut stage, mut gw, '${b}.mlp.gate_proj.weight', ly.w_gate, [
			i64(inter),
			i64(h),
		], stream)
		qpg_upload_bf16_tensor_staged(mut stage, mut gw, '${b}.mlp.up_proj.weight', ly.w_up, [
			i64(inter),
			i64(h),
		], stream)
		qpg_upload_bf16_tensor_staged(mut stage, mut gw, '${b}.mlp.down_proj.weight', ly.w_down, [
			i64(h),
			i64(inter),
		], stream)
	}
	stage.sync_all() or { panic('qpg_upload_te_weights sync failed: ${err}') }
	return gw
}

fn qpg_make_conv(c_out int, c_in int, k int, seed u64, amp f32) cpu_arch.QwenVaeConv2d {
	return cpu_arch.QwenVaeConv2d{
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

fn qpg_tiny_vae_cfg(spatial_factor int) cpu_arch.QwenVaeConfig {
	z := 4
	return cpu_arch.QwenVaeConfig{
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

fn qpg_init_vae_weights(cfg &cpu_arch.QwenVaeConfig, seed u64) cpu_arch.QwenVaeWeights {
	bd := cfg.base_dim
	dd := cfg.decoder_base_dim
	z := cfg.z_dim
	make_rb := fn [seed] (c int, off u64) cpu_arch.QwenVaeResBlock {
		return cpu_arch.QwenVaeResBlock{
			norm1_gamma: qpg_make_gamma(c, seed + off + 1)
			conv1:       qpg_make_conv(c, c, 3, seed + off + 2, 0.15)
			norm2_gamma: qpg_make_gamma(c, seed + off + 4)
			conv2:       qpg_make_conv(c, c, 3, seed + off + 5, 0.15)
		}
	}
	make_attn := fn [seed] (c int, off u64) cpu_arch.QwenVaeMidAttn {
		return cpu_arch.QwenVaeMidAttn{
			norm_gamma: qpg_make_gamma(c, seed + off + 1)
			to_q:       qpg_make_conv(c, c, 1, seed + off + 2, 0.2)
			to_k:       qpg_make_conv(c, c, 1, seed + off + 4, 0.2)
			to_v:       qpg_make_conv(c, c, 1, seed + off + 6, 0.2)
			to_out:     qpg_make_conv(c, c, 1, seed + off + 8, 0.2)
		}
	}
	return cpu_arch.QwenVaeWeights{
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

fn qpg_push_conv_tensor(mut ts []QpgTensor, prefix string, c &cpu_arch.QwenVaeConv2d) {
	ts << QpgTensor{'${prefix}.weight', 'BF16', [i64(c.c_out), i64(c.c_in), i64(c.kh), i64(c.kw)], qpg_f32_arr_to_bf16_bytes(c.weight)}
	if c.bias.len > 0 {
		ts << QpgTensor{'${prefix}.bias', 'BF16', [i64(c.c_out)], qpg_f32_arr_to_bf16_bytes(c.bias)}
	}
}

fn qpg_vae_weights_to_safetensors(w &cpu_arch.QwenVaeWeights) []QpgTensor {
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

fn qpg_upload_vae_weights(w &cpu_arch.QwenVaeWeights, stream cuda.Stream) gpu_weights.GpuModelWeights {
	mut gw := gpu_weights.GpuModelWeights{
		arch: .qwen_image_21
	}
	mut stage := new_qp_pinned_h2d_stage()
	defer {
		stage.free()
	}
	up_conv := fn [mut gw, mut stage, stream] (prefix string, c &cpu_arch.QwenVaeConv2d) {
		qpg_upload_bf16_tensor_staged(mut stage, mut gw, '${prefix}.weight', c.weight, [i64(c.c_out), i64(c.c_in),
			i64(c.kh), i64(c.kw)], stream)
		if c.bias.len > 0 {
			qpg_upload_bf16_tensor_staged(mut stage, mut gw, '${prefix}.bias', c.bias, [i64(c.c_out)], stream)
		}
	}
	up_conv('encoder.conv_in', &w.enc_conv_in)
	rb_e := w.enc_blocks[0]
	qpg_upload_bf16_tensor_staged(mut stage, mut gw, 'encoder.down_blocks.0.resnets.0.norm1.gamma', rb_e.norm1_gamma,
		[i64(rb_e.norm1_gamma.len)], stream)
	up_conv('encoder.down_blocks.0.resnets.0.conv1', &rb_e.conv1)
	qpg_upload_bf16_tensor_staged(mut stage, mut gw, 'encoder.down_blocks.0.resnets.0.norm2.gamma', rb_e.norm2_gamma,
		[i64(rb_e.norm2_gamma.len)], stream)
	up_conv('encoder.down_blocks.0.resnets.0.conv2', &rb_e.conv2)
	qpg_upload_bf16_tensor_staged(mut stage, mut gw, 'encoder.mid_block.attentions.0.norm.gamma', w.enc_mid_attn.norm_gamma,
		[i64(w.enc_mid_attn.norm_gamma.len)], stream)
	up_conv('encoder.mid_block.attentions.0.to_q', &w.enc_mid_attn.to_q)
	up_conv('encoder.mid_block.attentions.0.to_k', &w.enc_mid_attn.to_k)
	up_conv('encoder.mid_block.attentions.0.to_v', &w.enc_mid_attn.to_v)
	up_conv('encoder.mid_block.attentions.0.to_out', &w.enc_mid_attn.to_out)
	qpg_upload_bf16_tensor_staged(mut stage, mut gw, 'encoder.norm_out.gamma', w.enc_norm_out, [
		i64(w.enc_norm_out.len),
	], stream)
	up_conv('encoder.conv_out', &w.enc_conv_out)
	up_conv('quant_conv', &w.quant_conv)
	up_conv('post_quant_conv', &w.post_quant_conv)
	up_conv('decoder.conv_in', &w.dec_conv_in)
	qpg_upload_bf16_tensor_staged(mut stage, mut gw, 'decoder.mid_block.attentions.0.norm.gamma', w.dec_mid_attn.norm_gamma,
		[i64(w.dec_mid_attn.norm_gamma.len)], stream)
	up_conv('decoder.mid_block.attentions.0.to_q', &w.dec_mid_attn.to_q)
	up_conv('decoder.mid_block.attentions.0.to_k', &w.dec_mid_attn.to_k)
	up_conv('decoder.mid_block.attentions.0.to_v', &w.dec_mid_attn.to_v)
	up_conv('decoder.mid_block.attentions.0.to_out', &w.dec_mid_attn.to_out)
	rb_d := w.dec_blocks[0]
	qpg_upload_bf16_tensor_staged(mut stage, mut gw, 'decoder.up_blocks.0.resnets.0.norm1.gamma', rb_d.norm1_gamma,
		[i64(rb_d.norm1_gamma.len)], stream)
	up_conv('decoder.up_blocks.0.resnets.0.conv1', &rb_d.conv1)
	qpg_upload_bf16_tensor_staged(mut stage, mut gw, 'decoder.up_blocks.0.resnets.0.norm2.gamma', rb_d.norm2_gamma,
		[i64(rb_d.norm2_gamma.len)], stream)
	up_conv('decoder.up_blocks.0.resnets.0.conv2', &rb_d.conv2)
	qpg_upload_bf16_tensor_staged(mut stage, mut gw, 'decoder.norm_out.gamma', w.dec_norm_out, [
		i64(w.dec_norm_out.len),
	], stream)
	up_conv('decoder.conv_out', &w.dec_conv_out)
	stage.sync_all() or { panic('qpg_upload_vae_weights sync failed: ${err}') }
	return gw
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
}
