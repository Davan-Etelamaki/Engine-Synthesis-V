// Live CUDA verification tests for GPU safetensors and EXL3 weight materialization:
// byte-exact H2D->D2H round-trips across all four loaders (manifest, sharded,
// single-file, subset), multi-chunk streaming (>4 MiB) boundary integrity,
// workspace growth accounting, mid-load error rollback, and zero leaked VRAM
// across 10 rapid hot-swap load/free cycles.
module gpu_weights

import cuda
import encoding.binary
import os
import diffusion.core

struct GwgTensorData {
	name  string
	dtype string
	shape []i64
	bytes []u8
}

// Process-local, deterministic leak diagnostics. Device-global cudaMemGetInfo
// jitters when another process shares the GPU, so it cannot prove zero leak.
// We instead assert exact equality of the process-local device allocation
// accounting (cuda.live_device_alloc_bytes/count, tracking every malloc_device/
// free_device in this process) plus the diffusion workspace/handle lifetime
// diagnostics (es_diff_live_workspace_bytes/es_diff_live_lt_handle_count).
fn C.cuda_host_live_device_bytes() u64
fn C.cuda_host_live_device_count() u64

fn gwg_live_alloc_bytes() u64 {
	return C.cuda_host_live_device_bytes()
}

fn gwg_live_alloc_count() u64 {
	return C.cuda_host_live_device_count()
}

struct GwgLeakSnapshot {
	device_bytes u64
	device_count u64
	workspace    u64
	handles      u32
}

fn gwg_leak_snapshot(stream cuda.Stream) GwgLeakSnapshot {
	return GwgLeakSnapshot{
		device_bytes: gwg_live_alloc_bytes()
		device_count: gwg_live_alloc_count()
		workspace:    cuda.es_diff_live_workspace_bytes(stream)
		handles:      cuda.es_diff_live_lt_handle_count(stream)
	}
}

fn gwg_assert_no_leak(label string, before GwgLeakSnapshot, stream cuda.Stream) {
	after := gwg_leak_snapshot(stream)
	assert after.device_bytes == before.device_bytes
		&& after.device_count == before.device_count,
		'${label}: tracked device allocation leak: bytes ${before.device_bytes}->${after.device_bytes}, count ${before.device_count}->${after.device_count}'
	assert after.workspace == before.workspace && after.handles == before.handles,
		'${label}: diffusion workspace/handle leak: ws ${before.workspace}->${after.workspace}, handles ${before.handles}->${after.handles}'
	assert after.workspace == 0 && after.handles == 0,
		'${label}: residual diffusion workspace=${after.workspace} handles=${after.handles}'
}

fn gwg_pattern(length u64, seed u8) []u8 {
	mut out := []u8{len: int(length)}
	mut s := u32(seed) * 1664525 + 1013904223
	for i := 0; i < int(length); i++ {
		s = s * 1664525 + 1013904223
		out[i] = u8((s >> 24) ^ u32(i & 0xff))
	}
	return out
}

fn gwg_write_safetensors(path string, tensors []GwgTensorData, meta map[string]string) {
	parent := os.dir(path)
	os.mkdir_all(parent) or { panic(err) }
	mut parts := []string{}
	if meta.len > 0 {
		mut mparts := []string{}
		for k, v in meta {
			mparts << '"${k}":"${v}"'
		}
		parts << '"__metadata__":{${mparts.join(',')}}'
	}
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
	mut f := os.create(path) or { panic(err) }
	defer {
		f.close()
	}
	mut len_buf := []u8{len: 8}
	binary.little_endian_put_u64(mut len_buf, u64(hdr_bytes.len))
	f.write(len_buf) or { panic(err) }
	f.write(hdr_bytes) or { panic(err) }
	for t in tensors {
		if t.bytes.len > 0 {
			f.write(t.bytes) or { panic(err) }
		}
	}
}

fn gwg_write_bad_len_safetensors(path string, good_name string, good_bytes []u8, bad_name string) {
	parent := os.dir(path)
	os.mkdir_all(parent) or { panic(err) }
	good_end := u64(good_bytes.len)
	bad_end := good_end + 8
	// Header claims BF16 shape [4, 4] (32 bytes) but only allocates 8 bytes.
	hdr := '{"${good_name}":{"dtype":"F16","shape":[${good_bytes.len / 2}],"data_offsets":[0,${good_end}]},"${bad_name}":{"dtype":"BF16","shape":[4,4],"data_offsets":[${good_end},${bad_end}]}}'
	hdr_bytes := hdr.bytes()
	mut out := []u8{len: 8 + hdr_bytes.len + int(bad_end)}
	binary.little_endian_put_u64(mut out[..8], u64(hdr_bytes.len))
	for i, b in hdr_bytes {
		out[8 + i] = b
	}
	for i, b in good_bytes {
		out[8 + hdr_bytes.len + i] = b
	}
	os.write_file_array(path, out) or { panic(err) }
}

fn gwg_assert_dev_equals(ptr voidptr, expected []u8, stream cuda.Stream, label string) {
	assert ptr != unsafe { nil }, '${label}: device pointer is nil'
	mut got := []u8{len: expected.len}
	rc := cuda.memcpy_async(unsafe { voidptr(got.data) }, ptr, u64(expected.len),
		cuda.cuda_memcpy_device_to_host, stream)
	assert rc == 0, '${label}: D2H memcpy failed rc=${rc}'
	rc_sync := cuda.stream_synchronize(stream)
	assert rc_sync == 0, '${label}: stream sync failed rc=${rc_sync}'
	assert got == expected, '${label}: D2H bytes mismatch (len=${expected.len})'
}

fn gwg_temp_dir(tag string) string {
	d := os.join_path(os.temp_dir(), 'esv_gpu_weights_live_${tag}_${os.getpid()}')
	os.rmdir_all(d) or {}
	os.mkdir_all(d) or { panic(err) }
	return d
}

fn test_gpu_manifest_loader_roundtrip_and_bias() {
	assert cuda.is_cuda_enabled() && cuda.device_count() > 0, 'CUDA GPU required for *_gpu_test.v'

	tmp := gwg_temp_dir('manifest')
	defer {
		os.rmdir_all(tmp) or {}
	}
	stream := cuda.stream_create_non_blocking()
	defer {
		cuda.stream_destroy(stream)
	}

	// Layer 0 uses prefixed keys + inline bias; layer 1 uses bare trellis/suh/svh keys.
	t0 := gwg_pattern(16384, 11)
	s0 := gwg_pattern(256, 12)
	v0 := gwg_pattern(512, 13)
	b0 := gwg_pattern(512, 14)
	t1 := gwg_pattern(16384, 21)
	s1 := gwg_pattern(256, 22)
	v1 := gwg_pattern(512, 23)
	unq_bf16 := gwg_pattern(2048, 31)
	unq_f32 := gwg_pattern(1024, 32)
	ret_f16 := gwg_pattern(512, 41)

	gwg_write_safetensors(os.join_path(tmp, 'l0.safetensors'), [
		GwgTensorData{
			name:  'blocks.0.attn.to_q.trellis'
			dtype: 'I16'
			shape: [i64(8), 16, 64]
			bytes: t0
		},
		GwgTensorData{
			name:  'blocks.0.attn.to_q.suh'
			dtype: 'F16'
			shape: [i64(128)]
			bytes: s0
		},
		GwgTensorData{
			name:  'blocks.0.attn.to_q.svh'
			dtype: 'F16'
			shape: [i64(256)]
			bytes: v0
		},
		GwgTensorData{
			name:  'blocks.0.attn.to_q.bias'
			dtype: 'BF16'
			shape: [i64(256)]
			bytes: b0
		},
	], {})

	gwg_write_safetensors(os.join_path(tmp, 'l1.safetensors'), [
		GwgTensorData{
			name:  'trellis'
			dtype: 'I16'
			shape: [i64(8), 16, 64]
			bytes: t1
		},
		GwgTensorData{
			name:  'suh'
			dtype: 'F16'
			shape: [i64(128)]
			bytes: s1
		},
		GwgTensorData{
			name:  'svh'
			dtype: 'F16'
			shape: [i64(256)]
			bytes: v1
		},
	], {})

	gwg_write_safetensors(os.join_path(tmp, 'unquantized.safetensors'), [
		GwgTensorData{
			name:  'img_in.weight'
			dtype: 'BF16'
			shape: [i64(32), 32]
			bytes: unq_bf16
		},
		GwgTensorData{
			name:  'time_in.scale'
			dtype: 'F32'
			shape: [i64(256)]
			bytes: unq_f32
		},
	], {})

	gwg_write_safetensors(os.join_path(tmp, 'retained.safetensors'), [
		GwgTensorData{
			name:  'final_norm.weight'
			dtype: 'F16'
			shape: [i64(256)]
			bytes: ret_f16
		},
	], {})

	qjson := '{"schema_version":1,"format":"exl3","bits":4,"complete":true,"unquantized_file":"unquantized.safetensors","layers":[{"name":"blocks.0.attn.to_q","file":"l0.safetensors","bits":4,"in_features":128,"out_features":256,"mcg":true,"mul1":false,"bias":true},{"name":"blocks.1.mlp.proj","file":"l1.safetensors","bits":4,"in_features":128,"out_features":256,"mcg":false,"mul1":true,"bias":false}],"retained":[{"name":"final_norm.weight","file":"retained.safetensors","dtype":"F16"}]}'
	os.write_file(os.join_path(tmp, 'quantization.json'), qjson) or { panic(err) }

	mut w := load_gpu_exl3_manifest_weights(tmp, .qwen_image_21, stream) or { panic(err) }
	defer {
		free_gpu_weights(mut w)
	}
	assert w.arch == .qwen_image_21
	assert w.exl3_layers.len == 2
	assert w.dense_tensors.len == 4

	l0 := w.exl3_layers['blocks.0.attn.to_q'] or { panic('missing l0') }
	assert l0.codebook_id == 1
	assert l0.in_features == 128 && l0.out_features == 256
	gwg_assert_dev_equals(l0.trellis, t0, stream, 'manifest.l0.trellis')
	gwg_assert_dev_equals(l0.suh, s0, stream, 'manifest.l0.suh')
	gwg_assert_dev_equals(l0.svh, v0, stream, 'manifest.l0.svh')

	l1 := w.exl3_layers['blocks.1.mlp.proj'] or { panic('missing l1') }
	assert l1.codebook_id == 2
	gwg_assert_dev_equals(l1.trellis, t1, stream, 'manifest.l1.trellis')
	gwg_assert_dev_equals(l1.suh, s1, stream, 'manifest.l1.suh')
	gwg_assert_dev_equals(l1.svh, v1, stream, 'manifest.l1.svh')

	gwg_assert_dev_equals((w.dense_tensors['blocks.0.attn.to_q.bias'] or { panic('missing b0') }).dev_ptr,
		b0, stream, 'manifest.l0.bias')
	gwg_assert_dev_equals((w.dense_tensors['img_in.weight'] or { panic('missing img_in') }).dev_ptr,
		unq_bf16, stream, 'manifest.unq.bf16')
	gwg_assert_dev_equals((w.dense_tensors['time_in.scale'] or { panic('missing time_in') }).dev_ptr,
		unq_f32, stream, 'manifest.unq.f32')
	gwg_assert_dev_equals((w.dense_tensors['final_norm.weight'] or { panic('missing final_norm') }).dev_ptr,
		ret_f16, stream, 'manifest.retained.f16')

	expected_ws := core.exl3_scratch_bytes(1, 128, 256) + u64(unq_bf16.len)
	assert w.workspace_bytes == expected_ws
	assert w.workspace_ptr != unsafe { nil }
	expected_total := l0.total_bytes + l1.total_bytes + u64(b0.len + unq_bf16.len + unq_f32.len +
		ret_f16.len) + expected_ws
	assert w.total_vram_bytes == expected_total

	free_gpu_weights(mut w)
	free_gpu_weights(mut w)
	assert w.total_vram_bytes == 0
	assert w.workspace_bytes == 0
}

fn test_gpu_sharded_exl3_loader_roundtrip() {
	assert cuda.is_cuda_enabled() && cuda.device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	tmp := gwg_temp_dir('sharded')
	defer {
		os.rmdir_all(tmp) or {}
	}
	stream := cuda.stream_create_non_blocking()
	defer {
		cuda.stream_destroy(stream)
	}

	// Cross-shard triplet: trellis in shard 1, suh & svh in shard 2.
	t0 := gwg_pattern(16384, 51)
	s0 := gwg_pattern(256, 52)
	v0 := gwg_pattern(512, 53)
	// Second layer uses scalar () I32 .mul1 marker (matching real EXL3 text-encoder checkpoints).
	t1 := gwg_pattern(16384, 56)
	s1 := gwg_pattern(256, 57)
	v1 := gwg_pattern(512, 58)
	// Unused generative LM head layer must be skipped during diffusion TE upload & workspace sizing.
	t_lm := gwg_pattern(32768, 59)
	s_lm := gwg_pattern(256, 60)
	v_lm := gwg_pattern(1024, 61)
	emb := gwg_pattern(4096, 54)
	norm := gwg_pattern(256, 55)

	gwg_write_safetensors(os.join_path(tmp, 'model-00001-of-00002.safetensors'), [
		GwgTensorData{
			name:  'model.layers.0.q_proj.trellis'
			dtype: 'I16'
			shape: [i64(8), 16, 64]
			bytes: t0
		},
		GwgTensorData{
			name:  'model.layers.0.q_proj.mcg'
			dtype: 'I32'
			shape: []i64{}
			bytes: []u8{len: 4}
		},
		GwgTensorData{
			name:  'model.layers.1.v_proj.trellis'
			dtype: 'I16'
			shape: [i64(8), 16, 64]
			bytes: t1
		},
		GwgTensorData{
			name:  'model.layers.1.v_proj.mul1'
			dtype: 'I32'
			shape: []i64{}
			bytes: []u8{len: 4}
		},
		GwgTensorData{
			name:  'lm_head.trellis'
			dtype: 'I16'
			shape: [i64(8), 32, 64]
			bytes: t_lm
		},
		GwgTensorData{
			name:  'lm_head.suh'
			dtype: 'F16'
			shape: [i64(128)]
			bytes: s_lm
		},
		GwgTensorData{
			name:  'lm_head.svh'
			dtype: 'F16'
			shape: [i64(512)]
			bytes: v_lm
		},
		GwgTensorData{
			name:  'lm_head.mul1'
			dtype: 'I32'
			shape: []i64{}
			bytes: []u8{len: 4}
		},
		GwgTensorData{
			name:  'model.embed_tokens.weight'
			dtype: 'BF16'
			shape: [i64(16), 128]
			bytes: emb
		},
	], {})

	gwg_write_safetensors(os.join_path(tmp, 'model-00002-of-00002.safetensors'), [
		GwgTensorData{
			name:  'model.layers.0.q_proj.suh'
			dtype: 'F16'
			shape: [i64(128)]
			bytes: s0
		},
		GwgTensorData{
			name:  'model.layers.0.q_proj.svh'
			dtype: 'F16'
			shape: [i64(256)]
			bytes: v0
		},
		GwgTensorData{
			name:  'model.layers.1.v_proj.suh'
			dtype: 'F16'
			shape: [i64(128)]
			bytes: s1
		},
		GwgTensorData{
			name:  'model.layers.1.v_proj.svh'
			dtype: 'F16'
			shape: [i64(256)]
			bytes: v1
		},
		GwgTensorData{
			name:  'model.norm.weight'
			dtype: 'F16'
			shape: [i64(128)]
			bytes: norm
		},
	], {})

	idx_json := '{"weight_map":{"model.layers.0.q_proj.trellis":"model-00001-of-00002.safetensors","model.layers.0.q_proj.mcg":"model-00001-of-00002.safetensors","model.layers.1.v_proj.trellis":"model-00001-of-00002.safetensors","model.layers.1.v_proj.mul1":"model-00001-of-00002.safetensors","lm_head.trellis":"model-00001-of-00002.safetensors","lm_head.suh":"model-00001-of-00002.safetensors","lm_head.svh":"model-00001-of-00002.safetensors","lm_head.mul1":"model-00001-of-00002.safetensors","model.embed_tokens.weight":"model-00001-of-00002.safetensors","model.layers.0.q_proj.suh":"model-00002-of-00002.safetensors","model.layers.0.q_proj.svh":"model-00002-of-00002.safetensors","model.layers.1.v_proj.suh":"model-00002-of-00002.safetensors","model.layers.1.v_proj.svh":"model-00002-of-00002.safetensors","model.norm.weight":"model-00002-of-00002.safetensors"}}'
	os.write_file(os.join_path(tmp, 'model.safetensors.index.json'), idx_json) or { panic(err) }

	mut w := load_gpu_sharded_exl3_weights(tmp, .qwen_image_v1, stream) or { panic(err) }
	defer {
		free_gpu_weights(mut w)
	}
	assert w.exl3_layers.len == 2
	assert w.dense_tensors.len == 2
	assert 'lm_head' !in w.exl3_layers
	assert 'lm_head.mul1' !in w.dense_tensors
	assert 'model.layers.0.q_proj.mcg' !in w.dense_tensors
	assert 'model.layers.1.v_proj.mul1' !in w.dense_tensors
	expected_ws := core.exl3_scratch_bytes(1, 128, 256) + u64(emb.len)
	assert w.workspace_bytes == expected_ws, 'lm_head must not inflate workspace: got=${w.workspace_bytes} expected=${expected_ws}'

	l0 := w.exl3_layers['model.layers.0.q_proj'] or { panic('missing q_proj') }
	assert l0.codebook_id == 1
	gwg_assert_dev_equals(l0.trellis, t0, stream, 'sharded.l0.trellis')
	gwg_assert_dev_equals(l0.suh, s0, stream, 'sharded.l0.suh')
	gwg_assert_dev_equals(l0.svh, v0, stream, 'sharded.l0.svh')
	l1 := w.exl3_layers['model.layers.1.v_proj'] or { panic('missing v_proj') }
	assert l1.codebook_id == 2
	gwg_assert_dev_equals(l1.trellis, t1, stream, 'sharded.l1.trellis')
	gwg_assert_dev_equals(l1.suh, s1, stream, 'sharded.l1.suh')
	gwg_assert_dev_equals(l1.svh, v1, stream, 'sharded.l1.svh')
	gwg_assert_dev_equals((w.dense_tensors['model.embed_tokens.weight'] or { panic('missing emb') }).dev_ptr,
		emb, stream, 'sharded.emb')
	gwg_assert_dev_equals((w.dense_tensors['model.norm.weight'] or { panic('missing norm') }).dev_ptr,
		norm, stream, 'sharded.norm')
}

fn test_gpu_singlefile_loader_dense_and_exl3() {
	assert cuda.is_cuda_enabled() && cuda.device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	tmp := gwg_temp_dir('singlefile')
	defer {
		os.rmdir_all(tmp) or {}
	}
	stream := cuda.stream_create_non_blocking()
	defer {
		cuda.stream_destroy(stream)
	}

	// Dense SD1.5 single-file checkpoint.
	sd_w := gwg_pattern(6144, 61)
	vae_w := gwg_pattern(128, 62)
	sd15_path := os.join_path(tmp, 'sd15_dense.safetensors')
	gwg_write_safetensors(sd15_path, [
		GwgTensorData{
			name:  'model.diffusion_model.input_blocks.1.1.transformer_blocks.0.attn2.to_k.weight'
			dtype: 'F16'
			shape: [i64(4), 768]
			bytes: sd_w
		},
		GwgTensorData{
			name:  'first_stage_model.post_quant_conv.weight'
			dtype: 'F16'
			shape: [i64(8), 8, 1, 1]
			bytes: vae_w
		},
	], {})
	mut w_sd15 := load_gpu_singlefile_weights(sd15_path, stream) or { panic(err) }
	defer {
		free_gpu_weights(mut w_sd15)
	}
	assert w_sd15.arch == .sd15
	assert w_sd15.exl3_layers.len == 0
	assert w_sd15.dense_tensors.len == 2
	gwg_assert_dev_equals((w_sd15.dense_tensors['model.diffusion_model.input_blocks.1.1.transformer_blocks.0.attn2.to_k.weight'] or {
		panic('missing sd15 attn2')
	}).dev_ptr, sd_w, stream, 'singlefile.sd15.attn2')

	// EXL3 SDXL single-file checkpoint including backbone, text_encoder, VAE, and an .other EXL3 layer.
	t_bb := gwg_pattern(16384, 71)
	s_bb := gwg_pattern(256, 72)
	v_bb := gwg_pattern(512, 73)
	t_other := gwg_pattern(16384, 74)
	s_other := gwg_pattern(256, 75)
	v_other := gwg_pattern(512, 76)
	bf16_vae := gwg_pattern(512, 77)
	sdxl_path := os.join_path(tmp, 'sdxl_exl3.safetensors')
	gwg_write_safetensors(sdxl_path, [
		GwgTensorData{
			name:  'model.diffusion_model.input_blocks.4.1.transformer_blocks.0.attn1.to_q.trellis'
			dtype: 'I16'
			shape: [i64(8), 16, 64]
			bytes: t_bb
		},
		GwgTensorData{
			name:  'model.diffusion_model.input_blocks.4.1.transformer_blocks.0.attn1.to_q.suh'
			dtype: 'F16'
			shape: [i64(128)]
			bytes: s_bb
		},
		GwgTensorData{
			name:  'model.diffusion_model.input_blocks.4.1.transformer_blocks.0.attn1.to_q.svh'
			dtype: 'F16'
			shape: [i64(256)]
			bytes: v_bb
		},
		GwgTensorData{
			name:  'model.diffusion_model.label_emb.0.0.weight'
			dtype: 'BF16'
			shape: [i64(16), 16]
			bytes: bf16_vae
		},
		GwgTensorData{
			name:  'custom_aux.proj.trellis'
			dtype: 'I16'
			shape: [i64(8), 16, 64]
			bytes: t_other
		},
		GwgTensorData{
			name:  'custom_aux.proj.suh'
			dtype: 'F16'
			shape: [i64(128)]
			bytes: s_other
		},
		GwgTensorData{
			name:  'custom_aux.proj.svh'
			dtype: 'F16'
			shape: [i64(256)]
			bytes: v_other
		},
		GwgTensorData{
			name:  'first_stage_model.post_quant_conv.weight'
			dtype: 'BF16'
			shape: [i64(16), 16, 1, 1]
			bytes: bf16_vae
		},
	], {})

	mut w_sdxl := load_gpu_singlefile_weights(sdxl_path, stream) or { panic(err) }
	defer {
		free_gpu_weights(mut w_sdxl)
	}
	assert w_sdxl.arch == .sdxl
	assert w_sdxl.exl3_layers.len == 2
	bb := w_sdxl.exl3_layers['model.diffusion_model.input_blocks.4.1.transformer_blocks.0.attn1.to_q'] or {
		panic('missing sdxl bb exl3')
	}
	gwg_assert_dev_equals(bb.trellis, t_bb, stream, 'singlefile.sdxl.bb.trellis')
	gwg_assert_dev_equals(bb.suh, s_bb, stream, 'singlefile.sdxl.bb.suh')
	gwg_assert_dev_equals(bb.svh, v_bb, stream, 'singlefile.sdxl.bb.svh')
	aux := w_sdxl.exl3_layers['custom_aux.proj'] or { panic('missing other exl3') }
	gwg_assert_dev_equals(aux.trellis, t_other, stream, 'singlefile.sdxl.aux.trellis')
	gwg_assert_dev_equals(aux.suh, s_other, stream, 'singlefile.sdxl.aux.suh')
	gwg_assert_dev_equals(aux.svh, v_other, stream, 'singlefile.sdxl.aux.svh')
}

fn test_gpu_safetensors_subset_and_multichunk_roundtrip() {
	assert cuda.is_cuda_enabled() && cuda.device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	tmp := gwg_temp_dir('subset')
	defer {
		os.rmdir_all(tmp) or {}
	}
	stream := cuda.stream_create_non_blocking()
	defer {
		cuda.stream_destroy(stream)
	}

	// Multi-chunk BF16 tensor: 5 MiB + 137 bytes (crosses 4 MiB chunk boundary; well below 128 MiB cap).
	big_len := u64(5 * 1024 * 1024 + 136) // even for BF16
	big_bytes := gwg_pattern(big_len, 81)
	small_lora := gwg_pattern(1024, 82)
	path := os.join_path(tmp, 'multi.safetensors')
	gwg_write_safetensors(path, [
		GwgTensorData{
			name:  'vae.decoder.big'
			dtype: 'BF16'
			shape: [i64(big_len / 2)]
			bytes: big_bytes
		},
		GwgTensorData{
			name:  'lora.attn.down'
			dtype: 'F16'
			shape: [i64(512)]
			bytes: small_lora
		},
	], {})

	mut w_sub := load_gpu_safetensors_subset(path, 'vae.', stream) or { panic(err) }
	assert w_sub.dense_tensors.len == 1
	assert 'vae.decoder.big' in w_sub.dense_tensors
	assert 'lora.attn.down' !in w_sub.dense_tensors
	gwg_assert_dev_equals((w_sub.dense_tensors['vae.decoder.big'] or { panic('missing vae.big') }).dev_ptr,
		big_bytes, stream, 'subset.multichunk.bf16')
	free_gpu_weights(mut w_sub)

	mut w_all := load_gpu_safetensors_subset(path, '', stream) or { panic(err) }
	assert w_all.dense_tensors.len == 2
	gwg_assert_dev_equals((w_all.dense_tensors['lora.attn.down'] or { panic('missing lora') }).dev_ptr,
		small_lora, stream, 'subset.all.lora')
	free_gpu_weights(mut w_all)
}

fn test_gpu_workspace_growth_rollback_and_hotswap_zero_leak() {
	assert cuda.is_cuda_enabled() && cuda.device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	tmp := gwg_temp_dir('leak')
	defer {
		os.rmdir_all(tmp) or {}
	}
	stream := cuda.stream_create_non_blocking()
	defer {
		cuda.stream_destroy(stream)
	}

	// Build reusable fixtures.
	t0 := gwg_pattern(16384, 91)
	s0 := gwg_pattern(256, 92)
	v0 := gwg_pattern(512, 93)
	bf16 := gwg_pattern(2048, 94)

	// Good subset fixture.
	good_sub := os.join_path(tmp, 'good_sub.safetensors')
	gwg_write_safetensors(good_sub, [
		GwgTensorData{
			name:  'vae.conv'
			dtype: 'BF16'
			shape: [i64(1024)]
			bytes: bf16
		},
	], {})

	// Bad manifest fixture: shard 0 valid, shard 1 has mismatched BF16 length (fails mid-load).
	m_bad_dir := os.join_path(tmp, 'bad_manifest')
	gwg_write_safetensors(os.join_path(m_bad_dir, 'l0.safetensors'), [
		GwgTensorData{
			name:  'l0.trellis'
			dtype: 'I16'
			shape: [i64(8), 16, 64]
			bytes: t0
		},
		GwgTensorData{
			name:  'l0.suh'
			dtype: 'F16'
			shape: [i64(128)]
			bytes: s0
		},
		GwgTensorData{
			name:  'l0.svh'
			dtype: 'F16'
			shape: [i64(256)]
			bytes: v0
		},
	], {})
	gwg_write_bad_len_safetensors(os.join_path(m_bad_dir, 'l1.safetensors'), 'l1.ok', bf16,
		'l1.bad')
	os.write_file(os.join_path(m_bad_dir, 'quantization.json'),
		'{"schema_version":1,"format":"exl3","bits":4,"complete":true,"layers":[{"name":"l0","file":"l0.safetensors","bits":4,"in_features":128,"out_features":256},{"name":"l1","file":"l1.safetensors","bits":4,"in_features":128,"out_features":256}]}') or {
		panic(err)
	}

	// Bad sharded fixture: shard 0 valid, shard 1 fails mid-load with mismatched BF16 length.
	s_bad_dir := os.join_path(tmp, 'bad_sharded')
	gwg_write_safetensors(os.join_path(s_bad_dir, 's0.safetensors'), [
		GwgTensorData{
			name:  'm.l0.trellis'
			dtype: 'I16'
			shape: [i64(8), 16, 64]
			bytes: t0
		},
		GwgTensorData{
			name:  'm.l0.suh'
			dtype: 'F16'
			shape: [i64(128)]
			bytes: s0
		},
		GwgTensorData{
			name:  'm.l0.svh'
			dtype: 'F16'
			shape: [i64(256)]
			bytes: v0
		},
	], {})
	gwg_write_bad_len_safetensors(os.join_path(s_bad_dir, 's1.safetensors'), 'm.ok', bf16,
		'm.bad')

	// Good sharded fixture for hot-swap cycles.
	s_good_dir := os.join_path(tmp, 'good_sharded')
	gwg_write_safetensors(os.join_path(s_good_dir, 's0.safetensors'), [
		GwgTensorData{
			name:  'm.l0.trellis'
			dtype: 'I16'
			shape: [i64(8), 16, 64]
			bytes: t0
		},
		GwgTensorData{
			name:  'm.l0.suh'
			dtype: 'F16'
			shape: [i64(128)]
			bytes: s0
		},
		GwgTensorData{
			name:  'm.l0.svh'
			dtype: 'F16'
			shape: [i64(256)]
			bytes: v0
		},
		GwgTensorData{
			name:  'm.emb.weight'
			dtype: 'BF16'
			shape: [i64(1024)]
			bytes: bf16
		},
	], {})

	// Bad single-file fixture: EXL3 layer valid, dense tensor fails mid-load.
	sf_bad_path := os.join_path(tmp, 'bad_singlefile.safetensors')
	gwg_write_bad_len_safetensors(sf_bad_path, 'model.diffusion_model.input_blocks.1.1.transformer_blocks.0.attn2.to_k.weight',
		gwg_pattern(6144, 95), 'model.diffusion_model.bad_norm.weight')
	// Note: gwg_write_bad_len_safetensors sets shape [3072] for good tensor; check arch detection via metadata-free path:
	// Use valid single-file EXL3 fixture with good prefix for hot-swap cycles.
	sf_good_path := os.join_path(tmp, 'good_singlefile.safetensors')
	gwg_write_safetensors(sf_good_path, [
		GwgTensorData{
			name:  'model.diffusion_model.input_blocks.1.1.transformer_blocks.0.attn2.to_k.weight'
			dtype: 'F16'
			shape: [i64(4), 768]
			bytes: gwg_pattern(6144, 96)
		},
	], {})

	// Warmup CUDA runtime once before snapshotting baseline free VRAM.
	mut warmup := load_gpu_safetensors_subset(good_sub, '', stream) or { panic(err) }
	_ = ensure_gpu_workspace(mut warmup, 65536) or { panic(err) }
	free_gpu_weights(mut warmup)
	assert cuda.stream_synchronize(stream) == 0

	snap_before := gwg_leak_snapshot(stream)
	assert snap_before.workspace == 0 && snap_before.handles == 0

	// Mid-load rollback checks across manifest, sharded, and subset (bad length).
	if _ := load_gpu_exl3_manifest_weights(m_bad_dir, .qwen_image_21, stream) {
		assert false, 'bad manifest must fail mid-load'
	}
	if _ := load_gpu_sharded_exl3_weights(s_bad_dir, .qwen_image_v1, stream) {
		assert false, 'bad sharded must fail mid-load'
	}
	bad_sub_path := os.join_path(tmp, 'bad_sub.safetensors')
	gwg_write_bad_len_safetensors(bad_sub_path, 'a.ok', bf16, 'b.bad')
	if _ := load_gpu_safetensors_subset(bad_sub_path, '', stream) {
		assert false, 'bad subset must fail mid-load'
	}
	if _ := load_gpu_singlefile_weights(sf_bad_path, stream) {
		assert false, 'bad singlefile must fail mid-load'
	}

	assert cuda.stream_synchronize(stream) == 0
	gwg_assert_no_leak('VRAM leak after mid-load rollback', snap_before, stream)

	// Positive control: the deterministic diagnostic must observe a live allocation
	// while weights are loaded (proves the leak oracle is not vacuous).
	mut probe := load_gpu_safetensors_subset(good_sub, '', stream) or { panic(err) }
	assert gwg_live_alloc_count() > snap_before.device_count,
		'leak diagnostic did not observe live weight allocation'
	free_gpu_weights(mut probe)
	assert cuda.stream_synchronize(stream) == 0
	gwg_assert_no_leak('VRAM leak after probe load/free', snap_before, stream)

	// 10 rapid hot-swap load/workspace-grow/free cycles with exact 0 leaked VMEM bytes.
	hot_swap_cycle := fn [good_sub, s_good_dir, sf_good_path, stream] () {
		mut ws := load_gpu_safetensors_subset(good_sub, '', stream) or { panic(err) }
		p1 := ensure_gpu_workspace(mut ws, 4096) or { panic(err) }
		assert p1 != unsafe { nil }
		p2 := ensure_gpu_workspace(mut ws, 1024) or { panic(err) }
		assert p2 == p1
		before_grow := ws.total_vram_bytes
		prev_ws := ws.workspace_bytes
		_ = ensure_gpu_workspace(mut ws, 262144) or { panic(err) }
		assert ws.workspace_bytes == 262144
		assert ws.total_vram_bytes == before_grow - prev_ws + 262144
		free_gpu_weights(mut ws)

		mut wsh := load_gpu_sharded_exl3_weights(s_good_dir, .qwen_image_v1, stream) or { panic(err) }
		free_gpu_weights(mut wsh)

		mut wsf := load_gpu_singlefile_weights(sf_good_path, stream) or { panic(err) }
		free_gpu_weights(mut wsf)
		assert cuda.stream_synchronize(stream) == 0
	}
	for i := 0; i < 10; i++ {
		hot_swap_cycle()
		gwg_assert_no_leak('VRAM leak after hot-swap cycle ${i + 1}', snap_before, stream)
	}

	assert cuda.stream_synchronize(stream) == 0
	gwg_assert_no_leak('VRAM leak after 10 hot-swap cycles', snap_before, stream)
}
