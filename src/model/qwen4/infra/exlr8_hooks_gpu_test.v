module infra

// Scope: EXLR8 model weight staging over the real CUDA path (H2D into device
// memory + D2H readback parity with the loader-decoded f16/f32 bytes).
// Targets: exlr8_preload_weights, exlr8_stage_engine_bytes, exlr8_decode_engine_manifest_tensor.
// Invariants: every manifest tensor lands in device memory byte-identical to
// its decoded engine representation, at manifest precision (f16 or f32).

import cuda
import loader.manifest as loader_manifest
import loader.runtime
import os

fn exlr8_gpu_copy_dir(src string, dst string) ! {
	os.mkdir_all(dst)!
	for entry in os.ls(src)! {
		sp := os.join_path(src, entry)
		dp := os.join_path(dst, entry)
		if os.is_dir(sp) {
			exlr8_gpu_copy_dir(sp, dp)!
		} else {
			os.write_file(dp, os.read_file(sp)!)!
		}
	}
}

fn exlr8_gpu_make_release(tag string) !string {
	src := os.join_path(os.dir(@FILE), '..', '..', '..', 'loader', 'exlr8_vectors')
	tmp := os.join_path(os.temp_dir(), 'es_exlr8_gpu_${tag}_${os.getpid()}')
	os.rmdir_all(tmp) or {}
	os.mkdir_all(tmp)!
	exlr8_gpu_copy_dir(os.join_path(src, 'valid_release'), tmp)!
	os.rm(os.join_path(tmp, 'manifests', 'exlr8-manifest-golden.json')) or {}
	os.rm(os.join_path(tmp, 'hashes', 'manifests', 'exlr8-manifest-golden.json.sha256')) or {}
	cfg := '{"architectures":["Qwen4ExpForCausalLM"],"model_type":"qwen4_exp","num_hidden_layers":1,"num_attention_heads":2,"num_key_value_heads":1,"head_dim":64,"rotary_dim":64,"hidden_size":128,"intermediate_size":128,"moe_intermediate_size":128,"shared_expert_intermediate_size":128,"num_experts":2,"num_experts_per_tok":1,"full_attention_interval":1,"linear_num_key_heads":0,"linear_num_value_heads":0,"vocab_size":128,"eos_token_id":127,"max_position_embeddings":128,"original_max_position_embeddings":128,"rms_norm_eps":1e-6,"rope_theta":10000.0,"hc_count":0,"hc_lowrank":0,"ple_layer_ids":[],"mtp_num_hidden_layers":0,"layer_types":["full_attention"]}'
	os.write_file(os.join_path(tmp, 'config.json'), cfg)!
	os.write_file(os.join_path(tmp, 'tokenizer.json'), '{}')!
	os.write_file(os.join_path(tmp, 'tokenizer_config.json'), '{}')!
	return tmp
}

fn test_exlr8_model_preload_device_parity_gpu() {
	assert cuda.is_cuda_enabled() && cuda.device_count() > 0
	dev := cuda.current_device() or { panic(err) }
	assert dev >= 0 && dev < cuda.device_count()
	tmp := exlr8_gpu_make_release('gpu') or { panic(err) }
	defer {
		os.rmdir_all(tmp) or {}
	}
	manifest := runtime.load_model_manifest(tmp) or { panic(err) }
	streams := cuda.new_stream_pair()
	mut ew := Exlr8WeightsState{}
	ew.open_session(&manifest) or { panic(err) }
	assert ew.active
	mut total := u64(0)
	for _, loc in manifest.tensor_index {
		if loc.meta.length == 0 {
			continue
		}
		total += exlr8_align256(loc.meta.length)
	}
	assert total > 0
	weight_dev := cuda.malloc_device(total) or { panic(err) }
	defer {
		cuda.free_device(weight_dev)
	}
	// Build a non-dry-run ShardLoader over the real device weight region.
	mut sl := runtime.ShardLoader{
		manifest:     manifest
		index:        map[string]loader_manifest.TensorLoc{}
		dry_run:      false
		weight_base:  weight_dev
		weight_limit: total
		device_ptrs:  map[string]voidptr{}
	}
	decoded := ew.preload_weights(&manifest, streams, mut sl) or { panic(err) }
	assert decoded > 0
	assert sl.weight_cursor == total
	assert sl.loaded_count == decoded
	// D2H readback: every staged tensor must be byte-identical to its decode.
	mut checked_f16 := 0
	mut checked_f32 := 0
	for name, loc in manifest.tensor_index {
		if loc.meta.length == 0 {
			continue
		}
		ptr := sl.device_ptrs[name] or { panic('missing device ptr for ${name}') }
		mut got := []u8{len: int(loc.meta.length)}
		rc := cuda.memcpy_sync(got.data, ptr, loc.meta.length, cuda.cuda_memcpy_device_to_host)
		assert rc == 0, 'D2H readback failed for ${name}: rc=${rc}'
		want := ew.decode_engine_manifest_tensor(&manifest, name) or { panic(err) }
		assert got == want, 'EXLR8 device parity mismatch for ${name}'
		if loc.meta.dtype == loader_manifest.exlr8_decoded_f16 {
			assert got.len % 2 == 0
			checked_f16++
		} else if loc.meta.dtype == loader_manifest.exlr8_decoded_f32 {
			assert got.len % 4 == 0
			checked_f32++
		} else {
			panic('unexpected manifest dtype ${loc.meta.dtype} for ${name}')
		}
	}
	assert checked_f16 > 0
	assert checked_f32 > 0
}

// Real device exercise of the three EXLR8 GEMV wrappers used by
// qwen4_layers.run_linear_on_stream for raw EXLR8 codebook tensors.
fn test_exlr8_model_gemv_wrappers_gpu() {
	assert cuda.is_cuda_enabled() && cuda.device_count() > 0
	k := 128
	n := 128
	rows := 1
	mut x_host := []u16{len: k, init: u16(0x3c00)}
	mut suh_host := []u16{len: k, init: u16(0x3c00)}
	mut svh_host := []u16{len: n, init: u16(0x3c00)}
	mut trellis := []u8{len: 64 * 32}
	for i in 0 .. trellis.len {
		trellis[i] = u8((i * 31 + 7) & 0xff)
	}
	x := cuda.malloc_device(u64(k * 2)) or { panic(err) }
	suh := cuda.malloc_device(u64(k * 2)) or { panic(err) }
	svh := cuda.malloc_device(u64(n * 2)) or { panic(err) }
	work_x := cuda.malloc_device(u64(k * 2)) or { panic(err) }
	y := cuda.malloc_device(u64(n * 2)) or { panic(err) }
	tr := cuda.malloc_device(u64(trellis.len)) or { panic(err) }
	w_scratch := cuda.malloc_device(u64(k * n * 2)) or { panic(err) }
	mut ids_host := [u8(6)]
	mut ids := cuda.malloc_device(1) or { panic(err) }
	defer {
		cuda.free_device(x)
		cuda.free_device(suh)
		cuda.free_device(svh)
		cuda.free_device(work_x)
		cuda.free_device(y)
		cuda.free_device(tr)
		cuda.free_device(w_scratch)
		cuda.free_device(ids)
	}
	assert cuda.memcpy_sync(x, x_host.data, u64(k * 2), cuda.cuda_memcpy_host_to_device) == 0
	assert cuda.memcpy_sync(suh, suh_host.data, u64(k * 2), cuda.cuda_memcpy_host_to_device) == 0
	assert cuda.memcpy_sync(svh, svh_host.data, u64(n * 2), cuda.cuda_memcpy_host_to_device) == 0
	assert cuda.memcpy_sync(tr, trellis.data, u64(trellis.len), cuda.cuda_memcpy_host_to_device) == 0
	assert cuda.memcpy_sync(ids, ids_host.data, 1, cuda.cuda_memcpy_host_to_device) == 0
	stream := cuda.Stream(unsafe { nil })
	// NaN-poison the destination before each wrapper so stale data cannot pass.
	mut y_poison := []u16{len: n, init: u16(0x7fc0)}
	assert cuda.memcpy_sync(y, y_poison.data, u64(n * 2), cuda.cuda_memcpy_host_to_device) == 0
	rc0 := cuda.exlr8_gemv_had(x, tr, suh, svh, work_x, y, i32(rows), i32(k), i32(n), i32(1), i32(6), i32(0), stream)
	assert rc0 == 0, 'exlr8_gemv_had rc=${rc0}'
	assert cuda.stream_synchronize(stream) == 0
	mut y_base := []u16{len: n}
	assert cuda.memcpy_sync(y_base.data, y, u64(n * 2), cuda.cuda_memcpy_device_to_host) == 0

	assert cuda.memcpy_sync(y, y_poison.data, u64(n * 2), cuda.cuda_memcpy_host_to_device) == 0
	rc1 := cuda.exlr8_gemv_had_f16_scratch(x, tr, suh, svh, work_x, w_scratch, y, i32(rows), i32(k), i32(n), i32(1), i32(6), i32(0), stream)
	assert rc1 == 0, 'exlr8_gemv_had_f16_scratch rc=${rc1}'
	assert cuda.stream_synchronize(stream) == 0
	mut y_scratch := []u16{len: n}
	assert cuda.memcpy_sync(y_scratch.data, y, u64(n * 2), cuda.cuda_memcpy_device_to_host) == 0

	assert cuda.memcpy_sync(y, y_poison.data, u64(n * 2), cuda.cuda_memcpy_host_to_device) == 0
	rc2 := cuda.exlr8_gemv_had_mixed(x, tr, suh, svh, work_x, y, i32(rows), i32(k), i32(n), i32(1), ids, i32(1), i32(0), i32(0), stream)
	assert rc2 == 0, 'exlr8_gemv_had_mixed rc=${rc2}'
	assert cuda.stream_synchronize(stream) == 0
	mut y_host := []u16{len: n}
	assert cuda.memcpy_sync(y_host.data, y, u64(n * 2), cuda.cuda_memcpy_device_to_host) == 0
	for v in y_host {
		assert v != u16(0x7fc0), 'EXLR8 GEMV left NaN poison output'
		assert (v & u16(0x7c00)) != u16(0x7c00), 'non-finite EXLR8 GEMV output'
	}
	// Differential parity: the f16-scratch and mixed(codebook 6) paths must agree with the base wrapper.
	for i in 0 .. n {
		assert y_scratch[i] != u16(0x7fc0), 'f16-scratch wrapper left NaN poison at ${i}'
		assert (y_scratch[i] & u16(0x7c00)) != u16(0x7c00), 'f16-scratch wrapper non-finite at ${i}'
		assert y_base[i] == y_scratch[i], 'f16-scratch parity mismatch at ${i}: base=0x${y_base[i]:04x} scratch=0x${y_scratch[i]:04x}'
		assert y_base[i] == y_host[i], 'mixed parity mismatch at ${i}: base=0x${y_base[i]:04x} mixed=0x${y_host[i]:04x}'
	}
	// Non-degenerate output check: non-zero input/table must not yield an all-zero vector.
	mut any_nonzero := false
	for v in y_base {
		if v != 0 {
			any_nonzero = true
			break
		}
	}
	assert any_nonzero, 'EXLR8 GEMV produced all-zero output from non-zero inputs'
	// Sensitivity: a different input vector must change the output (non-constant kernel).
	mut x2_host := x_host.clone()
	for i in 0 .. k {
		x2_host[i] = u16(0x3800) // 0.5 in fp16
	}
	d_x2 := cuda.malloc_device(u64(k * 2)) or { panic(err) }
	defer {
		cuda.free_device(d_x2)
	}
	assert cuda.memcpy_sync(d_x2, x2_host.data, u64(k * 2), cuda.cuda_memcpy_host_to_device) == 0
	assert cuda.memcpy_sync(work_x, x2_host.data, u64(k * 2), cuda.cuda_memcpy_host_to_device) == 0
	assert cuda.memcpy_sync(y, y_poison.data, u64(n * 2), cuda.cuda_memcpy_host_to_device) == 0
	rc_s := cuda.exlr8_gemv_had(d_x2, tr, suh, svh, work_x, y, i32(rows), i32(k), i32(n), i32(1), i32(6), i32(0), stream)
	assert rc_s == 0, 'exlr8_gemv_had sensitivity call rc=${rc_s}'
	assert cuda.stream_synchronize(stream) == 0
	mut y_sens := []u16{len: n}
	assert cuda.memcpy_sync(y_sens.data, y, u64(n * 2), cuda.cuda_memcpy_device_to_host) == 0
	mut differs := false
	for i in 0 .. n {
		if y_sens[i] != y_base[i] {
			differs = true
			break
		}
	}
	assert differs, 'EXLR8 GEMV output did not respond to changed input vector'
}
