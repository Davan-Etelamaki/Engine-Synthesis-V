// Runtime infrastructure tests: safetensors validation, GPU arena loader,
// planner, recovery ring, disk tier CRC32C/LRU, substrate, GPU health watchdog.
module integration

import config
import cuda
import kv.codecs
import loader.manifest as loader_manifest
import loader.runtime
import math
import os
import planner
import recovery
import storage
import sys.telemetry
import time

fn put_u64_le(v u64) []u8 {
	return [
		u8(v & 0xff),
		u8((v >> 8) & 0xff),
		u8((v >> 16) & 0xff),
		u8((v >> 24) & 0xff),
		u8((v >> 32) & 0xff),
		u8((v >> 40) & 0xff),
		u8((v >> 48) & 0xff),
		u8((v >> 56) & 0xff),
	]
}

fn write_synthetic_safetensors(path string, header_json string, payload []u8) ! {
	mut data := put_u64_le(u64(header_json.len))
	data << header_json.bytes()
	data << payload
	os.write_file_array(path, data)!
}

fn make_synthetic_manifest(weight_bytes u64) loader_manifest.ModelManifest {
	cfg := loader_manifest.ModelConfig{
		arch:                    'Qwen3NextForCausalLM'
		model_type:              'qwen3_next'
		num_hidden_layers:       16
		num_attention_heads:     16
		num_key_value_heads:     4
		head_dim:                128
		hidden_size:             2048
		full_attention_interval: 4
		linear_num_key_heads:    4
		linear_num_value_heads:  8
		linear_key_head_dim:     64
		linear_value_head_dim:   64
		linear_conv_kernel_dim:  4
		num_experts:             8
		num_experts_per_tok:     2
	}
	shard := loader_manifest.SafetensorsFile{
		path:        '/synthetic/model-00001.safetensors'
		header_size: 64
		data_offset: 72
		tensors:     {
			'model.layers.0.weight': loader_manifest.TensorMeta{
				name:   'model.layers.0.weight'
				dtype:  'BF16'
				shape:  [i64(1)]
				offset: 0
				length: weight_bytes
			}
		}
	}
	return loader_manifest.ModelManifest{
		dir:         '/synthetic'
		cfg:         cfg
		shards:      [shard]
		total_bytes: weight_bytes
	}
}

fn find_arena_region(a runtime.ArenaAllocator, name string) ?runtime.ArenaRegion {
	for r in a.regions {
		if r.name == name {
			return r
		}
	}
	return none
}

fn test_safetensors_valid_and_invalid_headers() {
	tmp := os.join_path(os.temp_dir(), 'es_infra_st_${os.getpid()}')
	os.mkdir_all(tmp) or { panic('mkdir_all failed: ${err}') }
	defer {
		os.rmdir_all(tmp) or {}
	}

	// 1. Valid synthetic safetensors header parse + exact payload readback.
	valid_path := os.join_path(tmp, 'valid.safetensors')
	hdr := '{"__metadata__":{"format":"pt"},"w.weight":{"dtype":"F16","shape":[2,4],"data_offsets":[0,16]},"b.bias":{"dtype":"F32","shape":[2],"data_offsets":[16,24]}}'
	mut payload := []u8{len: 24}
	for i := 0; i < payload.len; i++ {
		payload[i] = u8((i * 7 + 3) & 0xff)
	}
	write_synthetic_safetensors(valid_path, hdr, payload) or {
		panic('write_synthetic_safetensors failed: ${err}')
	}

	st := loader_manifest.open_safetensors_header(valid_path) or {
		panic('valid header parse failed: ${err}')
	}
	assert st.header_size == u64(hdr.len)
	assert st.data_offset == 8 + u64(hdr.len)
	assert '__metadata__' !in st.tensors
	assert st.tensors.len == 2

	w_meta := st.tensors['w.weight'] or { panic('missing w.weight') }
	assert w_meta.dtype == 'F16'
	assert w_meta.shape == [i64(2), 4]
	assert w_meta.offset == 0
	assert w_meta.length == 16

	b_meta := st.tensors['b.bias'] or { panic('missing b.bias') }
	assert b_meta.dtype == 'F32'
	assert b_meta.shape == [i64(2)]
	assert b_meta.offset == 16
	assert b_meta.length == 8

	w_bytes := loader_manifest.read_tensor_loc_bytes(loader_manifest.TensorLoc{
		shard_idx:   0
		shard_path:  valid_path
		data_offset: st.data_offset
		meta:        w_meta
	}) or { panic('read w.weight failed: ${err}') }
	assert w_bytes == payload[0..16]

	b_bytes := loader_manifest.read_tensor_loc_bytes(loader_manifest.TensorLoc{
		shard_idx:   0
		shard_path:  valid_path
		data_offset: st.data_offset
		meta:        b_meta
	}) or { panic('read b.bias failed: ${err}') }
	assert b_bytes == payload[16..24]

	// 2. Truncated file (< 8 byte length prefix) must be rejected.
	trunc_prefix := os.join_path(tmp, 'trunc_prefix.safetensors')
	os.write_file_array(trunc_prefix, [u8(1), 2, 3, 4]) or { panic(err) }
	mut trunc_prefix_err := false
	_ = loader_manifest.open_safetensors_header(trunc_prefix) or {
		trunc_prefix_err = true
		loader_manifest.SafetensorsFile{}
	}
	assert trunc_prefix_err

	// 3. Truncated JSON header (declared length > actual bytes) must be rejected.
	trunc_json := os.join_path(tmp, 'trunc_json.safetensors')
	mut tj_data := put_u64_le(64)
	tj_data << '{"a":1}'.bytes()
	os.write_file_array(trunc_json, tj_data) or { panic(err) }
	mut trunc_json_err := false
	_ = loader_manifest.open_safetensors_header(trunc_json) or {
		trunc_json_err = true
		loader_manifest.SafetensorsFile{}
	}
	assert trunc_json_err

	// 4. Corrupt JSON header must be rejected.
	corrupt_path := os.join_path(tmp, 'corrupt.safetensors')
	write_synthetic_safetensors(corrupt_path, '{corrupt json!!!', []u8{}) or { panic(err) }
	mut corrupt_err := false
	_ = loader_manifest.open_safetensors_header(corrupt_path) or {
		corrupt_err = true
		loader_manifest.SafetensorsFile{}
	}
	assert corrupt_err

	// 5. Oversize (> 128 MiB) and zero-length headers must be rejected.
	oversize_path := os.join_path(tmp, 'oversize.safetensors')
	os.write_file_array(oversize_path, put_u64_le(u64(128 * 1024 * 1024) + 1)) or { panic(err) }
	mut oversize_err := false
	_ = loader_manifest.open_safetensors_header(oversize_path) or {
		oversize_err = true
		loader_manifest.SafetensorsFile{}
	}
	assert oversize_err

	zero_hdr_path := os.join_path(tmp, 'zero_hdr.safetensors')
	os.write_file_array(zero_hdr_path, put_u64_le(0)) or { panic(err) }
	mut zero_hdr_err := false
	_ = loader_manifest.open_safetensors_header(zero_hdr_path) or {
		zero_hdr_err = true
		loader_manifest.SafetensorsFile{}
	}
	assert zero_hdr_err

	// 6. Valid payload opens and reads cleanly; out-of-bounds tensor data_offsets must be rejected on header open.
	valid_offsets_path := os.join_path(tmp, 'valid_offsets.safetensors')
	valid_hdr := '{"ok.weight":{"dtype":"F16","shape":[8],"data_offsets":[0,16]}}'
	valid_payload := []u8{len: 16, init: u8(0x42)}
	write_synthetic_safetensors(valid_offsets_path, valid_hdr, valid_payload) or { panic(err) }
	valid_st := loader_manifest.open_safetensors_header(valid_offsets_path) or {
		panic('valid header parse failed: ${err}')
	}
	valid_bytes := loader_manifest.read_tensor_loc_bytes(loader_manifest.TensorLoc{
		shard_idx:   0
		shard_path:  valid_offsets_path
		data_offset: valid_st.data_offset
		meta:        valid_st.tensors['ok.weight'] or { panic('missing ok.weight') }
	}) or { panic('valid tensor read failed: ${err}') }
	assert valid_bytes.len == 16
	assert valid_bytes[0] == u8(0x42)
	assert valid_bytes[15] == u8(0x42)

	oob_path := os.join_path(tmp, 'oob.safetensors')
	oob_hdr := '{"oob.weight":{"dtype":"F16","shape":[512],"data_offsets":[0,1024]},"past.weight":{"dtype":"F16","shape":[8],"data_offsets":[512,528]}}'
	write_synthetic_safetensors(oob_path, oob_hdr, []u8{len: 16}) or { panic(err) }
	mut oob_hdr_err := false
	_ = loader_manifest.open_safetensors_header(oob_path) or {
		oob_hdr_err = true
		loader_manifest.SafetensorsFile{}
	}
	assert oob_hdr_err

	oob_past_path := os.join_path(tmp, 'oob_past.safetensors')
	oob_past_hdr := '{"past.weight":{"dtype":"F16","shape":[8],"data_offsets":[512,528]}}'
	write_synthetic_safetensors(oob_past_path, oob_past_hdr, []u8{len: 16}) or { panic(err) }
	mut oob_past_err := false
	_ = loader_manifest.open_safetensors_header(oob_past_path) or {
		oob_past_err = true
		loader_manifest.SafetensorsFile{}
	}
	assert oob_past_err
}

fn test_gpu_loader_plan_model_arenas_with_opts() {
	manifest := make_synthetic_manifest(u64(4) * 1024 * 1024 * 1024) // 4 GiB weights

	// 1. Dynamic auto-slots calculation on >= 48 GiB card when max_batch <= 6.
	plan_low_res := runtime.plan_model_arenas_with_opts(manifest, 2, 4096, 16384, 96.0,
		65536, 8.0, true, true) or { panic('plan_low_res failed: ${err}') }
	assert plan_low_res.resolved_max_batch > 2
	assert plan_low_res.cursor <= plan_low_res.total_budget
	assert find_arena_region(plan_low_res, 'weights') != none
	assert find_arena_region(plan_low_res, 'kv_pool_nvfp4') != none
	assert find_arena_region(plan_low_res, 'sealkv_fp16_sink_tail') != none
	assert find_arena_region(plan_low_res, 'gdn_base_and_stage') != none
	assert find_arena_region(plan_low_res, 'moe_ptr_tables') != none
	assert find_arena_region(plan_low_res, 'act_scratch_and_graph_desc') != none

	// 2. Increasing vram_reserve_gib strictly reduces auto-expanded slots and arena footprint.
	plan_high_res := runtime.plan_model_arenas_with_opts(manifest, 2, 4096, 16384, 96.0,
		65536, 40.0, true, true) or { panic('plan_high_res failed: ${err}') }
	assert plan_high_res.resolved_max_batch < plan_low_res.resolved_max_batch
	assert plan_high_res.cursor < plan_low_res.cursor

	// 3. Explicit total_kv_tokens overrides max_batch * max_seq KV pool sizing.
	plan_derived_kv := runtime.plan_model_arenas_with_opts(manifest, 8, 4096, 4096, 96.0,
		0, 8.0, true, true) or { panic('plan_derived_kv failed: ${err}') }
	assert plan_derived_kv.resolved_max_batch == 8
	kv_derived := find_arena_region(plan_derived_kv, 'kv_pool_nvfp4') or {
		panic('missing kv_pool_nvfp4')
	}
	assert kv_derived.size == u64(8 * 4096) * 4096

	plan_explicit_kv := runtime.plan_model_arenas_with_opts(manifest, 8, 4096, 4096, 96.0,
		100000, 8.0, true, true) or { panic('plan_explicit_kv failed: ${err}') }
	kv_explicit := find_arena_region(plan_explicit_kv, 'kv_pool_nvfp4') or {
		panic('missing kv_pool_nvfp4')
	}
	assert kv_explicit.size == u64(100000) * 4096

	// 4. gdn_state_f16=false doubles the SSM plane vs gdn_state_f16=true.
	plan_f32_gdn := runtime.plan_model_arenas_with_opts(manifest, 8, 4096, 4096, 96.0,
		65536, 8.0, false, true) or { panic('plan_f32_gdn failed: ${err}') }
	gdn_f16 := find_arena_region(plan_explicit_kv, 'gdn_base_and_stage') or {
		panic('missing gdn_base_and_stage (f16)')
	}
	gdn_f32 := find_arena_region(plan_f32_gdn, 'gdn_base_and_stage') or {
		panic('missing gdn_base_and_stage (f32)')
	}
	assert gdn_f32.size > gdn_f16.size

	// 5. OOM error path when VRAM budget is insufficient for weights + fixed arenas.
	huge_manifest := make_synthetic_manifest(u64(40) * 1024 * 1024 * 1024) // 40 GiB weights
	mut oom_failed := false
	_ = runtime.plan_model_arenas_with_opts(huge_manifest, 4, 4096, 16384, 16.0, 65536,
		2.0, true, true) or {
		oom_failed = true
		assert err.msg().contains('arena OOM')
		runtime.ArenaAllocator{}
	}
	assert oom_failed
}


fn test_gpu_loader_plan_model_arenas_with_knobs_gdn_state_int8() {
	manifest := make_synthetic_manifest(u64(4) * 1024 * 1024 * 1024)
	// gdn_state_int8 is an explicit planner knob (cfg.gdn_state_int8 single source),
	// independent of any environment fallback: turning it on must reserve the extra
	// INT8 GDN state planes and increase the arena footprint.
	plan_off := runtime.plan_model_arenas_with_knobs(manifest, 2, 4096, 16384, 96.0,
		65536, 8.0, true, true, false) or { panic('plan_off failed: ${err}') }
	plan_on := runtime.plan_model_arenas_with_knobs(manifest, 2, 4096, 16384, 96.0,
		65536, 8.0, true, true, true) or { panic('plan_on failed: ${err}') }
	assert plan_off.cursor <= plan_off.total_budget
	assert plan_on.cursor <= plan_on.total_budget
	assert find_arena_region(plan_off, 'gdn_base_and_stage') != none
	assert find_arena_region(plan_on, 'gdn_base_and_stage') != none
	// INT8 planes enlarge per-slot state, so the same VRAM budget expands to fewer
	// auto slots while the planner still reserves the explicit INT8 state.
	assert plan_on.resolved_max_batch < plan_off.resolved_max_batch
	assert plan_on.cursor != plan_off.cursor

	// Legacy wrapper reads injected GdnLoaderEnvOptions; explicit false stays false when default.
	runtime.set_gdn_loader_env_options(runtime.GdnLoaderEnvOptions{})
	defer {
		runtime.set_gdn_loader_env_options(runtime.GdnLoaderEnvOptions{})
	}
	plan_legacy := runtime.plan_model_arenas_with_opts(manifest, 2, 4096, 16384, 96.0,
		65536, 8.0, true, true) or { panic('plan_legacy failed: ${err}') }
	assert plan_legacy.cursor == plan_off.cursor
}

fn test_planner_capacity_and_bucket_invariants() {
	default_cfg := config.RuntimeConfig{}

	// 1. Default config on 96 GiB card fits with exact accounting and monotonic roofline.
	rep := planner.compute_plan(default_cfg, 96.0, 1792.0)
	assert rep.fits
	assert rep.spare_gib >= 0.0
	expected_total := rep.weights_gib + rep.kv_pool_gib + rep.recurrent_gib + rep.staging_gib +
		rep.reserve_gib
	assert math.abs(rep.total_needed_gib - expected_total) < 1e-9
	assert math.abs(rep.spare_gib - (96.0 - rep.total_needed_gib)) < 1e-9
	assert rep.total_context_tokens == config.total_context_tokens(default_cfg)
	assert rep.total_kv_pages == int(rep.total_context_tokens / i64(default_cfg.page_size))
	assert rep.roofline_0k_tps > rep.roofline_64k_tps
	assert rep.roofline_64k_tps > rep.roofline_max_tps
	assert rep.roofline_max_tps > 0.0

	// 2. Unquantized FP16 KV (without SealKV) scales KV pool footprint by exact geometry-derived codec ratio.
	no_seal_cfg := config.RuntimeConfig{
		sealkv_enabled: false
		kv_codec: 'fp16'
	}
	rep_no_seal := planner.compute_plan(no_seal_cfg, 96.0, 1792.0)
	ratio := rep_no_seal.kv_pool_gib / rep.kv_pool_gib
	expected_ratio := codecs.kv_codec_bytes_per_token(.fp16, 12, 4, 256) / codecs.kv_codec_bytes_per_token(.nvfp4, 12, 4, 256)
	assert math.abs(ratio - expected_ratio) < 1e-6

	// 3. vram_reserve_gib override propagates directly into reserve_gib and spare_gib.
	res_cfg := config.RuntimeConfig{
		vram_reserve_gib: 12.5
	}
	rep_res := planner.compute_plan(res_cfg, 96.0, 1792.0)
	assert math.abs(rep_res.reserve_gib - 12.5) < 1e-9
	assert rep_res.spare_gib < rep.spare_gib

	// 4. validate_plan passes when fitting, rejects insufficient VRAM, and rejects invalid config.
	val_ok := planner.validate_plan(default_cfg, 96.0, 1792.0) or {
		panic('validate_plan should pass on 96 GiB: ${err}')
	}
	assert val_ok.fits

	mut vram_err := false
	_ = planner.validate_plan(default_cfg, 24.0, 1008.0) or {
		vram_err = true
		assert err.msg().contains('exceeds card VRAM')
		planner.PlanReport{}
	}
	assert vram_err

	mut bad_cfg_err := false
	_ = planner.validate_plan(config.RuntimeConfig{ page_size: 128 }, 96.0, 1792.0) or {
		bad_cfg_err = true
		planner.PlanReport{}
	}
	assert bad_cfg_err

	// 5. recommend_buckets invariants: base buckets [8, 32, 64], powers of 2 up to max_rows.
	assert planner.recommend_buckets(6, 3) == [8, 32, 64]
	assert planner.recommend_buckets(32, 3) == [8, 32, 64, 128]
	b200 := planner.recommend_buckets(50, 3)
	assert b200 == [8, 32, 64, 128, 200]
	for i := 1; i < b200.len; i++ {
		assert b200[i] > b200[i - 1]
	}
}

fn test_recovery_ring_buffer_containment_and_reset() {
	tmp := os.join_path(os.temp_dir(), 'es_infra_rec_${os.getpid()}')
	os.mkdir_all(tmp) or { panic('mkdir_all failed: ${err}') }
	defer {
		os.rmdir_all(tmp) or {}
	}

	// 1. Policy mapping via decide_recovery.
	assert recovery.decide_recovery('cuda_graph_capture') == .reset_cuda_graph
	assert recovery.decide_recovery('mmap_store_load') == .quarantine_store
	assert recovery.decide_recovery('shutdown') == .graceful_drain
	assert recovery.decide_recovery('decode_step') == .reap_job

	// 2. Job fault containment and clear.
	mut rm := recovery.new_recovery_manager(os.join_path(tmp, 'quarantine'))
	rec := rm.contain_job_fault(42, 'decode_step', 'nan logits')
	assert rec.job_id == 42
	assert rec.action == .reap_job
	assert rm.is_job_quarantined(42)
	assert !rm.is_job_quarantined(99)
	st1 := rm.stats()
	assert st1.total_faults == 1
	assert st1.job_faults == 1
	assert st1.quarantined_jobs == 1

	rm.clear_job_fault(42)
	assert !rm.is_job_quarantined(42)
	assert rm.stats().quarantined_jobs == 0

	// 3. CUDA graph failure sets eager fallback; clear_eager_fallback resets it.
	grec := rm.handle_graph_capture_failure('capture timeout')
	assert grec.action == .reset_cuda_graph
	assert rm.is_eager_fallback()
	assert rm.stats().graph_resets == 1
	rm.clear_eager_fallback()
	assert !rm.is_eager_fallback()

	// 4. Fault ring buffer cap at recovery.max_fault_records (1024).
	mut ring_rm := recovery.new_recovery_manager(os.join_path(tmp, 'ring_q'))
	overflow := 50
	total_push := recovery.max_fault_records + overflow
	for i := 0; i < total_push; i++ {
		ring_rm.contain_job_fault(-1, 'prefill', 'fault-${i}')
	}
	rst := ring_rm.stats()
	assert rst.total_faults == recovery.max_fault_records
	assert rst.job_faults == total_push
	assert ring_rm.faults.len == recovery.max_fault_records
	assert ring_rm.faults[0].message == 'fault-${overflow}'
	assert ring_rm.faults[ring_rm.faults.len - 1].message == 'fault-${total_push - 1}'

	recent := ring_rm.recent_faults(5)
	assert recent.len == 5
	assert recent[0].message == 'fault-${total_push - 5}'
	assert recent[4].message == 'fault-${total_push - 1}'

	// 5. Corrupt file quarantine moves target and deduplicates collisions.
	bad1 := os.join_path(tmp, 'draft.mmap')
	os.write_file(bad1, 'corrupt-1') or { panic(err) }
	q1 := recovery.quarantine_corrupt_file(bad1, os.join_path(tmp, 'quarantine')) or {
		panic('quarantine 1 failed: ${err}')
	}
	assert !os.exists(bad1)
	assert os.is_file(q1)
	assert q1.ends_with('draft.mmap.corrupt')

	os.write_file(bad1, 'corrupt-2') or { panic(err) }
	q2 := recovery.quarantine_corrupt_file(bad1, os.join_path(tmp, 'quarantine')) or {
		panic('quarantine 2 failed: ${err}')
	}
	assert q2.ends_with('draft.mmap.corrupt.1')
	assert os.is_file(q2)

	mut missing_err := false
	_ = recovery.quarantine_corrupt_file(os.join_path(tmp, 'does_not_exist.bin'),
		os.join_path(tmp, 'quarantine')) or {
		missing_err = true
		''
	}
	assert missing_err
}

fn test_disk_tier_rw_lru_flush_delete_and_pinning() {
	tmp := os.join_path(os.temp_dir(), 'es_infra_dt_${os.getpid()}')
	os.mkdir_all(tmp) or { panic('mkdir_all failed: ${err}') }
	defer {
		os.rmdir_all(tmp) or {}
	}

	// 1. Write, read back exact bytes, stats accounting, and miss handling.
	mut dt := storage.new_disk_tier(os.join_path(tmp, 'tier_basic'), 4)
	defer {
		dt.close_all()
	}
	mut p1 := []u8{len: 4096}
	mut p2 := []u8{len: 8192}
	for i := 0; i < p1.len; i++ {
		p1[i] = u8((i * 13 + 5) & 0xff)
	}
	for i := 0; i < p2.len; i++ {
		p2[i] = u8((i * 29 + 11) & 0xff)
	}

	dt.put_page(0x1001, p1) or { panic('put_page p1 failed: ${err}') }
	dt.write_page(0x1002, p2) or { panic('write_page p2 failed: ${err}') }
	assert dt.has_page(0x1001)
	assert dt.has_page(0x1002)

	got1 := dt.get_page(0x1001) or { panic('get_page p1 failed: ${err}') }
	assert got1 == p1
	got2 := dt.read_page(0x1002) or { panic('read_page p2 failed: ${err}') }
	assert got2 == p2

	mut miss_err := false
	_ = dt.get_page(0x9999) or {
		miss_err = true
		[]u8{}
	}
	assert miss_err

	st := dt.stats()
	assert st.total_pages == 2
	assert st.writes == 2
	assert st.hits == 1
	assert st.misses == 1
	assert st.used_bytes == u64(p1.len + p2.len)

	// 2. Flush clears dirty flags and increments flushes counter.
	n_segs := dt.flush_all() or { panic('flush_all failed: ${err}') }
	assert n_segs >= 1
	assert dt.stats().flushes == 1
	for s in dt.segments {
		assert !s.dirty
	}

	// 3. Delete removes page, reclaims bytes, and cleans up dead segment file.
	seg0_path := dt.segments[0].path
	assert os.is_file(seg0_path)
	assert dt.delete_page(0x1001)
	assert !dt.delete_page(0x1001)
	assert !dt.has_page(0x1001)
	assert dt.delete_page(0x1002)
	assert dt.stats().total_pages == 0
	assert dt.stats().used_bytes == 0
	assert dt.stats().segment_count == 0
	assert !os.is_file(seg0_path)

	// 4. LRU eviction order and capacity-limit enforcement (1 MiB cap).
	mut dt_lru := storage.new_disk_tier(os.join_path(tmp, 'tier_lru'), 1)
	defer {
		dt_lru.close_all()
	}
	chunk := 300 * 1024 // 300 KiB
	b1 := []u8{len: chunk, init: u8(0x11)}
	b2 := []u8{len: chunk, init: u8(0x22)}
	b3 := []u8{len: chunk, init: u8(0x33)}
	b4 := []u8{len: chunk, init: u8(0x44)}

	dt_lru.put_page(201, b1) or { panic(err) }
	dt_lru.put_page(202, b2) or { panic(err) }
	dt_lru.put_page(203, b3) or { panic(err) }
	// Touch 201 so 202 becomes the least-recently-used page.
	_ = dt_lru.get_page(201) or { panic(err) }
	evicted := dt_lru.evict_lru(u64(chunk))
	assert evicted == 1
	assert !dt_lru.has_page(202)
	assert dt_lru.has_page(201)
	assert dt_lru.has_page(203)

	// Writing b4 overflows the 1 MiB physical segment cap and triggers automatic eviction.
	dt_lru.put_page(204, b4) or { panic('put_page b4 failed: ${err}') }
	assert dt_lru.has_page(204)
	assert dt_lru.stats().used_bytes <= u64(1024 * 1024)
	assert dt_lru.stats().evictions >= 2
	got4 := dt_lru.get_page(204) or { panic('get_page b4 failed: ${err}') }
	assert got4 == b4

	// Oversize page (> 1 MiB limit) must be rejected.
	mut oversize_err := false
	dt_lru.put_page(205, []u8{len: 1024 * 1024 + 64}) or { oversize_err = true }
	assert oversize_err

	// 5. Refcount pinning via in-flight prefetch defers fd close & segment unlink until finish.
	mut dt_pin := storage.new_disk_tier(os.join_path(tmp, 'tier_pin'), 4)
	defer {
		dt_pin.close_all()
	}
	dt_pin.put_page(301, p1) or { panic(err) }
	dt_pin.put_page(302, p2) or { panic(err) }
	pin_seg_path := dt_pin.segments[0].path
	assert os.is_file(pin_seg_path)

	ticket := dt_pin.issue_prefetch([u64(301), u64(302)])
	assert (dt_pin.in_flight_reads[0] or { 0 }) == 2

	// Deleting both pages while pinned must defer segment unlink & fd close.
	assert dt_pin.delete_page(301)
	assert dt_pin.delete_page(302)
	assert os.is_file(pin_seg_path)
	assert 0 in dt_pin.deferred_unlink_paths
	assert 0 in dt_pin.deferred_close_fds

	// Finishing prefetch returns intact bytes and drains deferred close/unlink.
	fetched := dt_pin.finish_prefetch(ticket)
	assert fetched.len == 2
	assert fetched[0] == p1
	assert fetched[1] == p2
	assert (dt_pin.in_flight_reads[0] or { 0 }) == 0
	assert 0 !in dt_pin.deferred_unlink_paths
	assert 0 !in dt_pin.deferred_close_fds
	assert !os.is_file(pin_seg_path)
}

fn test_substrate_proc_gpu_and_memory_without_nvidia_smi() {
	tmp := os.join_path(os.temp_dir(), 'es_infra_sub_${os.getpid()}')
	empty_bin := os.join_path(tmp, 'empty_bin')
	os.mkdir_all(empty_bin) or { panic('mkdir_all failed: ${err}') }
	defer {
		os.rmdir_all(tmp) or {}
	}

	// Point PATH to an empty directory so any accidental nvidia-smi exec would fail.
	orig_path := os.getenv('PATH')
	os.setenv('PATH', empty_bin, true)
	defer {
		os.setenv('PATH', orig_path, true)
	}

	ram_gib := telemetry.probe_host_ram_gib()
	assert ram_gib > 0.0

	free_gib := telemetry.probe_nvme_free_gib(tmp)
	assert free_gib >= 0.0

	assert telemetry.check_volume_ready(tmp)
	assert !telemetry.check_volume_ready(os.join_path(tmp, 'nonexistent_vol'))

	// /proc/driver/nvidia/gpus readonly probe works cleanly with or without NVIDIA GPUs.
	if gpu := telemetry.probe_gpu_readonly() {
		assert gpu.name.len > 0
		assert gpu.compute_cap.len > 0
		assert gpu.vram_gib > 0.0
		assert gpu.count >= 1
	}

	caps_no_ple := telemetry.probe_host(tmp)
	assert caps_no_ple.host_ram_gib > 0.0
	assert caps_no_ple.nvme_free_gib >= 0.0
	assert caps_no_ple.gpu_name.len > 0
	assert caps_no_ple.vram_gib > 0.0
	assert caps_no_ple.gpu_count >= 1
	assert !caps_no_ple.nvme_table_ready

	ple_marker := os.join_path(tmp, 'ngram_embedding.safetensors')
	os.write_file(ple_marker, '') or { panic(err) }
	caps_with_ple := telemetry.probe_host(tmp)
	assert caps_with_ple.nvme_table_ready
}

fn test_disk_tier_4k_alignment_and_index_persistence() {
	tmp := os.join_path(os.temp_dir(), 'es_infra_dt_persist_${os.getpid()}')
	os.rmdir_all(tmp) or {}
	os.mkdir_all(tmp) or { panic('mkdir_all failed: ${err}') }
	defer {
		os.rmdir_all(tmp) or {}
	}

	dir := os.join_path(tmp, 'tier_aligned')
	mut dt := storage.new_disk_tier(dir, 16)

	mut b1 := []u8{len: 137}
	mut b2 := []u8{len: 5000}
	mut b3 := []u8{len: 4096}
	for i := 0; i < b1.len; i++ {
		b1[i] = u8((i * 3 + 1) & 0xff)
	}
	for i := 0; i < b2.len; i++ {
		b2[i] = u8((i * 7 + 9) & 0xff)
	}
	for i := 0; i < b3.len; i++ {
		b3[i] = u8((i * 11 + 17) & 0xff)
	}

	dt.put_page(0xa001, b1) or { panic('put_page b1 failed: ${err}') }
	dt.put_page(0xa002, b2) or { panic('put_page b2 failed: ${err}') }
	dt.put_page(0xa003, b3) or { panic('put_page b3 failed: ${err}') }

	// Every written page must land on a 4 KiB boundary.
	loc1 := dt.page_index[0xa001] or { panic('missing loc1') }
	loc2 := dt.page_index[0xa002] or { panic('missing loc2') }
	loc3 := dt.page_index[0xa003] or { panic('missing loc3') }
	assert loc1.offset == 0
	assert loc1.offset % 4096 == 0
	assert loc2.offset == 4096
	assert loc2.offset % 4096 == 0
	assert loc3.offset == 12288
	assert loc3.offset % 4096 == 0

	// Flush on unload persists index.bin; close and reopen must restore all pages cleanly.
	_ = dt.flush_on_unload()
	assert os.is_file(os.join_path(dir, 'index.bin'))
	dt.close_all()

	mut dt2 := storage.new_disk_tier(dir, 16)
	defer {
		dt2.close_all()
	}
	st2 := dt2.stats()
	assert st2.total_pages == 3
	assert st2.used_bytes == u64(b1.len + b2.len + b3.len)
	assert dt2.get_page(0xa001) or { panic('reopen get b1 failed: ${err}') } == b1
	assert dt2.get_page(0xa002) or { panic('reopen get b2 failed: ${err}') } == b2
	assert dt2.get_page(0xa003) or { panic('reopen get b3 failed: ${err}') } == b3

	// Writing a new page after reopen must also land on a 4 KiB boundary.
	b4 := []u8{len: 255, init: u8(0x5a)}
	dt2.put_page(0xa004, b4) or { panic('put_page b4 failed: ${err}') }
	loc4 := dt2.page_index[0xa004] or { panic('missing loc4') }
	assert loc4.offset % 4096 == 0
	assert dt2.get_page(0xa004) or { panic('get b4 failed: ${err}') } == b4

	// Corrupt/truncated index.bin must be ignored safely without panicking.
	corrupt_dir := os.join_path(tmp, 'tier_corrupt')
	os.mkdir_all(corrupt_dir) or { panic(err) }
	os.write_file_array(os.join_path(corrupt_dir, 'index.bin'), 'ESDTIDX3short'.bytes()) or {
		panic(err)
	}
	mut dt_bad := storage.new_disk_tier(corrupt_dir, 4)
	defer {
		dt_bad.close_all()
	}
	assert dt_bad.stats().total_pages == 0
}

fn test_disk_tier_crc32c_bitrot_and_namespace_mismatch() {
	// Castagnoli CRC32C standard check value for "123456789" is 0xe3069283.
	assert storage.crc32c('123456789'.bytes()) == u32(0xe3069283)

	tmp := os.join_path(os.temp_dir(), 'es_infra_dt_crc_ns_${os.getpid()}')
	os.rmdir_all(tmp) or {}
	os.mkdir_all(tmp) or { panic('mkdir_all failed: ${err}') }
	defer {
		os.rmdir_all(tmp) or {}
	}

	dir := os.join_path(tmp, 'tier_crc')
	mut dt := storage.new_disk_tier(dir, 16)
	dt.set_namespace_hash(u64(0x1111222233334444))
	mut payload := []u8{len: 256}
	for i := 0; i < payload.len; i++ {
		payload[i] = u8((i * 13 + 7) & 0xff)
	}
	dt.put_page(0xc001, payload) or { panic('put_page failed: ${err}') }
	_ = dt.flush_on_unload()
	dt.close_all()

	// Reopen with same namespace: reads cleanly.
	mut dt2 := storage.new_disk_tier(dir, 16)
	dt2.set_namespace_hash(u64(0x1111222233334444))
	assert dt2.stats().total_pages == 1
	assert dt2.get_page(0xc001) or { panic('clean get_page failed: ${err}') } == payload
	assert dt2.read_page(0xc001) or { panic('clean read_page failed: ${err}') } == payload
	dt2.close_all()

	// Corrupt 1 byte in seg_0000.bin and verify CRC32C detects bitrot on get_page, read_page, and finish_prefetch.
	seg_path := os.join_path(dir, 'seg_0000.bin')
	mut seg_bytes := os.read_bytes(seg_path) or { panic('read seg_0000.bin failed: ${err}') }
	assert seg_bytes.len >= 256
	seg_bytes[42] ^= u8(0x01)
	os.write_file_array(seg_path, seg_bytes) or { panic('write corrupted seg_0000.bin failed: ${err}') }

	mut dt_rot := storage.new_disk_tier(dir, 16)
	defer {
		dt_rot.close_all()
	}
	dt_rot.set_namespace_hash(u64(0x1111222233334444))
	mut got_get_err := false
	_ = dt_rot.get_page(0xc001) or {
		got_get_err = true
		[]u8{}
	}
	assert got_get_err, 'expected CRC32C error on get_page after 1-byte bitrot'

	mut got_read_err := false
	_ = dt_rot.read_page(0xc001) or {
		got_read_err = true
		[]u8{}
	}
	assert got_read_err, 'expected CRC32C error on read_page after 1-byte bitrot'

	ticket := dt_rot.issue_prefetch([u64(0xc001)])
	prefetched := dt_rot.finish_prefetch(ticket)
	assert prefetched.len == 1
	assert prefetched[0].len == 0, 'expected empty slice on finish_prefetch after 1-byte bitrot'

	// Namespace mismatch invalidation on reopen: swapping checkpoints must clear stale pages cleanly.
	ns_dir := os.join_path(tmp, 'tier_ns')
	mut dt_ns1 := storage.new_disk_tier(ns_dir, 16)
	dt_ns1.set_namespace_hash(u64(0xaaaa111122223333))
	dt_ns1.put_page(0xd001, payload) or { panic('put_page ns1 failed: ${err}') }
	_ = dt_ns1.flush_on_unload()
	dt_ns1.close_all()

	mut dt_ns2 := storage.new_disk_tier(ns_dir, 16)
	defer {
		dt_ns2.close_all()
	}
	assert dt_ns2.stats().total_pages == 1
	dt_ns2.set_namespace_hash(u64(0xbbbb444455556666))
	assert dt_ns2.stats().total_pages == 0
	assert dt_ns2.stats().used_bytes == 0
	assert dt_ns2.segments.len == 0
	assert !dt_ns2.has_page(0xd001)
}

fn test_plan_arena_24gib_enforces_runtime_headroom() {
	mut shards := []loader_manifest.SafetensorsFile{}
	mut tensors := map[string]loader_manifest.TensorMeta{}
	// Model Qwen4-35B-A3B on RTX 4090 (16.36 GiB weights, 40L = 30 GDN + 10 QSA, 262,144 NVFP4 KV tokens).
	tensors['model.layers.0.weights'] = loader_manifest.TensorMeta{
		name:   'model.layers.0.weights'
		dtype:  'U16'
		offset: 0
		length: u64(16_750) * 1024 * 1024
	}
	shards << loader_manifest.SafetensorsFile{
		path:    'model-00001.safetensors'
		tensors: tensors
	}
	mut layer_types := []string{len: 40, init: 'linear_attention'}
	for i := 3; i < 40; i += 4 {
		layer_types[i] = 'full_attention'
	}
	manifest := loader_manifest.ModelManifest{
		cfg:    loader_manifest.ModelConfig{
			model_type:             'qwen4_moe'
			num_hidden_layers:      40
			hidden_size:            2048
			num_key_value_heads:    2
			head_dim:               256
			num_experts:            256
			linear_num_key_heads:   16
			linear_num_value_heads: 32
			linear_key_head_dim:    128
			linear_value_head_dim:  128
			linear_conv_kernel_dim: 4
			hc_count:               4
			hc_lowrank:             256
			layer_types:            layer_types
		}
		shards: shards
	}
	kv_bpt := u64(7168)
	card_gib := 24.0
	plan := runtime.plan_model_arenas(manifest, 8, 262144, kv_bpt, card_gib, 262144, 0.0) or {
		panic('plan_model_arenas 24 GiB failed: ${err}')
	}
	total_card := u64(card_gib * f64(u64(1) << 30))
	assert total_card > plan.cursor
	unallocated := total_card - plan.cursor
	min_headroom := u64(2560) * 1024 * 1024
	assert unallocated >= min_headroom, 'expected >= 2.5 GiB headroom below 24 GiB, got ${unallocated / (1024 * 1024)} MiB'
	mut kv_bytes := u64(0)
	for r in plan.regions {
		if r.name == 'kv_pool_nvfp4' {
			kv_bytes = r.size
		}
	}
	assert kv_bytes == u64(262144) * kv_bpt, 'expected full 262,144-token KV pool, got ${kv_bytes / kv_bpt} tok'
}

// ============================================================================
// Infra & Runtime Tests & Adversarial Proofs
// ============================================================================

fn test_d10_01_gpu_health_probe_sticky_fault_and_stall_sentinel() {
	tmp := os.join_path(os.temp_dir(), 'es_w2e_d10_01_${os.getpid()}')
	os.mkdir_all(tmp) or { panic(err) }
	defer {
		os.rmdir_all(tmp) or {}
	}
	fault_log := os.join_path(tmp, 'faults.jsonl')

	// 1. CUDA rc classification: 0=healthy, 2=oom_transient, 700/714/719/100=sticky_fault.
	assert cuda.classify_cuda_rc(0) == .healthy
	assert cuda.classify_cuda_rc(2) == .oom_transient
	assert !cuda.is_sticky_cuda_error(2)
	for rc in [700, 702, 709, 714, 715, 716, 719, 100, 999] {
		assert cuda.is_sticky_cuda_error(rc), 'expected rc=${rc} to be sticky'
		assert cuda.classify_cuda_rc(rc) == .sticky_fault
	}
	assert cuda.parse_cuda_rc_from_err('cudaMemGetInfo failed: rc=700') == 700
	assert cuda.parse_cuda_rc_from_err('cudaMalloc failed: rc=2') == 2
	assert cuda.parse_cuda_rc_from_err('CUDA ILLEGAL_ADDRESS') == 700
	assert cuda.parse_cuda_rc_from_err('ECC_UNCORRECTABLE fault') == 714
	assert cuda.parse_cuda_rc_from_err('DEVICE_LOST') == 100

	// 2. OOM (rc=2) is transient: remains HTTP 200 healthy, increments oom_count.
	mut probe := cuda.new_gpu_health_probe(5, 10, false, fault_log)
	s0 := probe.snapshot()
	assert s0.healthy && s0.http_status == 200 && s0.status == .healthy

	st_oom := probe.observe_cuda_rc(2, 'kv alloc OOM')
	assert st_oom == .oom_transient
	s_oom := probe.snapshot()
	assert s_oom.healthy && s_oom.http_status == 200
	assert s_oom.oom_count == 1

	// 3. Stall sentinel: idle never stalls; active stalls at >= stall_timeout_s.
	t_base := time.now().unix_nano()
	probe.set_activity_ns(t_base)
	probe.set_active_requests(0)
	assert !probe.check_stall_at(t_base + i64(60) * 1_000_000_000)

	probe.set_active_requests(2)
	probe.set_activity_ns(t_base)
	assert !probe.check_stall_at(t_base + i64(9) * 1_000_000_000)
	assert probe.check_stall_at(t_base + i64(10) * 1_000_000_000)
	s_stall := probe.snapshot()
	assert !s_stall.healthy && s_stall.http_status == 500 && s_stall.status == .stalled
	assert s_stall.stall_count == 1
	probe.record_activity()
	assert probe.snapshot().status == .healthy

	// 4. Non-blocking 5s ticker triggers only when interval elapsed.
	c_before := probe.snapshot().probe_count
	_ = probe.tick_if_due(probe.snapshot().last_probe_ns + i64(2) * 1_000_000_000)
	assert probe.snapshot().probe_count == c_before
	_ = probe.tick_if_due(probe.snapshot().last_probe_ns + i64(6) * 1_000_000_000)
	assert probe.snapshot().probe_count == c_before + 1

	// 5. Sticky fault latches permanently: HTTP 500 and cannot be cleared by rc=0.
	st_dead := probe.observe_cuda_rc(700, 'illegal memory access')
	assert st_dead == .sticky_fault
	s_dead := probe.snapshot()
	assert !s_dead.healthy && s_dead.http_status == 500 && s_dead.sticky_fault_rc == 700
	assert s_dead.to_json().contains('"status":"sticky_fault"')
	assert s_dead.to_json().contains('"http_status":500')

	st_after_ok := probe.observe_cuda_rc(0, 'subsequent probe')
	assert st_after_ok == .sticky_fault, 'sticky CUDA fault must never self-clear'
}

fn test_d11_02_exit_if_gpu_dead_watchdog_and_persistent_fault_log() {
	tmp := os.join_path(os.temp_dir(), 'es_w2e_d11_02_${os.getpid()}')
	os.mkdir_all(tmp) or { panic(err) }
	defer {
		os.rmdir_all(tmp) or {}
	}
	fault_log := os.join_path(tmp, 'nested', 'gpu_faults.jsonl')

	mut probe_exit := cuda.new_gpu_health_probe(5, 30, true, fault_log)
	assert probe_exit.evaluate_watchdog_action() == .none
	assert !probe_exit.should_exit_on_dead()
	assert !probe_exit.exit_if_gpu_dead(86)

	_ = probe_exit.observe_cuda_rc(2, 'transient oom')
	assert probe_exit.evaluate_watchdog_action() == .warn_oom
	assert !probe_exit.should_exit_on_dead()

	_ = probe_exit.observe_cuda_rc(714, 'ECC_UNCORRECTABLE on SM120')
	assert probe_exit.evaluate_watchdog_action() == .exit_gpu_dead
	assert probe_exit.should_exit_on_dead()

	// Verify persistent fault log has both OOM and sticky fault JSONL entries.
	lines := cuda.read_fault_log(fault_log)
	assert lines.len == 2
	assert lines[0].contains('"kind":"cuda_oom"')
	assert lines[1].contains('"kind":"cuda_sticky_fault"')
	assert lines[1].contains('"cuda_rc":714')
	assert lines[1].contains('"action":"exit_if_gpu_dead"')

	// Negative control: with exit_on_dead=false, sticky fault marks unhealthy but does NOT exit.
	mut probe_noexit := cuda.new_gpu_health_probe(5, 30, false, fault_log)
	_ = probe_noexit.observe_cuda_rc(719, 'launch failure')
	assert probe_noexit.evaluate_watchdog_action() == .none
	assert !probe_noexit.should_exit_on_dead()
	assert !probe_noexit.exit_if_gpu_dead(86)
}

fn test_d11_03_boot_warmup_config_and_graph_bucket_invariants() {
	cfg := config.RuntimeConfig{}
	assert cfg.warmup == true
	assert cfg.graph_buckets.len > 0
	assert 1 in cfg.graph_buckets
	assert 4 in cfg.graph_buckets

	// Empty graph_buckets is legal (disables CUDA graphs cleanly during warmup/serve).
	cfg_no_graph := config.RuntimeConfig{
		graph_buckets: []int{}
		warmup:        true
	}
	config.validate_config(cfg_no_graph) or { panic('empty graph_buckets should validate: ${err}') }

	// Explicit --no-warmup / warmup=false validates cleanly.
	cfg_no_warm := config.RuntimeConfig{
		warmup: false
	}
	config.validate_config(cfg_no_warm) or { panic('warmup=false should validate: ${err}') }
}

fn test_gpu_health_probe_update_config_live_and_concurrent() {
	tmp := os.join_path(os.temp_dir(), 'es_gh_cfg_${os.getpid()}')
	os.mkdir_all(tmp) or { panic(err) }
	defer {
		os.rmdir_all(tmp) or {}
	}
	fault_log := os.join_path(tmp, 'faults.jsonl')
	mut probe := cuda.new_gpu_health_probe(10, 60, false, fault_log)
	t_base := time.now().unix_nano()
	probe.set_active_requests(1)
	probe.set_activity_ns(t_base)
	assert !probe.check_stall_at(t_base + i64(5) * 1_000_000_000)

	// Tightening stall_timeout_s and interval_s takes effect immediately on the live probe.
	probe.update_config(2, 3, true)
	assert probe.snapshot().exit_on_dead
	assert probe.snapshot().active_requests == 1
	assert probe.snapshot().last_activity_ns == t_base
	assert probe.check_stall_at(t_base + i64(5) * 1_000_000_000)
	probe.record_activity()
	assert probe.snapshot().status == .healthy

	p_before := probe.snapshot().probe_count
	last_p := probe.snapshot().last_probe_ns
	_ = probe.tick_if_due(last_p + i64(1) * 1_000_000_000)
	assert probe.snapshot().probe_count == p_before
	_ = probe.tick_if_due(last_p + i64(3) * 1_000_000_000)
	assert probe.snapshot().probe_count == p_before + 1

	// Clamping matches new_gpu_health_probe: interval_s<=0 -> 5, stall_timeout_s<0 -> 0.
	probe.update_config(0, -5, false)
	assert !probe.snapshot().exit_on_dead
	probe.set_activity_ns(t_base)
	assert !probe.check_stall_at(t_base + i64(1000) * 1_000_000_000)
	p_clamp := probe.snapshot().probe_count
	lp_clamp := probe.snapshot().last_probe_ns
	_ = probe.tick_if_due(lp_clamp + i64(4) * 1_000_000_000)
	assert probe.snapshot().probe_count == p_clamp
	_ = probe.tick_if_due(lp_clamp + i64(5) * 1_000_000_000)
	assert probe.snapshot().probe_count == p_clamp + 1

	// Sticky fault stays latched while exit_on_dead updates live.
	assert probe.observe_cuda_rc(700, 'illegal access') == .sticky_fault
	assert probe.evaluate_watchdog_action() == .none
	probe.update_config(5, 10, true)
	assert probe.snapshot().status == .sticky_fault
	assert probe.snapshot().sticky_fault_rc == 700
	assert probe.evaluate_watchdog_action() == .exit_gpu_dead
	probe.update_config(5, 10, false)
	assert probe.evaluate_watchdog_action() == .none

	// Concurrent config updates and reads remain synchronized and race-free.
	mut probe_ref := probe
	t_writer := spawn fn (mut p cuda.GpuHealthProbe) {
		for i in 0 .. 200 {
			p.update_config((i % 7) + 1, i % 5, (i & 1) == 0)
		}
		p.update_config(12, 30, true)
	}(mut probe_ref)
	t_reader := spawn fn (mut p cuda.GpuHealthProbe) {
		now := time.now().unix_nano()
		for _ in 0 .. 200 {
			_ = p.snapshot()
			_ = p.check_stall_at(now)
			_ = p.tick_if_due(now)
		}
	}(mut probe_ref)
	t_writer.wait()
	t_reader.wait()
	final_snap := probe.snapshot()
	assert final_snap.exit_on_dead
	assert final_snap.status == .sticky_fault
	assert final_snap.sticky_fault_rc == 700
}
