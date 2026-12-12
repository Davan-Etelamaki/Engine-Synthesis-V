module main

import cognition
import config
import crypto.hmac
import crypto.sha256
import loader
import math
import os
import planner
import recovery
import storage
import substrate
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

fn make_synthetic_manifest(weight_bytes u64) loader.ModelManifest {
	cfg := loader.ModelConfig{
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
	shard := loader.SafetensorsFile{
		path:        '/synthetic/model-00001.safetensors'
		header_size: 64
		data_offset: 72
		tensors:     {
			'model.layers.0.weight': loader.TensorMeta{
				name:   'model.layers.0.weight'
				dtype:  'BF16'
				shape:  [i64(1)]
				offset: 0
				length: weight_bytes
			}
		}
	}
	return loader.ModelManifest{
		dir:         '/synthetic'
		cfg:         cfg
		shards:      [shard]
		total_bytes: weight_bytes
	}
}

fn find_arena_region(a loader.ArenaAllocator, name string) ?loader.ArenaRegion {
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

	st := loader.open_safetensors_header(valid_path) or {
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

	w_bytes := loader.read_tensor_loc_bytes(loader.TensorLoc{
		shard_idx:   0
		shard_path:  valid_path
		data_offset: st.data_offset
		meta:        w_meta
	}) or { panic('read w.weight failed: ${err}') }
	assert w_bytes == payload[0..16]

	b_bytes := loader.read_tensor_loc_bytes(loader.TensorLoc{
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
	_ = loader.open_safetensors_header(trunc_prefix) or {
		trunc_prefix_err = true
		loader.SafetensorsFile{}
	}
	assert trunc_prefix_err

	// 3. Truncated JSON header (declared length > actual bytes) must be rejected.
	trunc_json := os.join_path(tmp, 'trunc_json.safetensors')
	mut tj_data := put_u64_le(64)
	tj_data << '{"a":1}'.bytes()
	os.write_file_array(trunc_json, tj_data) or { panic(err) }
	mut trunc_json_err := false
	_ = loader.open_safetensors_header(trunc_json) or {
		trunc_json_err = true
		loader.SafetensorsFile{}
	}
	assert trunc_json_err

	// 4. Corrupt JSON header must be rejected.
	corrupt_path := os.join_path(tmp, 'corrupt.safetensors')
	write_synthetic_safetensors(corrupt_path, '{corrupt json!!!', []u8{}) or { panic(err) }
	mut corrupt_err := false
	_ = loader.open_safetensors_header(corrupt_path) or {
		corrupt_err = true
		loader.SafetensorsFile{}
	}
	assert corrupt_err

	// 5. Oversize (> 128 MiB) and zero-length headers must be rejected.
	oversize_path := os.join_path(tmp, 'oversize.safetensors')
	os.write_file_array(oversize_path, put_u64_le(u64(128 * 1024 * 1024) + 1)) or { panic(err) }
	mut oversize_err := false
	_ = loader.open_safetensors_header(oversize_path) or {
		oversize_err = true
		loader.SafetensorsFile{}
	}
	assert oversize_err

	zero_hdr_path := os.join_path(tmp, 'zero_hdr.safetensors')
	os.write_file_array(zero_hdr_path, put_u64_le(0)) or { panic(err) }
	mut zero_hdr_err := false
	_ = loader.open_safetensors_header(zero_hdr_path) or {
		zero_hdr_err = true
		loader.SafetensorsFile{}
	}
	assert zero_hdr_err

	// 6. Out-of-bounds tensor data_offsets must be rejected on read.
	oob_path := os.join_path(tmp, 'oob.safetensors')
	oob_hdr := '{"oob.weight":{"dtype":"F16","shape":[512],"data_offsets":[0,1024]},"past.weight":{"dtype":"F16","shape":[8],"data_offsets":[512,528]}}'
	write_synthetic_safetensors(oob_path, oob_hdr, []u8{len: 16}) or { panic(err) }
	oob_st := loader.open_safetensors_header(oob_path) or {
		panic('oob header parse failed: ${err}')
	}

	mut oob_err := false
	_ = loader.read_tensor_loc_bytes(loader.TensorLoc{
		shard_idx:   0
		shard_path:  oob_path
		data_offset: oob_st.data_offset
		meta:        oob_st.tensors['oob.weight'] or { panic('missing oob.weight') }
	}) or {
		oob_err = true
		[]u8{}
	}
	assert oob_err

	mut past_err := false
	_ = loader.read_tensor_loc_bytes(loader.TensorLoc{
		shard_idx:   0
		shard_path:  oob_path
		data_offset: oob_st.data_offset
		meta:        oob_st.tensors['past.weight'] or { panic('missing past.weight') }
	}) or {
		past_err = true
		[]u8{}
	}
	assert past_err
}

fn test_gpu_loader_plan_model_arenas_with_opts() {
	manifest := make_synthetic_manifest(u64(4) * 1024 * 1024 * 1024) // 4 GiB weights

	// 1. Dynamic auto-slots calculation on >= 48 GiB card when max_batch <= 6.
	plan_low_res := loader.plan_model_arenas_with_opts(manifest, 2, 4096, 16384, 96.0,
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
	plan_high_res := loader.plan_model_arenas_with_opts(manifest, 2, 4096, 16384, 96.0,
		65536, 40.0, true, true) or { panic('plan_high_res failed: ${err}') }
	assert plan_high_res.resolved_max_batch < plan_low_res.resolved_max_batch
	assert plan_high_res.cursor < plan_low_res.cursor

	// 3. Explicit total_kv_tokens overrides max_batch * max_seq KV pool sizing.
	plan_derived_kv := loader.plan_model_arenas_with_opts(manifest, 8, 4096, 4096, 96.0,
		0, 8.0, true, true) or { panic('plan_derived_kv failed: ${err}') }
	assert plan_derived_kv.resolved_max_batch == 8
	kv_derived := find_arena_region(plan_derived_kv, 'kv_pool_nvfp4') or {
		panic('missing kv_pool_nvfp4')
	}
	assert kv_derived.size == u64(8 * 4096) * 4096

	plan_explicit_kv := loader.plan_model_arenas_with_opts(manifest, 8, 4096, 4096, 96.0,
		100000, 8.0, true, true) or { panic('plan_explicit_kv failed: ${err}') }
	kv_explicit := find_arena_region(plan_explicit_kv, 'kv_pool_nvfp4') or {
		panic('missing kv_pool_nvfp4')
	}
	assert kv_explicit.size == u64(100000) * 4096

	// 4. gdn_state_f16=false doubles the SSM plane vs gdn_state_f16=true.
	plan_f32_gdn := loader.plan_model_arenas_with_opts(manifest, 8, 4096, 4096, 96.0,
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
	_ = loader.plan_model_arenas_with_opts(huge_manifest, 4, 4096, 16384, 16.0, 65536,
		2.0, true, true) or {
		oom_failed = true
		assert err.msg().contains('arena OOM')
		loader.ArenaAllocator{}
	}
	assert oom_failed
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

	// 2. Disabling SealKV increases KV pool footprint proportionally (49152 / 12480).
	no_seal_cfg := config.RuntimeConfig{
		sealkv_enabled: false
	}
	rep_no_seal := planner.compute_plan(no_seal_cfg, 96.0, 1792.0)
	ratio := rep_no_seal.kv_pool_gib / rep.kv_pool_gib
	assert math.abs(ratio - (49152.0 / 12480.0)) < 1e-6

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

	ram_gib := substrate.probe_host_ram_gib()
	assert ram_gib > 0.0

	free_gib := substrate.probe_nvme_free_gib(tmp)
	assert free_gib >= 0.0

	assert substrate.check_volume_ready(tmp)
	assert !substrate.check_volume_ready(os.join_path(tmp, 'nonexistent_vol'))

	// /proc/driver/nvidia/gpus readonly probe works cleanly with or without NVIDIA GPUs.
	if gpu := substrate.probe_gpu_readonly() {
		assert gpu.name.len > 0
		assert gpu.compute_cap.len > 0
		assert gpu.vram_gib > 0.0
		assert gpu.count >= 1
	}

	caps_no_ple := substrate.probe_host(tmp)
	assert caps_no_ple.host_ram_gib > 0.0
	assert caps_no_ple.nvme_free_gib >= 0.0
	assert caps_no_ple.gpu_name.len > 0
	assert caps_no_ple.vram_gib > 0.0
	assert caps_no_ple.gpu_count >= 1
	assert !caps_no_ple.nvme_table_ready

	ple_marker := os.join_path(tmp, 'ngram_embedding.safetensors')
	os.write_file(ple_marker, '') or { panic(err) }
	caps_with_ple := substrate.probe_host(tmp)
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
	mut shards := []loader.SafetensorsFile{}
	mut tensors := map[string]loader.TensorMeta{}
	// Model Qwen4-35B-A3B on RTX 4090 (16.36 GiB weights, 40L = 30 GDN + 10 QSA, 262,144 NVFP4 KV tokens).
	tensors['model.layers.0.weights'] = loader.TensorMeta{
		name:   'model.layers.0.weights'
		dtype:  'U16'
		offset: 0
		length: u64(16_750) * 1024 * 1024
	}
	shards << loader.SafetensorsFile{
		path:    'model-00001.safetensors'
		tensors: tensors
	}
	mut layer_types := []string{len: 40, init: 'linear_attention'}
	for i := 3; i < 40; i += 4 {
		layer_types[i] = 'full_attention'
	}
	manifest := loader.ModelManifest{
		cfg:    loader.ModelConfig{
			model_type:              'qwen4_moe'
			num_hidden_layers:       40
			hidden_size:             2048
			num_key_value_heads:     2
			head_dim:                256
			num_experts:             256
			linear_num_key_heads:    16
			linear_num_value_heads:  32
			linear_key_head_dim:     128
			linear_value_head_dim:   128
			linear_conv_kernel_dim:  4
			hc_count:                4
			hc_lowrank:              256
			layer_types:             layer_types
		}
		shards: shards
	}
	kv_bpt := u64(7168)
	card_gib := 24.0
	plan := loader.plan_model_arenas(manifest, 8, 262144, kv_bpt, card_gib, 262144, 0.0) or {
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
	assert substrate.classify_cuda_rc(0) == .healthy
	assert substrate.classify_cuda_rc(2) == .oom_transient
	assert !substrate.is_sticky_cuda_error(2)
	for rc in [700, 702, 709, 714, 715, 716, 719, 100, 999] {
		assert substrate.is_sticky_cuda_error(rc), 'expected rc=${rc} to be sticky'
		assert substrate.classify_cuda_rc(rc) == .sticky_fault
	}
	assert substrate.parse_cuda_rc_from_err('cudaMemGetInfo failed: rc=700') == 700
	assert substrate.parse_cuda_rc_from_err('cudaMalloc failed: rc=2') == 2
	assert substrate.parse_cuda_rc_from_err('CUDA ILLEGAL_ADDRESS') == 700
	assert substrate.parse_cuda_rc_from_err('ECC_UNCORRECTABLE fault') == 714
	assert substrate.parse_cuda_rc_from_err('DEVICE_LOST') == 100

	// 2. OOM (rc=2) is transient: remains HTTP 200 healthy, increments oom_count.
	mut probe := substrate.new_gpu_health_probe(5, 10, false, fault_log)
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

	mut probe_exit := substrate.new_gpu_health_probe(5, 30, true, fault_log)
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
	lines := substrate.read_fault_log(fault_log)
	assert lines.len == 2
	assert lines[0].contains('"kind":"cuda_oom"')
	assert lines[1].contains('"kind":"cuda_sticky_fault"')
	assert lines[1].contains('"cuda_rc":714')
	assert lines[1].contains('"action":"exit_if_gpu_dead"')

	// Negative control: with exit_on_dead=false, sticky fault marks unhealthy but does NOT exit.
	mut probe_noexit := substrate.new_gpu_health_probe(5, 30, false, fault_log)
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

fn test_d11_04_rotating_request_log_copytruncate_and_page_cache_drop() {
	tmp := os.join_path(os.temp_dir(), 'es_w2e_d11_04_${os.getpid()}')
	os.mkdir_all(tmp) or { panic(err) }
	defer {
		os.rmdir_all(tmp) or {}
	}

	// 1. Rotating JSONL logger with tight max_bytes (250 bytes) and max_backups=2.
	log_path := os.join_path(tmp, 'logs', 'requests.jsonl')
	mut logger := substrate.new_request_logger(log_path, 250, 2)
	assert logger.enabled()
	for i := 0; i < 6; i++ {
		logger.log_entry(substrate.RequestLogEntry{
			ts_unix_ms:        1700000000000 + i64(i)
			request_id:        'req-${i}'
			method:            'POST'
			path:              '/v1/chat/completions'
			status:            200
			prompt_tokens:     128 + i
			completion_tokens: 32
			cached_tokens:     64
			latency_ms:        12.5
			ttft_ms:           3.2
		}) or { panic('log_entry ${i} failed: ${err}') }
	}
	st := logger.stats()
	assert st.written_count == 6
	assert st.rotation_count >= 2
	assert os.is_file(log_path)
	assert os.is_file('${log_path}.1')
	assert os.is_file('${log_path}.2')
	assert !os.is_file('${log_path}.3'), 'max_backups=2 must not leave .3'

	// 2. Adversarial copytruncate test: external truncation to 0 bytes must not produce sparse holes.
	os.write_file(log_path, '') or { panic(err) }
	logger.log_entry(substrate.RequestLogEntry{
		request_id: 'after-copytruncate'
		method:     'GET'
		path:       '/health'
		status:     200
	}) or { panic('post-copytruncate write failed: ${err}') }
	after_txt := os.read_file(log_path) or { panic(err) }
	assert after_txt.contains('"request_id":"after-copytruncate"')
	assert i64(after_txt.len) == logger.stats().current_bytes

	// 3. OS page-cache drop (posix_fadvise POSIX_FADV_DONTNEED) on model shard directory.
	model_dir := os.join_path(tmp, 'synth_model')
	os.mkdir_all(model_dir) or { panic(err) }
	os.write_file_array(os.join_path(model_dir, 'model-00001.safetensors'), []u8{len: 8192, init: u8(0xab)}) or {
		panic(err)
	}
	os.write_file_array(os.join_path(model_dir, 'weights.bin'), []u8{len: 4096, init: u8(0xcd)}) or {
		panic(err)
	}
	os.write_file(os.join_path(model_dir, 'config.json'), '{}') or { panic(err) }

	rep := substrate.drop_model_dir_page_cache(model_dir)
	assert rep.files_dropped == 2
	assert rep.bytes_dropped == 8192 + 4096
	assert rep.errors == 0

	// Negative control: nonexistent file returns error.
	mut missing_err := false
	_ = substrate.drop_file_page_cache(os.join_path(model_dir, 'missing.safetensors')) or {
		missing_err = true
		i64(0)
	}
	assert missing_err
}

struct TestWhiteLabelExt {
	tag string
}

fn (e TestWhiteLabelExt) name() string {
	return e.tag
}

fn (e TestWhiteLabelExt) on_request_start(mut ctx substrate.RequestContext) bool {
	ctx.metadata['ext'] = e.tag
	if (ctx.headers['X-Block'] or { '' }) == '1' {
		ctx.reject_status = 451
		ctx.reject_reason = 'blocked by policy'
		return false
	}
	return true
}

fn (e TestWhiteLabelExt) on_request_complete(ctx substrate.RequestContext, status int, latency_ms f64) {
	_ = ctx
	_ = status
	_ = latency_ms
}

fn test_d11_05_prefill_profiles_demo_tiny_and_request_extension() {
	// 1. All 4 prefill profiles + aliases + monotonic invariants.
	mut cfg := config.RuntimeConfig{}
	config.apply_prefill_profile(mut cfg, 'low_latency') or { panic(err) }
	assert cfg.prefill_profile == 'low_latency'
	assert cfg.chunk_size == 4096 && cfg.prefill_yield_chunks == 2 && cfg.sloweave_target_itl_ms == 50

	config.apply_prefill_profile(mut cfg, 'batch') or { panic(err) }
	assert cfg.prefill_profile == 'throughput'
	assert cfg.chunk_size == 32768 && cfg.prefill_yield_chunks == 0

	config.apply_prefill_profile(mut cfg, 'eco') or { panic(err) }
	assert cfg.prefill_profile == 'eco'
	assert cfg.chunk_size == 2048 && cfg.prefill_yield_chunks == 4

	config.apply_prefill_profile(mut cfg, 'balanced') or { panic(err) }
	assert cfg.prefill_profile == 'balanced' && cfg.chunk_size == 16384

	mut bad_prof := false
	config.apply_prefill_profile(mut cfg, 'nonexistent_profile') or { bad_prof = true }
	assert bad_prof

	// 2. --demo-tiny defaults validate cleanly.
	mut tiny := config.RuntimeConfig{}
	config.apply_demo_tiny_defaults(mut tiny)
	assert tiny.demo_tiny == true
	assert tiny.served_name == 'esv-demo-tiny'
	assert tiny.max_batch_size == 2 && tiny.max_seq_len == 2048 && !tiny.warmup
	config.validate_config(tiny) or { panic('demo_tiny config must be valid: ${err}') }

	// 3. Pluggable RequestExtension white-label chain.
	mut chain := substrate.new_request_extension_chain()
	chain.register(TestWhiteLabelExt{ tag: 'acme-policy' })

	mut ok_ctx := substrate.RequestContext{
		request_id: 'r1'
		path:       '/v1/chat/completions'
		model:      'esv'
		headers:    {}
		metadata:   {}
	}
	assert chain.run_start(mut ok_ctx)
	assert ok_ctx.metadata['ext'] == 'acme-policy'
	chain.run_complete(ok_ctx, 200, 4.2)

	mut blk_ctx := substrate.RequestContext{
		request_id: 'r2'
		path:       '/v1/chat/completions'
		model:      'esv'
		headers:    {
			'X-Block': '1'
		}
		metadata:   {}
	}
	assert !chain.run_start(mut blk_ctx)
	assert blk_ctx.reject_status == 451
	assert blk_ctx.reject_reason == 'blocked by policy'
}

fn run_bash_script(args []string) (int, string) {
	bash_path := os.find_abs_path_of_executable('bash') or { '/bin/bash' }
	mut proc := os.new_process(bash_path)
	proc.set_args(args)
	proc.set_redirect_stdio()
	proc.run()
	out := proc.stdout_slurp()
	err_out := proc.stderr_slurp()
	proc.wait()
	code := proc.code
	proc.close()
	return code, out + err_out
}

fn test_d12_02_e2e_verify_self_test_and_sabotage_proofs() {
	rc, out := run_bash_script(['scripts/e2e_verify.sh', '--self-test'])
	assert rc == 0, 'e2e_verify.sh --self-test failed (rc=${rc}): ${out}'
	assert out.contains('repeat_check GREEN arm')
	assert out.contains('repeat_check RED sabotage arm')
	assert out.contains('overlap_check GREEN arm')
	assert out.contains('overlap_check RED text sabotage arm')
	assert out.contains('overlap_check RED logprob sabotage arm')

	dry_rc, dry_out := run_bash_script(['scripts/e2e_verify.sh', '--dry-run'])
	assert dry_rc == 0, 'e2e_verify.sh --dry-run failed: ${dry_out}'
	assert dry_out.contains('Gate 1:') && dry_out.contains('Gate 6:')
}

fn test_d12_03_zero_unwired_and_static_watchdogs_green() {
	rc, out := run_bash_script(['scripts/check_zero_unwired.sh'])
	assert rc == 0, 'check_zero_unwired.sh failed (rc=${rc}): ${out}'
	assert out.contains('TOTAL UNWIRED: 0')
	assert out.contains('Static/Live watchdogs (no-py/no-sleep/no-fork/ISA/gates): 0 failures')

	mk := os.read_file('Makefile') or { panic('cannot read Makefile: ${err}') }
	assert mk.contains('./scripts/check_zero_unwired.sh')
	assert mk.contains('./scripts/e2e_verify.sh --self-test')
}

fn feed_chunked(mut p cognition.StreamParser, text string, chunk_sz int) []cognition.StreamDelta {
	mut out := []cognition.StreamDelta{}
	mut i := 0
	for i < text.len {
		end := if i + chunk_sz < text.len { i + chunk_sz } else { text.len }
		out << p.feed(text[i..end])
		i = end
	}
	out << p.flush()
	return out
}

fn test_d12_04_tool_call_drift_corpus_and_vision_security_suite() {
	// 1. Real-world agent tool-call drift corpus (whole + 3-byte chunked splits).
	// Specimen 1: Standard XML tool call
	mut p1 := cognition.StreamParser{}
	d1 := feed_chunked(mut p1, '<tool_call><function=search_code><parameter=query>kv_cache</parameter><parameter=limit>10</parameter></function></tool_call>', 3)
	mut calls1 := []cognition.ParsedToolCall{}
	for d in d1 {
		if tc := d.tool_call {
			calls1 << tc
		}
	}
	assert calls1.len == 1
	assert calls1[0].name == 'search_code'
	assert (calls1[0].args['query'] or { '' }) == 'kv_cache'
	assert (calls1[0].args['limit'] or { '' }) == '10'

	// Specimen 2: <think> block followed by tool call
	mut p2 := cognition.StreamParser{}
	d2 := feed_chunked(mut p2, '<think>Need to check disk.</think><tool_call><function=df_check><parameter=path>/data</parameter></function></tool_call>', 5)
	mut saw_think := false
	mut calls2 := []cognition.ParsedToolCall{}
	for d in d2 {
		if d.reasoning.len > 0 {
			saw_think = true
		}
		if tc := d.tool_call {
			calls2 << tc
		}
	}
	assert saw_think
	assert calls2.len == 1 && calls2[0].name == 'df_check'

	// Specimen 3: Multi-tool call in a single turn
	mut p3 := cognition.StreamParser{}
	d3 := feed_chunked(mut p3, '<tool_call><function=a><parameter=x>1</parameter></function></tool_call><tool_call><function=b><parameter=y>2</parameter></function></tool_call>', 7)
	mut calls3 := []cognition.ParsedToolCall{}
	for d in d3 {
		if tc := d.tool_call {
			calls3 << tc
		}
	}
	assert calls3.len == 2 && calls3[0].name == 'a' && calls3[1].name == 'b'

	// Specimen 4: Nested JSON & schema coercion (bool, int, object, array, double-encoded)
	schema := '{"type":"object","properties":{"count":{"type":"integer"},"enabled":{"type":"boolean"},"tags":{"type":"array","items":{"type":"string"}},"opts":{"type":"object"}}}'
	norm := cognition.normalize_tool_args_json({
		'count':   '42'
		'enabled': 'true'
		'tags':    '["a","b"]'
		'opts':    '{"k":"v"}'
	}, schema)
	assert norm.contains('"count":42')
	assert norm.contains('"enabled":true')
	assert norm.contains('"tags":["a","b"]')
	assert norm.contains('"opts":{"k":"v"}')

	// Specimen 5: Streaming incremental ToolCallDelta emission
	mut p5 := cognition.new_streaming_tool_parser()
	d5 := feed_chunked(mut p5, '<tool_call><function=write_file><parameter=content>hello world</parameter></function></tool_call>', 4)
	mut saw_delta := false
	for d in d5 {
		if _ := d.tool_call_delta {
			saw_delta = true
		}
	}
	assert saw_delta

	// Specimen 6: Empty XML arguments & UTF-8 CJK/emoji arguments
	mut p6 := cognition.StreamParser{}
	d6 := feed_chunked(mut p6, '<tool_call><function=ping></function></tool_call><tool_call><function=echo><parameter=msg>日本語🚀ok</parameter></function></tool_call>', 4)
	mut calls6 := []cognition.ParsedToolCall{}
	for d in d6 {
		if tc := d.tool_call {
			calls6 << tc
		}
	}
	assert calls6.len == 2 && calls6[0].name == 'ping' && calls6[1].name == 'echo'
	assert (calls6[1].args['msg'] or { '' }).contains('日本語')

	// Specimen 7: Runaway argument repetition loop detector (positive & negative control)
	loop_str := 'repeat_segment_1234567890_'.repeat(5)
	assert cognition.detect_arg_repetition_loop(loop_str) == true
	assert cognition.detect_arg_repetition_loop('normal non-repeating tool argument payload with unique tokens 12345') == false

	// 2. Verify validate_vision.sh has all 5 D12-04 security checks and valid bash syntax.
	vis := os.read_file('scripts/bench/validate_vision.sh') or { panic(err) }
	assert vis.contains('file:///etc/passwd')
	assert vis.contains('169.254.169.254')
	assert vis.contains('#EXTM3U')
	assert vis.contains('non-user role visual attachment')
	assert vis.contains('<|esv_media_0|>')
	bn_rc, bn_out := run_bash_script(['-n', 'scripts/bench/validate_vision.sh'])
	assert bn_rc == 0, 'validate_vision.sh syntax error: ${bn_out}'
}

// ---------------------------------------------------------------------------
// Substrate UI, Monitor, and Launcher Proofs
// ---------------------------------------------------------------------------

fn test_web_ui_memory_map_monitor_and_agent_launcher() {
	// 1. Memory Map conservation invariant: non-overlapping regions summing to 1.0
	regions := substrate.compute_memory_map_layout(96000.0, 42000.0, 28000.0, 4000.0, 2000.0)
	assert regions.len == 5 // weights, kv_cache, activations, overhead, free
	mut total_w := 0.0
	mut prev_end := 0.0
	for r in regions {
		assert math.abs(r.x_norm - prev_end) < 1e-9
		assert r.width_norm > 0.0
		assert !r.overflow
		prev_end = r.x_norm + r.width_norm
		total_w += r.width_norm
	}
	assert math.abs(total_w - 1.0) < 1e-9

	// 2. Adversarial oversubscription: flags overflow=true and normalizes without exceeding 1.0
	over := substrate.compute_memory_map_layout(24000.0, 20000.0, 10000.0, 2000.0, 1000.0)
	assert over.len == 4 // no free slice
	mut over_sum := 0.0
	for r in over {
		assert r.overflow == true
		over_sum += r.width_norm
	}
	assert math.abs(over_sum - 1.0) < 1e-9
	assert substrate.compute_memory_map_layout(0.0, 100.0, 100.0, 0.0, 0.0).len == 0

	// 3. API Monitor ring buffer bounded eviction + secret header redaction (sabotage proof)
	mut ring := substrate.new_api_monitor_ring(2)
	ring.record(substrate.ApiMonitorRecord{
		request_id: 'r1'
		method:     'POST'
		path:       '/v1/chat/completions'
		status:     200
		latency_ms: 12.5
		tokens:     42
		ts_unix:    1000
		headers:    {
			'Authorization': 'Bearer super-secret-token'
			'X-Api-Key':     'sk-secret-123'
			'Content-Type':  'application/json'
		}
	})
	assert ring.records[0].headers['Authorization'] == '[REDACTED]'
	assert ring.records[0].headers['X-Api-Key'] == '[REDACTED]'
	assert ring.records[0].headers['Content-Type'] == 'application/json'
	ring.record(substrate.ApiMonitorRecord{ request_id: 'r2', method: 'GET', path: '/health', status: 200 })
	ring.record(substrate.ApiMonitorRecord{ request_id: 'r3', method: 'GET', path: '/v1/models', status: 200 })
	assert ring.records.len == 2 && ring.dropped == 1 && ring.records[0].request_id == 'r2'
	rj := ring.to_json()
	assert rj.contains('"dropped":1') && !rj.contains('super-secret-token')

	// 4. i18n fallback + Playground/Tauri manifest + Agent launcher injection sabotage guard
	assert substrate.i18n_lookup('es', 'ui.memmap') == 'Mapa de Memoria'
	assert substrate.i18n_lookup('zz', 'ui.memmap') == 'Memory Map'
	assert substrate.i18n_lookup('en', 'ui.missing_key') == 'ui.missing_key'
	cfg := substrate.UiBundleConfig{ locale: 'de', served_model: 'qwen4-35b' }
	assert substrate.render_playground_manifest(cfg).contains('"offline_katex":true')
	assert substrate.render_tauri_desktop_config(cfg).contains('Engine Synthesis Spielplatz')
	env_ok := substrate.build_agent_launch_env('claude', 'http://127.0.0.1:8888', 'qwen4-35b', 'tok123') or { panic(err) }
	assert env_ok['ANTHROPIC_BASE_URL'] == 'http://127.0.0.1:8888'
	mut rejected_inj := false
	_ = substrate.build_agent_launch_env('codex', 'http://127.0.0.1:8888\nEVIL=1', 'm', 'k') or {
		rejected_inj = true
		map[string]string{}
	}
	assert rejected_inj
	mut rejected_scheme := false
	_ = substrate.build_agent_launch_env('codex', 'file:///etc/passwd', 'm', 'k') or {
		rejected_scheme = true
		map[string]string{}
	}
	assert rejected_scheme
}

fn test_d10_04_tui_sparkline_sixel_dashboard_and_keys() {
	// 1. ANSI sparkline monotonic invariant & NaN/Inf resilience
	sp := substrate.render_ansi_sparkline([10.0, 20.0, 30.0, 40.0, 50.0], 5)
	assert sp == '▁▃▅▆█'
	assert substrate.render_ansi_sparkline([], 8) == ''
	sp_nan := substrate.render_ansi_sparkline([math.nan(), 5.0, 5.0], 3)
	assert sp_nan.len > 0

	// 2. 24-bit DEC Sixel DCS bar framing & clamping invariant
	sx := substrate.render_sixel_bar(50.0, 100, 12)
	assert sx.starts_with('\x1bPq#0;2;') && sx.ends_with('\x1b\\')
	assert sx.contains('#1!50~#0!50~')
	sx_clamp := substrate.render_sixel_bar(250.0, 40, 6)
	assert sx_clamp.contains('#1!40~') && !sx_clamp.contains('#0!0~')

	// 3. Full dashboard render respects row limit & sixel toggle
	snap := substrate.TuiMetricsSnapshot{
		model_name:     'qwen4-35b'
		tps:            112.4
		ttft_ms:        45.2
		itl_ms:         8.9
		vram_used_gib:  48.0
		vram_total_gib: 96.0
		gpu_temp_c:     64
		gpu_power_w:    285.0
		active_reqs:    3
		kv_util_pct:    42.0
		history_tps:    [90.0, 100.0, 112.4]
	}
	dash_ascii := substrate.render_tui_dashboard(snap, 80, 10, false)
	assert dash_ascii.contains('112.4 tok/s') && dash_ascii.contains('KV-Gauge: [')
	dash_sixel := substrate.render_tui_dashboard(snap, 80, 10, true)
	assert dash_sixel.contains('\x1bPq')
	dash_short := substrate.render_tui_dashboard(snap, 80, 2, false)
	assert dash_short.split_into_lines().len == 2

	// 4. Key decoder covering Ctrl+C, q, CSI arrows, Shift+Tab
	assert substrate.decode_tui_key([u8(3)]) == .quit
	assert substrate.decode_tui_key([u8(`q`)]) == .quit
	assert substrate.decode_tui_key([u8(0x1b), u8(`[`), u8(`A`)]) == .scroll_up
	assert substrate.decode_tui_key([u8(0x1b), u8(`[`), u8(`Z`)]) == .prev_tab
	assert substrate.decode_tui_key([]) == .none_action
}

fn test_d10_05_telemetry_hub_otlp_power_experts_stacks_and_usage() {
	// 1. Multi-node hub ingest, replay & alert cooldown deduplication
	rules := [
		substrate.AlertRule{ name: 'hot_gpu', metric: 'gpu_temp_c', threshold: 80.0, cooldown_s: 60, severity: 'critical' },
	]
	mut hub := substrate.new_telemetry_hub(16, rules)
	ev1 := hub.ingest(substrate.NodeTelemetrySample{ node_id: 'n1', ts_unix: 1000, tps: 90.0, gpu_temp_c: 85 })
	assert ev1.len == 1 && ev1[0].rule_name == 'hot_gpu'
	// Within cooldown (1030 - 1000 < 60): must NOT re-fire
	ev2 := hub.ingest(substrate.NodeTelemetrySample{ node_id: 'n1', ts_unix: 1030, tps: 88.0, gpu_temp_c: 86 })
	assert ev2.len == 0
	// After cooldown (1065 - 1000 >= 60): fires again
	ev3 := hub.ingest(substrate.NodeTelemetrySample{ node_id: 'n1', ts_unix: 1065, tps: 85.0, gpu_temp_c: 87 })
	assert ev3.len == 1
	assert hub.replay_node('n1', 1020).len == 2

	// 2. OTLP JSON validation (GREEN + sabotaged all-zero trace_id RED)
	otlp_ok := substrate.format_otlp_json_batch([
		substrate.OtlpSpan{
			trace_id:      '4bf92f3577b34da6a3ce929d0e0e4736'
			span_id:       '00f067aa0ba902b7'
			name:          'decode_step'
			start_unix_ns: 1000
			end_unix_ns:   2500
		},
	], 'engine-synthesis') or { panic(err) }
	assert otlp_ok.contains('"resourceSpans"') && otlp_ok.contains('decode_step')
	mut bad_otlp := false
	_ = substrate.format_otlp_json_batch([
		substrate.OtlpSpan{
			trace_id:      '00000000000000000000000000000000'
			span_id:       '00f067aa0ba902b7'
			name:          'bad'
			start_unix_ns: 1000
			end_unix_ns:   2000
		},
	], 'svc') or {
		bad_otlp = true
		''
	}
	assert bad_otlp

	// 3. Power efficiency (RAPL + NVML) mathematical identity: joules_per_tok * tok_per_watt == 1.0
	pwr := substrate.compute_power_efficiency(substrate.PowerSample{
		nvml_gpu_watts:  300.0
		rapl_pkg_watts:  80.0
		rapl_dram_watts: 20.0
	}, 100.0)
	assert math.abs(pwr.total_watts - 400.0) < 1e-9
	assert math.abs(pwr.joules_per_tok - 4.0) < 1e-9
	assert math.abs(pwr.joules_per_tok * pwr.tok_per_watt - 1.0) < 1e-9

	// 4. Expert heatmap entropy & imbalance mathematical bounds
	mut hm := substrate.new_expert_heatmap(2, 4)
	// Uniform layer 0: imbalance == 1.0, normalized entropy == 1.0
	for e := 0; e < 4; e++ {
		assert hm.record_route(0, e, 25)
	}
	assert math.abs(hm.layer_imbalance_ratio(0) - 1.0) < 1e-9
	assert math.abs(hm.layer_entropy_norm(0) - 1.0) < 1e-9
	// Collapsed layer 1 (all hits on expert 0): imbalance == 4.0, entropy == 0.0
	assert hm.record_route(1, 0, 100)
	assert math.abs(hm.layer_imbalance_ratio(1) - 4.0) < 1e-9
	assert math.abs(hm.layer_entropy_norm(1) - 0.0) < 1e-9
	assert !hm.record_route(99, 0, 1)

	// 5. Stack sampler folding + atomic usage.json roundtrip + Grafana JSON
	folded := substrate.fold_stack_samples([
		substrate.StackFrameSample{ frames: ['main', 'step_batch', 'moe_gemm'], weight: 3 },
		substrate.StackFrameSample{ frames: ['main', 'step_batch', 'moe_gemm'], weight: 2 },
	])
	assert folded['main;step_batch;moe_gemm'] == 5
	upath := '/tmp/esv_test_usage_${os.getpid()}.json'
	defer { os.rm(upath) or {} }
	substrate.persist_usage_json(upath, substrate.UsageLedger{
		prompt_tokens:     1234
		completion_tokens: 567
		cached_tokens:     890
		requests:          12
		uptime_s:          3600
	}) or { panic(err) }
	loaded := substrate.load_usage_json(upath) or { panic(err) }
	assert loaded.prompt_tokens == 1234 && loaded.completion_tokens == 567 && loaded.requests == 12
	assert substrate.generate_grafana_dashboard_json('esv').contains('es_decode_tps')
}

fn test_d10_06_hardware_fit_autotune_and_operator_doctor() {
	spec := substrate.ModelFitSpec{
		name:            'qwen4-35b-a3b'
		params_b:        35.0
		active_params_b: 3.0
		quant_bits:      4.25
		num_layers:      40
		kv_heads:        4
		head_dim:        256
		context_len:     32768
		batch_size:      2
	}
	// 1. 96 GiB Blackwell fits comfortably with high estimated TPS
	fit96 := substrate.predict_hardware_fit(spec, 95.6, 1792.0, 2.0)
	assert fit96.fits && fit96.verdict == 'FIT_OK'
	assert fit96.headroom_gib > 50.0
	assert fit96.est_decode_tps > 500.0

	// 2. Sabotage/adversarial: 16 GiB GPU cannot fit 35B Q4 weights -> OOM_RISK
	fit16 := substrate.predict_hardware_fit(spec, 16.0, 716.0, 1.0)
	assert !fit16.fits && fit16.verdict == 'OOM_RISK'
	assert fit16.max_safe_context == 0

	// 3. Monotonicity invariant: increasing batch_size strictly reduces headroom
	spec_b4 := substrate.ModelFitSpec{
		...spec
		batch_size: 4
	}
	fit96_b4 := substrate.predict_hardware_fit(spec_b4, 95.6, 1792.0, 2.0)
	assert fit96_b4.kv_cache_gib > fit96.kv_cache_gib
	assert fit96_b4.headroom_gib < fit96.headroom_gib

	// 4. Autotune adapts profile & batch to hardware
	caps_big := substrate.HostCapabilities{ gpu_name: 'RTX PRO 6000', compute_cap: '12.0', vram_gib: 95.6, host_ram_gib: 128.0 }
	rec := substrate.autotune_runtime_knobs(spec, caps_big, 1792.0)
	assert rec.kv_codec == 'nvfp4' && rec.profile == 'throughput' && rec.max_batch_size == 8

	// 5. Operator doctor GREEN vs RED sabotage (invalid port + missing model_dir)
	doc_ok := substrate.run_operator_doctor(caps_big, '', 8888)
	assert doc_ok.overall_ok
	assert substrate.format_doctor_report(doc_ok).contains('verdict=GREEN')
	doc_bad := substrate.run_operator_doctor(substrate.HostCapabilities{ vram_gib: 4.0 }, '/nonexistent/esv/dir', 99999)
	assert !doc_bad.overall_ok
	assert substrate.format_doctor_report(doc_bad).contains('verdict=RED')
}

fn test_d11_06_enterprise_auth_cidr_hmac_ratelimit_tls_spake2_ssh() {
	// 1. Hot-reloaded SHA-256 http-token + separate METRICS_TOKEN
	mut store := substrate.new_hot_token_store('initial-http-tok', 'separate-metrics-tok')
	assert store.verify_http_token('initial-http-tok')
	assert !store.verify_http_token('separate-metrics-tok')
	assert store.verify_metrics_token('separate-metrics-tok')
	assert !store.verify_metrics_token('initial-http-tok')
	tok_file := '/tmp/esv_hot_tok_${os.getpid()}.txt'
	defer { os.rm(tok_file) or {} }
	os.write_file(tok_file, 'rotated-http-tok\n') or { panic(err) }
	store.reload_http_token_from_file(tok_file) or { panic(err) }
	assert store.reload_count == 1
	assert !store.verify_http_token('initial-http-tok')
	assert store.verify_http_token('rotated-http-tok')

	// 2. IPv4 CIDR allowlist (RFC 5737 TEST-NET + RFC 1918 10/8) + malformed IP rejection
	rules := substrate.parse_cidr_list('10.0.0.0/8, 203.0.113.0/24') or { panic(err) }
	assert substrate.cidr_allows_ip(rules, '10.42.1.7')
	assert substrate.cidr_allows_ip(rules, '203.0.113.55')
	assert !substrate.cidr_allows_ip(rules, '198.51.100.1')
	assert !substrate.cidr_allows_ip(rules, '999.0.0.1')
	mut bad_cidr := false
	_ = substrate.parse_cidr('10.0.0.0/33') or {
		bad_cidr = true
		substrate.CidrRule{}
	}
	assert bad_cidr

	// 3. HMAC dashboard cookie: valid, tampered (sabotage), and expired
	signer := substrate.HmacCookieSigner{ secret: '0123456789abcdef-hmac-key' }
	cookie := signer.sign_session('admin', 2000) or { panic(err) }
	assert signer.verify_session(cookie, 1500)
	assert !signer.verify_session(cookie, 2500) // expired
	tampered := 'root' + cookie[5..]
	assert !signer.verify_session(tampered, 1500)

	// 4. Sliding-window 5/min login rate limiter
	mut rl := substrate.new_login_rate_limiter(5, 60)
	for i := 0; i < 5; i++ {
		assert rl.allow_attempt('203.0.113.9', 1000 + i)
	}
	assert !rl.allow_attempt('203.0.113.9', 1010) // 6th attempt within 60s blocked
	assert rl.allow_attempt('203.0.113.9', 1061)  // after window slides, allowed

	// 5. TLS validator: half-configured cert/key rejected
	substrate.validate_tls_config(substrate.TlsConfig{ cert_path: '/etc/esv/cert.pem', key_path: '/etc/esv/key.pem', min_version: '1.3' }) or { panic(err) }
	mut bad_tls := false
	substrate.validate_tls_config(substrate.TlsConfig{ cert_path: '/etc/esv/cert.pem', key_path: '' }) or { bad_tls = true }
	assert bad_tls

	// 6. SPAKE2 LAN pairing + mDNS + SSH remote control plane injection guard
	pair := substrate.Spake2PairingSession{
		pin_code:     '482913'
		client_nonce: 'client-nonce-001'
		server_nonce: 'server-nonce-002'
		service_name: 'esv-node-a'
		port:         8888
	}
	commit := pair.transcript_commitment() or { panic(err) }
	assert pair.verify_peer_commitment(commit)
	assert !pair.verify_peer_commitment('0'.repeat(64))
	assert pair.mdns_service_record().contains('._esv._tcp.local.')

	ssh_args := substrate.build_engine_ctl_ssh_args('node-a.example.org', 'esvops', 2222, .drain) or { panic(err) }
	assert ssh_args.contains('BatchMode=yes') && ssh_args.last() == 'drain'
	mut bad_ssh := false
	_ = substrate.build_engine_ctl_ssh_args('node-a;rm -rf /', 'esvops', 22, .status) or {
		bad_ssh = true
		[]string{}
	}
	assert bad_ssh
}

fn test_d11_07_packaging_lifeline_signed_update_and_build_gates() {
	// 1. Hardened systemd, Dockerfile, Nix Flake, AppArmor generators
	unit := substrate.render_systemd_unit(substrate.SystemdUnitConfig{})
	assert unit.contains('NoNewPrivileges=yes') && unit.contains('ProtectSystem=strict')
	df := substrate.render_dockerfile('', 'sm_120')
	assert df.contains('ENTRYPOINT ["/usr/local/bin/engine-synthesis"]')
	flake := substrate.render_nix_flake('2.1.0')
	assert flake.contains('version = "2.1.0"')
	aa := substrate.render_apparmor_profile('/usr/local/bin/engine-synthesis', '/var/lib/engine-synthesis')
	assert aa.contains('deny /etc/shadow r,')

	// 2. Parent-loss lifeline watchdog + keep-awake guard
	mut life := substrate.new_lifeline_watchdog(4242)
	assert life.check_parent_alive(4242) && !life.tripped
	assert !life.check_parent_alive(1) && life.tripped
	mut ka := substrate.KeepAwakeGuard{}
	ka.acquire('serving')
	assert ka.active && ka.acquire_cnt == 1
	ka.release()
	assert !ka.active

	// 3. Signed self-updater: valid upgrade PASSES, downgrade & tampered payload FAIL (sabotage)
	secret := 'release-signing-secret-0123456789'
	payload := 'engine-synthesis-v2.2.0-binary'.bytes()
	digest := sha256.sum(payload).hex()
	sig := hmac.new(secret.bytes(), '2.2.0|${digest}'.bytes(), sha256.sum, sha256.block_size).hex()
	ok := substrate.verify_signed_update(substrate.UpdateManifest{
		version:         '2.2.0'
		current_version: '2.1.0'
		sha256_hex:      digest
		signature_hex:   sig
	}, payload, secret) or { panic(err) }
	assert ok

	// Anti-downgrade sabotage
	mut downgrade_blocked := false
	_ = substrate.verify_signed_update(substrate.UpdateManifest{
		version:         '2.0.9'
		current_version: '2.1.0'
		sha256_hex:      digest
		signature_hex:   sig
	}, payload, secret) or {
		downgrade_blocked = true
		false
	}
	assert downgrade_blocked

	// Tampered payload sabotage
	mut tamper_blocked := false
	_ = substrate.verify_signed_update(substrate.UpdateManifest{
		version:         '2.2.0'
		current_version: '2.1.0'
		sha256_hex:      digest
		signature_hex:   sig
	}, 'tampered-binary'.bytes(), secret) or {
		tamper_blocked = true
		false
	}
	assert tamper_blocked

	// 4. Build/portability gates: GREEN vs 4 RED violations
	g_ok := substrate.evaluate_build_gates(0, 0, 34, 16384)
	assert g_ok.passed && g_ok.violations.len == 0
	g_bad := substrate.evaluate_build_gates(2, 5, 38, 131072)
	assert !g_bad.passed && g_bad.violations.len == 4
}
