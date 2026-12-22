// GPU tests for NemoChonk prefix caching: GDP milestone D2H/H2D round-trip,
// chunked DSA KV page export/import (FP8 & FP16), fail-closed bounds checks,
// and capture/restore of multi-page prefixes with slot lens/MTP resets.
// All tests require a real CUDA GPU and verify exact D2H readback parity.
module model

import config
import cuda
import loader

fn test_nemochonk_gdp_milestone_roundtrip_and_guards_gpu() {
	assert cuda.is_cuda_enabled() && cuda.device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	gdp_hv := 2
	gdp_dk := 8
	gdp_dv := 4
	n_hh := 2
	gdp_k := 4
	conv_s := nc_gdp_state_conv_s(gdp_k)
	cq_n := gdp_hv * gdp_dk * conv_s
	ck_n := gdp_hv * n_hh * gdp_dk * conv_s
	cv_n := gdp_hv * n_hh * gdp_dv * conv_s
	ssm_n := gdp_hv * gdp_dk * gdp_dv
	cq_b := u64(cq_n * 2)
	ck_b := u64(ck_n * 2)
	cv_b := u64(cv_n * 2)
	ssm_b := u64(ssm_n * 4)
	alloc_q_b := u64(gdp_hv * gdp_dk * gdp_k * 2)
	alloc_k_b := u64(gdp_hv * n_hh * gdp_dk * gdp_k * 2)
	alloc_v_b := u64(gdp_hv * n_hh * gdp_dv * gdp_k * 2)

	mut mdl := Qwen4ExpModel{
		manifest:    loader.ModelManifest{
			cfg: loader.ModelConfig{
				arch:                 'mistral5'
				model_type:           'nemochonk'
				gdp_n_v_heads:        gdp_hv
				gdp_qk_head_dim:      gdp_dk
				gdp_v_head_dim:       gdp_dv
				gdp_num_householder:  n_hh
				gdp_conv_kernel_size: gdp_k
			}
		}
		cfg:         config.RuntimeConfig{
			max_batch_size: 1
			max_seq_len:    512
		}
		active_arch: ArchFamilyDescriptor{
			family: .nemochonk
		}
		streams:     cuda.new_stream_pair()
	}
	mdl.nc.loaded = true
	mdl.nc.max_slots = 1
	mdl.nc.dsa_kv_lens = [32]
	mdl.nc.mtp_dsa_kv_lens = [31]
	mdl.nc.pending_mtp_valid = [true]
	mdl.nc.pending_mtp_pos = [31]
	mdl.nc.stage_slot_valid = [true]

	cq_dev := cuda.malloc_device(alloc_q_b) or { panic(err) }
	ck_dev := cuda.malloc_device(alloc_k_b) or { panic(err) }
	cv_dev := cuda.malloc_device(alloc_v_b) or { panic(err) }
	ssm_dev := unsafe { &f32(cuda.malloc_device(ssm_b) or { panic(err) }) }
	defer {
		cuda.free_device(cq_dev)
		cuda.free_device(ck_dev)
		cuda.free_device(cv_dev)
		cuda.free_device(voidptr(ssm_dev))
	}
	mdl.nc.gdp_conv_q = [[cq_dev]]
	mdl.nc.gdp_conv_k = [[ck_dev]]
	mdl.nc.gdp_conv_v = [[cv_dev]]
	mdl.nc.gdp_ssm_state = [[ssm_dev]]

	// Verify exact byte sizing matches nc_gdp_copy_slot conv_s layout
	gdn_b, ple_b := mdl.gdn_milestone_bytes()
	want_b := cq_b + ck_b + cv_b + ssm_b
	assert gdn_b == want_b, 'gdn_milestone_bytes got=${gdn_b} want=${want_b}'
	assert ple_b == 0

	// Fail-closed nil host slab guards
	mut nil_snap := false
	mdl.snapshot_slot_milestone(0, unsafe { nil }, unsafe { nil }) or { nil_snap = true }
	assert nil_snap, 'snapshot_slot_milestone must reject nil gdn_dst'
	mut nil_rest := false
	mdl.restore_slot_milestone(0, unsafe { nil }, unsafe { nil }, []i64{}, 0) or { nil_rest = true }
	assert nil_rest, 'restore_slot_milestone must reject nil gdn_src'

	mut orig_q := []u16{len: cq_n, init: u16(0x3c00 + index)}
	mut orig_k := []u16{len: ck_n, init: u16(0x4000 + index)}
	mut orig_v := []u16{len: cv_n, init: u16(0x4200 + index)}
	mut orig_ssm := []f32{len: ssm_n, init: f32(index) * 0.125 + 1.25}
	assert cuda.memcpy_sync(cq_dev, voidptr(orig_q.data), cq_b, cuda.cuda_memcpy_host_to_device) == 0
	assert cuda.memcpy_sync(ck_dev, voidptr(orig_k.data), ck_b, cuda.cuda_memcpy_host_to_device) == 0
	assert cuda.memcpy_sync(cv_dev, voidptr(orig_v.data), cv_b, cuda.cuda_memcpy_host_to_device) == 0
	assert cuda.memcpy_sync(voidptr(ssm_dev), voidptr(orig_ssm.data), ssm_b,
		cuda.cuda_memcpy_host_to_device) == 0

	// D2H snapshot into host slab
	mut host_slab := []u8{len: int(gdn_b)}
	hist, dsa_len := mdl.snapshot_slot_milestone(0, voidptr(host_slab.data), unsafe { nil }) or {
		panic(err)
	}
	assert hist.len == 0
	assert dsa_len == 32

	// Poison live GPU slot state
	mut poison_q := []u16{len: cq_n, init: u16(0x7e00)}
	mut poison_k := []u16{len: ck_n, init: u16(0x7e00)}
	mut poison_v := []u16{len: cv_n, init: u16(0x7e00)}
	mut poison_ssm := []f32{len: ssm_n, init: f32(-1234.5)}
	assert cuda.memcpy_sync(cq_dev, voidptr(poison_q.data), cq_b, cuda.cuda_memcpy_host_to_device) == 0
	assert cuda.memcpy_sync(ck_dev, voidptr(poison_k.data), ck_b, cuda.cuda_memcpy_host_to_device) == 0
	assert cuda.memcpy_sync(cv_dev, voidptr(poison_v.data), cv_b, cuda.cuda_memcpy_host_to_device) == 0
	assert cuda.memcpy_sync(voidptr(ssm_dev), voidptr(poison_ssm.data), ssm_b,
		cuda.cuda_memcpy_host_to_device) == 0

	// H2D restore from host slab
	mdl.restore_slot_milestone(0, voidptr(host_slab.data), unsafe { nil }, hist, dsa_len) or {
		panic(err)
	}
	assert !mdl.nc.stage_slot_valid[0]
	assert mdl.nc.mtp_dsa_kv_lens[0] == 0
	assert !mdl.nc.pending_mtp_valid[0]
	assert mdl.nc.pending_mtp_pos[0] == 0

	mut got_q := []u16{len: cq_n}
	mut got_k := []u16{len: ck_n}
	mut got_v := []u16{len: cv_n}
	mut got_ssm := []f32{len: ssm_n}
	assert cuda.memcpy_sync(voidptr(got_q.data), cq_dev, cq_b, cuda.cuda_memcpy_device_to_host) == 0
	assert cuda.memcpy_sync(voidptr(got_k.data), ck_dev, ck_b, cuda.cuda_memcpy_device_to_host) == 0
	assert cuda.memcpy_sync(voidptr(got_v.data), cv_dev, cv_b, cuda.cuda_memcpy_device_to_host) == 0
	assert cuda.memcpy_sync(voidptr(got_ssm.data), voidptr(ssm_dev), ssm_b,
		cuda.cuda_memcpy_device_to_host) == 0
	assert got_q == orig_q
	assert got_k == orig_k
	assert got_v == orig_v
	assert got_ssm == orig_ssm
}

fn run_nc_dsa_page_roundtrip_case(use_fp8 bool) {
	ps := 4
	n_pages := 2
	total_toks := ps * n_pages
	kv_heads := 2
	hd := 8
	dsa_hd := 4
	mut mdl := Qwen4ExpModel{
		manifest:    loader.ModelManifest{
			cfg: loader.ModelConfig{
				arch:                'mistral5'
				model_type:          'nemochonk'
				num_key_value_heads: kv_heads
				head_dim:            hd
				dsa_head_dim:        dsa_hd
				layer_specs:         [
					loader.LayerSpec{
						has_dsa: true
					},
				]
			}
		}
		cfg:         config.RuntimeConfig{
			max_batch_size: 1
			max_seq_len:    64
			kv_codec:       if use_fp8 { 'fp8' } else { 'fp16' }
		}
		active_arch: ArchFamilyDescriptor{
			family: .nemochonk
		}
		streams:     cuda.new_stream_pair()
	}
	mdl.nc.loaded = true
	mdl.nc.max_slots = 1
	mdl.nc.dsa_kv_cap = 32
	mdl.nc.dsa_use_fp8 = use_fp8
	mdl.nc.dsa_kv_lens = [total_toks]
	mdl.nc.mtp_dsa_kv_lens = [total_toks - 1]
	mdl.nc.pending_mtp_valid = [true]
	mdl.nc.pending_mtp_pos = [total_toks - 1]
	mdl.ensure_nemochonk_dsa_slot_cap(0, total_toks - 1) or { panic(err) }

	kv_rb, ik_rb, kvs_rb, iks_rb := nc_dsa_row_bytes(mdl.manifest.cfg, use_fp8)
	kv_bytes := total_toks * int(kv_rb)
	ik_bytes := total_toks * int(ik_rb)
	mut orig_k := []u8{len: kv_bytes, init: u8((index * 7 + 11) & 0xFF)}
	mut orig_v := []u8{len: kv_bytes, init: u8((index * 13 + 29) & 0xFF)}
	mut orig_ik := []u8{len: ik_bytes, init: u8((index * 5 + 3) & 0xFF)}
	assert cuda.memcpy_sync(mdl.nc.dsa_k_cache[0][0], voidptr(orig_k.data), u64(kv_bytes),
		cuda.cuda_memcpy_host_to_device) == 0
	assert cuda.memcpy_sync(mdl.nc.dsa_v_cache[0][0], voidptr(orig_v.data), u64(kv_bytes),
		cuda.cuda_memcpy_host_to_device) == 0
	assert cuda.memcpy_sync(mdl.nc.dsa_idx_k_cache[0][0], voidptr(orig_ik.data), u64(ik_bytes),
		cuda.cuda_memcpy_host_to_device) == 0

	mut orig_ks := []u8{}
	mut orig_vs := []u8{}
	mut orig_iks := []u8{}
	if use_fp8 {
		kvs_bytes := total_toks * int(kvs_rb)
		iks_bytes := total_toks * int(iks_rb)
		orig_ks = []u8{len: kvs_bytes, init: u8((index * 17 + 1) & 0xFF)}
		orig_vs = []u8{len: kvs_bytes, init: u8((index * 19 + 2) & 0xFF)}
		orig_iks = []u8{len: iks_bytes, init: u8((index * 23 + 3) & 0xFF)}
		assert cuda.memcpy_sync(mdl.nc.dsa_k_scale[0][0], voidptr(orig_ks.data), u64(kvs_bytes),
			cuda.cuda_memcpy_host_to_device) == 0
		assert cuda.memcpy_sync(mdl.nc.dsa_v_scale[0][0], voidptr(orig_vs.data), u64(kvs_bytes),
			cuda.cuda_memcpy_host_to_device) == 0
		assert cuda.memcpy_sync(mdl.nc.dsa_idx_k_scale[0][0], voidptr(orig_iks.data),
			u64(iks_bytes), cuda.cuda_memcpy_host_to_device) == 0
	}

	// Capture two pages via host-RAM page store and verify export/import delegation
	pids := [10, 11]
	mdl.capture_nc_prefix_pages(0, pids, ps) or { panic(err) }
	raw10 := mdl.export_kv_page_bytes(10) or { panic(err) }
	assert raw10.len > nc_dsa_page_hdr_bytes
	// Reject truncated/corrupt payloads fail-closed
	mut bad_rejected := false
	mdl.import_kv_page_bytes(12, raw10[..raw10.len - 1]) or { bad_rejected = true }
	assert bad_rejected, 'import_kv_page_bytes must reject truncated payload'
	mdl.import_kv_page_bytes(12, raw10) or { panic(err) }

	// Poison live GPU DSA buffers and clear dsa_kv_lens
	zero_kv := []u8{len: kv_bytes, init: u8(0xAA)}
	zero_ik := []u8{len: ik_bytes, init: u8(0x55)}
	assert cuda.memcpy_sync(mdl.nc.dsa_k_cache[0][0], voidptr(zero_kv.data), u64(kv_bytes),
		cuda.cuda_memcpy_host_to_device) == 0
	assert cuda.memcpy_sync(mdl.nc.dsa_v_cache[0][0], voidptr(zero_kv.data), u64(kv_bytes),
		cuda.cuda_memcpy_host_to_device) == 0
	assert cuda.memcpy_sync(mdl.nc.dsa_idx_k_cache[0][0], voidptr(zero_ik.data), u64(ik_bytes),
		cuda.cuda_memcpy_host_to_device) == 0
	mdl.nc.dsa_kv_lens[0] = 0

	// Fail closed if any page is missing
	mut miss_failed := false
	mdl.restore_nc_prefix_pages(0, [10, 999], ps) or { miss_failed = true }
	assert miss_failed, 'restore_nc_prefix_pages must fail on missing page id'

	// Restore both pages and verify exact parity + dsa_kv_lens + MTP resets
	mdl.restore_nc_prefix_pages(0, pids, ps) or { panic(err) }
	assert mdl.nc.dsa_kv_lens[0] == total_toks
	assert mdl.nc.mtp_dsa_kv_lens[0] == 0
	assert !mdl.nc.pending_mtp_valid[0]
	assert mdl.nc.pending_mtp_pos[0] == 0

	mut got_k := []u8{len: kv_bytes}
	mut got_v := []u8{len: kv_bytes}
	mut got_ik := []u8{len: ik_bytes}
	assert cuda.memcpy_sync(voidptr(got_k.data), mdl.nc.dsa_k_cache[0][0], u64(kv_bytes),
		cuda.cuda_memcpy_device_to_host) == 0
	assert cuda.memcpy_sync(voidptr(got_v.data), mdl.nc.dsa_v_cache[0][0], u64(kv_bytes),
		cuda.cuda_memcpy_device_to_host) == 0
	assert cuda.memcpy_sync(voidptr(got_ik.data), mdl.nc.dsa_idx_k_cache[0][0], u64(ik_bytes),
		cuda.cuda_memcpy_device_to_host) == 0
	assert got_k == orig_k
	assert got_v == orig_v
	assert got_ik == orig_ik
	if use_fp8 {
		mut got_ks := []u8{len: orig_ks.len}
		mut got_vs := []u8{len: orig_vs.len}
		mut got_iks := []u8{len: orig_iks.len}
		assert cuda.memcpy_sync(voidptr(got_ks.data), mdl.nc.dsa_k_scale[0][0], u64(orig_ks.len),
			cuda.cuda_memcpy_device_to_host) == 0
		assert cuda.memcpy_sync(voidptr(got_vs.data), mdl.nc.dsa_v_scale[0][0], u64(orig_vs.len),
			cuda.cuda_memcpy_device_to_host) == 0
		assert cuda.memcpy_sync(voidptr(got_iks.data), mdl.nc.dsa_idx_k_scale[0][0],
			u64(orig_iks.len), cuda.cuda_memcpy_device_to_host) == 0
		assert got_ks == orig_ks
		assert got_vs == orig_vs
		assert got_iks == orig_iks
	}

	// Evict + recycle pid=10 regression: stale bytes must never survive eviction or overwrite.
	mdl.evict_nc_kv_page(10)
	mut evicted_miss := false
	_ = mdl.export_kv_page_bytes(10) or {
		evicted_miss = true
		[]u8{}
	}
	assert evicted_miss, 'evict_nc_kv_page must remove pid from dsa_page_cache'

	// Write distinct pattern B into GPU slot, re-capture pid=10, then overwrite directly with pattern C.
	mut pat_b := []u8{len: kv_bytes, init: u8((index * 3 + 77) & 0xFF)}
	mut pat_c := []u8{len: kv_bytes, init: u8((index * 11 + 193) & 0xFF)}
	assert cuda.memcpy_sync(mdl.nc.dsa_k_cache[0][0], voidptr(pat_b.data), u64(kv_bytes),
		cuda.cuda_memcpy_host_to_device) == 0
	mdl.capture_nc_prefix_pages(0, [10], ps) or { panic(err) }
	assert cuda.memcpy_sync(mdl.nc.dsa_k_cache[0][0], voidptr(pat_c.data), u64(kv_bytes),
		cuda.cuda_memcpy_host_to_device) == 0
	mdl.capture_nc_prefix_pages(0, [10], ps) or { panic(err) }
	assert cuda.memcpy_sync(mdl.nc.dsa_k_cache[0][0], voidptr(zero_kv.data), u64(kv_bytes),
		cuda.cuda_memcpy_host_to_device) == 0
	mdl.restore_nc_prefix_pages(0, [10], ps) or { panic(err) }
	mut got_recycled_k := []u8{len: ps * int(kv_rb)}
	assert cuda.memcpy_sync(voidptr(got_recycled_k.data), mdl.nc.dsa_k_cache[0][0],
		u64(got_recycled_k.len), cuda.cuda_memcpy_device_to_host) == 0
	assert got_recycled_k == pat_c[..ps * int(kv_rb)], 'recycled pid returned stale bytes instead of latest capture'
}

fn test_nemochonk_dsa_prefix_pages_fp8_and_fp16_gpu() {
	assert cuda.is_cuda_enabled() && cuda.device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	run_nc_dsa_page_roundtrip_case(true)
	run_nc_dsa_page_roundtrip_case(false)
}
