// GPU tests for NemoChonk prefix caching: GDP milestone D2H/H2D round-trip,
// chunked DSA KV page export/import (FP8 & FP16), fail-closed bounds checks,
// and capture/restore of multi-page prefixes with slot lens/MTP resets.
// All tests require a real CUDA GPU and verify exact D2H readback parity.
module nemochonk

import config
import cuda
import loader.manifest
import model.qwen4.infra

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

	mut mdl := NemoChonkEngine{
		manifest:    manifest.ModelManifest{
			cfg: manifest.ModelConfig{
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
		active_arch: infra.ArchFamilyDescriptor{
			family: .nemochonk
		}
		streams:     cuda.new_stream_pair()
	}
	mdl.nc.weights.loaded = true
	mdl.nc.gdp.max_slots = 1
	mdl.nc.dsa.dsa_kv_lens = [32]
	mdl.nc.dsa.mtp_dsa_kv_lens = [31]
	mdl.nc.slots.pending_mtp_valid = [true]
	mdl.nc.slots.pending_mtp_pos = [31]
	mdl.nc.slots.stage_slot_valid = [true]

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
	mdl.nc.gdp.gdp_conv_q = [[cq_dev]]
	mdl.nc.gdp.gdp_conv_k = [[ck_dev]]
	mdl.nc.gdp.gdp_conv_v = [[cv_dev]]
	mdl.nc.gdp.gdp_ssm_state = [[ssm_dev]]

	// Verify exact byte sizing matches nc_gdp_copy_slot conv_s layout
	gdn_b := mdl.nc_gdp_milestone_bytes()
	want_b := cq_b + ck_b + cv_b + ssm_b
	assert gdn_b == want_b, 'nc_gdp_milestone_bytes got=${gdn_b} want=${want_b}'

	// Fail-closed nil host slab guards
	mut nil_snap := false
	mdl.snapshot_nc_slot_milestone(0, unsafe { nil }) or { nil_snap = true }
	assert nil_snap, 'snapshot_nc_slot_milestone must reject nil gdn_dst'
	mut nil_rest := false
	mdl.restore_nc_slot_milestone(0, unsafe { nil }, []i64{}, 0) or { nil_rest = true }
	assert nil_rest, 'restore_nc_slot_milestone must reject nil gdn_src'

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
	hist, dsa_len := mdl.snapshot_nc_slot_milestone(0, voidptr(host_slab.data)) or {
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
	mdl.restore_nc_slot_milestone(0, voidptr(host_slab.data), hist, dsa_len) or {
		panic(err)
	}
	assert !mdl.nc.slots.stage_slot_valid[0]
	assert mdl.nc.dsa.dsa_kv_lens[0] == 0
	assert mdl.nc.dsa.mtp_dsa_kv_lens[0] == 0
	assert !mdl.nc.slots.pending_mtp_valid[0]
	assert mdl.nc.slots.pending_mtp_pos[0] == 0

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
	hidden_dim := 16
	mut mdl := NemoChonkEngine{
		manifest:    manifest.ModelManifest{
			cfg: manifest.ModelConfig{
				arch:                'mistral5'
				model_type:          'nemochonk'
				hidden_size:         hidden_dim
				num_key_value_heads: kv_heads
				head_dim:            hd
				dsa_head_dim:        dsa_hd
				layer_specs:         [
					manifest.LayerSpec{
						has_dsa: true
					},
				]
			}
		}
		cfg:         config.RuntimeConfig{
			max_batch_size: 2
			max_seq_len:    64
			kv_codec:       if use_fp8 { 'fp8' } else { 'fp16' }
		}
		active_arch: infra.ArchFamilyDescriptor{
			family: .nemochonk
		}
		streams:     cuda.new_stream_pair()
	}
	mdl.nc.weights.loaded = true
	mdl.nc.gdp.max_slots = 2
	mdl.nc.dsa.dsa_kv_cap = 32
	mdl.nc.dsa.dsa_use_fp8 = use_fp8
	mdl.nc.weights.mtp.active = true
	mdl.nc.dsa.dsa_kv_lens = [total_toks, 0]
	mdl.nc.dsa.mtp_dsa_kv_lens = [total_toks - 1, 0]
	mdl.nc.slots.pending_mtp_valid = [true, false]
	mdl.nc.slots.pending_mtp_pos = [total_toks - 1, 0]
	mdl.ensure_nemochonk_dsa_slot_cap(0, total_toks - 1) or { panic(err) }
	mdl.ensure_nemochonk_pending_mtp_slot(0) or { panic(err) }

	kv_rb, ik_rb, kvs_rb, iks_rb := nc_dsa_row_bytes(&mdl.manifest.cfg, use_fp8)
	kv_bytes := total_toks * int(kv_rb)
	ik_bytes := total_toks * int(ik_rb)
	mtp_rows_valid := total_toks - 1
	mtp_kv_bytes := mtp_rows_valid * int(kv_rb)
	mtp_ik_bytes := mtp_rows_valid * int(ik_rb)
	pend_h_bytes := hidden_dim * 2
	mut orig_k := []u8{len: kv_bytes, init: u8((index * 7 + 11) & 0xFF)}
	mut orig_v := []u8{len: kv_bytes, init: u8((index * 13 + 29) & 0xFF)}
	mut orig_ik := []u8{len: ik_bytes, init: u8((index * 5 + 3) & 0xFF)}
	mut orig_mk := []u8{len: mtp_kv_bytes, init: u8((index * 3 + 41) & 0xFF)}
	mut orig_mv := []u8{len: mtp_kv_bytes, init: u8((index * 9 + 53) & 0xFF)}
	mut orig_mik := []u8{len: mtp_ik_bytes, init: u8((index * 11 + 61) & 0xFF)}
	mut orig_ph := []u8{len: pend_h_bytes, init: u8((index * 15 + 73) & 0xFF)}
	assert cuda.memcpy_sync(mdl.nc.dsa.dsa_k_cache[0][0], voidptr(orig_k.data), u64(kv_bytes),
		cuda.cuda_memcpy_host_to_device) == 0
	assert cuda.memcpy_sync(mdl.nc.dsa.dsa_v_cache[0][0], voidptr(orig_v.data), u64(kv_bytes),
		cuda.cuda_memcpy_host_to_device) == 0
	assert cuda.memcpy_sync(mdl.nc.dsa.dsa_idx_k_cache[0][0], voidptr(orig_ik.data), u64(ik_bytes),
		cuda.cuda_memcpy_host_to_device) == 0
	assert cuda.memcpy_sync(mdl.nc.dsa.mtp_dsa_k_cache[0], voidptr(orig_mk.data), u64(mtp_kv_bytes),
		cuda.cuda_memcpy_host_to_device) == 0
	assert cuda.memcpy_sync(mdl.nc.dsa.mtp_dsa_v_cache[0], voidptr(orig_mv.data), u64(mtp_kv_bytes),
		cuda.cuda_memcpy_host_to_device) == 0
	assert cuda.memcpy_sync(mdl.nc.dsa.mtp_dsa_idx_k_cache[0], voidptr(orig_mik.data),
		u64(mtp_ik_bytes), cuda.cuda_memcpy_host_to_device) == 0
	assert cuda.memcpy_sync(mdl.nc.slots.pending_mtp_h[0], voidptr(orig_ph.data), u64(pend_h_bytes),
		cuda.cuda_memcpy_host_to_device) == 0

	mut orig_ks := []u8{}
	mut orig_vs := []u8{}
	mut orig_iks := []u8{}
	mut orig_mks := []u8{}
	mut orig_mvs := []u8{}
	mut orig_miks := []u8{}
	if use_fp8 {
		kvs_bytes := total_toks * int(kvs_rb)
		iks_bytes := total_toks * int(iks_rb)
		mtp_kvs_bytes := mtp_rows_valid * int(kvs_rb)
		mtp_iks_bytes := mtp_rows_valid * int(iks_rb)
		orig_ks = []u8{len: kvs_bytes, init: u8((index * 17 + 1) & 0xFF)}
		orig_vs = []u8{len: kvs_bytes, init: u8((index * 19 + 2) & 0xFF)}
		orig_iks = []u8{len: iks_bytes, init: u8((index * 23 + 3) & 0xFF)}
		orig_mks = []u8{len: mtp_kvs_bytes, init: u8((index * 29 + 5) & 0xFF)}
		orig_mvs = []u8{len: mtp_kvs_bytes, init: u8((index * 31 + 7) & 0xFF)}
		orig_miks = []u8{len: mtp_iks_bytes, init: u8((index * 37 + 9) & 0xFF)}
		assert cuda.memcpy_sync(mdl.nc.dsa.dsa_k_scale[0][0], voidptr(orig_ks.data), u64(kvs_bytes),
			cuda.cuda_memcpy_host_to_device) == 0
		assert cuda.memcpy_sync(mdl.nc.dsa.dsa_v_scale[0][0], voidptr(orig_vs.data), u64(kvs_bytes),
			cuda.cuda_memcpy_host_to_device) == 0
		assert cuda.memcpy_sync(mdl.nc.dsa.dsa_idx_k_scale[0][0], voidptr(orig_iks.data),
			u64(iks_bytes), cuda.cuda_memcpy_host_to_device) == 0
		assert cuda.memcpy_sync(mdl.nc.dsa.mtp_dsa_k_scale[0], voidptr(orig_mks.data),
			u64(mtp_kvs_bytes), cuda.cuda_memcpy_host_to_device) == 0
		assert cuda.memcpy_sync(mdl.nc.dsa.mtp_dsa_v_scale[0], voidptr(orig_mvs.data),
			u64(mtp_kvs_bytes), cuda.cuda_memcpy_host_to_device) == 0
		assert cuda.memcpy_sync(mdl.nc.dsa.mtp_dsa_idx_k_scale[0], voidptr(orig_miks.data),
			u64(mtp_iks_bytes), cuda.cuda_memcpy_host_to_device) == 0
	}

	// Capture two pages via host-RAM page store and verify v2 headers + export/import delegation.
	pids := [10, 11]
	mdl.capture_nc_prefix_pages(0, pids, ps) or { panic(err) }
	raw10 := mdl.export_nc_kv_page_bytes(10) or { panic(err) }
	raw11 := mdl.export_nc_kv_page_bytes(11) or { panic(err) }
	assert raw10.len > nc_dsa_page_hdr_bytes
	assert nc_get_u32_le(raw10, 4) == nc_dsa_page_version
	assert int(nc_get_u32_le(raw10, 36)) == ps
	assert nc_get_u32_le(raw10, 40) == 0
	assert int(nc_get_u32_le(raw11, 36)) == ps - 1
	assert nc_get_u32_le(raw11, 40) == nc_dsa_page_flag_pending_mtp_h

	// Reject truncated/corrupt/v1/invalid-mtp headers fail-closed.
	mut bad_rejected := false
	mdl.import_nc_kv_page_bytes(12, raw10[..raw10.len - 1]) or { bad_rejected = true }
	assert bad_rejected, 'import_kv_page_bytes must reject truncated payload'
	mut v1_hdr := raw10.clone()
	nc_put_u32_le(mut v1_hdr, 4, 1)
	mut v1_rejected := false
	mdl.import_nc_kv_page_bytes(12, v1_hdr) or { v1_rejected = true }
	assert v1_rejected, 'import_kv_page_bytes must reject v1 header'
	mut bad_mtp := raw10.clone()
	nc_put_u32_le(mut bad_mtp, 36, u32(ps + 1))
	mut mtp_rejected := false
	mdl.import_nc_kv_page_bytes(12, bad_mtp) or { mtp_rejected = true }
	assert mtp_rejected, 'import_kv_page_bytes must reject mtp_rows > page_size'
	mut bad_flag := raw10.clone()
	nc_put_u32_le(mut bad_flag, 40, u32(2))
	mut flag_rejected := false
	mdl.import_nc_kv_page_bytes(12, bad_flag) or { flag_rejected = true }
	assert flag_rejected, 'import_kv_page_bytes must reject unknown header flag'
	mut bad_ph := raw10.clone()
	nc_put_u32_le(mut bad_ph, 40, nc_dsa_page_flag_pending_mtp_h)
	mut ph_rejected := false
	mdl.import_nc_kv_page_bytes(12, bad_ph) or { ph_rejected = true }
	assert ph_rejected, 'import_kv_page_bytes must reject pending_mtp_h when mtp_rows != ps-1'
	mdl.import_nc_kv_page_bytes(12, raw10) or { panic(err) }

	// Poison live GPU DSA + MTP buffers and clear lens/pending metadata.
	zero_kv := []u8{len: kv_bytes, init: u8(0xAA)}
	zero_ik := []u8{len: ik_bytes, init: u8(0x55)}
	zero_ph := []u8{len: pend_h_bytes, init: u8(0xCC)}
	assert cuda.memcpy_sync(mdl.nc.dsa.dsa_k_cache[0][0], voidptr(zero_kv.data), u64(kv_bytes),
		cuda.cuda_memcpy_host_to_device) == 0
	assert cuda.memcpy_sync(mdl.nc.dsa.dsa_v_cache[0][0], voidptr(zero_kv.data), u64(kv_bytes),
		cuda.cuda_memcpy_host_to_device) == 0
	assert cuda.memcpy_sync(mdl.nc.dsa.dsa_idx_k_cache[0][0], voidptr(zero_ik.data), u64(ik_bytes),
		cuda.cuda_memcpy_host_to_device) == 0
	assert cuda.memcpy_sync(mdl.nc.dsa.mtp_dsa_k_cache[0], voidptr(zero_kv.data), u64(mtp_kv_bytes),
		cuda.cuda_memcpy_host_to_device) == 0
	assert cuda.memcpy_sync(mdl.nc.dsa.mtp_dsa_v_cache[0], voidptr(zero_kv.data), u64(mtp_kv_bytes),
		cuda.cuda_memcpy_host_to_device) == 0
	assert cuda.memcpy_sync(mdl.nc.dsa.mtp_dsa_idx_k_cache[0], voidptr(zero_ik.data),
		u64(mtp_ik_bytes), cuda.cuda_memcpy_host_to_device) == 0
	assert cuda.memcpy_sync(mdl.nc.slots.pending_mtp_h[0], voidptr(zero_ph.data), u64(pend_h_bytes),
		cuda.cuda_memcpy_host_to_device) == 0
	mdl.nc.dsa.dsa_kv_lens[0] = 0
	mdl.nc.dsa.mtp_dsa_kv_lens[0] = 0
	mdl.nc.slots.pending_mtp_valid[0] = false
	mdl.nc.slots.pending_mtp_pos[0] = 0

	// Fail closed if any page is missing
	mut miss_failed := false
	mdl.restore_nc_prefix_pages(0, [10, 999], ps) or { miss_failed = true }
	assert miss_failed, 'restore_nc_prefix_pages must fail on missing page id'

	// Restore both pages and verify exact parity + dsa_kv_lens + MTP state preserved
	mdl.restore_nc_prefix_pages(0, pids, ps) or { panic(err) }
	assert mdl.nc.dsa.dsa_kv_lens[0] == total_toks
	assert mdl.nc.dsa.mtp_dsa_kv_lens[0] == total_toks - 1
	assert mdl.nc.slots.pending_mtp_valid[0]
	assert mdl.nc.slots.pending_mtp_pos[0] == total_toks - 1

	mut got_k := []u8{len: kv_bytes}
	mut got_v := []u8{len: kv_bytes}
	mut got_ik := []u8{len: ik_bytes}
	mut got_mk := []u8{len: mtp_kv_bytes}
	mut got_mv := []u8{len: mtp_kv_bytes}
	mut got_mik := []u8{len: mtp_ik_bytes}
	mut got_ph := []u8{len: pend_h_bytes}
	assert cuda.memcpy_sync(voidptr(got_k.data), mdl.nc.dsa.dsa_k_cache[0][0], u64(kv_bytes),
		cuda.cuda_memcpy_device_to_host) == 0
	assert cuda.memcpy_sync(voidptr(got_v.data), mdl.nc.dsa.dsa_v_cache[0][0], u64(kv_bytes),
		cuda.cuda_memcpy_device_to_host) == 0
	assert cuda.memcpy_sync(voidptr(got_ik.data), mdl.nc.dsa.dsa_idx_k_cache[0][0], u64(ik_bytes),
		cuda.cuda_memcpy_device_to_host) == 0
	assert cuda.memcpy_sync(voidptr(got_mk.data), mdl.nc.dsa.mtp_dsa_k_cache[0], u64(mtp_kv_bytes),
		cuda.cuda_memcpy_device_to_host) == 0
	assert cuda.memcpy_sync(voidptr(got_mv.data), mdl.nc.dsa.mtp_dsa_v_cache[0], u64(mtp_kv_bytes),
		cuda.cuda_memcpy_device_to_host) == 0
	assert cuda.memcpy_sync(voidptr(got_mik.data), mdl.nc.dsa.mtp_dsa_idx_k_cache[0],
		u64(mtp_ik_bytes), cuda.cuda_memcpy_device_to_host) == 0
	assert cuda.memcpy_sync(voidptr(got_ph.data), mdl.nc.slots.pending_mtp_h[0], u64(pend_h_bytes),
		cuda.cuda_memcpy_device_to_host) == 0
	assert got_k == orig_k
	assert got_v == orig_v
	assert got_ik == orig_ik
	assert got_mk == orig_mk
	assert got_mv == orig_mv
	assert got_mik == orig_mik
	assert got_ph == orig_ph
	if use_fp8 {
		mut got_ks := []u8{len: orig_ks.len}
		mut got_vs := []u8{len: orig_vs.len}
		mut got_iks := []u8{len: orig_iks.len}
		mut got_mks := []u8{len: orig_mks.len}
		mut got_mvs := []u8{len: orig_mvs.len}
		mut got_miks := []u8{len: orig_miks.len}
		assert cuda.memcpy_sync(voidptr(got_ks.data), mdl.nc.dsa.dsa_k_scale[0][0], u64(orig_ks.len),
			cuda.cuda_memcpy_device_to_host) == 0
		assert cuda.memcpy_sync(voidptr(got_vs.data), mdl.nc.dsa.dsa_v_scale[0][0], u64(orig_vs.len),
			cuda.cuda_memcpy_device_to_host) == 0
		assert cuda.memcpy_sync(voidptr(got_iks.data), mdl.nc.dsa.dsa_idx_k_scale[0][0],
			u64(orig_iks.len), cuda.cuda_memcpy_device_to_host) == 0
		assert cuda.memcpy_sync(voidptr(got_mks.data), mdl.nc.dsa.mtp_dsa_k_scale[0], u64(orig_mks.len),
			cuda.cuda_memcpy_device_to_host) == 0
		assert cuda.memcpy_sync(voidptr(got_mvs.data), mdl.nc.dsa.mtp_dsa_v_scale[0], u64(orig_mvs.len),
			cuda.cuda_memcpy_device_to_host) == 0
		assert cuda.memcpy_sync(voidptr(got_miks.data), mdl.nc.dsa.mtp_dsa_idx_k_scale[0],
			u64(orig_miks.len), cuda.cuda_memcpy_device_to_host) == 0
		assert got_ks == orig_ks
		assert got_vs == orig_vs
		assert got_iks == orig_iks
		assert got_mks == orig_mks
		assert got_mvs == orig_mvs
		assert got_miks == orig_miks
	}

	// Restore into fresh slot 1 (unallocated MTP buffers) and verify auto-alloc + exact parity.
	mdl.restore_nc_prefix_pages(1, pids, ps) or { panic(err) }
	assert mdl.nc.dsa.dsa_kv_lens[1] == total_toks
	assert mdl.nc.dsa.mtp_dsa_kv_lens[1] == total_toks - 1
	assert mdl.nc.slots.pending_mtp_valid[1]
	assert mdl.nc.slots.pending_mtp_pos[1] == total_toks - 1
	mut got_mk1 := []u8{len: mtp_kv_bytes}
	mut got_ph1 := []u8{len: pend_h_bytes}
	assert cuda.memcpy_sync(voidptr(got_mk1.data), mdl.nc.dsa.mtp_dsa_k_cache[1], u64(mtp_kv_bytes),
		cuda.cuda_memcpy_device_to_host) == 0
	assert cuda.memcpy_sync(voidptr(got_ph1.data), mdl.nc.slots.pending_mtp_h[1], u64(pend_h_bytes),
		cuda.cuda_memcpy_device_to_host) == 0
	assert got_mk1 == orig_mk
	assert got_ph1 == orig_ph

	// Verify full-page MTP case (mtp_dsa_kv_lens == total_toks) restores exact match with pending_valid=false.
	mut full_mk := []u8{len: kv_bytes, init: u8((index * 5 + 17) & 0xFF)}
	assert cuda.memcpy_sync(mdl.nc.dsa.mtp_dsa_k_cache[0], voidptr(full_mk.data), u64(kv_bytes),
		cuda.cuda_memcpy_host_to_device) == 0
	mdl.nc.dsa.mtp_dsa_kv_lens[0] = total_toks
	mdl.nc.slots.pending_mtp_valid[0] = false
	mdl.capture_nc_prefix_pages(0, [20, 21], ps) or { panic(err) }
	raw21 := mdl.export_nc_kv_page_bytes(21) or { panic(err) }
	assert int(nc_get_u32_le(raw21, 36)) == ps
	assert nc_get_u32_le(raw21, 40) == 0
	mdl.restore_nc_prefix_pages(1, [20, 21], ps) or { panic(err) }
	assert mdl.nc.dsa.dsa_kv_lens[1] == total_toks
	assert mdl.nc.dsa.mtp_dsa_kv_lens[1] == total_toks
	assert !mdl.nc.slots.pending_mtp_valid[1]
	assert mdl.nc.slots.pending_mtp_pos[1] == 0
	mut got_full_mk := []u8{len: kv_bytes}
	assert cuda.memcpy_sync(voidptr(got_full_mk.data), mdl.nc.dsa.mtp_dsa_k_cache[1], u64(kv_bytes),
		cuda.cuda_memcpy_device_to_host) == 0
	assert got_full_mk == full_mk

	// Evict + recycle pid=10 regression: stale bytes must never survive eviction or overwrite.
	mdl.evict_nc_kv_page(10)
	mut evicted_miss := false
	_ = mdl.export_nc_kv_page_bytes(10) or {
		evicted_miss = true
		[]u8{}
	}
	assert evicted_miss, 'evict_nc_kv_page must remove pid from dsa_page_cache'

	// Write distinct pattern B into GPU slot, re-capture pid=10, then overwrite directly with pattern C.
	mut pat_b := []u8{len: kv_bytes, init: u8((index * 3 + 77) & 0xFF)}
	mut pat_c := []u8{len: kv_bytes, init: u8((index * 11 + 193) & 0xFF)}
	assert cuda.memcpy_sync(mdl.nc.dsa.dsa_k_cache[0][0], voidptr(pat_b.data), u64(kv_bytes),
		cuda.cuda_memcpy_host_to_device) == 0
	mdl.capture_nc_prefix_pages(0, [10], ps) or { panic(err) }
	assert cuda.memcpy_sync(mdl.nc.dsa.dsa_k_cache[0][0], voidptr(pat_c.data), u64(kv_bytes),
		cuda.cuda_memcpy_host_to_device) == 0
	mdl.capture_nc_prefix_pages(0, [10], ps) or { panic(err) }
	assert cuda.memcpy_sync(mdl.nc.dsa.dsa_k_cache[0][0], voidptr(zero_kv.data), u64(kv_bytes),
		cuda.cuda_memcpy_host_to_device) == 0
	mdl.restore_nc_prefix_pages(0, [10], ps) or { panic(err) }
	mut got_recycled_k := []u8{len: ps * int(kv_rb)}
	assert cuda.memcpy_sync(voidptr(got_recycled_k.data), mdl.nc.dsa.dsa_k_cache[0][0],
		u64(got_recycled_k.len), cuda.cuda_memcpy_device_to_host) == 0
	assert got_recycled_k == pat_c[..ps * int(kv_rb)], 'recycled pid returned stale bytes instead of latest capture'
}

fn test_nemochonk_dsa_prefix_pages_fp8_and_fp16_gpu() {
	assert cuda.is_cuda_enabled() && cuda.device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	run_nc_dsa_page_roundtrip_case(true)
	run_nc_dsa_page_roundtrip_case(false)
}

fn test_nemochonk_dsa_page_cache_lru_pressure_and_guards_gpu() {
	assert cuda.is_cuda_enabled() && cuda.device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	ps := 4
	total_toks := 12
	kv_heads := 2
	hd := 8
	dsa_hd := 4
	mut mdl := NemoChonkEngine{
		manifest:    manifest.ModelManifest{
			cfg: manifest.ModelConfig{
				arch:                'mistral5'
				model_type:          'nemochonk'
				hidden_size:         16
				num_key_value_heads: kv_heads
				head_dim:            hd
				dsa_head_dim:        dsa_hd
				layer_specs:         [manifest.LayerSpec{ has_dsa: true }]
			}
		}
		cfg:         config.RuntimeConfig{
			max_batch_size: 1
			max_seq_len:    64
			kv_codec:       'fp8'
		}
		active_arch: infra.ArchFamilyDescriptor{ family: .nemochonk }
		streams:     cuda.new_stream_pair()
	}
	mdl.nc.weights.loaded = true
	mdl.nc.gdp.max_slots = 1
	mdl.nc.dsa.dsa_kv_cap = 32
	mdl.nc.dsa.dsa_use_fp8 = true
	mdl.nc.dsa.dsa_kv_lens = [total_toks]
	mdl.ensure_nemochonk_dsa_slot_cap(0, total_toks - 1) or { panic(err) }

	// Out-of-bounds export against dsa_kv_len must fail closed even within slot_cap.
	mut kv_len_oob := false
	_ = mdl.export_nc_dsa_page_slice(0, 3, ps) or {
		kv_len_oob = err.msg().contains('exceeds dsa_kv_len')
		[]u8{}
	}
	assert kv_len_oob

	// Fill 3 pages with distinct patterns; cap cache to 2 pages and confirm LRU + active-batch protection.
	kv_rb, _, _, _ := nc_dsa_row_bytes(&mdl.manifest.cfg, true)
	k_bytes := total_toks * int(kv_rb)
	pat := []u8{len: k_bytes, init: u8((index * 7 + 13) & 0xFF)}
	assert cuda.memcpy_sync(mdl.nc.dsa.dsa_k_cache[0][0], voidptr(pat.data), u64(k_bytes),
		cuda.cuda_memcpy_host_to_device) == 0
	p0 := mdl.export_nc_dsa_page_slice(0, 0, ps) or { panic(err) }
	page_b := u64(p0.len)
	mdl.nc.dsa.dsa_cache_max_bytes = page_b * 2
	mdl.capture_nc_prefix_pages(0, [100, 101], ps) or { panic(err) }
	assert mdl.nc.dsa.dsa_page_cache.len == 2
	assert mdl.nc.dsa.dsa_cache_bytes == page_b * 2
	// Overwrite GPU page 0 with new bytes; interior page 100 must be skipped on re-capture.
	alt := []u8{len: ps * int(kv_rb), init: u8(0x5A)}
	assert cuda.memcpy_sync(mdl.nc.dsa.dsa_k_cache[0][0], voidptr(alt.data), u64(alt.len),
		cuda.cuda_memcpy_host_to_device) == 0
	mdl.capture_nc_prefix_pages(0, [100, 101], ps) or { panic(err) }
	kept100 := mdl.export_nc_kv_page_bytes(100) or { panic(err) }
	assert kept100 == p0, 'interior cached page 100 must be skipped rather than re-exported'
	// Touching 100 above makes 101 the LRU victim when inserting 102 via a 1-page batch.
	mdl.capture_nc_prefix_pages(0, [102], ps) or { panic(err) }
	assert 100 in mdl.nc.dsa.dsa_page_cache
	assert 102 in mdl.nc.dsa.dsa_page_cache
	assert 101 !in mdl.nc.dsa.dsa_page_cache
	// Active batch protection + hard byte cap: capturing 3 pages [200,201,202] under a 2-page
	// cap must never evict active members and must refuse inserting 202 past dsa_cache_max_bytes.
	mdl.capture_nc_prefix_pages(0, [200, 201, 202], ps) or { panic(err) }
	assert 200 in mdl.nc.dsa.dsa_page_cache && 201 in mdl.nc.dsa.dsa_page_cache
	assert 202 !in mdl.nc.dsa.dsa_page_cache
	assert mdl.nc.dsa.dsa_cache_bytes == page_b * 2
	// Raising the cap to 3 pages allows all 3 active members to be cached together.
	mdl.nc.dsa.dsa_cache_max_bytes = page_b * 3
	mdl.capture_nc_prefix_pages(0, [200, 201, 202], ps) or { panic(err) }
	assert 200 in mdl.nc.dsa.dsa_page_cache && 201 in mdl.nc.dsa.dsa_page_cache && 202 in mdl.nc.dsa.dsa_page_cache
	assert mdl.nc.dsa.dsa_cache_bytes == page_b * 3
	// Pressure eviction with protected_pids skips protected entries; empty protected list evicts remainder.
	p_n, p_pids, p_freed := mdl.evict_dsa_page_cache_for_pressure_except(page_b, [200, 201])
	assert p_n == 1 && p_pids == [202] && p_freed == page_b
	assert 200 in mdl.nc.dsa.dsa_page_cache && 201 in mdl.nc.dsa.dsa_page_cache
	ev_n, ev_pids, ev_freed := mdl.evict_dsa_page_cache_for_pressure_except(page_b, []int{})
	assert ev_n == 1 && ev_pids == [200] && ev_freed == page_b
	assert mdl.nc.dsa.dsa_page_cache.len == 1
	assert mdl.nc.dsa.dsa_cache_bytes == page_b
	// Guard against changing dsa_use_fp8 while cache is non-empty.
	mdl.cfg.kv_codec = 'fp16'
	mut codec_err := false
	mdl.ensure_nemochonk_dsa_slot_cap(0, 0) or {
		codec_err = err.msg().contains('dsa_use_fp8 change')
	}
	assert codec_err
	mdl.cfg.kv_codec = 'fp8'
	mdl.free_nemochonk_resources()
	assert mdl.nc.dsa.dsa_page_cache.len == 0 && mdl.nc.dsa.dsa_cache_bytes == 0
}
