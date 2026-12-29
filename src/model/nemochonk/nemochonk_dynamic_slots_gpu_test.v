// GPU regression tests for NemoChonk dynamic slot shrinking, idle predicates,
// release semantics, and transactional device pointer-table rebuilds.
// Executes real CUDA allocations, H2D/D2H sentinel & NaN-poison checks,
// stream synchronization, trailing-slot cudaFree, and rebuilt pointer readback.
module nemochonk

import cuda
import loader.manifest
import loader.runtime
import math
import model.qwen4.runtime as q4rt

fn alloc_and_fill_f32_dev(val f32, count int) !voidptr {
	nbytes := u64(count) * u64(sizeof(f32))
	ptr := cuda.malloc_device(nbytes)!
	host := []f32{len: count, init: val}
	rc := cuda.memcpy_sync(ptr, host.data, nbytes, cuda.cuda_memcpy_host_to_device)
	if rc != 0 {
		cuda.free_device(ptr)
		return error('memcpy_sync H2D failed: rc=${rc}')
	}
	return ptr
}

fn readback_f32_dev(ptr voidptr, count int) ![]f32 {
	nbytes := u64(count) * u64(sizeof(f32))
	mut host := []f32{len: count}
	rc := cuda.memcpy_sync(host.data, ptr, nbytes, cuda.cuda_memcpy_device_to_host)
	if rc != 0 {
		return error('memcpy_sync D2H failed: rc=${rc}')
	}
	return host
}

fn readback_voidptr_table(d_tbl &voidptr, count int) ![]voidptr {
	nbytes := u64(count) * u64(sizeof(voidptr))
	mut host := []voidptr{len: count, init: unsafe { nil }}
	rc := cuda.memcpy_sync(host.data, voidptr(d_tbl), nbytes, cuda.cuda_memcpy_device_to_host)
	if rc != 0 {
		return error('memcpy_sync D2H ptr table failed: rc=${rc}')
	}
	return host
}

fn test_nemochonk_dynamic_slots_real_cuda_shrink_and_ptr_rebuild_gpu() {
	assert cuda.is_cuda_enabled() && cuda.device_count() > 0, 'CUDA device required for nemochonk_dynamic_slots_gpu_test'

	// Verify graph_bucket_slot_key isolates slots even when ple_loaded is false.
	assert q4rt.graph_bucket_slot_key(1, 2, false, 3) == 3
	assert q4rt.graph_bucket_slot_key(1, 2, true, 3) == 3
	assert q4rt.graph_bucket_slot_key(1, 1, false, 3) == 0
	assert q4rt.graph_bucket_slot_key(2, 2, false, 3) == 0

	stream := cuda.stream_create_non_blocking()
	assert stream != unsafe { nil }, 'stream_create_non_blocking returned nil'
	mut m := NemoChonkEngine{
		device_arena: &runtime.DeviceArena{
			dry_run: false
		}
		streams:      cuda.StreamPair{
			compute: stream
		}
		manifest:     manifest.ModelManifest{
			cfg: manifest.ModelConfig{
				layer_specs: [
					manifest.LayerSpec{
						has_gdp: true
						has_dsa: true
					},
				]
			}
		}
	}
	slots := 4
	m.nc.gdp.max_slots = slots
	m.cfg.max_batch_size = slots
	m.nc.dsa.dsa_kv_lens = [10, 0, 20, 0]
	m.nc.dsa.mtp_dsa_kv_lens = [10, 0, 20, 0]
	m.nc.slots.stage_slot_valid = [false, false, false, false]
	m.nc.slots.stage_slot_allocated = [true, true, true, true]
	m.nc.slots.pending_mtp_valid = [false, false, false, false]
	m.nc.slots.pending_mtp_pos = [0, 0, 0, 0]
	m.nc.slots.verify_slot_stride = [0, 0, 0, 0]
	m.nc.slots.verify_slot_allocated = [false, false, false, false]
	m.nc.slots.saved_dsa_kv_lens = [0, 0, 0, 0]
	m.nc.slots.saved_mtp_dsa_kv_lens = [0, 0, 0, 0]
	m.nc.feat.unwrite_slot_ready = [false, false, false, false]
	m.nc.feat.unwrite_slot_m = [0, 0, 0, 0]
	m.nc.slots.proj_keep_slot_cap = [0, 0, 0, 0]
	m.nc.slots.proj_keep_slot_stride = [0, 0, 0, 0]

	// Allocate real GPU per-slot buffers with distinct sentinels on slot 0 and
	// NaN poison on trailing slots 1..3.
	elems := 16
	slot0_sentinel := f32(42.25)
	poison_nan := f32(math.nan())

	mut cq_tbl := []voidptr{cap: slots}
	mut ck_tbl := []voidptr{cap: slots}
	mut cv_tbl := []voidptr{cap: slots}
	mut ss_tbl := []voidptr{cap: slots}
	mut dk_tbl := []voidptr{cap: slots}
	mut dv_tbl := []voidptr{cap: slots}
	mut dik_tbl := []voidptr{cap: slots}
	mut dks_tbl := []voidptr{cap: slots}
	mut dvs_tbl := []voidptr{cap: slots}
	mut diks_tbl := []voidptr{cap: slots}
	mut sq_tbl := []voidptr{cap: slots}
	mut sk_tbl := []voidptr{cap: slots}
	mut sv_tbl := []voidptr{cap: slots}
	mut sss_tbl := []voidptr{cap: slots}
	mut mk_tbl := []voidptr{cap: slots}
	mut mv_tbl := []voidptr{cap: slots}
	mut mik_tbl := []voidptr{cap: slots}
	mut mks_tbl := []voidptr{cap: slots}
	mut mvs_tbl := []voidptr{cap: slots}
	mut miks_tbl := []voidptr{cap: slots}

	for sid := 0; sid < slots; sid++ {
		val := if sid == 0 { slot0_sentinel } else { poison_nan }
		cq := alloc_and_fill_f32_dev(val, elems) or { panic(err) }
		ck := alloc_and_fill_f32_dev(val, elems) or { panic(err) }
		cv := alloc_and_fill_f32_dev(val, elems) or { panic(err) }
		ss := alloc_and_fill_f32_dev(val, elems) or { panic(err) }
		m.nc.gdp.gdp_conv_q << [cq]
		m.nc.gdp.gdp_conv_k << [ck]
		m.nc.gdp.gdp_conv_v << [cv]
		m.nc.gdp.gdp_ssm_state << [unsafe { &f32(ss) }]
		m.nc.weights.owned_dev_ptrs << ss
		cq_tbl << cq
		ck_tbl << ck
		cv_tbl << cv
		ss_tbl << ss

		dk := alloc_and_fill_f32_dev(val, elems) or { panic(err) }
		dv := alloc_and_fill_f32_dev(val, elems) or { panic(err) }
		dik := alloc_and_fill_f32_dev(val, elems) or { panic(err) }
		dks := alloc_and_fill_f32_dev(val, elems) or { panic(err) }
		dvs := alloc_and_fill_f32_dev(val, elems) or { panic(err) }
		diks := alloc_and_fill_f32_dev(val, elems) or { panic(err) }
		m.nc.dsa.dsa_k_cache << [dk]
		m.nc.dsa.dsa_v_cache << [dv]
		m.nc.dsa.dsa_idx_k_cache << [dik]
		m.nc.dsa.dsa_k_scale << [dks]
		m.nc.dsa.dsa_v_scale << [dvs]
		m.nc.dsa.dsa_idx_k_scale << [diks]
		dk_tbl << dk
		dv_tbl << dv
		dik_tbl << dik
		dks_tbl << dks
		dvs_tbl << dvs
		diks_tbl << diks

		sq := alloc_and_fill_f32_dev(val, elems) or { panic(err) }
		sk := alloc_and_fill_f32_dev(val, elems) or { panic(err) }
		sv := alloc_and_fill_f32_dev(val, elems) or { panic(err) }
		sss := alloc_and_fill_f32_dev(val, elems) or { panic(err) }
		m.nc.slots.stage_gdp_conv_q << [sq]
		m.nc.slots.stage_gdp_conv_k << [sk]
		m.nc.slots.stage_gdp_conv_v << [sv]
		m.nc.slots.stage_gdp_ssm_state << [unsafe { &f32(sss) }]
		sq_tbl << sq
		sk_tbl << sk
		sv_tbl << sv
		sss_tbl << sss

		mk := alloc_and_fill_f32_dev(val, elems) or { panic(err) }
		mv := alloc_and_fill_f32_dev(val, elems) or { panic(err) }
		mik := alloc_and_fill_f32_dev(val, elems) or { panic(err) }
		mks := alloc_and_fill_f32_dev(val, elems) or { panic(err) }
		mvs := alloc_and_fill_f32_dev(val, elems) or { panic(err) }
		miks := alloc_and_fill_f32_dev(val, elems) or { panic(err) }
		m.nc.dsa.mtp_dsa_k_cache << mk
		m.nc.dsa.mtp_dsa_v_cache << mv
		m.nc.dsa.mtp_dsa_idx_k_cache << mik
		m.nc.dsa.mtp_dsa_k_scale << mks
		m.nc.dsa.mtp_dsa_v_scale << mvs
		m.nc.dsa.mtp_dsa_idx_k_scale << miks
		mk_tbl << mk
		mv_tbl << mv
		mik_tbl << mik
		mks_tbl << mks
		mvs_tbl << mvs
		miks_tbl << miks
	}

	m.nc.gdp.d_gdp_conv_q_ptrs = [nc_alloc_ptr_table(cq_tbl) or { panic(err) }]
	m.nc.gdp.d_gdp_conv_k_ptrs = [nc_alloc_ptr_table(ck_tbl) or { panic(err) }]
	m.nc.gdp.d_gdp_conv_v_ptrs = [nc_alloc_ptr_table(cv_tbl) or { panic(err) }]
	m.nc.gdp.d_gdp_ssm_ptrs = [nc_alloc_ptr_table(ss_tbl) or { panic(err) }]
	m.nc.gdp.d_gdp_conv_q_layer_ptrs = unsafe { nc_build_outer_layer_table(m.nc.gdp.d_gdp_conv_q_ptrs) } or { panic(err) }
	m.nc.gdp.d_gdp_conv_k_layer_ptrs = unsafe { nc_build_outer_layer_table(m.nc.gdp.d_gdp_conv_k_ptrs) } or { panic(err) }
	m.nc.gdp.d_gdp_conv_v_layer_ptrs = unsafe { nc_build_outer_layer_table(m.nc.gdp.d_gdp_conv_v_ptrs) } or { panic(err) }
	m.nc.gdp.d_gdp_ssm_layer_ptrs = unsafe { nc_build_outer_layer_table(m.nc.gdp.d_gdp_ssm_ptrs) } or { panic(err) }

	m.nc.dsa.d_dsa_k_ptrs = [nc_alloc_ptr_table(dk_tbl) or { panic(err) }]
	m.nc.dsa.d_dsa_v_ptrs = [nc_alloc_ptr_table(dv_tbl) or { panic(err) }]
	m.nc.dsa.d_dsa_idx_k_ptrs = [nc_alloc_ptr_table(dik_tbl) or { panic(err) }]
	m.nc.dsa.d_dsa_k_scale_ptrs = [nc_alloc_ptr_table(dks_tbl) or { panic(err) }]
	m.nc.dsa.d_dsa_v_scale_ptrs = [nc_alloc_ptr_table(dvs_tbl) or { panic(err) }]
	m.nc.dsa.d_dsa_idx_k_scale_ptrs = [nc_alloc_ptr_table(diks_tbl) or { panic(err) }]

	m.nc.gdp.d_stage_gdp_conv_q_ptrs = [nc_alloc_ptr_table(sq_tbl) or { panic(err) }]
	m.nc.gdp.d_stage_gdp_conv_k_ptrs = [nc_alloc_ptr_table(sk_tbl) or { panic(err) }]
	m.nc.gdp.d_stage_gdp_conv_v_ptrs = [nc_alloc_ptr_table(sv_tbl) or { panic(err) }]
	m.nc.gdp.d_stage_gdp_ssm_ptrs = [nc_alloc_ptr_table(sss_tbl) or { panic(err) }]
	m.nc.gdp.d_stage_gdp_conv_q_layer_ptrs = unsafe { nc_build_outer_layer_table(m.nc.gdp.d_stage_gdp_conv_q_ptrs) } or {
		panic(err)
	}
	m.nc.gdp.d_stage_gdp_conv_k_layer_ptrs = unsafe { nc_build_outer_layer_table(m.nc.gdp.d_stage_gdp_conv_k_ptrs) } or {
		panic(err)
	}
	m.nc.gdp.d_stage_gdp_conv_v_layer_ptrs = unsafe { nc_build_outer_layer_table(m.nc.gdp.d_stage_gdp_conv_v_ptrs) } or {
		panic(err)
	}
	m.nc.gdp.d_stage_gdp_ssm_layer_ptrs = unsafe { nc_build_outer_layer_table(m.nc.gdp.d_stage_gdp_ssm_ptrs) } or {
		panic(err)
	}

	m.nc.dsa.d_mtp_dsa_k_ptrs = nc_alloc_ptr_table(mk_tbl) or { panic(err) }
	m.nc.dsa.d_mtp_dsa_v_ptrs = nc_alloc_ptr_table(mv_tbl) or { panic(err) }
	m.nc.dsa.d_mtp_dsa_idx_k_ptrs = nc_alloc_ptr_table(mik_tbl) or { panic(err) }
	m.nc.dsa.d_mtp_dsa_k_scale_ptrs = nc_alloc_ptr_table(mks_tbl) or { panic(err) }
	m.nc.dsa.d_mtp_dsa_v_scale_ptrs = nc_alloc_ptr_table(mvs_tbl) or { panic(err) }
	m.nc.dsa.d_mtp_dsa_idx_k_scale_ptrs = nc_alloc_ptr_table(miks_tbl) or { panic(err) }

	defer {
		m.free_trailing_slot_buffers(0, m.nc.gdp.max_slots)
		nc_free_ptr_table_slice(mut m, mut m.nc.gdp.d_gdp_conv_q_ptrs)
		nc_free_ptr_table_slice(mut m, mut m.nc.gdp.d_gdp_conv_k_ptrs)
		nc_free_ptr_table_slice(mut m, mut m.nc.gdp.d_gdp_conv_v_ptrs)
		nc_free_ptr_table_slice(mut m, mut m.nc.gdp.d_gdp_ssm_ptrs)
		nc_free_ptr_table_ref(&m.nc.gdp.d_gdp_conv_q_layer_ptrs)
		nc_free_ptr_table_ref(&m.nc.gdp.d_gdp_conv_k_layer_ptrs)
		nc_free_ptr_table_ref(&m.nc.gdp.d_gdp_conv_v_layer_ptrs)
		nc_free_ptr_table_ref(&m.nc.gdp.d_gdp_ssm_layer_ptrs)
		nc_free_ptr_table_slice(mut m, mut m.nc.dsa.d_dsa_k_ptrs)
		nc_free_ptr_table_slice(mut m, mut m.nc.dsa.d_dsa_v_ptrs)
		nc_free_ptr_table_slice(mut m, mut m.nc.dsa.d_dsa_idx_k_ptrs)
		nc_free_ptr_table_slice(mut m, mut m.nc.dsa.d_dsa_k_scale_ptrs)
		nc_free_ptr_table_slice(mut m, mut m.nc.dsa.d_dsa_v_scale_ptrs)
		nc_free_ptr_table_slice(mut m, mut m.nc.dsa.d_dsa_idx_k_scale_ptrs)
		nc_free_ptr_table_slice(mut m, mut m.nc.gdp.d_stage_gdp_conv_q_ptrs)
		nc_free_ptr_table_slice(mut m, mut m.nc.gdp.d_stage_gdp_conv_k_ptrs)
		nc_free_ptr_table_slice(mut m, mut m.nc.gdp.d_stage_gdp_conv_v_ptrs)
		nc_free_ptr_table_slice(mut m, mut m.nc.gdp.d_stage_gdp_ssm_ptrs)
		nc_free_ptr_table_ref(&m.nc.gdp.d_stage_gdp_conv_q_layer_ptrs)
		nc_free_ptr_table_ref(&m.nc.gdp.d_stage_gdp_conv_k_layer_ptrs)
		nc_free_ptr_table_ref(&m.nc.gdp.d_stage_gdp_conv_v_layer_ptrs)
		nc_free_ptr_table_ref(&m.nc.gdp.d_stage_gdp_ssm_layer_ptrs)
		nc_free_ptr_table_ref(&m.nc.dsa.d_mtp_dsa_k_ptrs)
		nc_free_ptr_table_ref(&m.nc.dsa.d_mtp_dsa_v_ptrs)
		nc_free_ptr_table_ref(&m.nc.dsa.d_mtp_dsa_idx_k_ptrs)
		nc_free_ptr_table_ref(&m.nc.dsa.d_mtp_dsa_k_scale_ptrs)
		nc_free_ptr_table_ref(&m.nc.dsa.d_mtp_dsa_v_scale_ptrs)
		nc_free_ptr_table_ref(&m.nc.dsa.d_mtp_dsa_idx_k_scale_ptrs)
		cuda.stream_destroy(stream)
	}

	slot0_ss_ptr := voidptr(m.nc.gdp.gdp_ssm_state[0][0])
	slot0_dk_ptr := m.nc.dsa.dsa_k_cache[0][0]
	slot0_mk_ptr := m.nc.dsa.mtp_dsa_k_cache[0]

	// Slot 2 holds live KV tokens -> shrink(1) clamps at 3 and frees slot 3 on GPU.
	eff1 := m.shrink_nemochonk_slots(1) or { panic(err) }
	assert eff1 == 3
	assert m.nc.gdp.max_slots == 3
	assert m.cfg.max_batch_size == 3
	assert m.nc.weights.owned_dev_ptrs.len == 3

	// Releasing slot 2 marks it idle and lets shrink(1) reclaim slots 1 and 2 on GPU.
	m.release_nemochonk_slot(2)
	assert m.is_nemochonk_slot_idle(2)
	eff2 := m.shrink_nemochonk_slots(1) or { panic(err) }
	assert eff2 == 1
	assert m.nc.gdp.max_slots == 1
	assert m.cfg.max_batch_size == 1
	assert m.nc.weights.owned_dev_ptrs.len == 1

	// D2H readback of rebuilt device pointer tables confirms slot-0 pointers match.
	rebuilt_ss := readback_voidptr_table(m.nc.gdp.d_gdp_ssm_ptrs[0], 1) or { panic(err) }
	assert rebuilt_ss[0] == slot0_ss_ptr
	rebuilt_outer := readback_voidptr_table(m.nc.gdp.d_gdp_ssm_layer_ptrs, 1) or { panic(err) }
	assert rebuilt_outer[0] == voidptr(m.nc.gdp.d_gdp_ssm_ptrs[0])
	rebuilt_dk := readback_voidptr_table(m.nc.dsa.d_dsa_k_ptrs[0], 1) or { panic(err) }
	assert rebuilt_dk[0] == slot0_dk_ptr
	rebuilt_mk := readback_voidptr_table(m.nc.dsa.d_mtp_dsa_k_ptrs, 1) or { panic(err) }
	assert rebuilt_mk[0] == slot0_mk_ptr

	// D2H readback of surviving slot-0 GPU buffers proves sentinel data survived untouched.
	host_ss := readback_f32_dev(slot0_ss_ptr, elems) or { panic(err) }
	for v in host_ss {
		assert v == slot0_sentinel
	}
	host_dk := readback_f32_dev(slot0_dk_ptr, elems) or { panic(err) }
	for v in host_dk {
		assert v == slot0_sentinel
	}
}

fn test_nemochonk_is_slot_idle_covers_all_live_markers_gpu() {
	assert cuda.is_cuda_enabled() && cuda.device_count() > 0, 'CUDA device required for nemochonk_dynamic_slots_gpu_test'

	stream := cuda.stream_create_non_blocking()
	assert stream != unsafe { nil }, 'stream_create_non_blocking returned nil'
	defer {
		cuda.stream_destroy(stream)
	}
	mut m := NemoChonkEngine{
		device_arena: &runtime.DeviceArena{
			dry_run: false
		}
		streams:      cuda.StreamPair{
			compute: stream
		}
	}
	m.nc.gdp.max_slots = 4
	m.cfg.max_batch_size = 4
	m.nc.dsa.dsa_kv_lens = [0, 0, 0, 0]
	m.nc.dsa.mtp_dsa_kv_lens = [0, 0, 0, 0]
	m.nc.slots.stage_slot_valid = [false, false, false, false]
	m.nc.slots.pending_mtp_valid = [false, false, false, false]
	m.nc.slots.pending_mtp_pos = [0, 0, 0, 0]
	m.nc.slots.verify_slot_stride = [0, 0, 0, 0]
	m.nc.slots.saved_dsa_kv_lens = [0, 0, 0, 0]
	m.nc.slots.saved_mtp_dsa_kv_lens = [0, 0, 0, 0]
	m.nc.feat.unwrite_slot_ready = [false, false, false, false]
	m.nc.feat.unwrite_slot_m = [0, 0, 0, 0]
	m.nc.slots.proj_keep_slot_cap = [0, 0, 0, 0]
	m.nc.slots.proj_keep_slot_stride = [0, 0, 0, 0]
	m.nc.slots.proj_keep_q = [[], [], [], []]
	m.nc.slots.proj_keep_k = [[], [], [], []]
	m.nc.slots.proj_keep_v = [[], [], [], []]
	m.nc.slots.proj_keep_beta = [[], [], [], []]
	m.nc.slots.proj_keep_decay = [[], [], [], []]

	// unwrite_slot_ready on slot 3 prevents shrink below 4.
	m.nc.feat.unwrite_slot_ready[3] = true
	assert !m.is_nemochonk_slot_idle(3)
	assert (m.shrink_nemochonk_slots(1) or { panic(err) }) == 4
	m.nc.feat.unwrite_slot_ready[3] = false

	// unwrite_slot_m on slot 3 prevents shrink below 4.
	m.nc.feat.unwrite_slot_m[3] = 2
	assert !m.is_nemochonk_slot_idle(3)
	assert (m.shrink_nemochonk_slots(1) or { panic(err) }) == 4
	m.nc.feat.unwrite_slot_m[3] = 0

	// proj_keep_slot_cap with a real GPU buffer on slot 2 prevents shrink below 3.
	pk_buf := alloc_and_fill_f32_dev(7.5, 8) or { panic(err) }
	m.nc.slots.proj_keep_q[2] << pk_buf
	m.nc.slots.proj_keep_slot_cap[2] = 8
	assert !m.is_nemochonk_slot_idle(2)
	assert (m.shrink_nemochonk_slots(1) or { panic(err) }) == 3

	// release_nemochonk_slot frees the GPU proj_keep buffer and clears markers.
	m.release_nemochonk_slot(2)
	assert m.is_nemochonk_slot_idle(2)
	assert m.nc.slots.proj_keep_slot_cap[2] == 0
	assert m.nc.slots.proj_keep_q[2].len == 0

	// mtp_dsa_kv_lens on slot 1 prevents shrink below 2.
	m.nc.dsa.mtp_dsa_kv_lens[1] = 5
	assert !m.is_nemochonk_slot_idle(1)
	assert (m.shrink_nemochonk_slots(1) or { panic(err) }) == 2

	m.release_nemochonk_slot(1)
	assert m.is_nemochonk_slot_idle(1)
	assert (m.shrink_nemochonk_slots(1) or { panic(err) }) == 1
}
