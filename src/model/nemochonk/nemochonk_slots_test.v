// Scope: Nemochonk slot rollback, verify sample_n, and pending-MTP flush guard invariants.
// Targets: ensure_nemochonk_verify_slot, ensure_nemochonk_stage_slot, ensure_nemochonk_dsa_slot_cap, nc_verify_sample_rows, nc_can_flush_pending_mtp.
// Invariants: OOB/mid-alloc roll back; sample_n keeps [2, rows] else 1; pending MTP flush requires prev_sid > 0 and matching positions.
module nemochonk

import loader.manifest
import model.qwen4.infra
import model.qwen4.runtime as q4rt

fn test_nemochonk_slot_alloc_rollback_and_bounds() {
	mut m := NemoChonkEngine{}
	m.nc.gdp.max_slots = 2
	m.nc.gdp.gdp_ssm_state = [[unsafe { &f32(nil) }], [unsafe { &f32(nil) }]]

	// Out-of-range slot fails closed.
	mut oob_v := false
	m.ensure_nemochonk_verify_slot(-1) or { oob_v = true }
	assert oob_v
	mut oob_s := false
	m.ensure_nemochonk_stage_slot(2) or { oob_s = true }
	assert oob_s

	// In CPU test mode (no CUDA), malloc_device fails; transactional rollback must keep allocated=false.
	mut fail_v := false
	m.ensure_nemochonk_verify_slot(0) or { fail_v = true }
	assert fail_v
	assert !m.nc.slots.verify_slot_allocated[0]

	mut fail_s := false
	m.ensure_nemochonk_stage_slot(0) or { fail_s = true }
	assert fail_s
	assert !m.nc.slots.stage_slot_allocated[0]
}

fn test_nemochonk_dsa_slot_cap_invalidates_graphs_before_replace() {
	mut m := NemoChonkEngine{
		manifest: manifest.ModelManifest{
			cfg: manifest.ModelConfig{
				layer_specs: [manifest.LayerSpec{
					has_dsa: true
				}]
			}
		}
	}
	m.cfg.kv_codec = 'fp16'
	m.nc.gdp.max_slots = 1
	m.nc.dsa.dsa_kv_cap = 16
	m.nc.dsa.dsa_slot_caps = [4]
	m.nc.dsa.d_dsa_k_ptrs = [unsafe { &voidptr(0x4000) }]
	m.nc.dsa.dsa_k_cache = [[voidptr(0x1000)]]
	m.nc.dsa.dsa_v_cache = [[voidptr(0x2000)]]
	m.nc.dsa.dsa_idx_k_cache = [[voidptr(0x3000)]]
	m.nc.graphs.decode_graph_captured[1] = true
	m.nc.graphs.verify_graph_captured[1] = true
	// On CPU (no CUDA), ensure_nemochonk_dsa_slot_cap must fail on malloc after
	// invalidating captured decode/verify graphs up front before touching old pointers.
	mut failed := false
	m.ensure_nemochonk_dsa_slot_cap(0, 8) or { failed = true }
	assert failed
	assert m.nc.graphs.decode_graph_captured.len == 0
	assert m.nc.graphs.verify_graph_captured.len == 0
}

fn test_nc_verify_sample_rows_edges() {
	assert nc_verify_sample_rows(4, 4) == 4
	assert nc_verify_sample_rows(4, 2) == 2
	assert nc_verify_sample_rows(4, 1) == 1
	assert nc_verify_sample_rows(4, 5) == 1
	assert nc_verify_sample_rows(4, 0) == 1
	assert nc_verify_sample_rows(4, -1) == 1
	assert nc_verify_sample_rows(0, 4) == 1
}

fn test_nc_can_flush_pending_mtp_edges() {
	assert !nc_can_flush_pending_mtp(0, 0, [true], [-1], [-1])
	assert nc_can_flush_pending_mtp(1, 0, [true], [0], [0])
	assert !nc_can_flush_pending_mtp(1, 0, [false], [0], [0])
	assert !nc_can_flush_pending_mtp(1, 0, [true], [1], [0])
	assert !nc_can_flush_pending_mtp(1, 0, [true], [0], [1])
	assert !nc_can_flush_pending_mtp(1, -1, [true], [0], [0])
	assert !nc_can_flush_pending_mtp(1, 1, [true], [0], [0])
	assert !nc_can_flush_pending_mtp(1, 0, []bool{}, [0], [0])
	assert !nc_can_flush_pending_mtp(1, 0, [true], []int{}, [0])
	assert !nc_can_flush_pending_mtp(1, 0, [true], [0], []int{})
}

fn test_nemochonk_engine_accessors_and_reset_coverage() {
	mut m := NemoChonkEngine{}
	assert !m.is_loaded()
	s0, s1 := m.stage_valid_lens()
	assert s0 == 0 && s1 == 0
	assert !m.is_slot_staged(0)
	assert !m.is_slot_strided(0)
	assert m.saved_dsa_kv_len(0) == 0
	m.nc.graphs.mtp_graph_captured[1] = true
	m.invalidate_nc_mtp_graph()
	assert m.nc.graphs.mtp_graph_captured.len == 0
	m.nc.gdp.max_slots = 2
	m.nc.gdp.gdp_ssm_state = [[], []]
	m.nc.dsa.dsa_kv_lens = [5, 7]
	if _ := m.reset_nemochonk_slot(-1) {
		assert false, 'OOB slot reset must fail'
	}
	m.reset_nemochonk_slot(0) or { panic(err) }
	assert m.nc.dsa.dsa_kv_lens[0] == 0
	assert m.nc.dsa.dsa_kv_lens[1] == 7
	mut a := &q4rt.Qwen4Arenas{}
	mut ex := &infra.Exlr8WeightsState{}
	mut wl := &q4rt.Qwen4WeightLoader{
		arenas: a
	}
	mut ml := NemoChonkEngine{
		arenas:        a
		device_arena:  &a.device_arena
		exlr8:         ex
		weight_loader: wl
	}
	mut load_ok := true
	ml.load_nemochonk_weights(true) or { load_ok = false }
	assert load_ok || !ml.nc.weights.loaded
}
