// Scope: Transactional rollback invariants for Nemochonk verify/stage slot allocation.
// Targets: ensure_nemochonk_verify_slot, ensure_nemochonk_stage_slot.
// Invariants: Out-of-range slots and mid-allocation failures fail closed without marking slots allocated.
module model

import loader

fn test_nemochonk_slot_alloc_rollback_and_bounds() {
	mut m := Qwen4ExpModel{}
	m.nc.max_slots = 2
	m.nc.gdp_ssm_state = [[unsafe { &f32(nil) }], [unsafe { &f32(nil) }]]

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
	assert !m.nc.verify_slot_allocated[0]

	mut fail_s := false
	m.ensure_nemochonk_stage_slot(0) or { fail_s = true }
	assert fail_s
	assert !m.nc.stage_slot_allocated[0]
}

fn test_nemochonk_dsa_slot_cap_invalidates_graphs_before_replace() {
	mut m := Qwen4ExpModel{
		manifest: loader.ModelManifest{
			cfg: loader.ModelConfig{
				layer_specs: [loader.LayerSpec{
					has_dsa: true
				}]
			}
		}
	}
	m.cfg.kv_codec = 'fp16'
	m.nc.max_slots = 1
	m.nc.dsa_kv_cap = 16
	m.nc.dsa_slot_caps = [4]
	m.nc.d_dsa_k_ptrs = [unsafe { &voidptr(0x4000) }]
	m.nc.dsa_k_cache = [[voidptr(0x1000)]]
	m.nc.dsa_v_cache = [[voidptr(0x2000)]]
	m.nc.dsa_idx_k_cache = [[voidptr(0x3000)]]
	m.nc.decode_graph_captured[1] = true
	m.nc.verify_graph_captured[1] = true
	// On CPU (no CUDA), ensure_nemochonk_dsa_slot_cap must fail on malloc after
	// invalidating captured decode/verify graphs up front before touching old pointers.
	mut failed := false
	m.ensure_nemochonk_dsa_slot_cap(0, 8) or { failed = true }
	assert failed
	assert m.nc.decode_graph_captured.len == 0
	assert m.nc.verify_graph_captured.len == 0
}
