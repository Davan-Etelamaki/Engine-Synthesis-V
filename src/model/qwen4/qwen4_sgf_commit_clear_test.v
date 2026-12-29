// Scope: SGF slot delta state is reset at every speculative-verify commit/rollback boundary.
// Targets: commit_or_replay_proj_keep_slot, replay_proj_keep_many_slots, commit_tree_verify_slot,
//          commit_ple_verify_slot_offset, commit_verify_state_slot, commit_tree_verify_state_slot.
// Invariants: a commit/rollback clears sgf_last_pos for every participating slot (so the next
//             chunk starts at delta 0 instead of a stale negative delta) for both qwen4 and
//             nemochonk, and never touches unrelated slots. Host-only; no GPU work.

module qwen4

import loader.runtime
import model.qwen4.infra
import model.qwen4.runtime as q4rt

fn sgf_commit_test_model(family infra.ArchFamily) Qwen4ExpModel {
	mut ar := &q4rt.Qwen4Arenas{}
	mut wl := &q4rt.Qwen4WeightLoader{
		arenas: ar
	}
	mut sb := &q4rt.Qwen4SlotBank{
		arenas: ar
	}
	sb.clear_sgf_slot_cb = fn [mut wl] (s int) {
		wl.clear_sgf_slot_state(s)
	}
	sb.nc_hooks = infra.NcSlotHooks{
		is_loaded:          fn () bool { return false }
		max_slots:          fn () int { return 0 }
		stage_valid_lens:   fn () (int, int) { return 0, 0 }
		is_slot_staged:     fn (_ int) bool { return false }
		is_slot_strided:    fn (_ int) bool { return false }
		saved_dsa_kv_len:   fn (_ int) int { return 0 }
		commit_verify_slot: fn (_ int, _ int, _ int) ! {}
	}
	return Qwen4ExpModel{
		arenas:        ar
		weight_loader: wl
		slot_bank:     sb
		device_arena:  runtime.DeviceArena{
			dry_run: true
		}
		active_arch:   infra.ArchFamilyDescriptor{
			family: family
		}
	}
}

fn sgf_commit_seed(mut m Qwen4ExpModel, layers []int, slots []int) {
	for slot in slots {
		for layer in layers {
			m.weight_loader.aqua_state.sgf_last_pos[q4rt.sgf_rerope_key(layer, slot)] = 100 + layer * 7 + slot
		}
	}
}

fn sgf_commit_slot_cleared(m &Qwen4ExpModel, layers []int, slot int) bool {
	for layer in layers {
		if q4rt.sgf_rerope_key(layer, slot) in m.weight_loader.aqua_state.sgf_last_pos {
			return false
		}
	}
	return true
}

fn test_sgf_cleared_commit_or_replay_proj_keep_slot() {
	layers := [0, 5]
	for fam in [infra.ArchFamily.qwen4_exp, infra.ArchFamily.nemochonk] {
		mut m := sgf_commit_test_model(fam)
		sgf_commit_seed(mut m, layers, [1, 2])
		m.commit_or_replay_proj_keep_slot(1, 3, false)!
		assert sgf_commit_slot_cleared(&m, layers, 1), 'partial commit must clear SGF slot 1'
		assert m.weight_loader.aqua_state.sgf_last_pos[q4rt.sgf_rerope_key(0, 2)] == 102, 'unrelated slot 2 must keep SGF state'
	}
}

fn test_sgf_cleared_replay_proj_keep_many_slots() {
	layers := [0, 2]
	for fam in [infra.ArchFamily.qwen4_exp, infra.ArchFamily.nemochonk] {
		mut m := sgf_commit_test_model(fam)
		sgf_commit_seed(mut m, layers, [3, 7, 9])
		m.replay_proj_keep_many_slots([i32(3), i32(7)], [i32(1), i32(2)], 2)!
		assert sgf_commit_slot_cleared(&m, layers, 3), 'batch commit must clear SGF slot 3'
		assert sgf_commit_slot_cleared(&m, layers, 7), 'batch commit must clear SGF slot 7'
		assert m.weight_loader.aqua_state.sgf_last_pos[q4rt.sgf_rerope_key(0, 9)] == 109, 'unrelated slot 9 must keep SGF state'
	}
}

fn test_sgf_cleared_commit_tree_verify_slots() {
	layers := [0, 4]
	for fam in [infra.ArchFamily.qwen4_exp, infra.ArchFamily.nemochonk] {
		mut m := sgf_commit_test_model(fam)
		sgf_commit_seed(mut m, layers, [1, 2])
		m.sync_to_arenas()
		m.slot_bank.commit_tree_verify_slot(1, [i32(0)])!
		m.sync_from_arenas()
		assert sgf_commit_slot_cleared(&m, layers, 1), 'tree commit must clear SGF slot 1'
		mut m2 := sgf_commit_test_model(fam)
		sgf_commit_seed(mut m2, layers, [1, 2])
		m2.sync_to_arenas()
		m2.slot_bank.commit_tree_verify_state_slot(1, 0, [i32(0)])!
		m2.sync_from_arenas()
		assert sgf_commit_slot_cleared(&m2, layers, 1), 'tree state commit must clear SGF slot 1'
		assert m2.weight_loader.aqua_state.sgf_last_pos[q4rt.sgf_rerope_key(0, 2)] == 102, 'unrelated slot 2 must keep SGF state'
	}
}

fn test_sgf_cleared_commit_ple_and_state_verify_slots() {
	layers := [0, 3]
	for fam in [infra.ArchFamily.qwen4_exp, infra.ArchFamily.nemochonk] {
		mut m := sgf_commit_test_model(fam)
		sgf_commit_seed(mut m, layers, [1, 2])
		m.commit_ple_verify_slot(1, 1, 0, [u32(7)])!
		assert sgf_commit_slot_cleared(&m, layers, 1), 'PLE verify commit must clear SGF slot 1'
		mut m2 := sgf_commit_test_model(fam)
		sgf_commit_seed(mut m2, layers, [1, 2])
		m2.commit_verify_state_slot(1, 1, 0, [u32(7)])!
		assert sgf_commit_slot_cleared(&m2, layers, 1), 'state verify commit must clear SGF slot 1'
		assert m2.weight_loader.aqua_state.sgf_last_pos[q4rt.sgf_rerope_key(0, 2)] == 102, 'unrelated slot 2 must keep SGF state'
	}
}
