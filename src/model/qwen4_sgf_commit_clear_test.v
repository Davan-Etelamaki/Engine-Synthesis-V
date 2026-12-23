// Scope: SGF slot delta state is reset at every speculative-verify commit/rollback boundary.
// Targets: commit_or_replay_proj_keep_slot, replay_proj_keep_many_slots, commit_tree_verify_slot,
//          commit_ple_verify_slot_offset, commit_verify_state_slot, commit_tree_verify_state_slot.
// Invariants: a commit/rollback clears sgf_last_pos for every participating slot (so the next
//             chunk starts at delta 0 instead of a stale negative delta) for both qwen4 and
//             nemochonk, and never touches unrelated slots. Host-only; no GPU work.

module model

import loader

fn sgf_commit_test_model(family ArchFamily) Qwen4ExpModel {
	return Qwen4ExpModel{
		device_arena: loader.DeviceArena{
			dry_run: true
		}
		active_arch:  ArchFamilyDescriptor{
			family: family
		}
	}
}

fn sgf_commit_seed(mut m Qwen4ExpModel, layers []int, slots []int) {
	for slot in slots {
		for layer in layers {
			m.aqua_state.sgf_last_pos[sgf_rerope_key(layer, slot)] = 100 + layer * 7 + slot
		}
	}
}

fn sgf_commit_slot_cleared(m &Qwen4ExpModel, layers []int, slot int) bool {
	for layer in layers {
		if sgf_rerope_key(layer, slot) in m.aqua_state.sgf_last_pos {
			return false
		}
	}
	return true
}

fn test_sgf_cleared_commit_or_replay_proj_keep_slot() {
	layers := [0, 5]
	for fam in [ArchFamily.qwen4_exp, ArchFamily.nemochonk] {
		mut m := sgf_commit_test_model(fam)
		sgf_commit_seed(mut m, layers, [1, 2])
		m.commit_or_replay_proj_keep_slot(1, 3, false)!
		assert sgf_commit_slot_cleared(&m, layers, 1), 'partial commit must clear SGF slot 1'
		assert m.aqua_state.sgf_last_pos[sgf_rerope_key(0, 2)] == 102, 'unrelated slot 2 must keep SGF state'
	}
}

fn test_sgf_cleared_replay_proj_keep_many_slots() {
	layers := [0, 2]
	for fam in [ArchFamily.qwen4_exp, ArchFamily.nemochonk] {
		mut m := sgf_commit_test_model(fam)
		sgf_commit_seed(mut m, layers, [3, 7, 9])
		m.replay_proj_keep_many_slots([i32(3), i32(7)], [i32(1), i32(2)], 2)!
		assert sgf_commit_slot_cleared(&m, layers, 3), 'batch commit must clear SGF slot 3'
		assert sgf_commit_slot_cleared(&m, layers, 7), 'batch commit must clear SGF slot 7'
		assert m.aqua_state.sgf_last_pos[sgf_rerope_key(0, 9)] == 109, 'unrelated slot 9 must keep SGF state'
	}
}

fn test_sgf_cleared_commit_tree_verify_slots() {
	layers := [0, 4]
	for fam in [ArchFamily.qwen4_exp, ArchFamily.nemochonk] {
		mut m := sgf_commit_test_model(fam)
		sgf_commit_seed(mut m, layers, [1, 2])
		m.commit_tree_verify_slot(1, [i32(0)])!
		assert sgf_commit_slot_cleared(&m, layers, 1), 'tree commit must clear SGF slot 1'
		mut m2 := sgf_commit_test_model(fam)
		sgf_commit_seed(mut m2, layers, [1, 2])
		m2.commit_tree_verify_state_slot(1, 0, [i32(0)])!
		assert sgf_commit_slot_cleared(&m2, layers, 1), 'tree state commit must clear SGF slot 1'
		assert m2.aqua_state.sgf_last_pos[sgf_rerope_key(0, 2)] == 102, 'unrelated slot 2 must keep SGF state'
	}
}

fn test_sgf_cleared_commit_ple_and_state_verify_slots() {
	layers := [0, 3]
	for fam in [ArchFamily.qwen4_exp, ArchFamily.nemochonk] {
		mut m := sgf_commit_test_model(fam)
		sgf_commit_seed(mut m, layers, [1, 2])
		m.commit_ple_verify_slot(1, 1, 0, [u32(7)])!
		assert sgf_commit_slot_cleared(&m, layers, 1), 'PLE verify commit must clear SGF slot 1'
		mut m2 := sgf_commit_test_model(fam)
		sgf_commit_seed(mut m2, layers, [1, 2])
		m2.commit_verify_state_slot(1, 1, 0, [u32(7)])!
		assert sgf_commit_slot_cleared(&m2, layers, 1), 'state verify commit must clear SGF slot 1'
		assert m2.aqua_state.sgf_last_pos[sgf_rerope_key(0, 2)] == 102, 'unrelated slot 2 must keep SGF state'
	}
}
