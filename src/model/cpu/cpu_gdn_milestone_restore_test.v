// CPU GDN milestone restore fail-closed regression tests.
//
// Scope & shapes:
//   - 4-element conv state and 3-element recurrent state, stride 8, target positions 1 and 9.
//   - Covers exact-prefix success, older-ancestor checkpoint, mismatched branch hash, missing hash, and missing checkpoint.
//
// Targets:
//   - Production cpu_plan_gdn_milestone_restore validation and error text.
//
// Invariants:
//   - pos > 0 restores only an exact pos-1 checkpoint whose prefix_hash matches the current branch.
//   - Older-ancestor/mismatched/missing cases return hard errors and never mutate/clear checkpoints or zero state.
module cpu

import kv.codecs

fn gdn_restore_error_text(pos int, tbl &codecs.GdnRadixMilestoneTable, hashes map[int]u64) string {
	cpu_plan_gdn_milestone_restore(pos, tbl, hashes) or { return '${err}' }
	return ''
}

fn test_gdn_milestone_restore_exact_prefix_success() {
	mut tbl := codecs.new_gdn_radix_milestone_table(4, 3, 8) or {
		panic('new_gdn_radix_milestone_table failed: ${err}')
	}
	conv0 := [f32(0.25), -0.5, 0.75, 1.0]
	ssm0 := [f32(0.125), -0.25, 0.5]
	conv8 := [f32(-0.75), 0.5, 0.25, -1.0]
	ssm8 := [f32(0.625), 0.125, -0.5]
	tbl.record_milestone(0, u64(0x1111), conv0, ssm0) or {
		panic('record milestone 0 failed: ${err}')
	}
	tbl.record_milestone(8, u64(0x2222), conv8, ssm8) or {
		panic('record milestone 8 failed: ${err}')
	}
	mut hashes := map[int]u64{}
	hashes[0] = u64(0x1111)
	hashes[8] = u64(0x2222)
	plan := cpu_plan_gdn_milestone_restore(9, &tbl, hashes) or {
		panic('exact prefix restore failed: ${err}')
	}
	assert plan.milestone_pos == 8
	assert plan.checkpoint.prefix_hash == u64(0x2222)
	assert plan.checkpoint.conv_state == conv8
	assert plan.checkpoint.recurrent_state == ssm8
}

fn test_gdn_milestone_restore_older_ancestor_errors() {
	mut tbl := codecs.new_gdn_radix_milestone_table(4, 3, 8) or {
		panic('new_gdn_radix_milestone_table failed: ${err}')
	}
	conv0 := [f32(1.0), 2.0, 3.0, 4.0]
	ssm0 := [f32(5.0), 6.0, 7.0]
	tbl.record_milestone(0, u64(0x1111), conv0, ssm0) or {
		panic('record milestone 0 failed: ${err}')
	}
	mut hashes := map[int]u64{}
	hashes[0] = u64(0x1111)
	err_text := gdn_restore_error_text(9, &tbl, hashes)
	assert err_text.contains('older ancestor')
	assert tbl.checkpoints.len == 1
}

fn test_gdn_milestone_restore_mismatched_hash_errors() {
	mut tbl := codecs.new_gdn_radix_milestone_table(4, 3, 8) or {
		panic('new_gdn_radix_milestone_table failed: ${err}')
	}
	tbl.record_milestone(0, u64(0x1111), [f32(1.0), 2.0, 3.0, 4.0], [f32(5.0), 6.0, 7.0]) or {
		panic('record milestone 0 failed: ${err}')
	}
	tbl.record_milestone(8, u64(0x2222), [f32(2.0), 3.0, 4.0, 5.0], [f32(6.0), 7.0, 8.0]) or {
		panic('record milestone 8 failed: ${err}')
	}
	mut hashes := map[int]u64{}
	hashes[0] = u64(0x1111)
	hashes[8] = u64(0x9999)
	err_text := gdn_restore_error_text(9, &tbl, hashes)
	assert err_text.contains('prefix hash mismatch')
	assert tbl.checkpoints.len == 2
}

fn test_gdn_milestone_restore_missing_checkpoint_and_hash_error() {
	mut empty_tbl := codecs.new_gdn_radix_milestone_table(4, 3, 8) or {
		panic('new_gdn_radix_milestone_table failed: ${err}')
	}
	mut hashes := map[int]u64{}
	hashes[8] = u64(0x2222)
	missing_text := gdn_restore_error_text(9, &empty_tbl, hashes)
	assert missing_text.contains('missing checkpoint')
	assert empty_tbl.checkpoints.len == 0

	mut tbl := codecs.new_gdn_radix_milestone_table(4, 3, 8) or {
		panic('new_gdn_radix_milestone_table failed: ${err}')
	}
	tbl.record_milestone(8, u64(0x2222), [f32(1.0), 2.0, 3.0, 4.0], [f32(5.0), 6.0, 7.0]) or {
		panic('record milestone 8 failed: ${err}')
	}
	mut missing_hash_hashes := map[int]u64{}
	assert 8 !in missing_hash_hashes
	err_text := gdn_restore_error_text(9, &tbl, missing_hash_hashes)
	assert err_text.contains('missing branch hash')
	assert tbl.checkpoints.len == 1
}
