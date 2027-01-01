// Scope: In-place PleTable Markov transition counting, top-4 ranking, clone isolation, saturation, and bounded eviction.
// Targets: update_markov, predict_top4.
// Invariants: Exact transition counts and deterministic top-4 ranking without map cloning; predict_top4 returns an isolated clone; counters saturate at u32 max; keys and successors remain bounded with deterministic tie-breaking.
module ple

import sync

fn test_ple_table_markov_in_place_counts_top4_and_eviction() {
	mut pt := PleTable{
		markov_active: true
		state_mu:      sync.new_mutex()
		markov_counts: map[u32]map[u32]u32{}
		markov_top:    map[u32][]u32{}
	}
	// Record exact transition frequencies for prev_tok=7:
	// 30 -> 4, 10 -> 3, 20 -> 3, 50 -> 2, 40 -> 1.
	for _ in 0 .. 4 {
		pt.update_markov(7, 30)
	}
	for _ in 0 .. 3 {
		pt.update_markov(7, 20)
		pt.update_markov(7, 10)
	}
	for _ in 0 .. 2 {
		pt.update_markov(7, 50)
	}
	pt.update_markov(7, 40)

	assert pt.markov_counts[7][30] == u32(4)
	assert pt.markov_counts[7][10] == u32(3)
	assert pt.markov_counts[7][20] == u32(3)
	assert pt.markov_counts[7][50] == u32(2)
	assert pt.markov_counts[7][40] == u32(1)
	// Tie between 10 and 20 breaks deterministically by lower token ID first.
	mut got_top := pt.predict_top4(7)
	assert got_top == [u32(30), u32(10), u32(20), u32(50)]
	// Mutating returned slice must not mutate internal markov_top.
	got_top[0] = 99999
	assert pt.predict_top4(7) == [u32(30), u32(10), u32(20), u32(50)]

	// Fill to markov_max_succ_per_key (64), adding two tied min-count=1 successors (40 and 35):
	// deterministic tie-break evicts lowest token ID (35) first, then 40.
	pt.update_markov(7, 35)
	for s := u32(100); s < u32(159); s++ {
		pt.update_markov(7, s)
		pt.update_markov(7, s)
	}
	assert pt.markov_counts[7].len == markov_max_succ_per_key
	assert u32(35) !in pt.markov_counts[7]
	assert u32(40) in pt.markov_counts[7]
	pt.update_markov(7, 160)
	assert pt.markov_counts[7].len == markov_max_succ_per_key
	assert u32(40) !in pt.markov_counts[7]
	assert pt.markov_counts[7][30] == u32(4)
	assert pt.predict_top4(7) == [u32(30), u32(10), u32(20), u32(50)]

	// Counter saturation at u32(0xffffffff) must not wrap to 0.
	pt.markov_counts[7][30] = u32(0xffffffff)
	pt.update_markov(7, 30)
	assert pt.markov_counts[7][30] == u32(0xffffffff)

	// markov_max_keys (4096) cap evicts cleanly when exceeded.
	mut cap_pt := PleTable{
		markov_active: true
		state_mu:      sync.new_mutex()
		markov_counts: map[u32]map[u32]u32{}
		markov_top:    map[u32][]u32{}
	}
	for k := u32(0); k < u32(markov_max_keys + 4); k++ {
		cap_pt.update_markov(k, k + 1)
	}
	assert cap_pt.markov_counts.len == markov_max_keys
	assert cap_pt.markov_top.len == markov_max_keys

	// Inactive toggle preserves pre-populated state without mutating it.
	mut toggled := PleTable{
		markov_active: false
		state_mu:      sync.new_mutex()
		markov_counts: {
			u32(9): {
				u32(10): u32(3)
			}
		}
		markov_top:    {
			u32(9): [u32(10)]
		}
	}
	toggled.update_markov(9, 10)
	toggled.update_markov(9, 11)
	assert toggled.markov_counts[9][10] == u32(3)
	assert u32(11) !in toggled.markov_counts[9]
	assert toggled.predict_top4(9) == [u32(10)]
}

fn test_ple_fitq_shard_bounds_and_prefix() {
	mut pt := PleTable{
		fitq_backed:        true
		fitq_rows:          []u8{len: 24, init: u8(0x3c)}
		fitq_shard_offsets: [u64(0), u64(12)]
		shards:             [
			PleShardLoc{
				name:      's0'
				offset:    0
				length:    12
				num_rows:  3
				row_words: 2
			},
			PleShardLoc{
				name:      's1'
				offset:    12
				length:    12
				num_rows:  3
				row_words: 2
			},
		]
		row_bytes:          4
		row_words:          2
		rows_per_shard:     3
		total_rows:         6
		metadata_loaded:    true
		ple_prefix:         'model.ple'
	}
	assert pt.fitq_row_in_shard_bounds(0, 0, 4)
	assert pt.fitq_row_in_shard_bounds(0, 8, 4)
	assert !pt.fitq_row_in_shard_bounds(0, 10, 4)
	assert pt.fitq_row_in_shard_bounds(1, 12, 4)
	assert pt.fitq_row_in_shard_bounds(1, 20, 4)
	assert !pt.fitq_row_in_shard_bounds(1, 22, 4)
	assert !pt.fitq_row_in_shard_bounds(1, 8, 4)
	assert !pt.fitq_row_in_shard_bounds(-1, 0, 4)
	assert !pt.fitq_row_in_shard_bounds(2, 0, 4)

	p0 := pt.shard_row_ptr(0, unsafe { nil }, 0) or { panic('expected row 0') }
	p3 := pt.shard_row_ptr(3, unsafe { nil }, 0) or { panic('expected row 3') }
	assert u64(p0) == u64(pt.fitq_rows.data)
	assert u64(p3) == u64(pt.fitq_rows.data) + 12

	// Corrupted next-shard offset blocks row 2 (offset 8, len 4 -> 12 > 10) from crossing shard boundary.
	pt.fitq_shard_offsets = [u64(0), u64(10)]
	assert pt.shard_row_ptr(2, unsafe { nil }, 0) == none

	// Length mismatch between fitq_shard_offsets and shards fails closed.
	pt.fitq_shard_offsets = [u64(0)]
	assert !pt.fitq_row_in_shard_bounds(0, 0, 4)
	assert pt.shard_row_ptr(0, unsafe { nil }, 0) == none
}
