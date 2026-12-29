// Scope: Exhaustive equivalence proof for Level-2 Ordered Hashing pair-merge lookup.
// Targets: tokenizer ordered-hashing open-addressed table and probe-chain early exit.
// Invariants: matches reference map lookup across dense prefix overflow and missing keys.
module tokenizer

fn test_ordered_hashing_exhaustive_equivalence_and_early_exit() {
	// Use a small dense_prefix=16 so almost all test pairs land in the Level-2
	// Ordered Hashing open-addressed table, exercising probe-chain sorting and early exit.
	mut entries := []PairMergeEntry{}
	mut ref_map := map[u64]u32{}

	// Insert 600 pairs across both dense (<16) and sparse (>=16) regions with
	// non-monotonic keys to force out-of-order insertions and displacement swaps.
	mut rank := u32(1)
	for i := 0; i < 600; i++ {
		a := u32(16 + ((i * 37) % 120))
		b := u32(16 + ((i * 53 + 7) % 120))
		key := (u64(a) << pair_id_bits) | u64(b)
		if key in ref_map {
			continue
		}
		ref_map[key] = rank
		entries << PairMergeEntry{
			left:      a
			right:     b
			rank:      rank
			merged_id: u32(10000) + rank
		}
		rank++
	}
	// Also include dense-prefix pairs and duplicate-key lower-rank update.
	entries << PairMergeEntry{
		left:      3
		right:     7
		rank:      50
		merged_id: 20050
	}
	entries << PairMergeEntry{
		left:      3
		right:     7
		rank:      12
		merged_id: 20012
	}
	ref_map[(u64(3) << pair_id_bits) | u64(7)] = 12

	tbl := new_pair_rank_table_with_dense(entries, 16) or { panic(err) }

	// 1. Every inserted key must be found with its exact minimum rank.
	for k, expected_rank in ref_map {
		a := u32(k >> pair_id_bits)
		b := u32(k & pair_id_mask)
		got := tbl.lookup_rank(a, b)
		assert got == expected_rank, 'mismatch for (${a}, ${b}): got=${got} want=${expected_rank}'
	}

	// 2. Exhaustive probe over uninserted keys, explicitly counting keys that
	// hit the Ordered Hashing early-exit condition `(slot >> pair_id_bits) > key`.
	mut early_exit_hits := 0
	for a := u32(16); a < 140; a++ {
		for b := u32(16); b < 140; b++ {
			key := (u64(a) << pair_id_bits) | u64(b)
			expected := ref_map[key] or { pair_rank_none }
			got := tbl.lookup_rank(a, b)
			assert got == expected, 'lookup mismatch for (${a}, ${b}): got=${got} want=${expected}'
			if expected == pair_rank_none {
				init_idx := (key * pair_fib_mult) >> tbl.slot_shift
				slot := tbl.slots[init_idx]
				if slot != pair_slot_empty && (slot >> pair_id_bits) > key {
					early_exit_hits++
				}
			}
		}
	}
	// Prove the early-exit branch was actually exercised, not vacuously skipped.
	assert early_exit_hits > 0
}
