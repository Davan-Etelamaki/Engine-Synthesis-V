// Scope: Flat-edge suffix tree structural and branching invariants.
// Targets: SuffixTreeDrafter longest-suffix selection, confidence threshold gating, and node cap.
// Invariants: parallel array conservation, deterministic first-inserted tie-breaks, and max_nodes ceiling.
module draft

fn test_flat_edge_suffix_tree_longest_suffix_and_branching_invariants() {
	mut st := new_suffix_tree_drafter(8, 4096)

	// Ingest sequences with overlapping suffixes and controlled branch frequencies:
	// Short suffix [20, 30] is followed by 99 three times, while longer suffix [10, 20, 30]
	// is followed by 40, 50 once. Longest-suffix match MUST prefer [10, 20, 30] -> [40, 50].
	st.ingest([u32(10), 20, 30, 40, 50])
	st.ingest([u32(77), 20, 30, 99, 100])
	st.ingest([u32(78), 20, 30, 99, 100])
	st.ingest([u32(79), 20, 30, 99, 100])

	// Flat-edge parallel array conservation invariant.
	assert st.edge_tok.len == st.edge_dst.len
	assert st.edge_tok.len == st.edge_next.len
	assert st.edge_tok.len == st.nodes.len - 1

	// Longest-suffix match for [10, 20, 30] -> [40, 50].
	long_draft := st.draft([u32(10), 20, 30], 4, 0.5)
	assert long_draft == [u32(40), 50]

	// Shorter context [20, 30] -> highest-count branch [99, 100] (3/4 = 0.75 >= 0.5).
	short_draft := st.draft([u32(20), 30], 4, 0.5)
	assert short_draft == [u32(99), 100]

	// Confidence threshold invariant: 3/4 = 0.75 < 0.80 -> must refuse to draft.
	low_conf := st.draft([u32(20), 30], 4, 0.80)
	assert low_conf.len == 0

	// Branching tie-break determinism: equal counts pick lowest child_idx (first inserted).
	mut st_tie := new_suffix_tree_drafter(6, 1024)
	st_tie.ingest([u32(1), 2, 100])
	st_tie.ingest([u32(1), 2, 200])
	assert st_tie.draft([u32(1), 2], 1, 0.4) == [u32(100)]

	// Node-cap invariant: never exceed max_nodes.
	mut st_cap := new_suffix_tree_drafter(8, 12)
	st_cap.ingest([u32(1), 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15])
	assert st_cap.nodes.len <= 12
	assert st_cap.edge_tok.len == st_cap.nodes.len - 1
}
