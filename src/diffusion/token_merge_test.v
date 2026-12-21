// Scope: Bipartite cosine token consolidation and exact length/duplicate unmerging.
// Targets: build_bipartite_merge_map, unmerge_tokens_f32.
// Invariants: ratio==0 bit-exact identity, ratio in [0.0, 0.7] validated, keep+src==orig_len, exact duplicate reconstruction, non-finite/corrupt map rejection.
// Edge cases: empty/single-token sequences, ratio > 0.5 multi-round path compression, zero vectors, distinct orthogonal tokens.
module diffusion

import math

fn test_bipartite_merge_identity_and_edge_cases() {
	tokens := [
		f32(1.0),
		0.0,
		0.0,
		f32(0.0),
		1.0,
		0.0,
		f32(0.0),
		0.0,
		1.0,
		f32(1.0),
		1.0,
		0.0,
	]
	mp0, merged0 := build_bipartite_merge_map(tokens, 4, 3, 0.0) or { panic(err) }
	assert mp0.orig_len == 4 && mp0.merged_len == 4
	assert mp0.keep_indices == [0, 1, 2, 3]
	assert mp0.merge_src.len == 0 && mp0.merge_dst.len == 0
	assert merged0 == tokens
	restored0 := unmerge_tokens_f32(merged0, &mp0, 3) or { panic(err) }
	assert restored0 == tokens

	// Empty sequence.
	mpe, mergede := build_bipartite_merge_map([]f32{}, 0, 3, 0.5) or { panic(err) }
	assert mpe.orig_len == 0 && mpe.merged_len == 0 && mergede.len == 0
	assert (unmerge_tokens_f32(mergede, &mpe, 3) or { panic(err) }).len == 0

	// Single token sequence.
	mp1, merged1 := build_bipartite_merge_map([f32(2.0), 3.0], 1, 2, 0.7) or { panic(err) }
	assert mp1.orig_len == 1 && mp1.merged_len == 1 && merged1 == [f32(2.0), 3.0]
}

fn test_bipartite_merge_exact_duplicates_and_multi_round() {
	// Alternating exact duplicates so even/odd pairs match with cosine similarity 1.0.
	dup_tokens := [
		f32(1.0),
		2.0,
		3.0,
		f32(1.0),
		2.0,
		3.0,
		f32(-4.0),
		5.0,
		-6.0,
		f32(-4.0),
		5.0,
		-6.0,
		f32(0.5),
		-0.5,
		1.5,
		f32(0.5),
		-0.5,
		1.5,
	]
	mp, merged := build_bipartite_merge_map(dup_tokens, 6, 3, 0.5) or { panic(err) }
	assert mp.orig_len == 6 && mp.merged_len == 3
	assert mp.keep_indices.len == 3 && mp.merge_src.len == 3 && mp.merge_dst.len == 3
	assert merged.len == 9

	restored := unmerge_tokens_f32(merged, &mp, 3) or { panic(err) }
	assert restored.len == dup_tokens.len
	for i := 0; i < dup_tokens.len; i++ {
		assert math.abs(f64(restored[i] - dup_tokens[i])) <= 1e-6
	}

	// ratio == 0.7 with 2 distinct clusters exercises multi-round consolidation & flat path-compressed dst indices.
	mut seq10 := []f32{len: 10 * 4}
	for i := 0; i < 10; i++ {
		for d := 0; d < 4; d++ {
			seq10[i * 4 + d] = if i % 2 == 0 { f32(d + 1) } else { f32((d + 1) * -2) }
		}
	}
	mp7, merged7 := build_bipartite_merge_map(seq10, 10, 4, 0.7) or { panic(err) }
	assert mp7.orig_len == 10 && mp7.merged_len == 3
	assert mp7.keep_indices.len + mp7.merge_src.len == 10
	for dst in mp7.merge_dst {
		assert dst in mp7.keep_indices
	}
	restored7 := unmerge_tokens_f32(merged7, &mp7, 4) or { panic(err) }
	assert restored7.len == seq10.len
	for v in restored7 {
		assert !math.is_nan(f64(v)) && !math.is_inf(f64(v), 0)
	}

	// Distinct near-duplicate pair merges before orthogonal tokens.
	clustered := [
		f32(1.0),
		0.0,
		0.0,
		0.0, // 0: cluster A
		f32(0.99),
		0.01,
		0.0,
		0.0, // 1: near-duplicate of 0
		f32(0.0),
		1.0,
		0.0,
		0.0, // 2: orthogonal B
		f32(0.0),
		0.0,
		1.0,
		0.0, // 3: orthogonal C
	]
	mpc, mergedc := build_bipartite_merge_map(clustered, 4, 4, 0.25) or { panic(err) }
	assert mpc.merged_len == 3 && mpc.merge_src.len == 1
	assert (mpc.merge_src[0] == 0 && mpc.merge_dst[0] == 1) || (mpc.merge_src[0] == 1 && mpc.merge_dst[0] == 0)
	restoredc := unmerge_tokens_f32(mergedc, &mpc, 4) or { panic(err) }
	for v in restoredc {
		assert !math.is_nan(f64(v)) && !math.is_inf(f64(v), 0)
	}
}

fn test_bipartite_merge_guards_and_corrupt_map_reject() {
	tokens := [f32(1.0), 0.0, 0.0, 1.0]
	if _, _ := build_bipartite_merge_map(tokens, 2, 2, -0.01) {
		assert false
	}
	if _, _ := build_bipartite_merge_map(tokens, 2, 2, 0.71) {
		assert false
	}
	if _, _ := build_bipartite_merge_map(tokens, 2, 2, f32(math.nan())) {
		assert false
	}
	if _, _ := build_bipartite_merge_map([f32(math.inf(1)), 0.0], 1, 2, 0.5) {
		assert false
	}
	if _, _ := build_bipartite_merge_map(tokens, 3, 2, 0.5) {
		assert false
	}

	// Corrupt map rejected by unmerge_tokens_f32.
	bad_mp := TokenMergeMap{
		keep_indices: [0]
		merge_src:    [1]
		merge_dst:    [1] // destination not in keep_indices
		orig_len:     2
		merged_len:   1
	}
	if _ := unmerge_tokens_f32([f32(1.0), 2.0], &bad_mp, 2) {
		assert false
	}
	// Zero-vector tokens must not divide by zero in cosine norm.
	z_toks := [f32(0.0), 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0]
	mpz, mergedz := build_bipartite_merge_map(z_toks, 4, 2, 0.5) or { panic(err) }
	for v in mergedz {
		assert !math.is_nan(f64(v)) && !math.is_inf(f64(v), 0)
	}
	assert mpz.keep_indices.len + mpz.merge_src.len == 4
	if _, _ := build_bipartite_merge_map(tokens, 2, 0, 0.5) {
		assert false
	}
	bad_dup_keep := TokenMergeMap{
		keep_indices: [0, 0]
		merge_src:    []int{}
		merge_dst:    []int{}
		orig_len:     2
		merged_len:   2
	}
	if _ := unmerge_tokens_f32(tokens, &bad_dup_keep, 2) {
		assert false
	}
	bad_src_len := TokenMergeMap{
		keep_indices: [0]
		merge_src:    [1]
		merge_dst:    []int{}
		orig_len:     2
		merged_len:   1
	}
	if _ := unmerge_tokens_f32([f32(1.0), 2.0], &bad_src_len, 2) {
		assert false
	}
}
