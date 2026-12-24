module diffusion

import math

// TokenMergeMap records exact kept indices and source->destination pairs for token consolidation.
pub struct TokenMergeMap {
pub:
	keep_indices []int
	merge_src    []int
	merge_dst    []int
	orig_len     int
	merged_len   int
}

struct MergeCandidate {
	src_pos int
	dst_pos int
	score   f64
}

fn cosine_sim_rows_f64(a []f32, a_off int, b []f32, b_off int, dim int) f64 {
	mut dot := f64(0.0)
	mut na := f64(0.0)
	mut nb := f64(0.0)
	for d := 0; d < dim; d++ {
		va := f64(a[a_off + d])
		vb := f64(b[b_off + d])
		dot += va * vb
		na += va * va
		nb += vb * vb
	}
	if na == 0.0 && nb == 0.0 {
		return 1.0
	}
	if na == 0.0 || nb == 0.0 {
		return 0.0
	}
	return dot / (math.sqrt(na) * math.sqrt(nb))
}

fn sort_candidates_desc(mut cands []MergeCandidate) {
	// Insertion sort is deterministic and fast for bounded token rounds; use comb-style shell for larger.
	mut gap := cands.len / 2
	for gap > 0 {
		for i := gap; i < cands.len; i++ {
			cur := cands[i]
			mut j := i
			for j >= gap {
				prev := cands[j - gap]
				should_swap := cur.score > prev.score
					|| (cur.score == prev.score && cur.src_pos < prev.src_pos)
				if !should_swap {
					break
				}
				cands[j] = prev
				j -= gap
			}
			cands[j] = cur
		}
		gap /= 2
	}
}

// build_bipartite_merge_map consolidates similar tokens via bipartite cosine matching
// up to ratio in [0.0, 0.7]. ratio == 0 returns bit-exact identity.
pub fn build_bipartite_merge_map(tokens []f32, seq_len int, dim int, ratio f32) !(TokenMergeMap, []f32) {
	if seq_len < 0 || dim <= 0 {
		return error('build_bipartite_merge_map: invalid dims seq_len=${seq_len} dim=${dim}')
	}
	if tokens.len != seq_len * dim {
		return error('build_bipartite_merge_map: tokens len ${tokens.len} != ${seq_len * dim}')
	}
	if !is_finite_f32(ratio) || ratio < f32(0.0) || ratio > f32(0.7) {
		return error('build_bipartite_merge_map: ratio must be finite in [0.0, 0.7], got ${ratio}')
	}
	for i, v in tokens {
		if !is_finite_f32(v) {
			return error('build_bipartite_merge_map: non-finite token value at ${i}')
		}
	}
	target_remove := int(math.floor(f64(seq_len) * f64(ratio) + 1e-6))
	if ratio == f32(0.0) || seq_len < 2 || target_remove <= 0 {
		mut keep := []int{len: seq_len}
		for i := 0; i < seq_len; i++ {
			keep[i] = i
		}
		return TokenMergeMap{
			keep_indices: keep
			merge_src:    []int{}
			merge_dst:    []int{}
			orig_len:     seq_len
			merged_len:   seq_len
		}, tokens.clone()
	}

	// Track active original indices and union sums/counts so multi-round merges (ratio > 0.5)
	// average all original tokens cleanly with flat path-compressed dst indices.
	mut active := []int{len: seq_len}
	mut sum_vecs := []f64{len: seq_len * dim}
	mut counts := []int{len: seq_len, init: 1}
	mut root_of := []int{len: seq_len}
	for i := 0; i < seq_len; i++ {
		active[i] = i
		root_of[i] = i
		off := i * dim
		for d := 0; d < dim; d++ {
			sum_vecs[off + d] = f64(tokens[off + d])
		}
	}

	mut cur_vecs := tokens.clone()
	mut dst_set := []int{cap: (active.len + 1) / 2}
	mut src_set := []int{cap: active.len / 2}
	mut cands := []MergeCandidate{cap: active.len / 2}
	mut is_removed := []bool{len: active.len}
	mut next_active := []int{cap: active.len}
	mut removed := 0
	for removed < target_remove && active.len >= 2 {
		n := active.len
		dst_set.clear()
		src_set.clear()
		for pos := 0; pos < n; pos++ {
			if pos % 2 == 0 {
				dst_set << pos
			} else {
				src_set << pos
			}
		}
		cands.clear()
		for s_pos in src_set {
			mut best_d := dst_set[0]
			mut best_sc := cosine_sim_rows_f64(cur_vecs, s_pos * dim, cur_vecs, best_d * dim, dim)
			for di := 1; di < dst_set.len; di++ {
				d_pos := dst_set[di]
				sc := cosine_sim_rows_f64(cur_vecs, s_pos * dim, cur_vecs, d_pos * dim, dim)
				if sc > best_sc {
					best_sc = sc
					best_d = d_pos
				}
			}
			cands << MergeCandidate{
				src_pos: s_pos
				dst_pos: best_d
				score:   best_sc
			}
		}
		sort_candidates_desc(mut cands)
		mut round_r := target_remove - removed
		if round_r > cands.len {
			round_r = cands.len
		}
		for pos := 0; pos < n; pos++ {
			is_removed[pos] = false
		}
		for k := 0; k < round_r; k++ {
			c := cands[k]
			src_orig := active[c.src_pos]
			dst_orig := active[c.dst_pos]
			is_removed[c.src_pos] = true
			root_of[src_orig] = dst_orig
			counts[dst_orig] += counts[src_orig]
			s_off := src_orig * dim
			d_off := dst_orig * dim
			for d := 0; d < dim; d++ {
				sum_vecs[d_off + d] += sum_vecs[s_off + d]
			}
			removed++
		}
		next_active.clear()
		for pos := 0; pos < n; pos++ {
			if !is_removed[pos] {
				next_active << active[pos]
			}
		}
		active.clear()
		for v in next_active {
			active << v
		}
		for pos, orig_idx in active {
			inv_cnt := 1.0 / f64(counts[orig_idx])
			src_off := orig_idx * dim
			dst_off := pos * dim
			for d := 0; d < dim; d++ {
				cur_vecs[dst_off + d] = f32(sum_vecs[src_off + d] * inv_cnt)
			}
		}
	}
	cur_vecs.trim(active.len * dim)

	// Path-compress every non-kept index to its surviving root in active.
	mut is_kept := []bool{len: seq_len}
	for idx in active {
		is_kept[idx] = true
	}
	mut merge_src := []int{cap: removed}
	mut merge_dst := []int{cap: removed}
	for i := 0; i < seq_len; i++ {
		if is_kept[i] {
			continue
		}
		mut r := root_of[i]
		for !is_kept[r] {
			r = root_of[r]
		}
		merge_src << i
		merge_dst << r
	}
	for i, v in cur_vecs {
		if !is_finite_f32(v) {
			return error('build_bipartite_merge_map: non-finite merged output at ${i}')
		}
	}
	return TokenMergeMap{
		keep_indices: active
		merge_src:    merge_src
		merge_dst:    merge_dst
		orig_len:     seq_len
		merged_len:   active.len
	}, cur_vecs
}

// unmerge_tokens_f32 restores merged tokens back to orig_len rows using mp.
// Identical merged tokens reconstruct identically within float precision.
pub fn unmerge_tokens_f32(merged []f32, mp &TokenMergeMap, dim int) ![]f32 {
	if mp == unsafe { nil } {
		return error('unmerge_tokens_f32: merge map is nil')
	}
	if dim <= 0 || mp.orig_len < 0 || mp.merged_len < 0 {
		return error('unmerge_tokens_f32: invalid dims dim=${dim} orig=${mp.orig_len} merged=${mp.merged_len}')
	}
	if mp.merged_len != mp.keep_indices.len {
		return error('unmerge_tokens_f32: merged_len ${mp.merged_len} != keep_indices len ${mp.keep_indices.len}')
	}
	if mp.merge_src.len != mp.merge_dst.len {
		return error('unmerge_tokens_f32: merge_src len ${mp.merge_src.len} != merge_dst len ${mp.merge_dst.len}')
	}
	if mp.merged_len + mp.merge_src.len != mp.orig_len {
		return error('unmerge_tokens_f32: kept (${mp.merged_len}) + merged (${mp.merge_src.len}) != orig_len (${mp.orig_len})')
	}
	if merged.len != mp.merged_len * dim {
		return error('unmerge_tokens_f32: merged len ${merged.len} != ${mp.merged_len * dim}')
	}
	for i, v in merged {
		if !is_finite_f32(v) {
			return error('unmerge_tokens_f32: non-finite merged value at ${i}')
		}
	}
	if mp.orig_len == 0 {
		return []f32{}
	}
	mut orig_to_row := []int{len: mp.orig_len, init: -1}
	mut filled := []bool{len: mp.orig_len}
	mut out := []f32{len: mp.orig_len * dim}
	for row, orig_idx in mp.keep_indices {
		if orig_idx < 0 || orig_idx >= mp.orig_len {
			return error('unmerge_tokens_f32: keep index ${orig_idx} out of [0, ${mp.orig_len})')
		}
		if filled[orig_idx] {
			return error('unmerge_tokens_f32: duplicate keep index ${orig_idx}')
		}
		orig_to_row[orig_idx] = row
		filled[orig_idx] = true
		copy(mut out[orig_idx * dim..(orig_idx + 1) * dim], merged[row * dim..(row + 1) * dim])
	}
	for k := 0; k < mp.merge_src.len; k++ {
		src := mp.merge_src[k]
		dst := mp.merge_dst[k]
		if src < 0 || src >= mp.orig_len || dst < 0 || dst >= mp.orig_len {
			return error('unmerge_tokens_f32: merge pair (${src}, ${dst}) out of [0, ${mp.orig_len})')
		}
		if filled[src] {
			return error('unmerge_tokens_f32: duplicate source index ${src}')
		}
		dst_row := orig_to_row[dst]
		if dst_row < 0 {
			return error('unmerge_tokens_f32: merge destination ${dst} is not in keep_indices')
		}
		filled[src] = true
		copy(mut out[src * dim..(src + 1) * dim], merged[dst_row * dim..(dst_row + 1) * dim])
	}
	return out
}

// sd_unet_self_attn_with_tome runs UNet transformer self-attention, optionally
// consolidating similar tokens via build_bipartite_merge_map before Q/K/V/MHA/O
// and restoring full sequence length via unmerge_tokens_f32 before residual add.
fn sd_unet_self_attn_with_tome(n1 []f32, hw int, ch int, blk &SdUnetTransformerBlockWeights, num_heads int, head_dim int, bp string, adapters []SdUnetLoraAdapter, active_loras []LoraUnit, tome_ratio f32) ![]f32 {
	if tome_ratio > 0.0 && hw >= 2 {
		mp, n1_m := build_bipartite_merge_map(n1, hw, ch, tome_ratio)!
		m_len := mp.merged_len
		q1 := sd_unet_linear_forward(n1_m, &blk.attn1_q, m_len, sd_unet_collect_loras(adapters,
			active_loras, '${bp}.attn1.to_q'))!
		k1 := sd_unet_linear_forward(n1_m, &blk.attn1_k, m_len, sd_unet_collect_loras(adapters,
			active_loras, '${bp}.attn1.to_k'))!
		v1 := sd_unet_linear_forward(n1_m, &blk.attn1_v, m_len, sd_unet_collect_loras(adapters,
			active_loras, '${bp}.attn1.to_v'))!
		a1 := sd_unet_mha(q1, k1, v1, m_len, m_len, num_heads, head_dim)!
		o1_m := sd_unet_linear_forward(a1, &blk.attn1_o, m_len, sd_unet_collect_loras(adapters,
			active_loras, '${bp}.attn1.to_out'))!
		return unmerge_tokens_f32(o1_m, &mp, ch)
	}
	q1 := sd_unet_linear_forward(n1, &blk.attn1_q, hw, sd_unet_collect_loras(adapters,
		active_loras, '${bp}.attn1.to_q'))!
	k1 := sd_unet_linear_forward(n1, &blk.attn1_k, hw, sd_unet_collect_loras(adapters,
		active_loras, '${bp}.attn1.to_k'))!
	v1 := sd_unet_linear_forward(n1, &blk.attn1_v, hw, sd_unet_collect_loras(adapters,
		active_loras, '${bp}.attn1.to_v'))!
	a1 := sd_unet_mha(q1, k1, v1, hw, hw, num_heads, head_dim)!
	return sd_unet_linear_forward(a1, &blk.attn1_o, hw, sd_unet_collect_loras(adapters,
		active_loras, '${bp}.attn1.to_out'))
}
