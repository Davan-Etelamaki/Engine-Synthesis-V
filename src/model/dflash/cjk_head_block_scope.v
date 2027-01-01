// Scope: Stateless per-row CJK head-block masking using immutable cached vocab config.
// Targets: apply_cached_cjk_head_block_candidates_for_prompt.
// Invariants: Zero global mutable prompt state; mixed English+CJK batches isolate per row.
module dflash

// apply_cached_cjk_head_block_candidates_for_prompt masks CJK candidate logits
// using the immutable cached vocab block config and the caller row's own
// prompt_has_cjk flag (zero global mutable prompt state).
pub fn apply_cached_cjk_head_block_candidates_for_prompt(mut row []f32, cand_ids []u32, prompt_has_cjk bool) bool {
	if prompt_has_cjk {
		return false
	}
	if row.len == 0 {
		return false
	}
	if cand_ids.len != row.len {
		return false
	}
	mut c := unsafe { model_cjk_head_block_cache }
	c.mu.@lock()
	if !c.ready {
		c.mu.unlock()
		return false
	}
	if c.blk.blocked_count == 0 {
		c.mu.unlock()
		return false
	}
	blk := c.blk
	c.mu.unlock()
	mut masked := false
	for ci, tid in cand_ids {
		id := int(tid)
		if id >= 0 && id < blk.vocab_size {
			if !blk.allowed_mask.is_allowed(id) {
				row[ci] = f32(-1e30)
				masked = true
			}
		}
	}
	return masked
}

// apply_cached_cjk_head_block_candidates_row dispatches per-row CJK head
// masking using `row_prompt_has_cjk[row_idx]` when present, falling back to
// default non-CJK prompt handling when omitted.
pub fn apply_cached_cjk_head_block_candidates_row(mut row []f32, cand_ids []u32, row_prompt_has_cjk []bool, row_idx int) bool {
	if row_idx >= 0 && row_idx < row_prompt_has_cjk.len {
		return apply_cached_cjk_head_block_candidates_for_prompt(mut row, cand_ids, row_prompt_has_cjk[row_idx])
	}
	return apply_cached_cjk_head_block_candidates(mut row, cand_ids)
}
