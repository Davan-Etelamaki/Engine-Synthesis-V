module contracts

// Formal SMT-verified bounds and arithmetic contracts for core engine invariants.
// Verified statically with `v verify` (Z3 backend): zero C interop, zero loops,
// zero floating-point operations, and zero unsafe blocks.

pub fn next_replay_ladder_width(cur int, max_tokens int) int
	requires cur >= 0, max_tokens >= 1, max_tokens <= 4096
	ensures result >= 1, result <= max_tokens, result <= 1023
{
	next_w := if cur < 15 {
		15
	} else if cur < 31 {
		31
	} else if cur < 63 {
		63
	} else if cur < 127 {
		127
	} else if cur < 255 {
		255
	} else if cur < 511 {
		511
	} else {
		1023
	}
	return if next_w < max_tokens { next_w } else { max_tokens }
}

pub fn snap_replay_width_to_bucket(w int, max_tokens int) int
	requires w >= 1, max_tokens >= 1, max_tokens <= 4096
	ensures result >= 1, result <= max_tokens, result <= 1023
{
	clamped := if w < max_tokens { w } else { max_tokens }
	if max_tokens < 7 {
		return clamped
	}
	if clamped > 767 && max_tokens >= 1023 {
		return 1023
	}
	if clamped > 383 && max_tokens >= 511 {
		return 511
	}
	if clamped > 191 && max_tokens >= 255 {
		return 255
	}
	if clamped > 95 && max_tokens >= 127 {
		return 127
	}
	if clamped > 55 && max_tokens >= 63 {
		return 63
	}
	if clamped > 39 && max_tokens >= 47 {
		return 47
	}
	if clamped > 23 && max_tokens >= 31 {
		return 31
	}
	if clamped > 11 && max_tokens >= 15 {
		return 15
	}
	return 7
}

pub fn dflash2_ring_slot_index(pos0 int, eff_ctx int, idx int, ring_cap int) int
	requires ring_cap >= 1, ring_cap <= 1048576, eff_ctx >= 0, eff_ctx <= ring_cap, pos0 >= eff_ctx, pos0 <= 100000000, idx >= 0, idx < eff_ctx
	ensures result >= 0, result < ring_cap
{
	start := pos0 - eff_ctx
	linear := u32(start + idx)
	cap := u32(ring_cap)
	rem := linear % cap
	if rem >= cap {
		return 0
	}
	return int(rem)
}

pub fn clamp_dflash2_eff_ctx(ctx_len int, valid_len int, ring_cap int) int
	requires ctx_len >= 0, valid_len >= 0, ring_cap >= 1, ring_cap <= 1048576
	ensures result >= 0, result <= ctx_len, result <= valid_len, result <= ring_cap
{
	bounded_ctx := if ctx_len < valid_len { ctx_len } else { valid_len }
	return if bounded_ctx < ring_cap { bounded_ctx } else { ring_cap }
}

pub fn effective_replay_cap_bound(base_r int, hybrid_h int, n_replay int, total_rows int, batch_cap bool) int
	requires base_r >= 1, base_r <= 4096, hybrid_h >= 1, hybrid_h <= base_r, n_replay >= 0, total_rows >= 1, total_rows <= 1024
	ensures result >= hybrid_h, result <= base_r
{
	if !batch_cap || total_rows <= 1 || n_replay <= 0 || n_replay >= total_rows {
		return base_r
	}
	a := u32(u16(base_r))
	b := u32(u16(n_replay))
	c := u32(u16(total_rows))
	scaled := int((a * b) / c)
	if scaled < hybrid_h {
		return hybrid_h
	}
	return if scaled > base_r { base_r } else { scaled }
}

pub fn kv_page_index_bound(token_pos int, page_size int) int
	requires token_pos >= 0, token_pos <= 100000000, page_size >= 1, page_size <= 4096
	ensures result >= 0, result <= token_pos
{
	return token_pos / page_size
}

pub fn lm_head_chunk_rows(remaining int, chunk_cap int) int
	requires remaining >= 1, remaining <= 65536, chunk_cap >= 1, chunk_cap <= 65536
	ensures result >= 1, result <= remaining, result <= chunk_cap
{
	return if remaining < chunk_cap { remaining } else { chunk_cap }
}

pub fn clamp_template_extrap_width(want int, max_draft int) int
	requires want >= 0, want <= 4096, max_draft >= 0, max_draft <= 4096
	ensures result >= 0, result <= 1023, result <= max_draft
{
	cap := if max_draft > 1023 { 1023 } else { max_draft }
	return if want < cap { want } else { cap }
}

pub fn template_digit_buf_bound(n_digits int, pad_width int) int
	requires n_digits >= 1, n_digits <= 20, pad_width >= 0, pad_width <= 24
	ensures result >= 1, result <= 24
{
	w := if pad_width > n_digits { pad_width } else { n_digits }
	return if w > 24 { 24 } else { w }
}
