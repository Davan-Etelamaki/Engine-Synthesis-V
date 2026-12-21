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

pub fn braid_tier_split_conservation(total_blocks int, hbm_blocks int, ssd_blocks int) int
	requires total_blocks >= 0, total_blocks <= 65536, hbm_blocks >= 0, hbm_blocks <= 65536, ssd_blocks >= 0, ssd_blocks <= 65536, hbm_blocks + ssd_blocks <= total_blocks
	ensures result >= 0, hbm_blocks + result + ssd_blocks == total_blocks
{
	return total_blocks - hbm_blocks - ssd_blocks
}

pub fn sgf_frame_slot_bound(g_far int, g_near int, raw_pos int) int
	requires g_far >= 0, g_near >= g_far, g_near <= 1048576, raw_pos >= 0, raw_pos <= 1048576
	ensures result >= g_far, result <= g_near
{
	if raw_pos < g_far {
		return g_far
	}
	if raw_pos > g_near {
		return g_near
	}
	return raw_pos
}

pub fn aqua_2bit_packed_bytes(kv_dim int) int
	requires kv_dim >= 0, kv_dim <= 65536
	ensures result >= 0, result * 4 >= kv_dim
{
	return (kv_dim + 3) / 4
}

pub fn braid_closed_form_split_valid(total_blocks int, ram_blocks int, ssd_blocks int) int
	requires total_blocks >= 0, total_blocks <= 65536, ram_blocks >= 0, ram_blocks <= total_blocks, ssd_blocks >= 0, ssd_blocks <= total_blocks - ram_blocks
	ensures result >= 0, result <= total_blocks, result + ram_blocks + ssd_blocks == total_blocks
{
	return total_blocks - ram_blocks - ssd_blocks
}

pub fn sgf_layer_budget_bounds(layer_idx int, num_layers int, base_cap int) int
	requires layer_idx >= 0, num_layers >= 1, num_layers <= 1024, layer_idx < num_layers, base_cap >= 4, base_cap <= 4096
	ensures result >= 4, result <= base_cap
{
	half := base_cap / 2
	if layer_idx < num_layers / 4 {
		return if half > 4 { half } else { 4 }
	}
	return base_cap
}

pub fn aqua_hybrid_chain_acyclic(layer_idx int, anchor_idx int, num_layers int) int
	requires num_layers >= 1, num_layers <= 1024, anchor_idx >= 0, anchor_idx < num_layers, layer_idx >= anchor_idx, layer_idx < num_layers
	ensures result >= 0, result < num_layers, result <= layer_idx
{
	return layer_idx - anchor_idx
}

pub fn nc_meta_cap_bound(max_slots int, max_stride int) int
	requires max_slots >= 1, max_slots <= 65536, max_stride >= 1, max_stride <= 1024
	ensures result >= max_slots, result >= max_stride, result <= 65536
{
	return if max_slots >= max_stride { max_slots } else { max_stride }
}

pub fn nc_verify_slot_offset_bound(sid int, t_idx int, max_slots int) int
	requires max_slots >= 1, max_slots <= 4096, sid >= 0, sid < max_slots, t_idx >= 0, t_idx < 8
	ensures result >= 0, result < max_slots * 8, result == sid * 8 + t_idx
{
	return sid * 8 + t_idx
}

pub fn nc_gdp_conv_s_bound(gdp_k int) int
	requires gdp_k >= 0, gdp_k <= 64
	ensures result >= 1, result <= 63
{
	return if gdp_k > 1 { gdp_k - 1 } else { 3 }
}
