module runtime

// checked_add_u64 returns a + b or an error on unsigned 64-bit overflow.
pub fn checked_add_u64(a u64, b u64) !u64 {
	if a > ~u64(0) - b {
		return error('u64 add overflow: ${a} + ${b}')
	}
	return a + b
}

// checked_mul_u64 returns a * b or an error on unsigned 64-bit overflow.
pub fn checked_mul_u64(a u64, b u64) !u64 {
	if a != 0 && b > ~u64(0) / a {
		return error('u64 mul overflow: ${a} * ${b}')
	}
	return a * b
}

// checked_align_up_u64 rounds v up to a power-of-2 alignment or returns an error
// when align is zero, not a power of 2, or rounding would overflow u64.
pub fn checked_align_up_u64(v u64, align u64) !u64 {
	if align == 0 {
		return error('align_up requires align > 0, got 0')
	}
	if (align & (align - 1)) != 0 {
		return error('align_up requires power-of-2 align, got ${align}')
	}
	mask := align - 1
	if v > ~u64(0) - mask {
		return error('u64 align_up overflow: ${v} (align=${align})')
	}
	return (v + mask) & ~mask
}

// compute_hc_int8_headroom computes the HC INT8 slab headroom using checked u64 math.
fn compute_hc_int8_headroom(hidden_dim int, hc_mult int, hc_lowrank int, n_hc_layers u64, n_mtp u64) !u64 {
	if hidden_dim < 0 || hc_mult < 0 || hc_lowrank < 0 {
		return error('hc_int8_headroom requires non-negative dims (${hidden_dim}, ${hc_mult}, ${hc_lowrank})')
	}
	k_hc := checked_mul_u64(u64(hc_mult), u64(hidden_dim))!
	num_groups := checked_add_u64(k_hc, 127)! / 128
	lr_u := u64(hc_lowrank)
	mult_u := u64(hc_mult)
	down_i8_sz := checked_align_up_u64(checked_mul_u64(lr_u, k_hc)!, 256)!
	down_sc_sz := checked_align_up_u64(checked_mul_u64(checked_mul_u64(lr_u, num_groups)!, 2)!, 256)!
	up_i8_sz := checked_align_up_u64(checked_mul_u64(k_hc, lr_u)!, 256)!
	up_sc_sz := checked_align_up_u64(checked_mul_u64(k_hc, 2)!, 256)!
	inj_i8_sz := checked_align_up_u64(checked_mul_u64(mult_u, k_hc)!, 256)!
	inj_sc_sz := checked_align_up_u64(checked_mul_u64(checked_mul_u64(mult_u, num_groups)!, 2)!, 256)!
	i4_extra_sz := if hidden_dim == 2560 && hc_mult == 4 && hc_lowrank == 320 {
		e0 := checked_align_up_u64(checked_mul_u64(lr_u, k_hc / 2)!, 256)!
		e1 := checked_align_up_u64(checked_mul_u64(lr_u, 16)!, 256)!
		e2 := checked_align_up_u64(checked_mul_u64(k_hc, lr_u)! / 2, 256)!
		e3 := checked_align_up_u64(checked_mul_u64(k_hc, 2)!, 256)!
		checked_add_u64(checked_add_u64(e0, e1)!, checked_add_u64(e2, e3)!)!
	} else {
		u64(0)
	}
	collapse_sz := checked_add_u64(checked_add_u64(down_i8_sz, down_sc_sz)!,
		checked_add_u64(up_i8_sz, up_sc_sz)!)!
	full_blk_sz := checked_add_u64(checked_add_u64(collapse_sz,
		checked_add_u64(inj_i8_sz, inj_sc_sz)!)!, i4_extra_sz)!
	hc_layers_total := checked_add_u64(n_hc_layers, n_mtp)!
	part1 := checked_mul_u64(checked_mul_u64(hc_layers_total, 2)!, full_blk_sz)!
	part2 := checked_mul_u64(checked_add_u64(n_mtp, 1)!, collapse_sz)!
	return checked_add_u64(part1, part2)!
}
