module main

struct ArchProfile {
	name                  string
	cc_major              int
	cc_minor              int
	max_warps_per_sm      int
	max_blocks_per_sm     int
	regs_per_sm           int
	max_regs_per_thread   int
	reg_alloc_unit        int
	num_smsps             int
	max_smem_per_sm       int
	smem_align            int
	reserved_smem_per_cta int
	barrier_pool_per_sm   int
	allow_qmma            bool
	allow_omma            bool
	allow_wgmma           bool
	allow_tcgen05         bool
}

struct OccupancyReport {
	arch                 string
	threads_per_block    int
	warps_per_block      int
	regs_per_thread      int
	raw_shared_bytes     int
	user_smem_bytes      int
	alloc_smem_bytes     int
	barriers_used        int
	blocks_by_warps      int
	blocks_by_blocks     int
	blocks_by_regs       int
	blocks_by_smem       int
	blocks_by_barriers   int
	active_blocks_per_sm int
	active_warps_per_sm  int
	occupancy_pct        f64
	limiting_factor      string
	next_reg_cliff       int
	next_smem_cliff      int
}

fn canonical_arch_name(raw string) string {
	s := raw.trim_space().to_lower()
	match s {
		'sm_86', '86', 'compute_86' { return 'sm_86' }
		'sm_87', '87', 'compute_87' { return 'sm_87' }
		'sm_89', '89', 'compute_89' { return 'sm_89' }
		'sm_120', '120', 'compute_120' { return 'sm_120' }
		'sm_120a', '120a', 'compute_120a' { return 'sm_120a' }
		'sm_120f', '120f', 'compute_120f' { return 'sm_120f' }
		else { return s }
	}
}

fn arch_matches_target(found string, target string) bool {
	if target == '' {
		return true
	}
	f := canonical_arch_name(found)
	t := canonical_arch_name(target)
	if f == t {
		return true
	}
	if f == 'sm_120f' || t == 'sm_120f' {
		return false
	}
	if (f == 'sm_120' && t == 'sm_120a') || (f == 'sm_120a' && t == 'sm_120') {
		return true
	}
	return false
}

fn arch_profile(arch_name string) !ArchProfile {
	norm := canonical_arch_name(arch_name)
	match norm {
		'sm_86' {
			return ArchProfile{
				name:                  'sm_86'
				cc_major:              8
				cc_minor:              6
				max_warps_per_sm:      48
				max_blocks_per_sm:     16
				regs_per_sm:           65536
				max_regs_per_thread:   255
				reg_alloc_unit:        256
				num_smsps:             4
				max_smem_per_sm:       102400
				smem_align:            128
				reserved_smem_per_cta: 0
				barrier_pool_per_sm:   0
				allow_qmma:            false
				allow_omma:            false
				allow_wgmma:           false
				allow_tcgen05:         false
			}
		}
		'sm_87' {
			return ArchProfile{
				name:                  'sm_87'
				cc_major:              8
				cc_minor:              7
				max_warps_per_sm:      48
				max_blocks_per_sm:     16
				regs_per_sm:           65536
				max_regs_per_thread:   255
				reg_alloc_unit:        256
				num_smsps:             4
				max_smem_per_sm:       167936
				smem_align:            128
				reserved_smem_per_cta: 0
				barrier_pool_per_sm:   0
				allow_qmma:            false
				allow_omma:            false
				allow_wgmma:           false
				allow_tcgen05:         false
			}
		}
		'sm_89' {
			return ArchProfile{
				name:                  'sm_89'
				cc_major:              8
				cc_minor:              9
				max_warps_per_sm:      48
				max_blocks_per_sm:     24
				regs_per_sm:           65536
				max_regs_per_thread:   255
				reg_alloc_unit:        256
				num_smsps:             4
				max_smem_per_sm:       102400
				smem_align:            128
				reserved_smem_per_cta: 0
				barrier_pool_per_sm:   0
				allow_qmma:            true
				allow_omma:            false
				allow_wgmma:           false
				allow_tcgen05:         false
			}
		}
		'sm_120', 'sm_120a', 'sm_120f' {
			return ArchProfile{
				name:                  norm
				cc_major:              12
				cc_minor:              0
				max_warps_per_sm:      48
				max_blocks_per_sm:     24
				regs_per_sm:           65536
				max_regs_per_thread:   255
				reg_alloc_unit:        256
				num_smsps:             4
				max_smem_per_sm:       102400
				smem_align:            128
				reserved_smem_per_cta: 1024
				barrier_pool_per_sm:   24
				allow_qmma:            true
				allow_omma:            true
				allow_wgmma:           false
				allow_tcgen05:         false
			}
		}
		else {
			return error('unsupported CUDA architecture: ${arch_name}')
		}
	}
}

@[inline]
fn round_up_int(val int, align int) int {
	if val <= 0 {
		return 0
	}
	if align <= 1 {
		return val
	}
	return ((val + align - 1) / align) * align
}

// On CC >= 12.0 (sm_120*), cuobjdump --dump-resource-usage SHARED already includes
// the 1,024 B hardware-reserved SMEM per CTA; subtract once to recover user SMEM.
fn normalize_user_smem(prof ArchProfile, raw_shared_bytes int) int {
	if raw_shared_bytes <= 0 {
		return 0
	}
	if prof.reserved_smem_per_cta > 0 {
		if raw_shared_bytes >= prof.reserved_smem_per_cta {
			return raw_shared_bytes - prof.reserved_smem_per_cta
		}
		return 0
	}
	return raw_shared_bytes
}

// Compute effective per-CTA SMEM footprint for occupancy: add reserved SMEM once
// and round up to the 128 B hardware allocation granularity.
fn compute_alloc_smem(prof ArchProfile, user_smem_bytes int, dynamic_smem_bytes int) int {
	u := if user_smem_bytes > 0 { user_smem_bytes } else { 0 }
	d := if dynamic_smem_bytes > 0 { dynamic_smem_bytes } else { 0 }
	total := u + d + prof.reserved_smem_per_cta
	if total <= 0 {
		return 0
	}
	return round_up_int(total, prof.smem_align)
}

fn blocks_allowed_by_regs(prof ArchProfile, regs_per_thread int, warps_per_block int) int {
	if regs_per_thread <= 0 {
		return prof.max_blocks_per_sm
	}
	if regs_per_thread > prof.max_regs_per_thread {
		return 0
	}
	regs_per_warp := round_up_int(regs_per_thread * 32, prof.reg_alloc_unit)
	if regs_per_warp <= 0 {
		return prof.max_blocks_per_sm
	}
	regs_per_smsp := prof.regs_per_sm / prof.num_smsps
	warps_per_smsp := regs_per_smsp / regs_per_warp
	max_warps_by_regs := warps_per_smsp * prof.num_smsps
	if max_warps_by_regs <= 0 {
		return 0
	}
	blocks := max_warps_by_regs / warps_per_block
	if blocks > prof.max_blocks_per_sm {
		return prof.max_blocks_per_sm
	}
	return blocks
}

fn calc_next_reg_cliff(prof ArchProfile, regs_per_thread int, warps_per_block int, cur_blocks int) int {
	max_possible_blocks := prof.max_warps_per_sm / warps_per_block
	if regs_per_thread <= 1 || cur_blocks >= max_possible_blocks || cur_blocks >= prof.max_blocks_per_sm {
		return 0
	}
	target_blocks := cur_blocks + 1
	mut r := regs_per_thread - 1
	for r >= 1 {
		if blocks_allowed_by_regs(prof, r, warps_per_block) >= target_blocks {
			return r
		}
		r--
	}
	return 0
}

fn calc_next_smem_cliff(prof ArchProfile, user_smem_bytes int, dynamic_smem_bytes int, cur_blocks int) int {
	if cur_blocks >= prof.max_blocks_per_sm || (user_smem_bytes <= 0 && dynamic_smem_bytes <= 0) {
		return 0
	}
	target_blocks := cur_blocks + 1
	max_alloc_for_target := (prof.max_smem_per_sm / target_blocks / prof.smem_align) * prof.smem_align
	budget := max_alloc_for_target - prof.reserved_smem_per_cta - dynamic_smem_bytes
	if budget <= 0 {
		return 0
	}
	if budget >= user_smem_bytes {
		return 0
	}
	return budget
}

fn compute_occupancy(prof ArchProfile, regs_per_thread int, raw_shared_bytes int, barriers_used int, threads_per_block int, dynamic_smem_bytes int) OccupancyReport {
	tpb := if threads_per_block > 0 { threads_per_block } else { 256 }
	warps_per_block := (tpb + 31) / 32
	blocks_by_warps := if warps_per_block > 0 { prof.max_warps_per_sm / warps_per_block } else { 0 }
	blocks_by_blocks := prof.max_blocks_per_sm
	blocks_by_regs := blocks_allowed_by_regs(prof, regs_per_thread, warps_per_block)

	user_smem := normalize_user_smem(prof, raw_shared_bytes)
	alloc_smem := compute_alloc_smem(prof, user_smem, dynamic_smem_bytes)
	blocks_by_smem := if alloc_smem > 0 {
		b := prof.max_smem_per_sm / alloc_smem
		if b > prof.max_blocks_per_sm { prof.max_blocks_per_sm } else { b }
	} else {
		prof.max_blocks_per_sm
	}

	blocks_by_barriers := if prof.barrier_pool_per_sm > 0 && barriers_used > 0 {
		b := prof.barrier_pool_per_sm / barriers_used
		if b > prof.max_blocks_per_sm { prof.max_blocks_per_sm } else { b }
	} else {
		prof.max_blocks_per_sm
	}

	mut active_blocks := blocks_by_blocks
	if blocks_by_warps < active_blocks {
		active_blocks = blocks_by_warps
	}
	if blocks_by_regs < active_blocks {
		active_blocks = blocks_by_regs
	}
	if blocks_by_smem < active_blocks {
		active_blocks = blocks_by_smem
	}
	if blocks_by_barriers < active_blocks {
		active_blocks = blocks_by_barriers
	}
	if active_blocks < 0 {
		active_blocks = 0
	}

	active_warps := active_blocks * warps_per_block
	occ_pct := if prof.max_warps_per_sm > 0 {
		f64(active_warps) * 100.0 / f64(prof.max_warps_per_sm)
	} else {
		0.0
	}

	// Determine primary limiting factor: prioritize resource caps (barriers, regs, smem)
	// when they actually constrain occupancy below the warp/block ceiling.
	base_cap := if blocks_by_warps < blocks_by_blocks { blocks_by_warps } else { blocks_by_blocks }
	mut limiter := if blocks_by_warps <= blocks_by_blocks { 'warps' } else { 'blocks' }
	if active_blocks < base_cap {
		if blocks_by_barriers == active_blocks && prof.barrier_pool_per_sm > 0 && barriers_used > 0 {
			limiter = 'barriers'
		} else if blocks_by_regs == active_blocks {
			limiter = 'regs'
		} else if blocks_by_smem == active_blocks {
			limiter = 'smem'
		}
	}

	next_reg := calc_next_reg_cliff(prof, regs_per_thread, warps_per_block, blocks_by_regs)
	next_smem := calc_next_smem_cliff(prof, user_smem, dynamic_smem_bytes, blocks_by_smem)

	return OccupancyReport{
		arch:                 prof.name
		threads_per_block:    tpb
		warps_per_block:      warps_per_block
		regs_per_thread:      regs_per_thread
		raw_shared_bytes:     raw_shared_bytes
		user_smem_bytes:      user_smem
		alloc_smem_bytes:     alloc_smem
		barriers_used:        barriers_used
		blocks_by_warps:      blocks_by_warps
		blocks_by_blocks:     blocks_by_blocks
		blocks_by_regs:       blocks_by_regs
		blocks_by_smem:       blocks_by_smem
		blocks_by_barriers:   blocks_by_barriers
		active_blocks_per_sm: active_blocks
		active_warps_per_sm:  active_warps
		occupancy_pct:        occ_pct
		limiting_factor:      limiter
		next_reg_cliff:       next_reg
		next_smem_cliff:      next_smem
	}
}
