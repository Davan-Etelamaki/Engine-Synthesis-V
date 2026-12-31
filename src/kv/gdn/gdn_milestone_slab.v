module gdn

import sys

fn release_slab_backing(mut s GdnMilestoneSlab) u64 {
	mut freed := u64(0)
	if s.gdn_ptr != unsafe { nil } {
		free_slab_buf(s.gdn_ptr, s.gdn_bytes, s.gdn_is_mmap)
		s.gdn_ptr, s.gdn_is_mmap = unsafe { nil }, false
		freed += s.gdn_bytes
	}
	if s.ple_ptr != unsafe { nil } {
		free_slab_buf(s.ple_ptr, s.ple_bytes, s.ple_is_mmap)
		s.ple_ptr, s.ple_is_mmap = unsafe { nil }, false
		freed += s.ple_bytes
	}
	return freed
}

fn reset_slab_meta(mut s GdnMilestoneSlab) {
	s.in_use, s.pin_count, s.id, s.seq_len, s.photon_coarse_len, s.chained_hash = false, 0, -1, 0, 0, 0
	s.slot_id_hist = []i64{}
}

fn (mut c GdnMilestoneCache) record_evicted_ckpt(ckpt_id int) {
	for c.last_evicted_ckpts.len >= gdn_max_evicted_ckpts_queue {
		c.last_evicted_ckpts.delete(0)
	}
	c.last_evicted_ckpts << ckpt_id
}

fn (mut c GdnMilestoneCache) drop_slab_index(ckpt_id int) {
	c.slab_id_to_idx.delete(ckpt_id)
	ch := c.disk_ckpt_hashes[ckpt_id] or { u64(0) }
	c.disk_ckpts.delete(ckpt_id)
	c.disk_ckpt_hashes.delete(ckpt_id)
	if c.disk_tier != unsafe { nil } {
		mut dt := unsafe { c.disk_tier }
		ckey := gdn_ckpt_disk_key(ckpt_id)
		if dt.has_page(ckey) && !dt.delete_page(ckey) {
			eprintln('[gdn_state] WARN: delete_page failed for ckpt_id=${ckpt_id}')
		}
		if ch != 0 {
			hkey := gdn_hash_disk_key(ch)
			if dt.has_page(hkey) && !dt.delete_page(hkey) {
				eprintln('[gdn_state] WARN: delete_page failed for hash=0x${ch:016x}')
			}
		}
	}
}

fn (mut c GdnMilestoneCache) prune_disk_ckpts() {
	if c.disk_tier == unsafe { nil } {
		return
	}
	cap_disk := c.capacity * 2 + c.slab_max_slots * 2 + 64
	if c.disk_ckpts.len <= cap_disk && c.disk_ckpt_hashes.len <= cap_disk {
		return
	}
	mut stale := []int{}
	for id, _ in c.disk_ckpts {
		if !c.disk_tier.has_page(gdn_ckpt_disk_key(id)) {
			stale << id
		}
	}
	for id, _ in c.disk_ckpt_hashes {
		if id !in c.disk_ckpts {
			stale << id
		}
	}
	for id in stale {
		c.drop_slab_index(id)
	}
	if c.disk_ckpts.len > cap_disk {
		mut ids := c.disk_ckpts.keys()
		ids.sort()
		drop_n := c.disk_ckpts.len - cap_disk
		for i := 0; i < drop_n && i < ids.len; i++ {
			c.drop_slab_index(ids[i])
		}
	}
}

fn (mut c GdnMilestoneCache) release_evicted_slab_backing(mut slab GdnMilestoneSlab, slab_idx int) {
	if slab.gdn_ptr == unsafe { nil } && slab.ple_ptr == unsafe { nil } {
		return
	}
	mut warm_backed := 0
	for i, s in c.slabs {
		if i != slab_idx && !s.in_use && s.pin_count == 0
			&& (s.gdn_ptr != unsafe { nil } || s.ple_ptr != unsafe { nil }) {
			warm_backed++
		}
	}
	if c.slab_max_slots > gdn_slab_warm_slot_floor && warm_backed >= gdn_slab_warm_slot_floor {
		if release_slab_backing(mut slab) == 0 && slab.gdn_bytes + slab.ple_bytes > 0 {
			eprintln('[gdn_state] WARN: release_evicted_slab_backing freed 0 B for idx=${slab_idx}')
		}
		return
	}
	mut madv_ok := true
	if slab.gdn_is_mmap && slab.gdn_ptr != unsafe { nil } && slab.gdn_bytes > 0
		&& sys.madvise(slab.gdn_ptr, slab.gdn_bytes, sys.madv_dontneed) != 0 {
		eprintln('[gdn_state] WARN: madvise(MADV_DONTNEED) failed on gdn slab len=${slab.gdn_bytes} errno=${sys.last_errno()}')
		madv_ok = false
	}
	if slab.ple_is_mmap && slab.ple_ptr != unsafe { nil } && slab.ple_bytes > 0
		&& sys.madvise(slab.ple_ptr, slab.ple_bytes, sys.madv_dontneed) != 0 {
		eprintln('[gdn_state] WARN: madvise(MADV_DONTNEED) failed on ple slab len=${slab.ple_bytes} errno=${sys.last_errno()}')
		madv_ok = false
	}
	if !madv_ok {
		if release_slab_backing(mut slab) == 0 && slab.gdn_bytes + slab.ple_bytes > 0 {
			eprintln('[gdn_state] WARN: madvise fallback free released 0 B for idx=${slab_idx}')
		}
	}
}

pub fn (mut c GdnMilestoneCache) free_slabs() {
	for mut s in c.slabs {
		had_ptr := s.gdn_ptr != unsafe { nil } || s.ple_ptr != unsafe { nil }
		freed := release_slab_backing(mut s)
		if had_ptr && freed == 0 && s.gdn_bytes + s.ple_bytes > 0 {
			eprintln('[gdn_state] WARN: free_slabs released 0 B for backed slab id=${s.id}')
		}
		reset_slab_meta(mut s)
	}
	if c.disk_tier != unsafe { nil } {
		for id in c.disk_ckpts.keys() {
			c.drop_slab_index(id)
		}
		for id in c.disk_ckpt_hashes.keys() {
			c.drop_slab_index(id)
		}
	}
	c.slabs, c.slab_id_to_idx, c.last_evicted_ckpts = []&GdnMilestoneSlab{}, map[int]int{}, []int{}
	c.disk_ckpts, c.disk_ckpt_hashes = map[int]bool{}, map[int]u64{}
}
