module kv

import storage

pub enum PageTierState {
	free_page
	fp16_sink
	fp16_tail
	nvfp4_sealed
}

pub enum PageLocation {
	vram
	ram
	disk
}

pub struct PageMeta {
pub:
	page_id int
pub mut:
	state       PageTierState = .free_page
	tier        PageLocation  = .vram
	ref_count   int
	phash       u64
	disk_synced bool
	fp16_slot   int = -1
	seq_id      int = -1
	tok_count   int
	last_access u64
	data        []u8
}

pub struct ArchivedPage {
pub mut:
	phash     u64
	tier      PageLocation = .ram
	was_sink  bool
	tok_count int
	data      []u8
}

pub struct Snapshot {
pub:
	id        int
	page_ids  []int
	num_toks  int
	gdn_slot  int
	seq_id    int = -1
	phash     u64
}

@[heap]
pub struct PageTable {
pub:
	page_size int = 256
pub mut:
	pages             []PageMeta
	free_list         []int
	snapshots         map[int]Snapshot
	next_snap_id      int  = 1
	sealkv_enabled    bool
	sealkv_tail_pages int  = 1
	xpool_reclaim     bool
	cow_snapshots     bool = true
	seq_pages         map[int][]int
	seq_lens          map[int]int
	seq_hashes        map[int]u64
	ram_pages         map[u64]ArchivedPage
	disk_pages        map[u64]ArchivedPage
	disk_tier         &storage.DiskTier = unsafe { nil }
	access_tick       u64
	evictions_to_ram  u64
	demotions_to_disk u64
	restores          u64
}

pub fn new_page_table(num_pages int, page_size int, sealkv_enabled bool, xpool_reclaim bool) PageTable {
	mut pages := []PageMeta{len: num_pages}
	mut free_list := []int{cap: num_pages}
	for i := 0; i < num_pages; i++ {
		pages[i] = PageMeta{
			page_id: i
		}
		free_list << (num_pages - 1 - i)
	}
	return PageTable{
		page_size: page_size
		pages: pages
		free_list: free_list
		snapshots: map[int]Snapshot{}
		sealkv_enabled: sealkv_enabled
		xpool_reclaim: xpool_reclaim
		seq_pages: map[int][]int{}
		seq_lens: map[int]int{}
		seq_hashes: map[int]u64{}
		ram_pages: map[u64]ArchivedPage{}
		disk_pages: map[u64]ArchivedPage{}
	}
}

pub fn (mut pt PageTable) attach_disk_tier(dt &storage.DiskTier) {
	pt.disk_tier = dt
}

pub fn (mut pt PageTable) set_sealkv_tail_pages(n int) {
	if n >= 1 {
		pt.sealkv_tail_pages = n
	}
}

pub fn (mut pt PageTable) set_cow_snapshots(enabled bool) {
	pt.cow_snapshots = enabled
}

@[inline]
fn splitmix64(x u64) u64 {
	mut z := x ^ 0x9e3779b97f4a7c15
	z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9
	z = (z ^ (z >> 27)) * 0x94d049bb133111eb
	return z ^ (z >> 31)
}

@[inline]
fn chain_token_hash(prev_h u64, tok u32) u64 {
	return splitmix64(prev_h ^ (u64(tok) + 0x517cc1b727220a95))
}

pub fn (mut pt PageTable) alloc_page(is_sink bool) !int {
	if pt.free_list.len == 0 {
		return error('no free KV pages')
	}
	pid := pt.free_list.pop()
	pt.access_tick++
	pt.pages[pid].ref_count = 1
	pt.pages[pid].tier = .vram
	pt.pages[pid].disk_synced = false
	pt.pages[pid].phash = 0
	pt.pages[pid].seq_id = -1
	pt.pages[pid].tok_count = 0
	pt.pages[pid].last_access = pt.access_tick
	pt.pages[pid].data = []u8{}
	pt.pages[pid].state = if pt.sealkv_enabled && is_sink {
		.fp16_sink
	} else if pt.sealkv_enabled {
		.fp16_tail
	} else {
		.nvfp4_sealed
	}
	return pid
}

pub fn (mut pt PageTable) free_page(pid int) {
	if pid < 0 || pid >= pt.pages.len {
		return
	}
	if pt.pages[pid].ref_count > 0 {
		pt.pages[pid].ref_count--
	}
	if pt.pages[pid].ref_count == 0 && pt.pages[pid].state != .free_page {
		pt.reset_page_to_free(pid)
	}
}

fn (mut pt PageTable) reset_page_to_free(pid int) {
	pt.pages[pid].state = .free_page
	pt.pages[pid].tier = .vram
	pt.pages[pid].ref_count = 0
	pt.pages[pid].phash = 0
	pt.pages[pid].disk_synced = false
	pt.pages[pid].fp16_slot = -1
	pt.pages[pid].seq_id = -1
	pt.pages[pid].tok_count = 0
	pt.pages[pid].data = []u8{}
	pt.free_list << pid
}

pub fn (mut pt PageTable) seal_page(pid int) bool {
	if pid < 0 || pid >= pt.pages.len {
		return false
	}
	if !pt.sealkv_enabled {
		return false
	}
	if pt.pages[pid].state == .fp16_tail {
		pt.pages[pid].state = .nvfp4_sealed
		return true
	}
	return false
}

pub fn (mut pt PageTable) unseal_page(pid int) bool {
	if pid < 0 || pid >= pt.pages.len {
		return false
	}
	if pt.pages[pid].state == .nvfp4_sealed {
		pt.pages[pid].state = .fp16_tail
		return true
	}
	return false
}

pub fn (mut pt PageTable) create_snapshot(page_ids []int, num_toks int, gdn_slot int) int {
	id := pt.next_snap_id
	pt.next_snap_id++
	mut snap_h := u64(0)
	for pid in page_ids {
		if pid >= 0 && pid < pt.pages.len {
			pt.pages[pid].ref_count++
			snap_h = pt.pages[pid].phash
		}
	}
	pt.snapshots[id] = Snapshot{
		id: id
		page_ids: page_ids.clone()
		num_toks: num_toks
		gdn_slot: gdn_slot
		phash: snap_h
	}
	return id
}

pub fn (mut pt PageTable) attach_snapshot(snap_id int) ![]int {
	snap := pt.snapshots[snap_id] or { return error('unknown snapshot ${snap_id}') }
	for pid in snap.page_ids {
		if pid >= 0 && pid < pt.pages.len {
			pt.pages[pid].ref_count++
		}
	}
	return snap.page_ids.clone()
}

pub fn (mut pt PageTable) fork_sequence(snap_id int, new_seq_id int) ![]int {
	snap := pt.snapshots[snap_id] or { return error('unknown snapshot ${snap_id}') }
	mut out := []int{cap: snap.page_ids.len}
	if pt.cow_snapshots {
		for pid in snap.page_ids {
			if pid < 0 || pid >= pt.pages.len {
				return error('snapshot ${snap_id} references invalid page ${pid}')
			}
			pt.pages[pid].ref_count++
			out << pid
		}
	} else {
		for i, src_pid in snap.page_ids {
			if src_pid < 0 || src_pid >= pt.pages.len {
				return error('snapshot ${snap_id} references invalid page ${src_pid}')
			}
			new_pid := pt.alloc_page(i == 0)!
			pt.pages[new_pid].state = pt.pages[src_pid].state
			pt.pages[new_pid].phash = pt.pages[src_pid].phash
			pt.pages[new_pid].tok_count = pt.pages[src_pid].tok_count
			pt.pages[new_pid].data = pt.pages[src_pid].data.clone()
			pt.pages[new_pid].seq_id = new_seq_id
			out << new_pid
		}
	}
	pt.seq_pages[new_seq_id] = out.clone()
	pt.seq_lens[new_seq_id] = snap.num_toks
	pt.seq_hashes[new_seq_id] = snap.phash
	return out
}

pub fn (mut pt PageTable) mark_disk_synced(pid int) {
	if pid >= 0 && pid < pt.pages.len {
		pt.pages[pid].disk_synced = true
	}
}

pub fn (mut pt PageTable) reclaim_disk_synced() ?int {
	if !pt.xpool_reclaim {
		return none
	}
	for mut p in pt.pages {
		if p.disk_synced && p.ref_count == 1 && p.state != .free_page {
			pid := p.page_id
			pt.reset_page_to_free(pid)
			return pid
		}
	}
	return none
}

pub fn (mut pt PageTable) extend_cow_tail(seq_pages []int, is_sink bool) ![]int {
	mut out := seq_pages.clone()
	if out.len > 0 {
		last := out[out.len - 1]
		if pt.pages[last].ref_count > 1 {
			// Copy-on-write split for shared partial tail page
			pt.pages[last].ref_count--
			new_pid := pt.alloc_page(is_sink)!
			pt.pages[new_pid].phash = pt.pages[last].phash
			pt.pages[new_pid].tok_count = pt.pages[last].tok_count
			pt.pages[new_pid].data = pt.pages[last].data.clone()
			out[out.len - 1] = new_pid
			return out
		}
	}
	out << pt.alloc_page(is_sink)!
	return out
}

pub fn (mut pt PageTable) release_snapshot(snap_id int) {
	snap := pt.snapshots[snap_id] or { return }
	for pid in snap.page_ids {
		if pid >= 0 && pid < pt.pages.len && pt.pages[pid].ref_count > 0 {
			pt.pages[pid].ref_count--
			if pt.pages[pid].ref_count == 0 {
				pt.reset_page_to_free(pid)
			}
		}
	}
	pt.snapshots.delete(snap_id)
}

pub fn (mut pt PageTable) free_sequence(seq_id int) {
	pids := pt.seq_pages[seq_id] or { return }
	for pid in pids {
		pt.free_page(pid)
	}
	pt.seq_pages.delete(seq_id)
	pt.seq_lens.delete(seq_id)
	pt.seq_hashes.delete(seq_id)
}

pub fn (mut pt PageTable) append_tokens_kv(seq_id int, tokens []u32) ![]int {
	if tokens.len == 0 {
		return pt.seq_pages[seq_id] or { []int{} }
	}
	mut pids := (pt.seq_pages[seq_id] or { []int{} }).clone()
	mut seq_len := pt.seq_lens[seq_id] or { 0 }
	mut h := pt.seq_hashes[seq_id] or { u64(0) }

	for tok in tokens {
		h = chain_token_hash(h, tok)
		need_new_page := pids.len == 0 || pt.pages[pids[pids.len - 1]].tok_count >= pt.page_size
		if need_new_page {
			is_sink := pids.len == 0
			pids = pt.extend_cow_tail(pids, is_sink)!
			tail_pid := pids[pids.len - 1]
			pt.pages[tail_pid].seq_id = seq_id
		} else {
			last := pids[pids.len - 1]
			if pt.pages[last].ref_count > 1 {
				// CoW split before mutating shared tail page
				pt.pages[last].ref_count--
				new_pid := pt.alloc_page(pids.len == 1)!
				pt.pages[new_pid].phash = pt.pages[last].phash
				pt.pages[new_pid].tok_count = pt.pages[last].tok_count
				pt.pages[new_pid].data = pt.pages[last].data.clone()
				pt.pages[new_pid].seq_id = seq_id
				pids[pids.len - 1] = new_pid
			}
		}
		tail_pid := pids[pids.len - 1]
		pt.access_tick++
		pt.pages[tail_pid].tok_count++
		pt.pages[tail_pid].phash = h
		pt.pages[tail_pid].last_access = pt.access_tick
		// Record deterministic 4-byte token footprint in CPU payload for XPool/DiskTier roundtrips
		pt.pages[tail_pid].data << u8(tok & 0xff)
		pt.pages[tail_pid].data << u8((tok >> 8) & 0xff)
		pt.pages[tail_pid].data << u8((tok >> 16) & 0xff)
		pt.pages[tail_pid].data << u8((tok >> 24) & 0xff)
		seq_len++
	}
	pt.apply_sealkv_window(pids)
	pt.seq_pages[seq_id] = pids.clone()
	pt.seq_lens[seq_id] = seq_len
	pt.seq_hashes[seq_id] = h
	return pids
}

fn (mut pt PageTable) apply_sealkv_window(pids []int) {
	if !pt.sealkv_enabled || pids.len == 0 {
		return
	}
	tail_start := if pids.len > pt.sealkv_tail_pages { pids.len - pt.sealkv_tail_pages } else { 0 }
	for i, pid in pids {
		if pid < 0 || pid >= pt.pages.len {
			continue
		}
		if i == 0 {
			pt.pages[pid].state = .fp16_sink
		} else if i >= tail_start {
			pt.unseal_page(pid)
		} else if pt.pages[pid].tok_count >= pt.page_size {
			pt.seal_page(pid)
		}
	}
}

pub fn (mut pt PageTable) rewind(seq_id int, num_tokens int) !int {
	if num_tokens < 0 {
		return error('rewind num_tokens must be >= 0, got ${num_tokens}')
	}
	cur_len := pt.seq_lens[seq_id] or { return error('unknown sequence ${seq_id}') }
	if num_tokens > cur_len {
		return error('cannot rewind ${num_tokens} tokens from seq_len ${cur_len}')
	}
	if num_tokens == 0 {
		return cur_len
	}
	mut pids := (pt.seq_pages[seq_id] or { []int{} }).clone()
	new_len := cur_len - num_tokens
	new_num_pages := if new_len == 0 { 0 } else { (new_len + pt.page_size - 1) / pt.page_size }

	for pids.len > new_num_pages {
		drop_pid := pids.pop()
		pt.free_page(drop_pid)
	}
	if new_num_pages > 0 {
		tail_idx := new_num_pages - 1
		mut tail_pid := pids[tail_idx]
		rem := new_len % pt.page_size
		tail_toks := if rem == 0 { pt.page_size } else { rem }
		if pt.pages[tail_pid].ref_count > 1 {
			pt.pages[tail_pid].ref_count--
			new_pid := pt.alloc_page(tail_idx == 0)!
			need_bytes := tail_toks * 4
			src_data := pt.pages[tail_pid].data
			pt.pages[new_pid].data = if src_data.len >= need_bytes {
				src_data[..need_bytes].clone()
			} else {
				src_data.clone()
			}
			pt.pages[new_pid].seq_id = seq_id
			pt.pages[new_pid].phash = pt.pages[tail_pid].phash
			pids[tail_idx] = new_pid
			tail_pid = new_pid
		} else {
			need_bytes := tail_toks * 4
			if pt.pages[tail_pid].data.len > need_bytes {
				pt.pages[tail_pid].data = pt.pages[tail_pid].data[..need_bytes].clone()
			}
		}
		pt.pages[tail_pid].tok_count = tail_toks
		if tail_idx > 0 {
			pt.unseal_page(tail_pid)
		}
		pt.seq_hashes[seq_id] = pt.pages[tail_pid].phash
	} else {
		pt.seq_hashes[seq_id] = 0
	}
	pt.apply_sealkv_window(pids)
	pt.seq_pages[seq_id] = pids
	pt.seq_lens[seq_id] = new_len
	return new_len
}

pub fn (mut pt PageTable) evict_lru_to_ram() !int {
	mut best_pid := -1
	mut best_tick := u64(0xffffffffffffffff)
	// Prefer sealed interior pages first, then tail pages (never sink unless no other option)
	for pass := 0; pass < 2; pass++ {
		for p in pt.pages {
			if p.state == .free_page || p.tier != .vram || p.ref_count != 1 {
				continue
			}
			if pass == 0 && p.state != .nvfp4_sealed {
				continue
			}
			if pass == 1 && p.state == .fp16_sink {
				continue
			}
			if p.last_access < best_tick {
				best_tick = p.last_access
				best_pid = p.page_id
			}
		}
		if best_pid >= 0 {
			break
		}
	}
	if best_pid < 0 {
		return error('no evictable VRAM page available')
	}
	mut p := pt.pages[best_pid]
	if p.phash == 0 {
		p.phash = splitmix64(u64(best_pid + 1) ^ pt.access_tick)
	}
	if p.phash !in pt.ram_pages {
		pt.ram_pages[p.phash] = ArchivedPage{
			phash: p.phash
			tier: .ram
			was_sink: p.state == .fp16_sink
			tok_count: p.tok_count
			data: p.data.clone()
		}
	}
	pt.evictions_to_ram++
	if pt.xpool_reclaim {
		pt.reset_page_to_free(best_pid)
	} else {
		pt.pages[best_pid].tier = .ram
		pt.pages[best_pid].data = []u8{}
	}
	return best_pid
}

pub fn (mut pt PageTable) demote_to_disk(pid int) !u64 {
	if pt.disk_tier == unsafe { nil } {
		return error('no DiskTier attached to PageTable')
	}
	if pid < 0 || pid >= pt.pages.len || pt.pages[pid].state == .free_page {
		return error('cannot demote invalid or free page ${pid}')
	}
	mut p := pt.pages[pid]
	mut phash := p.phash
	if phash == 0 {
		phash = splitmix64(u64(pid + 1) ^ pt.access_tick)
		pt.pages[pid].phash = phash
	}
	payload := if p.data.len > 0 {
		p.data.clone()
	} else if rp := pt.ram_pages[phash] {
		rp.data.clone()
	} else {
		[]u8{len: 4}
	}
	mut dt := unsafe { pt.disk_tier }
	dt.put_page(phash, payload)!
	// Zero-redundancy: remove RAM copy once persisted to L3 disk tier
	pt.ram_pages.delete(phash)
	pt.disk_pages[phash] = ArchivedPage{
		phash: phash
		tier: .disk
		was_sink: p.state == .fp16_sink
		tok_count: p.tok_count
	}
	pt.pages[pid].disk_synced = true
	pt.pages[pid].tier = .disk
	pt.pages[pid].data = []u8{}
	pt.demotions_to_disk++
	if pt.xpool_reclaim && pt.pages[pid].ref_count == 1 {
		pt.reset_page_to_free(pid)
	}
	return phash
}

pub fn (mut pt PageTable) demote_ram_to_disk(phash u64) !u64 {
	if pt.disk_tier == unsafe { nil } {
		return error('no DiskTier attached to PageTable')
	}
	rp := pt.ram_pages[phash] or { return error('page ${phash} not in RAM tier') }
	mut dt := unsafe { pt.disk_tier }
	dt.put_page(phash, rp.data)!
	pt.ram_pages.delete(phash)
	pt.disk_pages[phash] = ArchivedPage{
		phash: phash
		tier: .disk
		was_sink: rp.was_sink
		tok_count: rp.tok_count
	}
	pt.demotions_to_disk++
	return phash
}

pub fn (mut pt PageTable) restore_page(phash u64, is_sink bool) !int {
	mut data := []u8{}
	mut tok_count := 0
	mut was_sink := is_sink
	mut from_disk := false
	if rp := pt.ram_pages[phash] {
		data = rp.data.clone()
		tok_count = rp.tok_count
		was_sink = rp.was_sink || is_sink
		pt.ram_pages.delete(phash)
	} else {
		if pt.disk_tier == unsafe { nil } {
			return error('page ${phash} not in RAM and no DiskTier attached')
		}
		mut dt := unsafe { pt.disk_tier }
		data = dt.get_page(phash)!
		if dp := pt.disk_pages[phash] {
			tok_count = dp.tok_count
			was_sink = dp.was_sink || is_sink
		}
		from_disk = true
	}
	pid := pt.alloc_page(was_sink)!
	pt.pages[pid].phash = phash
	pt.pages[pid].tok_count = tok_count
	pt.pages[pid].data = data
	pt.pages[pid].tier = .vram
	pt.pages[pid].disk_synced = from_disk
	pt.restores++
	return pid
}

pub fn (pt &PageTable) vram_free_count() int {
	return pt.free_list.len
}

pub fn (pt &PageTable) vram_used_count() int {
	return pt.pages.len - pt.free_list.len
}

pub fn (pt &PageTable) ram_page_count() int {
	return pt.ram_pages.len
}
