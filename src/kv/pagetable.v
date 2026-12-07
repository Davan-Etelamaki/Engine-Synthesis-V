module kv

pub enum PageTierState {
	free_page
	fp16_sink
	fp16_tail
	nvfp4_sealed
}

pub struct PageMeta {
pub:
	page_id int
pub mut:
	state       PageTierState = .free_page
	ref_count   int
	phash       u64
	disk_synced bool
	fp16_slot   int = -1
}

pub struct Snapshot {
pub:
	id        int
	page_ids  []int
	num_toks  int
	gdn_slot  int
}

@[heap]
pub struct PageTable {
pub:
	page_size int = 256
pub mut:
	pages          []PageMeta
	free_list      []int
	snapshots      map[int]Snapshot
	next_snap_id   int = 1
	sealkv_enabled bool
	xpool_reclaim  bool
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
	}
}

pub fn (mut pt PageTable) alloc_page(is_sink bool) !int {
	if pt.free_list.len == 0 {
		return error('no free KV pages')
	}
	pid := pt.free_list.pop()
	pt.pages[pid].ref_count = 1
	pt.pages[pid].state = if pt.sealkv_enabled && is_sink {
		.fp16_sink
	} else if pt.sealkv_enabled {
		.fp16_tail
	} else {
		.nvfp4_sealed
	}
	return pid
}

pub fn (mut pt PageTable) create_snapshot(page_ids []int, num_toks int, gdn_slot int) int {
	id := pt.next_snap_id
	pt.next_snap_id++
	for pid in page_ids {
		pt.pages[pid].ref_count++
	}
	pt.snapshots[id] = Snapshot{
		id: id
		page_ids: page_ids.clone()
		num_toks: num_toks
		gdn_slot: gdn_slot
	}
	return id
}

pub fn (mut pt PageTable) attach_snapshot(snap_id int) ![]int {
	snap := pt.snapshots[snap_id] or { return error('unknown snapshot ${snap_id}') }
	for pid in snap.page_ids {
		pt.pages[pid].ref_count++
	}
	return snap.page_ids.clone()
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
			p.ref_count = 0
			p.disk_synced = false
			p.state = .free_page
			pt.free_list << p.page_id
			return p.page_id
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
		if pt.pages[pid].ref_count > 0 {
			pt.pages[pid].ref_count--
			if pt.pages[pid].ref_count == 0 {
				pt.pages[pid].state = .free_page
				pt.free_list << pid
			}
		}
	}
	pt.snapshots.delete(snap_id)
}
