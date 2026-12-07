module storage

import os
import sync

pub const default_segment_max_bytes = u64(64 * 1024 * 1024)

pub struct DiskSegment {
pub:
	seg_id     int
	path       string
	size_bytes u64
	dirty      bool
}

pub struct PageLoc {
pub:
	seg_id      int
	offset      u64
	length      int
	last_access u64
}

pub struct DiskTierStats {
pub:
	total_pages   int
	used_bytes    u64
	max_bytes     u64
	segment_count int
	hits          u64
	misses        u64
	writes        u64
	evictions     u64
	flushes       u64
}

pub struct DiskTier {
pub:
	dir        string
	max_mb     int
	format_ver int = 3
pub mut:
	segments      []DiskSegment
	page_index    map[u64]PageLoc
	cur_seg_id    int
	cur_seg_off   u64
	flushed_pages u64
	used_bytes    u64
	access_tick   u64
	hits          u64
	misses        u64
	writes        u64
	evictions     u64
	flushes       u64
	mu            &sync.RwMutex = sync.new_rwmutex()
}

pub fn new_disk_tier(dir string, max_mb int) DiskTier {
	return DiskTier{
		dir: dir
		max_mb: max_mb
		segments: []DiskSegment{}
		page_index: map[u64]PageLoc{}
		mu: sync.new_rwmutex()
	}
}

fn (dt &DiskTier) max_bytes_limit() u64 {
	if dt.max_mb <= 0 {
		return 0
	}
	return u64(dt.max_mb) * 1024 * 1024
}

fn (dt &DiskTier) segment_path(seg_id int) string {
	return os.join_path(dt.dir, 'seg_${seg_id:04d}.bin')
}

pub fn (mut dt DiskTier) put_page(phash u64, data []u8) ! {
	dt.mu.@lock()
	defer {
		dt.mu.unlock()
	}
	dt.put_page_locked(phash, data)!
}

pub fn (mut dt DiskTier) write_page(phash u64, data []u8) ! {
	dt.mu.@lock()
	defer {
		dt.mu.unlock()
	}
	dt.put_page_locked(phash, data)!
}

fn (mut dt DiskTier) put_page_locked(phash u64, data []u8) ! {
	dt.access_tick++
	if loc := dt.page_index[phash] {
		dt.page_index[phash] = PageLoc{
			seg_id: loc.seg_id
			offset: loc.offset
			length: loc.length
			last_access: dt.access_tick
		}
		return
	}
	limit := dt.max_bytes_limit()
	need := u64(data.len)
	if limit > 0 {
		if need > limit {
			return error('page size ${need} bytes exceeds DiskTier limit ${limit} bytes')
		}
		if dt.used_bytes + need > limit {
			deficit := (dt.used_bytes + need) - limit
			dt.evict_lru_locked(deficit)
		}
		if dt.used_bytes + need > limit {
			return error('insufficient DiskTier space after LRU eviction')
		}
	}
	os.mkdir_all(dt.dir)!
	if dt.segments.len > 0 && dt.cur_seg_off + need > default_segment_max_bytes && dt.cur_seg_off > 0 {
		dt.cur_seg_id++
		dt.cur_seg_off = 0
	}
	seg_id := dt.cur_seg_id
	seg_path := dt.segment_path(seg_id)
	mut f := os.open_file(seg_path, 'r+') or { os.open_file(seg_path, 'w+')! }
	defer {
		f.close()
	}
	off := dt.cur_seg_off
	f.seek(i64(off), .start)!
	f.write(data)!
	dt.cur_seg_off += need
	dt.used_bytes += need
	dt.page_index[phash] = PageLoc{
		seg_id: seg_id
		offset: off
		length: data.len
		last_access: dt.access_tick
	}
	dt.upsert_segment_locked(seg_id, seg_path, dt.cur_seg_off, true)
	dt.flushed_pages++
	dt.writes++
}

fn (mut dt DiskTier) upsert_segment_locked(seg_id int, seg_path string, size_bytes u64, dirty bool) {
	for i, s in dt.segments {
		if s.seg_id == seg_id {
			dt.segments[i] = DiskSegment{
				seg_id: seg_id
				path: seg_path
				size_bytes: size_bytes
				dirty: dirty
			}
			return
		}
	}
	dt.segments << DiskSegment{
		seg_id: seg_id
		path: seg_path
		size_bytes: size_bytes
		dirty: dirty
	}
}

pub fn (mut dt DiskTier) get_page(phash u64) ![]u8 {
	dt.mu.@lock()
	defer {
		dt.mu.unlock()
	}
	loc := dt.page_index[phash] or {
		dt.misses++
		return error('page hash ${phash} not on disk tier')
	}
	buf := dt.read_loc(phash, loc)!
	dt.access_tick++
	dt.page_index[phash] = PageLoc{
		seg_id: loc.seg_id
		offset: loc.offset
		length: loc.length
		last_access: dt.access_tick
	}
	dt.hits++
	return buf
}

pub fn (dt &DiskTier) read_page(phash u64) ![]u8 {
	dt.mu.rlock()
	defer {
		dt.mu.runlock()
	}
	loc := dt.page_index[phash] or { return error('page hash ${phash} not on disk tier') }
	return dt.read_loc(phash, loc)
}

fn (dt &DiskTier) read_loc(phash u64, loc PageLoc) ![]u8 {
	seg_path := dt.segment_path(loc.seg_id)
	mut f := os.open(seg_path)!
	defer {
		f.close()
	}
	buf := f.read_bytes_at(loc.length, loc.offset)
	if buf.len < loc.length {
		return error('short disk page read for ${phash}: ${buf.len}/${loc.length}')
	}
	return buf
}

pub fn (dt &DiskTier) has_page(phash u64) bool {
	dt.mu.rlock()
	defer {
		dt.mu.runlock()
	}
	return phash in dt.page_index
}

pub fn (mut dt DiskTier) delete_page(phash u64) bool {
	dt.mu.@lock()
	defer {
		dt.mu.unlock()
	}
	loc := dt.page_index[phash] or { return false }
	dt.page_index.delete(phash)
	if dt.used_bytes >= u64(loc.length) {
		dt.used_bytes -= u64(loc.length)
	} else {
		dt.used_bytes = 0
	}
	dt.cleanup_dead_segments_locked()
	return true
}

pub fn (mut dt DiskTier) evict_lru(target_bytes u64) int {
	dt.mu.@lock()
	defer {
		dt.mu.unlock()
	}
	return dt.evict_lru_locked(target_bytes)
}

fn (mut dt DiskTier) evict_lru_locked(target_bytes u64) int {
	if target_bytes == 0 || dt.page_index.len == 0 {
		return 0
	}
	mut freed := u64(0)
	mut evicted := 0
	for freed < target_bytes && dt.page_index.len > 0 {
		mut oldest_hash := u64(0)
		mut oldest_tick := u64(0xffffffffffffffff)
		mut oldest_len := 0
		mut found := false
		for h, loc in dt.page_index {
			if loc.last_access < oldest_tick {
				oldest_tick = loc.last_access
				oldest_hash = h
				oldest_len = loc.length
				found = true
			}
		}
		if !found {
			break
		}
		dt.page_index.delete(oldest_hash)
		if dt.used_bytes >= u64(oldest_len) {
			dt.used_bytes -= u64(oldest_len)
		} else {
			dt.used_bytes = 0
		}
		freed += u64(oldest_len)
		evicted++
		dt.evictions++
	}
	if evicted > 0 {
		dt.cleanup_dead_segments_locked()
	}
	return evicted
}

fn (mut dt DiskTier) cleanup_dead_segments_locked() {
	mut live_segs := map[int]bool{}
	for _, loc in dt.page_index {
		live_segs[loc.seg_id] = true
	}
	mut kept := []DiskSegment{cap: dt.segments.len}
	for s in dt.segments {
		if s.seg_id in live_segs {
			kept << s
		} else {
			if os.is_file(s.path) {
				os.rm(s.path) or {}
			}
			if s.seg_id == dt.cur_seg_id {
				dt.cur_seg_off = 0
			}
		}
	}
	dt.segments = kept
}

pub fn (mut dt DiskTier) flush_all() !int {
	dt.mu.@lock()
	defer {
		dt.mu.unlock()
	}
	mut flushed := 0
	for i, s in dt.segments {
		if s.dirty {
			if os.is_file(s.path) {
				mut f := os.open_file(s.path, 'r+') or { continue }
				f.flush()
				f.close()
			}
			dt.segments[i] = DiskSegment{
				seg_id: s.seg_id
				path: s.path
				size_bytes: s.size_bytes
				dirty: false
			}
			flushed++
		}
	}
	dt.flushes++
	return dt.segments.len
}

pub fn (mut dt DiskTier) flush_on_unload() int {
	return dt.flush_all() or { dt.segments.len }
}

pub fn (dt &DiskTier) stats() DiskTierStats {
	dt.mu.rlock()
	defer {
		dt.mu.runlock()
	}
	return DiskTierStats{
		total_pages: dt.page_index.len
		used_bytes: dt.used_bytes
		max_bytes: dt.max_bytes_limit()
		segment_count: dt.segments.len
		hits: dt.hits
		misses: dt.misses
		writes: dt.writes
		evictions: dt.evictions
		flushes: dt.flushes
	}
}
