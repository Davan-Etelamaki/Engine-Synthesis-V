module storage

import os

pub struct DiskSegment {
pub:
	seg_id     int
	path       string
	size_bytes u64
	dirty      bool
}

pub struct PageLoc {
pub:
	seg_id int
	offset u64
	length int
}

pub struct DiskTier {
pub:
	dir        string
	max_mb     int
	format_ver int = 3
pub mut:
	segments      []DiskSegment
	page_index    map[u64]PageLoc
	cur_seg_off   u64
	flushed_pages u64
}

pub fn new_disk_tier(dir string, max_mb int) DiskTier {
	return DiskTier{
		dir: dir
		max_mb: max_mb
		segments: []DiskSegment{}
		page_index: map[u64]PageLoc{}
	}
}

pub fn (mut dt DiskTier) write_page(phash u64, data []u8) ! {
	if loc := dt.page_index[phash] {
		_ = loc
		return
	}
	os.mkdir_all(dt.dir)!
	seg_id := 0
	seg_path := os.join_path(dt.dir, 'seg_${seg_id:04d}.bin')
	mut f := os.open_file(seg_path, 'r+') or { os.open_file(seg_path, 'w+')! }
	defer {
		f.close()
	}
	off := dt.cur_seg_off
	f.seek(i64(off), .start)!
	f.write(data)!
	dt.cur_seg_off += u64(data.len)
	dt.page_index[phash] = PageLoc{
		seg_id: seg_id
		offset: off
		length: data.len
	}
	if dt.segments.len == 0 {
		dt.segments << DiskSegment{
			seg_id: seg_id
			path: seg_path
			size_bytes: dt.cur_seg_off
			dirty: true
		}
	} else {
		dt.segments[0] = DiskSegment{
			seg_id: seg_id
			path: seg_path
			size_bytes: dt.cur_seg_off
			dirty: true
		}
	}
	dt.flushed_pages++
}

pub fn (dt &DiskTier) read_page(phash u64) ![]u8 {
	loc := dt.page_index[phash] or { return error('page hash ${phash} not on disk tier') }
	seg_path := os.join_path(dt.dir, 'seg_${loc.seg_id:04d}.bin')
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

pub fn (mut dt DiskTier) flush_on_unload() int {
	for i, s in dt.segments {
		if s.dirty {
			dt.segments[i] = DiskSegment{
				seg_id: s.seg_id
				path: s.path
				size_bytes: s.size_bytes
				dirty: false
			}
		}
	}
	return dt.segments.len
}
