module storage

pub struct DiskSegment {
pub:
	seg_id     int
	path       string
	size_bytes u64
	dirty      bool
}

pub struct DiskTier {
pub:
	dir           string
	max_mb        int
	format_ver    int = 3
pub mut:
	segments      []DiskSegment
	page_index    map[u64]int
	flushed_pages u64
}

pub fn new_disk_tier(dir string, max_mb int) DiskTier {
	return DiskTier{
		dir: dir
		max_mb: max_mb
		segments: []DiskSegment{}
		page_index: map[u64]int{}
	}
}

pub fn (mut dt DiskTier) mark_synced(phash u64, seg_id int) {
	dt.page_index[phash] = seg_id
	dt.flushed_pages++
}

pub fn (mut dt DiskTier) flush_on_unload() int {
	return dt.segments.len
}
