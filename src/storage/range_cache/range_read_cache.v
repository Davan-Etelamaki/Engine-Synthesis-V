module range_cache

import sync

pub const range_cache_default_max_bytes = u64(64 * 1024 * 1024)
pub const range_cache_default_max_spans_per_key = 256

pub struct ByteSpan {
pub:
	start u64
	end   u64
}

pub struct RangeCacheConfig {
pub:
	max_total_bytes            u64 = range_cache_default_max_bytes
	max_spans_per_key          int = range_cache_default_max_spans_per_key
	max_staleness_displacement u64
}

pub struct RangeCacheStats {
pub:
	used_bytes   u64
	max_bytes    u64
	key_count    int
	span_count   int
	hits         u64
	partial_hits u64
	misses       u64
	evictions    u64
	stale_decays u64
}

struct CachedSpan {
mut:
	start        u64
	end          u64
	data         []u8
	last_access  u64
	displacement u64
}

// RangeReadCache caches merged non-overlapping [start, end) byte intervals per
// resource key with exact missing-span diffing, displacement-based staleness
// decay, and bounded LRU eviction across both span count and total bytes.
pub struct RangeReadCache {
pub:
	max_total_bytes            u64
	max_spans_per_key          int
	max_staleness_displacement u64
mut:
	mu           sync.Mutex
	tick         u64
	used_bytes   u64
	hits         u64
	partial_hits u64
	misses       u64
	evictions    u64
	stale_decays u64
	keys         map[string][]CachedSpan
}

pub fn new_range_read_cache(cfg RangeCacheConfig) RangeReadCache {
	max_b := if cfg.max_total_bytes > 0 {
		cfg.max_total_bytes
	} else {
		range_cache_default_max_bytes
	}
	max_s := if cfg.max_spans_per_key > 0 {
		cfg.max_spans_per_key
	} else {
		range_cache_default_max_spans_per_key
	}
	return RangeReadCache{
		max_total_bytes:            max_b
		max_spans_per_key:          max_s
		max_staleness_displacement: cfg.max_staleness_displacement
		keys:                       map[string][]CachedSpan{}
	}
}

fn validate_range_bounds(key string, start u64, end u64) ! {
	if key.len == 0 {
		return error('range_read_cache: key must be non-empty')
	}
	if end <= start {
		return error('range_read_cache: invalid byte range [${start}, ${end})')
	}
}

fn (mut c RangeReadCache) prune_stale_key_locked(key string) int {
	if c.max_staleness_displacement == 0 {
		return 0
	}
	spans := c.keys[key] or { return 0 }
	mut kept := []CachedSpan{cap: spans.len}
	mut dropped := 0
	for sp in spans {
		if sp.displacement > c.max_staleness_displacement {
			sz := u64(sp.data.len)
			c.used_bytes = if c.used_bytes >= sz { c.used_bytes - sz } else { u64(0) }
			c.stale_decays++
			dropped++
		} else {
			kept << sp
		}
	}
	if kept.len == 0 {
		c.keys.delete(key)
	} else if dropped > 0 {
		c.keys[key] = kept
	}
	return dropped
}

fn (mut c RangeReadCache) evict_one_lru_locked(filter_key string) bool {
	mut best_key := ''
	mut best_idx := -1
	mut best_tick := u64(0xffffffffffffffff)
	for k, spans in c.keys {
		if filter_key.len > 0 && k != filter_key {
			continue
		}
		for i, sp in spans {
			if best_idx == -1 || sp.last_access < best_tick {
				best_key = k
				best_idx = i
				best_tick = sp.last_access
			}
		}
	}
	if best_idx < 0 {
		return false
	}
	mut spans := c.keys[best_key]
	sz := u64(spans[best_idx].data.len)
	spans.delete(best_idx)
	c.used_bytes = if c.used_bytes >= sz { c.used_bytes - sz } else { u64(0) }
	c.evictions++
	if spans.len == 0 {
		c.keys.delete(best_key)
	} else {
		c.keys[best_key] = spans
	}
	return true
}

fn (mut c RangeReadCache) enforce_caps_locked(key string) {
	for {
		spans := c.keys[key] or { break }
		if spans.len <= c.max_spans_per_key {
			break
		}
		if !c.evict_one_lru_locked(key) {
			break
		}
	}
	for c.used_bytes > c.max_total_bytes {
		if !c.evict_one_lru_locked('') {
			break
		}
	}
}

// put inserts [start, start + data.len) into the cache, merging overlapping and
// adjacent intervals with newest-write byte precedence.
pub fn (mut c RangeReadCache) put(key string, start u64, data []u8) ! {
	if key.len == 0 {
		return error('range_read_cache.put: key must be non-empty')
	}
	if data.len == 0 {
		return error('range_read_cache.put: data must be non-empty')
	}
	dlen := u64(data.len)
	if start > ~u64(0) - dlen {
		return error('range_read_cache.put: range end overflow (start=${start}, len=${dlen})')
	}
	if dlen > c.max_total_bytes {
		return error('range_read_cache.put: span ${dlen} B exceeds max_total_bytes ${c.max_total_bytes} B')
	}
	end := start + dlen
	c.mu.@lock()
	defer {
		c.mu.unlock()
	}
	c.prune_stale_key_locked(key)
	c.tick++
	now_tick := c.tick
	existing := c.keys[key] or { []CachedSpan{} }
	mut merged := []CachedSpan{cap: existing.len + 1}
	mut m_start := start
	mut m_end := end
	mut touching := []CachedSpan{}
	mut old_touch_bytes := u64(0)
	for sp in existing {
		// Overlap or adjacency (sp.end >= start && sp.start <= end).
		if sp.end >= m_start && sp.start <= m_end {
			if sp.start < m_start {
				m_start = sp.start
			}
			if sp.end > m_end {
				m_end = sp.end
			}
			old_touch_bytes += u64(sp.data.len)
			touching << sp
		} else {
			merged << sp
		}
	}
	merged_len := m_end - m_start
	if merged_len > u64(0x7fffffff) {
		return error('range_read_cache.put: merged span ${merged_len} B exceeds 2 GiB slice limit')
	}
	if merged_len > c.max_total_bytes {
		// Avoid creating a single uncacheable span larger than cache capacity:
		// drop touching spans and store only the new range.
		c.used_bytes = if c.used_bytes >= old_touch_bytes {
			c.used_bytes - old_touch_bytes
		} else {
			u64(0)
		}
		merged << CachedSpan{
			start:        start
			end:          end
			data:         data.clone()
			last_access:  now_tick
			displacement: 0
		}
		c.used_bytes += dlen
	} else {
		mut buf := []u8{len: int(merged_len)}
		for sp in touching {
			dst_off := int(sp.start - m_start)
			for i := 0; i < sp.data.len; i++ {
				buf[dst_off + i] = sp.data[i]
			}
		}
		new_off := int(start - m_start)
		for i := 0; i < data.len; i++ {
			buf[new_off + i] = data[i]
		}
		c.used_bytes = if c.used_bytes >= old_touch_bytes {
			c.used_bytes - old_touch_bytes
		} else {
			u64(0)
		}
		merged << CachedSpan{
			start:        m_start
			end:          m_end
			data:         buf
			last_access:  now_tick
			displacement: 0
		}
		c.used_bytes += merged_len
	}
	merged.sort(a.start < b.start)
	c.keys[key] = merged
	c.enforce_caps_locked(key)
}

fn (c &RangeReadCache) compute_missing_locked(key string, start u64, end u64) []ByteSpan {
	spans := c.keys[key] or { return [ByteSpan{ start: start, end: end }] }
	mut missing := []ByteSpan{}
	mut cursor := start
	for sp in spans {
		if sp.end <= cursor {
			continue
		}
		if sp.start >= end {
			break
		}
		if sp.start > cursor {
			missing << ByteSpan{
				start: cursor
				end:   sp.start
			}
		}
		if sp.end >= end {
			cursor = end
			break
		}
		cursor = sp.end
	}
	if cursor < end {
		missing << ByteSpan{
			start: cursor
			end:   end
		}
	}
	return missing
}

pub fn (mut c RangeReadCache) missing_spans(key string, start u64, end u64) ![]ByteSpan {
	validate_range_bounds(key, start, end)!
	c.mu.@lock()
	defer {
		c.mu.unlock()
	}
	c.prune_stale_key_locked(key)
	return c.compute_missing_locked(key, start, end)
}

// read_range returns the full contiguous byte slice if [start, end) is cached
// and fresh, or an empty slice alongside the exact sorted missing sub-ranges.
pub fn (mut c RangeReadCache) read_range(key string, start u64, end u64) !([]u8, []ByteSpan) {
	validate_range_bounds(key, start, end)!
	req_len := end - start
	if req_len > u64(0x7fffffff) {
		return error('range_read_cache.read_range: requested length ${req_len} exceeds 2 GiB')
	}
	c.mu.@lock()
	defer {
		c.mu.unlock()
	}
	c.prune_stale_key_locked(key)
	missing := c.compute_missing_locked(key, start, end)
	if missing.len > 0 {
		if missing.len == 1 && missing[0].start == start && missing[0].end == end {
			c.misses++
		} else {
			c.partial_hits++
		}
		return []u8{}, missing
	}
	c.tick++
	now_tick := c.tick
	mut spans := c.keys[key]
	mut out := []u8{len: int(req_len)}
	for i := 0; i < spans.len; i++ {
		if spans[i].end <= start {
			continue
		}
		if spans[i].start >= end {
			break
		}
		ov_start := if spans[i].start > start { spans[i].start } else { start }
		ov_end := if spans[i].end < end { spans[i].end } else { end }
		src_off := int(ov_start - spans[i].start)
		dst_off := int(ov_start - start)
		copy_len := int(ov_end - ov_start)
		for j := 0; j < copy_len; j++ {
			out[dst_off + j] = spans[i].data[src_off + j]
		}
		spans[i].last_access = now_tick
	}
	c.keys[key] = spans
	c.hits++
	return out, []ByteSpan{}
}

// read_through satisfies [start, end) by fetching strictly missing sub-ranges
// via fetch(miss_start, miss_end), caching them, and returning the full slice.
pub fn (mut c RangeReadCache) read_through(key string, start u64, end u64, fetch fn (u64, u64) ![]u8) ![]u8 {
	validate_range_bounds(key, start, end)!
	data, missing := c.read_range(key, start, end)!
	if missing.len == 0 {
		return data
	}
	for sp in missing {
		want := sp.end - sp.start
		fetched := fetch(sp.start, sp.end)!
		if u64(fetched.len) != want {
			return error('range_read_cache.read_through: short fetch for [${sp.start}, ${sp.end}): got ${fetched.len}, want ${want}')
		}
		c.put(key, sp.start, fetched)!
	}
	full, rem := c.read_range(key, start, end)!
	if rem.len > 0 {
		return error('range_read_cache.read_through: range [${start}, ${end}) still incomplete after fetch')
	}
	return full
}

// invalidate_overlapping trims or removes cached spans overlapping [start, end).
pub fn (mut c RangeReadCache) invalidate_overlapping(key string, start u64, end u64) int {
	if key.len == 0 || end <= start {
		return 0
	}
	c.mu.@lock()
	defer {
		c.mu.unlock()
	}
	spans := c.keys[key] or { return 0 }
	mut next := []CachedSpan{cap: spans.len + 1}
	mut affected := 0
	for sp in spans {
		if sp.end <= start || sp.start >= end {
			next << sp
			continue
		}
		affected++
		sz := u64(sp.data.len)
		c.used_bytes = if c.used_bytes >= sz { c.used_bytes - sz } else { u64(0) }
		if sp.start < start {
			left := sp.data[..int(start - sp.start)].clone()
			c.used_bytes += u64(left.len)
			next << CachedSpan{
				start:        sp.start
				end:          start
				data:         left
				last_access:  sp.last_access
				displacement: sp.displacement
			}
		}
		if sp.end > end {
			right := sp.data[int(end - sp.start)..].clone()
			c.used_bytes += u64(right.len)
			next << CachedSpan{
				start:        end
				end:          sp.end
				data:         right
				last_access:  sp.last_access
				displacement: sp.displacement
			}
		}
	}
	if next.len == 0 {
		c.keys.delete(key)
	} else {
		next.sort(a.start < b.start)
		c.keys[key] = next
	}
	return affected
}

// record_displacement advances staleness displacement for cached spans of key
// (saturating u64) and evicts any spans exceeding max_staleness_displacement.
pub fn (mut c RangeReadCache) record_displacement(key string, delta u64) int {
	if key.len == 0 || delta == 0 {
		return 0
	}
	c.mu.@lock()
	defer {
		c.mu.unlock()
	}
	mut spans := c.keys[key] or { return 0 }
	for i := 0; i < spans.len; i++ {
		if spans[i].displacement > ~u64(0) - delta {
			spans[i].displacement = ~u64(0)
		} else {
			spans[i].displacement += delta
		}
	}
	c.keys[key] = spans
	return c.prune_stale_key_locked(key)
}

pub fn (c &RangeReadCache) stats() RangeCacheStats {
	mut mc := unsafe { &RangeReadCache(c) }
	mc.mu.@lock()
	defer {
		mc.mu.unlock()
	}
	mut span_count := 0
	for _, spans in mc.keys {
		span_count += spans.len
	}
	return RangeCacheStats{
		used_bytes:   mc.used_bytes
		max_bytes:    mc.max_total_bytes
		key_count:    mc.keys.len
		span_count:   span_count
		hits:         mc.hits
		partial_hits: mc.partial_hits
		misses:       mc.misses
		evictions:    mc.evictions
		stale_decays: mc.stale_decays
	}
}
