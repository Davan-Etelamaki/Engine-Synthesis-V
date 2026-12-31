// Scope: Merged-interval RangeReadCache coalescing, missing-span diffing,
// read_through minimal fetches, displacement staleness decay, and LRU caps.
module storage

import os
import storage.range_cache

@[heap]
struct TestFetchLog {
mut:
	bytes u64
	spans []range_cache.ByteSpan
}

fn test_range_read_cache_merge_missing_and_overwrite_precedence() {
	mut cache := range_cache.new_range_read_cache(range_cache.RangeCacheConfig{
		max_total_bytes:   4096
		max_spans_per_key: 16
	})
	cache.put('shard-a', 10, [u8(10), 11, 12, 13, 14]) or { panic(err) } // [10, 15)
	cache.put('shard-a', 15, [u8(15), 16, 17, 18, 19]) or { panic(err) } // adjacent [15, 20)
	assert cache.stats().span_count == 1
	assert cache.stats().used_bytes == 10

	// Overlapping overwrite replaces [13, 17) with new bytes while staying 1 merged span.
	cache.put('shard-a', 13, [u8(93), 94, 95, 96]) or { panic(err) }
	assert cache.stats().span_count == 1
	assert cache.stats().used_bytes == 10
	got, miss := cache.read_range('shard-a', 10, 20) or { panic(err) }
	assert miss.len == 0
	assert got == [u8(10), 11, 12, 93, 94, 95, 96, 17, 18, 19]

	// Add second disjoint span [25, 30) and verify multi-gap missing_spans diff.
	cache.put('shard-a', 25, [u8(25), 26, 27, 28, 29]) or { panic(err) }
	gaps := cache.missing_spans('shard-a', 5, 35) or { panic(err) }
	assert gaps.len == 3
	assert gaps[0] == range_cache.ByteSpan{ start: 5, end: 10 }
	assert gaps[1] == range_cache.ByteSpan{ start: 20, end: 25 }
	assert gaps[2] == range_cache.ByteSpan{ start: 30, end: 35 }

	// read_through fetches strictly missing gaps (5+5+5 = 15 bytes, not 30).
	mut oracle := []u8{len: 40}
	for i := 0; i < oracle.len; i++ {
		oracle[i] = u8(i)
	}
	oracle[13] = 93
	oracle[14] = 94
	oracle[15] = 95
	oracle[16] = 96
	mut log := &TestFetchLog{}
	full := cache.read_through('shard-a', 5, 35, fn [oracle, mut log] (s u64, e u64) ![]u8 {
		log.bytes += e - s
		log.spans << range_cache.ByteSpan{ start: s, end: e }
		return oracle[int(s)..int(e)].clone()
	}) or { panic(err) }
	assert log.bytes == 15
	assert log.spans == gaps
	assert full == oracle[5..35]
	assert cache.stats().span_count == 1
	assert cache.stats().used_bytes == 30
}

fn test_range_read_cache_displacement_decay_invalidate_and_lru_caps() {
	mut cache := range_cache.new_range_read_cache(range_cache.RangeCacheConfig{
		max_total_bytes:            16
		max_spans_per_key:          2
		max_staleness_displacement: 5
	})
	cache.put('k1', 0, [u8(1), 2, 3, 4]) or { panic(err) }
	assert cache.record_displacement('k1', 5) == 0
	assert cache.stats().span_count == 1

	// Refresh span at [10, 14) with displacement=0; older span [0, 4) now at displacement=5.
	cache.put('k1', 10, [u8(10), 11, 12, 13]) or { panic(err) }
	// Advance displacement by 1 -> [0, 4) hits 6 > 5 (decayed), [10, 14) hits 1 <= 5 (kept).
	assert cache.record_displacement('k1', 1) == 1
	assert cache.stats().stale_decays == 1
	assert cache.stats().span_count == 1
	assert (cache.missing_spans('k1', 10, 14) or { panic(err) }).len == 0
	assert (cache.missing_spans('k1', 0, 4) or { panic(err) }).len == 1

	// invalidate_overlapping splits [10, 16) into [10, 12) and [14, 16).
	cache.put('k1', 14, [u8(14), 15]) or { panic(err) }
	assert cache.invalidate_overlapping('k1', 12, 14) == 1
	assert cache.stats().span_count == 2
	assert (cache.missing_spans('k1', 12, 14) or { panic(err) }).len == 1

	// max_total_bytes=16 and max_spans_per_key=2 must evict oldest spans.
	cache.put('k2', 0, [u8(20), 21, 22, 23, 24, 25, 26, 27]) or { panic(err) }
	cache.put('k3', 0, [u8(30), 31, 32, 33, 34, 35, 36, 37]) or { panic(err) }
	st := cache.stats()
	assert st.used_bytes <= 16
	assert st.evictions >= 1

	// Validation errors fail loudly.
	mut bad_range := false
	_ = cache.missing_spans('k2', 5, 5) or {
		bad_range = true
		[]range_cache.ByteSpan{}
	}
	assert bad_range
	mut ovf_err := false
	cache.put('k2', ~u64(0) - 2, [u8(1), 2, 3, 4]) or { ovf_err = true }
	assert ovf_err
	mut big_err := false
	cache.put('k2', 0, []u8{len: 32}) or { big_err = true }
	assert big_err
}

fn test_disk_tier_range_read_cache_wiring_and_invalidation() {
	dir := os.join_path(os.temp_dir(), 'es_dt_rangecache_${os.getpid()}')
	os.rmdir_all(dir) or {}
	os.mkdir_all(dir) or { panic(err) }
	defer {
		os.rmdir_all(dir) or {}
	}
	mut dt := new_disk_tier(dir, 8)
	defer {
		dt.close_all()
	}
	assert dt.range_cache_active
	payload := [u8(1), 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]
	dt.put_page(0xabc1, payload) or { panic(err) }
	// First read populates RangeReadCache via read_through; second read hits cache cleanly.
	g1 := dt.get_page(0xabc1) or { panic(err) }
	assert g1 == payload
	assert dt.stats().range_cache_bytes == u64(payload.len)
	hits_before := dt.stats().range_cache_hits
	g2 := dt.get_page(0xabc1) or { panic(err) }
	assert g2 == payload
	assert dt.stats().range_cache_hits == hits_before + 1

	// delete_page invalidates cached segment range bytes cleanly.
	assert dt.delete_page(0xabc1)
	assert dt.stats().range_cache_bytes == 0

	// close_all resets any remaining cached bytes.
	dt.put_page(0xabc2, payload) or { panic(err) }
	_ = dt.get_page(0xabc2) or { panic(err) }
	assert dt.stats().range_cache_bytes == u64(payload.len)
	dt.close_all()
	assert dt.stats().range_cache_bytes == 0
}
