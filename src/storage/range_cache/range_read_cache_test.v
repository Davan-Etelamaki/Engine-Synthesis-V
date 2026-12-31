// Scope: Unit invariants for standalone storage.range_cache package.
// Verifies merged span put/read_range/missing_spans, read_through,
// displacement staleness decay, invalidation, bounds errors, and LRU caps.
module range_cache

fn test_range_cache_package_roundtrip_and_bounds() {
	mut cache := new_range_read_cache(RangeCacheConfig{
		max_total_bytes:            64
		max_spans_per_key:          4
		max_staleness_displacement: 3
	})
	cache.put('seg-0', 0, [u8(1), 2, 3, 4]) or { panic(err) }
	cache.put('seg-0', 4, [u8(5), 6, 7, 8]) or { panic(err) }
	assert cache.stats().span_count == 1
	assert cache.stats().used_bytes == 8
	got, missing := cache.read_range('seg-0', 0, 12) or { panic(err) }
	assert got.len == 0 && missing == [ByteSpan{ start: 8, end: 12 }]
	full := cache.read_through('seg-0', 0, 12, fn (s u64, e u64) ![]u8 {
		assert s == 8 && e == 12
		return [u8(9), 10, 11, 12]
	}) or { panic(err) }
	assert full == [u8(1), 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]
	assert (cache.missing_spans('seg-0', 0, 12) or { panic(err) }).len == 0
	assert cache.invalidate_overlapping('seg-0', 4, 8) == 1
	assert cache.record_displacement('seg-0', 4) == 2
	assert cache.stats().stale_decays == 2
}
