// Scope: IdleCompactContinuation cache-clear semantics for prepared idle summaries.
// Targets: invalidate_all, prepare_idle_summary, has_prepared, consume_for_continuation, invalidate.
// Invariants & Bounds: invalidate_all returns the exact count of distinct live sessions and leaves
//   zero residual entries (map empty, has_prepared false, consume none); empty/blank inputs ignored;
//   hits/misses are untouched by invalidation; repeated clears return 0; growth beyond initial cap.
// Roofline: O(sessions) map clear under one mutex; no GPU kernels.
module codecs

fn test_idle_compact_invalidate_all_empty_blank_and_repeat() {
	mut icc := new_idle_compact_continuation()
	assert icc.summaries.len == 0
	assert icc.invalidate_all() == 0
	assert icc.summaries.len == 0
	assert icc.summaries.keys().len == 0
	assert icc.hits == u64(0)
	assert icc.misses == u64(0)

	// Blank/empty session ids and blank summaries are never inserted.
	icc.prepare_idle_summary('', 1024, 'summary', 4)
	icc.prepare_idle_summary('blank', 1024, '   \t\n ', 4)
	assert icc.summaries.len == 0
	assert icc.invalidate_all() == 0

	// Clearing an already empty cache is idempotent and never mutates counters.
	assert icc.invalidate_all() == 0
	assert icc.hits == u64(0)
	assert icc.misses == u64(0)
}

fn test_idle_compact_invalidate_all_clears_entries_payloads_and_queries() {
	mut icc := new_idle_compact_continuation()
	icc.prepare_idle_summary('sess-a', 256, '  alpha summary  ', 0)
	icc.prepare_idle_summary('sess-b', 512, 'beta summary', 7)
	icc.prepare_idle_summary('sess-c', 1024, 'gamma summary', 99)
	assert icc.summaries.len == 3
	assert icc.has_prepared('sess-a')
	assert icc.has_prepared('sess-b')
	assert icc.has_prepared('sess-c')
	// Overwriting an existing session must not inflate the distinct-session count.
	icc.prepare_idle_summary('sess-b', 768, 'beta updated', 8)
	assert icc.summaries.len == 3
	// Prepared payload content is trimmed and token estimate is retained before clear.
	sm := icc.summaries['sess-b'] or {
		assert false, 'expected sess-b entry'
		return
	}
	assert sm.summary == 'beta updated'
	assert sm.summary_tokens == 8

	cleared := icc.invalidate_all()
	assert cleared == 3
	assert icc.summaries.len == 0
	assert icc.summaries.keys().len == 0
	assert icc.hits == u64(0)
	assert icc.misses == u64(0)
	// No session remains queryable or consumable; every miss is accounted.
	for sid in ['sess-a', 'sess-b', 'sess-c'] {
		assert !icc.has_prepared(sid)
		assert icc.consume_for_continuation(sid) == none
	}
	assert icc.misses == u64(3)
	assert icc.invalidate_all() == 0
	assert icc.summaries.len == 0

	// Cache remains usable after clear, and consumed entries are not re-counted by later clears.
	icc.prepare_idle_summary('sess-a', 2048, 'reborn', 4)
	assert icc.has_prepared('sess-a')
	assert icc.invalidate_all() == 1
	assert icc.summaries.len == 0
	icc.prepare_idle_summary('sess-a', 2048, 'reborn', 4)
	icc.prepare_idle_summary('sess-b', 4096, 'second', 5)
	consumed := icc.consume_for_continuation('sess-a') or {
		assert false, 'expected prepared summary after re-prepare'
		return
	}
	assert consumed.session_id == 'sess-a'
	assert consumed.summary == 'reborn'
	assert consumed.summary_tokens == 4
	assert consumed.consumed
	assert icc.hits == u64(1)
	assert icc.summaries.len == 1
	assert icc.invalidate_all() == 1
	assert icc.summaries.len == 0
	assert icc.summaries.keys().len == 0
	assert icc.hits == u64(1)
	assert icc.misses == u64(3)
}

fn test_idle_compact_invalidate_all_growth_boundary_clears_all_pools() {
	mut icc := new_idle_compact_continuation()
	total := 300
	for i in 0 .. total {
		icc.prepare_idle_summary('sess-${i}', i * 13 + 1, 'summary-${i}', i + 1)
	}
	assert icc.summaries.len == total
	assert icc.has_prepared('sess-0')
	assert icc.has_prepared('sess-${total - 1}')
	// Freshly prepared map survives an intermediate single-session invalidation.
	assert icc.summaries.len == total
	icc.invalidate('sess-150')
	assert icc.summaries.len == total - 1
	assert !icc.has_prepared('sess-150')
	cleared := icc.invalidate_all()
	assert cleared == total - 1
	assert icc.summaries.len == 0
	assert icc.summaries.keys().len == 0
	for i in [0, 1, 50, 149, 150, 151, 299] {
		assert !icc.has_prepared('sess-${i}')
		if _ := icc.consume_for_continuation('sess-${i}') {
			assert false, 'residual summary after invalidate_all'
		}
	}
	assert icc.misses == u64(7)
	assert icc.invalidate_all() == 0
	assert icc.summaries.len == 0
	// Re-population after a bulk clear starts from a clean slate.
	icc.prepare_idle_summary('fresh', 8192, 'fresh body', 2)
	assert icc.has_prepared('fresh')
	assert icc.invalidate_all() == 1
	assert icc.summaries.len == 0
}
