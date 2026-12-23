// Scope: Draft lookup-session pattern store persistence across calls.
// Targets: run_lookup_session_splice_with_store session reuse and turn accounting.
// Invariants: one session entry survives repeated calls with growing turn counts.
module draft

fn test_lookup_session_store_persists_across_calls() {
	mut store := new_session_pattern_store(300_000, 64, 12, 8192)
	mut sam := ReplaySAM{}
	prefix := [u32(10), 11, 12, 13, 14, 15]
	first := run_lookup_session_splice_with_store(prefix, prefix, []u32{}, mut sam, []u16{},
		6, 4, []u32{}, 'sess-a', 1000, mut store)
	assert first.ingested_ok
	assert 'sess-a' in store.sessions
	second := run_lookup_session_splice_with_store(prefix, prefix, []u32{}, mut sam, []u16{},
		6, 4, []u32{}, 'sess-a', 2000, mut store)
	assert second.ingested_ok
	assert store.sessions.len == 1
	assert store.sessions['sess-a'].turns >= 2
}
