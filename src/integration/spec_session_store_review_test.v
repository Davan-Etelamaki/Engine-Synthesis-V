// Scope: Draft lookup-session pattern store persistence across calls.
// Targets: run_lookup_session_splice_with_store session reuse and turn accounting.
// Invariants: one session entry survives repeated calls with growing turn counts.
module integration

import draft.control
import draft.replay
import draft.template

fn test_lookup_session_store_persists_across_calls() {
	mut pat_store := template.new_session_pattern_store(300_000, 64, 12, 8192)
	mut sam := replay.ReplaySAM{}
	prefix := [u32(10), 11, 12, 13, 14, 15]
	first := control.run_lookup_session_splice_with_store(prefix, prefix, []u32{}, mut sam, []u16{},
		6, 4, []u32{}, 'sess-a', 1000, mut pat_store)
	assert first.ingested_ok
	assert 'sess-a' in pat_store.sessions
	second := control.run_lookup_session_splice_with_store(prefix, prefix, []u32{}, mut sam, []u16{},
		6, 4, []u32{}, 'sess-a', 2000, mut pat_store)
	assert second.ingested_ok
	assert pat_store.sessions.len == 1
	assert pat_store.sessions['sess-a'].turns >= 2
}
