module contracts

// Compile-time invariants and lookup tables validated via V's `$comptime(...)`.
// Kept in a standalone `_test.v` so `$comptime(...)` runs on every `make test-v`
// without triggering V 0.5.3's `$comptime` + `json2` codegen interaction in imported builds.

const default_graph_buckets = [1, 2, 4, 6, 8, 16, 32, 48, 64, 128, 256]!

const default_replay_ladder = [15, 31, 63, 127, 255]!

const default_bucket_draft_widths = $comptime([default_graph_buckets[4] - 1, default_graph_buckets[5] - 1, default_graph_buckets[6] - 1, default_graph_buckets[7] - 1, default_graph_buckets[8] - 1, default_graph_buckets[9] - 1, default_graph_buckets[10] - 1]!)

const graph_buckets_strictly_increasing_ok = $comptime(default_graph_buckets[0] > 0 && default_graph_buckets[0] < default_graph_buckets[1] && default_graph_buckets[1] < default_graph_buckets[2] && default_graph_buckets[2] < default_graph_buckets[3] && default_graph_buckets[3] < default_graph_buckets[4] && default_graph_buckets[4] < default_graph_buckets[5] && default_graph_buckets[5] < default_graph_buckets[6] && default_graph_buckets[6] < default_graph_buckets[7] && default_graph_buckets[7] < default_graph_buckets[8] && default_graph_buckets[8] < default_graph_buckets[9] && default_graph_buckets[9] < default_graph_buckets[10] && default_graph_buckets[10] == 256)

const replay_ladder_reaches_255_ok = $comptime(default_replay_ladder[0] == 15 && default_replay_ladder[0] < default_replay_ladder[1] && default_replay_ladder[1] < default_replay_ladder[2] && default_replay_ladder[2] < default_replay_ladder[3] && default_replay_ladder[3] < default_replay_ladder[4] && default_replay_ladder[4] == 255)

fn test_comptime_invariants() {
	assert graph_buckets_strictly_increasing_ok
	assert replay_ladder_reaches_255_ok
	assert default_graph_buckets.len == 11
	assert default_graph_buckets[0] == 1
	assert default_graph_buckets[10] == 256
	assert default_bucket_draft_widths == [7, 15, 31, 47, 63, 127, 255]!
	mut cur := 0
	for expected in default_replay_ladder {
		cur = next_replay_ladder_width(cur, 256)
		assert cur == expected
	}
	assert cur == 255
}
