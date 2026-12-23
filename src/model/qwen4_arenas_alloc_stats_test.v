module model

// Scope: 64 MiB chunked weight arena allocation lifecycle, multi-chunk growth,
// oversized tensor chunks, utilization math, and weight_arena_stats accessor.
// Targets: weight_arena_stats, ChunkedWeightArena.alloc, ChunkedWeightArena.free_all.
// Invariants: stats equal live chunk/total_alloced/total_used/used/alloced;
// allocate/validate/reuse across growth boundaries then clean reset on free_all.

import math

fn wa_alloc_fails(mut wa ChunkedWeightArena) bool {
	_, _, _ := wa.alloc(0) or { return true }
	return false
}

fn wa_check_stats(m &Qwen4ExpModel, want_chunks int, want_alloced u64, want_used u64) {
	chunks, alloced, used, util := m.weight_arena_stats()
	assert chunks == want_chunks
	assert alloced == want_alloced
	assert used == want_used
	if want_alloced == 0 {
		assert util == 0.0
	} else {
		assert math.abs(util - f64(want_used) / f64(want_alloced)) <= 1e-12
	}
}

fn test_weight_arena_stats_growth_boundaries_and_free_all() {
	mut m := Qwen4ExpModel{}
	m.weight_arena = new_chunked_weight_arena(4096, true)
	assert m.weight_arena.chunk_bytes == 4096
	assert m.weight_arena.align_bytes == 256
	assert m.weight_arena.dry_run == true
	// Fresh arena: zero chunks/bytes/utilization.
	wa_check_stats(m, 0, 0, 0)

	// First allocation uses a fresh 4096-byte chunk.
	c0, o0, p0 := m.weight_arena.alloc(1000) or { panic(err) }
	assert c0 == 0
	assert o0 == 0
	assert p0 != unsafe { nil }
	wa_check_stats(m, 1, 4096, 1000)
	assert m.weight_arena.alloc_count == 1

	// Align 1000 -> 1024; 1024 + 2000 = 3024 <= 4096 reuses chunk 0.
	c1, o1, p1 := m.weight_arena.alloc(2000) or { panic(err) }
	assert c1 == 0
	assert o1 == 1024
	assert p1 == unsafe { voidptr(u64(p0) + 1024) }
	wa_check_stats(m, 1, 4096, 3000)
	assert m.weight_arena.alloc_count == 2

	// Align 3024 -> 3072; 3072 + 1500 = 4572 > 4096 triggers a second chunk.
	c2, o2, p2 := m.weight_arena.alloc(1500) or { panic(err) }
	assert c2 == 1
	assert o2 == 0
	assert p2 != unsafe { nil }
	assert p2 != p0
	wa_check_stats(m, 2, 8192, 4500)
	assert m.weight_arena.alloc_count == 3

	// Oversized (10000 > chunk_bytes) allocation gets its own aligned chunk capacity.
	c3, o3, p3 := m.weight_arena.alloc(10000) or { panic(err) }
	assert c3 == 2
	assert o3 == 0
	assert p3 != unsafe { nil }
	assert p3 != p2
	assert m.weight_arena.chunks[2].capacity == 10240
	assert m.weight_arena.chunks[2].used == 10000
	// total_alloced = 4096 + 4096 + 10240 = 18432; used = 1000 + 2000 + 1500 + 10000.
	wa_check_stats(m, 3, 18432, 14500)
	assert m.weight_arena.alloc_count == 4

	// Next-fit back into chunk 2: align 10000 -> 10240; 10240 + 1 > 10240 -> new chunk.
	c4, o4, _ := m.weight_arena.alloc(256) or { panic(err) }
	assert c4 == 3
	assert o4 == 0
	wa_check_stats(m, 4, 22528, 14756)

	// Zero-byte allocation fails closed and does not alter stats.
	assert wa_alloc_fails(mut m.weight_arena), 'zero-byte alloc must fail'
	wa_check_stats(m, 4, 22528, 14756)
	assert m.weight_arena.alloc_count == 5

	// free_all resets every counter and chunk; reuse afterwards starts from chunk 0.
	m.weight_arena.free_all()
	wa_check_stats(m, 0, 0, 0)
	assert m.weight_arena.alloc_count == 0
	assert m.weight_arena.chunks.len == 0
	c5, o5, p5 := m.weight_arena.alloc(512) or { panic(err) }
	assert c5 == 0
	assert o5 == 0
	assert p5 != unsafe { nil }
	wa_check_stats(m, 1, 4096, 512)
	assert m.weight_arena.alloc_count == 1

	// Repeated free_all is idempotent.
	m.weight_arena.free_all()
	m.weight_arena.free_all()
	wa_check_stats(m, 0, 0, 0)

	// Sub-4KiB requested chunk size falls back to the default 64MiB chunk size.
	tiny := new_chunked_weight_arena(1024, true)
	assert tiny.chunk_bytes == default_weight_arena_chunk_bytes
	// Boundary 4096 is honored as-is.
	assert new_chunked_weight_arena(4096, true).chunk_bytes == 4096
	assert new_chunked_weight_arena(8192, true).chunk_bytes == 8192
}

fn test_weight_arena_stats_utilization_exact_fraction() {
	mut m := Qwen4ExpModel{}
	m.weight_arena = new_chunked_weight_arena(8192, true)
	// 2048 + 2048 in one 8192 chunk: utilization = 4096/8192 = 0.5 exactly.
	m.weight_arena.alloc(2048) or { panic(err) }
	m.weight_arena.alloc(2048) or { panic(err) }
	wa_check_stats(m, 1, 8192, 4096)
	_, _, _, util := m.weight_arena_stats()
	assert util == 0.5
	// utilization() helper agrees with the stats accessor.
	assert m.weight_arena.utilization() == 0.5
	// A zero-capacity/empty arena reports utilization 0.0 (no divide-by-zero).
	empty := new_chunked_weight_arena(4096, true)
	assert empty.utilization() == 0.0
}
