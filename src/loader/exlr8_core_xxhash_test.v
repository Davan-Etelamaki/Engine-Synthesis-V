// EXLR8 test-only one-shot xxhash64 helper.
// Scope: exercised only by independent golden-vector/core oracle tests; the
// production streaming hasher lives in src/loader/exlr8_core_xxhash.v.
// Targets: V 0.5.3 module loader; wraps exlr8_xxh64_new/update/digest.
// Invariants: empty and known inputs must match the XXH64 reference digests.
module loader

pub fn exlr8_xxh64_bytes(data []u8) u64 {
	mut h := exlr8_xxh64_new()
	h.update(data)
	return h.digest()
}

fn test_exlr8_xxh64_reference_vectors_and_streaming() {
	// Published XXH64 reference digests (seed 0).
	assert exlr8_xxh64_bytes([]u8{}) == u64(0xef46db3751d8e999)
	assert exlr8_xxh64_bytes('abc'.bytes()) == u64(0x44bc2cf5ad770999)
	data := 'the quick brown fox jumps over the lazy dog'.bytes()
	mut h := exlr8_xxh64_new()
	// Chunked updates must match the one-shot helper.
	mut off := 0
	for step in [1, 2, 3, 7, 13, 100] {
		end := if off + step <= data.len { off + step } else { data.len }
		if end > off {
			h.update(data[off..end])
			off = end
		}
	}
	assert off == data.len
	assert h.digest() == exlr8_xxh64_bytes(data)
	// Empty streaming hasher matches the empty digest.
	h2 := exlr8_xxh64_new()
	assert h2.digest() == u64(0xef46db3751d8e999)
}
