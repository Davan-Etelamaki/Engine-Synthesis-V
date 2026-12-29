// Scope: Canonical pure-V Castagnoli CRC32C checksum correctness and slicing-by-8 tail parity.
// Targets: crc32c, crc32c_ptr.
// Invariants: standard check vector 0xe3069283, empty=0, nil=0, exact naive-reference parity across lengths 0..64.
module sys

fn crc32c_naive_ref(data []u8) u32 {
	mut crc := u32(0xffffffff)
	for b in data {
		crc ^= u32(b)
		for _ in 0 .. 8 {
			mask := u32(0) - (crc & u32(1))
			crc = (crc >> 1) ^ (u32(0x82f63b78) & mask)
		}
	}
	return ~crc
}

fn test_crc32c_known_vector_and_edge_cases() {
	assert crc32c([]u8{}) == u32(0)
	assert crc32c_ptr(unsafe { nil }, 16) == u32(0)
	assert crc32c_ptr(unsafe { nil }, 0) == u32(0)
	vec := '123456789'.bytes()
	want := u32(0xe3069283)
	assert crc32c(vec) == want
	assert crc32c_ptr(vec.data, vec.len) == want
	mut flipped := vec.clone()
	flipped[4] ^= u8(0x01)
	assert crc32c(flipped) != want
}

fn test_crc32c_slicing8_matches_bitwise_oracle() {
	for n in 0 .. 65 {
		mut buf := []u8{len: n}
		for i := 0; i < n; i++ {
			buf[i] = u8((i * 37 + 13) & 0xff)
		}
		assert crc32c(buf) == if n == 0 { u32(0) } else { crc32c_naive_ref(buf) }
	}
}
