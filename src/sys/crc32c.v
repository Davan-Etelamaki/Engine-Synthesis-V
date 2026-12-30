module sys

// Canonical pure-V Castagnoli CRC32C (polynomial 0x82f63b78) with slicing-by-8
// lookup tables. Zero C interop or #flag directives; callers on SSE4.2/ARM64
// hardware-CRC builds may keep an optional hardware fast path and fall back here.

fn init_crc32c_table() [256]u32 {
	mut tbl := [256]u32{}
	for i := u32(0); i < 256; i++ {
		mut c := i
		for _ in 0 .. 8 {
			mask := u32(0) - (c & u32(1))
			c = (c >> 1) ^ (u32(0x82f63b78) & mask)
		}
		tbl[i] = c
	}
	return tbl
}

fn init_crc32c_slicing8() [8][256]u32 {
	mut tbl := [8][256]u32{}
	base := init_crc32c_table()
	for i := 0; i < 256; i++ {
		tbl[0][i] = base[i]
	}
	for s := 1; s < 8; s++ {
		for i := 0; i < 256; i++ {
			prev := tbl[s - 1][i]
			tbl[s][i] = (prev >> 8) ^ base[prev & u32(0xff)]
		}
	}
	return tbl
}

const crc32c_table = init_crc32c_table()
const crc32c_slicing8 = init_crc32c_slicing8()

// crc32c_update_ptr updates a Castagnoli CRC32C checksum over `length` bytes at
// `ptr` starting from `seed` (pass 0 to begin a new checksum), using slicing-by-8
// with a byte-by-byte tail loop.
pub fn crc32c_update_ptr(seed u32, ptr &u8, length int) u32 {
	if length <= 0 || ptr == unsafe { nil } {
		return seed
	}
	mut crc := ~seed
	mut i := 0
	for i + 8 <= length {
		unsafe {
			lo := u32(ptr[i]) | (u32(ptr[i + 1]) << 8) | (u32(ptr[i + 2]) << 16) | (u32(ptr[i + 3]) << 24)
			hi := u32(ptr[i + 4]) | (u32(ptr[i + 5]) << 8) | (u32(ptr[i + 6]) << 16) | (u32(ptr[i + 7]) << 24)
			c := crc ^ lo
			crc = crc32c_slicing8[7][c & 0xff] ^ crc32c_slicing8[6][(c >> 8) & 0xff] ^ crc32c_slicing8[5][(c >> 16) & 0xff] ^ crc32c_slicing8[4][(c >> 24) & 0xff] ^ crc32c_slicing8[3][hi & 0xff] ^ crc32c_slicing8[2][(hi >> 8) & 0xff] ^ crc32c_slicing8[1][(hi >> 16) & 0xff] ^ crc32c_slicing8[0][(hi >> 24) & 0xff]
		}
		i += 8
	}
	for i < length {
		b := unsafe { ptr[i] }
		crc = crc32c_table[(crc ^ u32(b)) & u32(0xff)] ^ (crc >> 8)
		i++
	}
	return ~crc
}

// crc32c_ptr computes the Castagnoli CRC32C checksum over `length` bytes at `ptr`.
pub fn crc32c_ptr(ptr &u8, length int) u32 {
	return crc32c_update_ptr(0, ptr, length)
}

// crc32c computes the Castagnoli CRC32C checksum (polynomial 0x82f63b78).
pub fn crc32c(data []u8) u32 {
	if data.len == 0 {
		return 0
	}
	return crc32c_ptr(data.data, data.len)
}
