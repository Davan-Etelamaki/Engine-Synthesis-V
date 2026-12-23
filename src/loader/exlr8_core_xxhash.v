module loader

// Pure-V XXH64 (seed 0) used by EXLR8 unit/dense checksums.
// Streaming API matches xxhash64's canonical algorithm; no external dependency.

const exlr8_xxh_prime1 = u64(11400714785074694791)
const exlr8_xxh_prime2 = u64(14029467366897019727)
const exlr8_xxh_prime3 = u64(1609587929392839161)
const exlr8_xxh_prime4 = u64(9650029242287828579)
const exlr8_xxh_prime5 = u64(2870177450012600261)

pub struct Exlr8Xxh64 {
mut:
	v1      u64
	v2      u64
	v3      u64
	v4      u64
	total   u64
	mem     [32]u8
	memsize int
}

pub fn exlr8_xxh64_new() Exlr8Xxh64 {
	return Exlr8Xxh64{
		v1:      exlr8_xxh_prime1 + exlr8_xxh_prime2
		v2:      exlr8_xxh_prime2
		v3:      u64(0)
		v4:      u64(0) - exlr8_xxh_prime1
		total:   u64(0)
		memsize: 0
	}
}

fn exlr8_xxh_rotl(x u64, r int) u64 {
	return (x << u32(r)) | (x >> u32(64 - r))
}

fn exlr8_xxh_round(acc u64, input u64) u64 {
	mut a := acc
	a += input * exlr8_xxh_prime2
	a = exlr8_xxh_rotl(a, 31)
	a *= exlr8_xxh_prime1
	return a
}

fn exlr8_xxh_merge(acc u64, val u64) u64 {
	mut a := acc
	a ^= exlr8_xxh_round(u64(0), val)
	a = a * exlr8_xxh_prime1 + exlr8_xxh_prime4
	return a
}

fn exlr8_xxh_le64(b []u8, off int) u64 {
	return u64(b[off]) | (u64(b[off + 1]) << 8) | (u64(b[off + 2]) << 16) | (u64(b[off + 3]) << 24)
		| (u64(b[off + 4]) << 32) | (u64(b[off + 5]) << 40) | (u64(b[off + 6]) << 48) | (u64(b[off + 7]) << 56)
}

fn exlr8_xxh_le32(b []u8, off int) u32 {
	return u32(b[off]) | (u32(b[off + 1]) << 8) | (u32(b[off + 2]) << 16) | (u32(b[off + 3]) << 24)
}

fn (mut h Exlr8Xxh64) strip(data []u8, start int) int {
	mut p := start
	for p + 32 <= data.len {
		h.v1 = exlr8_xxh_round(h.v1, exlr8_xxh_le64(data, p))
		h.v2 = exlr8_xxh_round(h.v2, exlr8_xxh_le64(data, p + 8))
		h.v3 = exlr8_xxh_round(h.v3, exlr8_xxh_le64(data, p + 16))
		h.v4 = exlr8_xxh_round(h.v4, exlr8_xxh_le64(data, p + 24))
		p += 32
	}
	return p
}

pub fn (mut h Exlr8Xxh64) update(data []u8) {
	if data.len == 0 {
		return
	}
	h.total += u64(data.len)
	mut p := 0
	if h.memsize + data.len < 32 {
		for i in 0 .. data.len {
			h.mem[h.memsize + i] = data[i]
		}
		h.memsize += data.len
		return
	}
	if h.memsize > 0 {
		fill := 32 - h.memsize
		for i in 0 .. fill {
			h.mem[h.memsize + i] = data[i]
		}
		h.v1 = exlr8_xxh_round(h.v1, exlr8_xxh_le64(h.mem[..], 0))
		h.v2 = exlr8_xxh_round(h.v2, exlr8_xxh_le64(h.mem[..], 8))
		h.v3 = exlr8_xxh_round(h.v3, exlr8_xxh_le64(h.mem[..], 16))
		h.v4 = exlr8_xxh_round(h.v4, exlr8_xxh_le64(h.mem[..], 24))
		p = fill
		h.memsize = 0
	}
	p = h.strip(data, p)
	if p < data.len {
		h.memsize = data.len - p
		for i in 0 .. h.memsize {
			h.mem[i] = data[p + i]
		}
	}
}

pub fn (h &Exlr8Xxh64) digest() u64 {
	mut hh := u64(0)
	if h.total >= 32 {
		hh = exlr8_xxh_rotl(h.v1, 1) + exlr8_xxh_rotl(h.v2, 7) + exlr8_xxh_rotl(h.v3, 12)
			+ exlr8_xxh_rotl(h.v4, 18)
		hh = exlr8_xxh_merge(hh, h.v1)
		hh = exlr8_xxh_merge(hh, h.v2)
		hh = exlr8_xxh_merge(hh, h.v3)
		hh = exlr8_xxh_merge(hh, h.v4)
	} else {
		hh = exlr8_xxh_prime5
	}
	hh += h.total
	// The tail is the buffered bytes, or (when total >= 32) the partial block.
	mut off := 0
	for off + 8 <= h.memsize {
		k1 := exlr8_xxh_round(u64(0), exlr8_xxh_le64(h.mem[..], off))
		hh ^= k1
		hh = exlr8_xxh_rotl(hh, 27) * exlr8_xxh_prime1 + exlr8_xxh_prime4
		off += 8
	}
	if off + 4 <= h.memsize {
		hh ^= u64(exlr8_xxh_le32(h.mem[..], off)) * exlr8_xxh_prime1
		hh = exlr8_xxh_rotl(hh, 23) * exlr8_xxh_prime2 + exlr8_xxh_prime3
		off += 4
	}
	for off < h.memsize {
		hh ^= u64(h.mem[off]) * exlr8_xxh_prime5
		hh = exlr8_xxh_rotl(hh, 11) * exlr8_xxh_prime1
		off++
	}
	hh ^= hh >> 33
	hh *= exlr8_xxh_prime2
	hh ^= hh >> 29
	hh *= exlr8_xxh_prime3
	hh ^= hh >> 32
	return hh
}

