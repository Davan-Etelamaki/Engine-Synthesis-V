module tokenizer

// ============================================================================
// 4. ShortPretokenCache: 32B Cache-Line-Pair Open-Addressed Table (u128 Key)
// ============================================================================

pub const short_pretoken_max_bytes = 15
pub const short_cache_val_spill = u64(0x80)
pub const short_cache_inline_tok0_limit = u32(1 << 24)
pub const short_cache_default_max_entries = 65536
pub const short_cache_default_max_arena_len = 262144

// ShortPretokenKey packs a 1..15 byte pretoken into 128 bits (lo, hi) with
// length in the top byte of hi. Empty sentinel is {0, 0}.
pub struct ShortPretokenKey {
pub:
	lo u64
	hi u64
}

// ShortPretokenEntry is exactly 32 bytes: 16B key + 8B val + 8B ext.
// Even home bucket (idx & mask & ~1) places slots idx and idx+1 in one 64B cache line.
pub struct ShortPretokenEntry {
pub:
	key ShortPretokenKey
	val u64
	ext u64
}

pub fn pack_short_pretoken_key(bytes []u8) !ShortPretokenKey {
	if bytes.len == 0 || bytes.len > short_pretoken_max_bytes {
		return error('short pretoken length ${bytes.len} out of range 1..15')
	}
	mut lo := u64(0)
	mut hi := u64(0)
	for i := 0; i < bytes.len; i++ {
		if i < 8 {
			lo |= u64(bytes[i]) << u64(i * 8)
		} else {
			hi |= u64(bytes[i]) << u64((i - 8) * 8)
		}
	}
	hi |= u64(bytes.len) << 56
	return ShortPretokenKey{
		lo: lo
		hi: hi
	}
}

@[inline]
fn pack_short_str_fast(s string) ShortPretokenKey {
	n := s.len
	mut lo := u64(0)
	mut hi := u64(n) << 56
	unsafe {
		p := s.str
		if n <= 8 {
			match n {
				1 {
					lo = u64(p[0])
				}
				2 {
					lo = u64(p[0]) | (u64(p[1]) << 8)
				}
				3 {
					lo = u64(p[0]) | (u64(p[1]) << 8) | (u64(p[2]) << 16)
				}
				4 {
					lo = u64(p[0]) | (u64(p[1]) << 8) | (u64(p[2]) << 16) | (u64(p[3]) << 24)
				}
				5 {
					lo = u64(p[0]) | (u64(p[1]) << 8) | (u64(p[2]) << 16) | (u64(p[3]) << 24) | (u64(p[4]) << 32)
				}
				6 {
					lo = u64(p[0]) | (u64(p[1]) << 8) | (u64(p[2]) << 16) | (u64(p[3]) << 24) | (u64(p[4]) << 32) | (u64(p[5]) << 40)
				}
				7 {
					lo = u64(p[0]) | (u64(p[1]) << 8) | (u64(p[2]) << 16) | (u64(p[3]) << 24) | (u64(p[4]) << 32) | (u64(p[5]) << 40) | (u64(p[6]) << 48)
				}
				8 {
					lo = u64(p[0]) | (u64(p[1]) << 8) | (u64(p[2]) << 16) | (u64(p[3]) << 24) | (u64(p[4]) << 32) | (u64(p[5]) << 40) | (u64(p[6]) << 48) | (u64(p[7]) << 56)
				}
				else {}
			}
		} else {
			lo = u64(p[0]) | (u64(p[1]) << 8) | (u64(p[2]) << 16) | (u64(p[3]) << 24) | (u64(p[4]) << 32) | (u64(p[5]) << 40) | (u64(p[6]) << 48) | (u64(p[7]) << 56)
			match n {
				9 {
					hi |= u64(p[8])
				}
				10 {
					hi |= u64(p[8]) | (u64(p[9]) << 8)
				}
				11 {
					hi |= u64(p[8]) | (u64(p[9]) << 8) | (u64(p[10]) << 16)
				}
				12 {
					hi |= u64(p[8]) | (u64(p[9]) << 8) | (u64(p[10]) << 16) | (u64(p[11]) << 24)
				}
				13 {
					hi |= u64(p[8]) | (u64(p[9]) << 8) | (u64(p[10]) << 16) | (u64(p[11]) << 24) | (u64(p[12]) << 32)
				}
				14 {
					hi |= u64(p[8]) | (u64(p[9]) << 8) | (u64(p[10]) << 16) | (u64(p[11]) << 24) | (u64(p[12]) << 32) | (u64(p[13]) << 40)
				}
				15 {
					hi |= u64(p[8]) | (u64(p[9]) << 8) | (u64(p[10]) << 16) | (u64(p[11]) << 24) | (u64(p[12]) << 32) | (u64(p[13]) << 40) | (u64(p[14]) << 48)
				}
				else {}
			}
		}
	}
	return ShortPretokenKey{
		lo: lo
		hi: hi
	}
}

@[inline]
pub fn pack_short_pretoken_str(s string) !ShortPretokenKey {
	if s.len == 0 || s.len > short_pretoken_max_bytes {
		return error('short pretoken length ${s.len} out of range 1..15')
	}
	return pack_short_str_fast(s)
}

@[inline]
fn short_key_is_empty(k ShortPretokenKey) bool {
	return (k.lo | k.hi) == 0
}

@[inline]
fn short_key_eq(a ShortPretokenKey, b ShortPretokenKey) bool {
	return a.lo == b.lo && a.hi == b.hi
}

@[inline]
fn hash_short_key(k ShortPretokenKey) u64 {
	mut h := k.lo ^ (k.hi * u64(0x9E3779B97F4A7C15))
	h ^= h >> 30
	h *= u64(0xBF58476D1CE4E5B9)
	h ^= h >> 27
	h *= u64(0x94D049BB133111EB)
	h ^= h >> 31
	return h
}

// pack_inline_tokens packs 1..4 token IDs into (val, ext) with VAL_SPILL=0 when
// ids.len in 1..4 and ids[0] < 2^24. Returns (val, ext, true) on inline success,
// or (0, 0, false) if caller must spill to the token arena.
pub fn pack_inline_tokens(ids []u32) (u64, u64, bool) {
	if ids.len == 0 || ids.len > 4 {
		return 0, 0, false
	}
	if ids[0] >= short_cache_inline_tok0_limit {
		return 0, 0, false
	}
	t0 := u64(ids[0])
	t1 := if ids.len > 1 { u64(ids[1]) } else { u64(0) }
	t2 := if ids.len > 2 { u64(ids[2]) } else { u64(0) }
	t3 := if ids.len > 3 { u64(ids[3]) } else { u64(0) }
	val := u64(ids.len) | (t0 << 8) | (t1 << 32)
	ext := t2 | (t3 << 32)
	return val, ext, true
}

// pack_inline_tokens_fixed packs 1..4 token IDs from a fixed-size [16]u32 stack buffer
// into (val, ext) with VAL_SPILL=0 when n in 1..4 and ids[0] < 2^24.
pub fn pack_inline_tokens_fixed(ids [16]u32, n int) (u64, u64, bool) {
	if n <= 0 || n > 4 {
		return 0, 0, false
	}
	if ids[0] >= short_cache_inline_tok0_limit {
		return 0, 0, false
	}
	t0 := u64(ids[0])
	t1 := if n > 1 { u64(ids[1]) } else { u64(0) }
	t2 := if n > 2 { u64(ids[2]) } else { u64(0) }
	t3 := if n > 3 { u64(ids[3]) } else { u64(0) }
	val := u64(n) | (t0 << 8) | (t1 << 32)
	ext := t2 | (t3 << 32)
	return val, ext, true
}

// unpack_inline_tokens decodes an inline (VAL_SPILL == 0) (val, ext) pair into token IDs.
pub fn unpack_inline_tokens(val u64, ext u64) []u32 {
	if (val & short_cache_val_spill) != 0 {
		return []u32{}
	}
	count := int(val & u64(0x7F))
	if count <= 0 || count > 4 {
		return []u32{}
	}
	mut out := []u32{cap: count}
	out << u32((val >> 8) & u64(0xFFFFFF))
	if count >= 2 {
		out << u32(val >> 32)
	}
	if count >= 3 {
		out << u32(ext & u64(0xFFFFFFFF))
	}
	if count >= 4 {
		out << u32(ext >> 32)
	}
	return out
}

pub struct ShortPretokenCache {
pub mut:
	entries       []ShortPretokenEntry
	token_arena   []u32
	mask          u64
	count         int
	cap_slots     int
	max_entries   int = short_cache_default_max_entries
	max_arena_len int = short_cache_default_max_arena_len
	generations   u64
}

fn next_pow2_min4(n int) int {
	max_cap := 1 << 30
	if n >= max_cap {
		return max_cap
	}
	mut p := 4
	for p < n && p < max_cap {
		p <<= 1
	}
	return p
}

// new_short_pretoken_cache allocates a power-of-two (>= 4) open-addressed table of 32-byte
// ShortPretokenEntry slots with even cache-line-pair home buckets.
pub fn new_short_pretoken_cache(initial_cap int) ShortPretokenCache {
	cap_slots := next_pow2_min4(initial_cap)
	return ShortPretokenCache{
		entries:       []ShortPretokenEntry{len: cap_slots}
		token_arena:   []u32{}
		mask:          u64(cap_slots - 1)
		count:         0
		cap_slots:     cap_slots
		max_entries:   short_cache_default_max_entries
		max_arena_len: short_cache_default_max_arena_len
		generations:   1
	}
}

// load_factor returns current occupancy ratio in [0.0, 1.0].
pub fn (c &ShortPretokenCache) load_factor() f64 {
	if c.cap_slots <= 0 {
		return 0.0
	}
	return f64(c.count) / f64(c.cap_slots)
}

// clear resets all slots and truncates the spill arena in-place without reallocating.
pub fn (mut c ShortPretokenCache) clear() {
	for i := 0; i < c.entries.len; i++ {
		c.entries[i] = ShortPretokenEntry{}
	}
	c.token_arena.clear()
	c.count = 0
	c.generations++
}

fn (mut c ShortPretokenCache) grow() {
	old_entries := c.entries.clone()
	old_arena := c.token_arena.clone()
	new_cap := c.cap_slots << 1
	c.entries = []ShortPretokenEntry{len: new_cap}
	c.token_arena = []u32{cap: old_arena.len}
	c.mask = u64(new_cap - 1)
	c.cap_slots = new_cap
	c.count = 0

	for e in old_entries {
		if short_key_is_empty(e.key) {
			continue
		}
		mut val := e.val
		mut ext := e.ext
		if (val & short_cache_val_spill) != 0 {
			old_off := int(val >> 32)
			n := int(ext)
			new_off := c.token_arena.len
			for i := 0; i < n; i++ {
				c.token_arena << old_arena[old_off + i]
			}
			val = (u64(n) & u64(0x7F)) | short_cache_val_spill | (u64(new_off) << 32)
		}
		c.insert_raw(e.key, val, ext)
	}
}

fn (mut c ShortPretokenCache) insert_raw(key ShortPretokenKey, val u64, ext u64) {
	// Even home bucket: slots idx and idx+1 share one 64B cache line.
	mask := c.mask
	cap_slots := c.cap_slots
	mut idx := (hash_short_key(key) & mask) & (~u64(1))
	unsafe {
		entries_ptr := &ShortPretokenEntry(c.entries.data)
		for step := 0; step < cap_slots; step++ {
			cur := &entries_ptr[idx]
			if (cur.key.lo | cur.key.hi) == 0 {
				entries_ptr[idx] = ShortPretokenEntry{
					key: key
					val: val
					ext: ext
				}
				c.count++
				return
			}
			if cur.key.lo == key.lo && cur.key.hi == key.hi {
				entries_ptr[idx] = ShortPretokenEntry{
					key: key
					val: val
					ext: ext
				}
				return
			}
			idx = (idx + 1) & mask
		}
	}
}

// get looks up a 1..15 byte pretoken and returns its cached token IDs on hit.
pub fn (c &ShortPretokenCache) get(bytes []u8) ?[]u32 {
	key := pack_short_pretoken_key(bytes) or { return none }
	mut idx := (hash_short_key(key) & c.mask) & (~u64(1))
	mut spill_off := -1
	mut spill_n := 0
	for step := 0; step < c.cap_slots; step++ {
		cur := c.entries[int(idx)]
		if short_key_is_empty(cur.key) {
			return none
		}
		if short_key_eq(cur.key, key) {
			if (cur.val & short_cache_val_spill) == 0 {
				return unpack_inline_tokens(cur.val, cur.ext)
			}
			off := int(cur.val >> 32)
			n := int(cur.ext)
			if off < 0 || n < 0 || off + n > c.token_arena.len {
				return none
			}
			spill_off = off
			spill_n = n
			break
		}
		idx = (idx + 1) & c.mask
	}
	if spill_off >= 0 {
		return c.token_arena[spill_off..spill_off + spill_n].clone()
	}
	return none
}

// get_str looks up a 1..15 byte string pretoken without allocating a []u8 copy.
pub fn (c &ShortPretokenCache) get_str(s string) ?[]u32 {
	if c.cap_slots <= 0 {
		return none
	}
	key := pack_short_pretoken_str(s) or { return none }
	mask := c.mask
	cap_slots := c.cap_slots
	mut idx := (hash_short_key(key) & mask) & (~u64(1))
	mut spill_off := -1
	mut spill_n := 0
	unsafe {
		entries_ptr := &ShortPretokenEntry(c.entries.data)
		for step := 0; step < cap_slots; step++ {
			cur := &entries_ptr[idx]
			if (cur.key.lo | cur.key.hi) == 0 {
				return none
			}
			if cur.key.lo == key.lo && cur.key.hi == key.hi {
				if (cur.val & short_cache_val_spill) == 0 {
					return unpack_inline_tokens(cur.val, cur.ext)
				}
				off := int(cur.val >> 32)
				n := int(cur.ext)
				if off < 0 || n < 0 || off + n > c.token_arena.len {
					return none
				}
				spill_off = off
				spill_n = n
				break
			}
			idx = (idx + 1) & mask
		}
	}
	if spill_off >= 0 {
		return c.token_arena[spill_off..spill_off + spill_n].clone()
	}
	return none
}

// append_str looks up a 1..15 byte string pretoken and appends its cached token IDs
// directly into `out` with zero intermediate slice allocation.
pub fn (c &ShortPretokenCache) append_str(s string, mut out []u32) bool {
	if c.cap_slots <= 0 || s.len == 0 || s.len > short_pretoken_max_bytes {
		return false
	}
	key := pack_short_str_fast(s)
	mask := c.mask
	cap_slots := c.cap_slots
	mut idx := (hash_short_key(key) & mask) & (~u64(1))
	unsafe {
		entries_ptr := &ShortPretokenEntry(c.entries.data)
		for step := 0; step < cap_slots; step++ {
			cur := &entries_ptr[idx]
			if (cur.key.lo | cur.key.hi) == 0 {
				return false
			}
			if cur.key.lo == key.lo && cur.key.hi == key.hi {
				val := cur.val
				ext := cur.ext
				if (val & short_cache_val_spill) == 0 {
					count := int(val & u64(0x7F))
					if count <= 0 || count > 4 {
						return false
					}
					out << u32((val >> 8) & u64(0xFFFFFF))
					if count >= 2 {
						out << u32(val >> 32)
					}
					if count >= 3 {
						out << u32(ext & u64(0xFFFFFFFF))
					}
					if count >= 4 {
						out << u32(ext >> 32)
					}
					return true
				}
				off := int(val >> 32)
				n := int(ext)
				if off < 0 || n < 0 || off + n > c.token_arena.len {
					return false
				}
				arena_ptr := &u32(c.token_arena.data)
				for i := 0; i < n; i++ {
					out << arena_ptr[off + i]
				}
				return true
			}
			idx = (idx + 1) & mask
		}
	}
	return false
}

fn (c &ShortPretokenCache) find_slot(key ShortPretokenKey) int {
	if c.cap_slots <= 0 {
		return -1
	}
	mask := c.mask
	cap_slots := c.cap_slots
	mut idx := (hash_short_key(key) & mask) & (~u64(1))
	unsafe {
		entries_ptr := &ShortPretokenEntry(c.entries.data)
		for step := 0; step < cap_slots; step++ {
			cur := &entries_ptr[idx]
			if (cur.key.lo | cur.key.hi) == 0 {
				return -1
			}
			if cur.key.lo == key.lo && cur.key.hi == key.hi {
				return int(idx)
			}
			idx = (idx + 1) & mask
		}
	}
	return -1
}

// put_str inserts or updates a 1..15 byte string pretoken without allocating a []u8 copy.
pub fn (mut c ShortPretokenCache) put_str(s string, ids []u32) bool {
	if ids.len == 0 || c.cap_slots <= 0 {
		return false
	}
	key := pack_short_pretoken_str(s) or { return false }
	val_in, ext_in, is_inline := pack_inline_tokens(ids)
	existing_idx := c.find_slot(key)
	if existing_idx >= 0 {
		if is_inline {
			c.entries[existing_idx] = ShortPretokenEntry{
				key: key
				val: val_in
				ext: ext_in
			}
			return true
		}
		cur := c.entries[existing_idx]
		if (cur.val & short_cache_val_spill) != 0 {
			old_off := int(cur.val >> 32)
			old_n := int(cur.ext)
			if old_off >= 0 && old_off + old_n <= c.token_arena.len && ids.len <= old_n {
				for i := 0; i < ids.len; i++ {
					c.token_arena[old_off + i] = ids[i]
				}
				val_sp := (u64(ids.len) & u64(0x7F)) | short_cache_val_spill | (u64(old_off) << 32)
				c.entries[existing_idx] = ShortPretokenEntry{
					key: key
					val: val_sp
					ext: u64(ids.len)
				}
				return true
			}
		}
		max_a := if c.max_arena_len > 0 { c.max_arena_len } else { short_cache_default_max_arena_len }
		if c.token_arena.len + ids.len > max_a {
			return false
		}
		off := c.token_arena.len
		for id in ids {
			c.token_arena << id
		}
		val_sp := (u64(ids.len) & u64(0x7F)) | short_cache_val_spill | (u64(off) << 32)
		c.entries[existing_idx] = ShortPretokenEntry{
			key: key
			val: val_sp
			ext: u64(ids.len)
		}
		return true
	}
	max_e := if c.max_entries > 0 { c.max_entries } else { short_cache_default_max_entries }
	if c.count >= max_e {
		return false
	}
	if !is_inline {
		max_a := if c.max_arena_len > 0 { c.max_arena_len } else { short_cache_default_max_arena_len }
		if c.token_arena.len + ids.len > max_a {
			return false
		}
	}
	if c.load_factor() >= 0.75 || (c.count + 1) * 4 > c.cap_slots * 3 {
		c.grow()
	}
	if is_inline {
		c.insert_raw(key, val_in, ext_in)
		return true
	}
	off := c.token_arena.len
	for id in ids {
		c.token_arena << id
	}
	val_sp := (u64(ids.len) & u64(0x7F)) | short_cache_val_spill | (u64(off) << 32)
	ext_sp := u64(ids.len)
	c.insert_raw(key, val_sp, ext_sp)
	return true
}

// put_str_fixed inserts or updates a 1..15 byte string pretoken from a fixed-size [16]u32
// stack buffer with zero heap allocation on inline entries.
pub fn (mut c ShortPretokenCache) put_str_fixed(s string, ids [16]u32, n int) bool {
	if n <= 0 || n > 16 || c.cap_slots <= 0 || s.len == 0 || s.len > short_pretoken_max_bytes {
		return false
	}
	key := pack_short_str_fast(s)
	val_in, ext_in, is_inline := pack_inline_tokens_fixed(ids, n)
	existing_idx := c.find_slot(key)
	if existing_idx >= 0 {
		if is_inline {
			c.entries[existing_idx] = ShortPretokenEntry{
				key: key
				val: val_in
				ext: ext_in
			}
			return true
		}
		cur := c.entries[existing_idx]
		if (cur.val & short_cache_val_spill) != 0 {
			old_off := int(cur.val >> 32)
			old_n := int(cur.ext)
			if old_off >= 0 && old_off + old_n <= c.token_arena.len && n <= old_n {
				for i := 0; i < n; i++ {
					c.token_arena[old_off + i] = ids[i]
				}
				val_sp := (u64(n) & u64(0x7F)) | short_cache_val_spill | (u64(old_off) << 32)
				c.entries[existing_idx] = ShortPretokenEntry{
					key: key
					val: val_sp
					ext: u64(n)
				}
				return true
			}
		}
		max_a := if c.max_arena_len > 0 { c.max_arena_len } else { short_cache_default_max_arena_len }
		if c.token_arena.len + n > max_a {
			return false
		}
		off := c.token_arena.len
		for i := 0; i < n; i++ {
			c.token_arena << ids[i]
		}
		val_sp := (u64(n) & u64(0x7F)) | short_cache_val_spill | (u64(off) << 32)
		c.entries[existing_idx] = ShortPretokenEntry{
			key: key
			val: val_sp
			ext: u64(n)
		}
		return true
	}
	max_e := if c.max_entries > 0 { c.max_entries } else { short_cache_default_max_entries }
	if c.count >= max_e {
		return false
	}
	if !is_inline {
		max_a := if c.max_arena_len > 0 { c.max_arena_len } else { short_cache_default_max_arena_len }
		if c.token_arena.len + n > max_a {
			return false
		}
	}
	if c.load_factor() >= 0.75 || (c.count + 1) * 4 > c.cap_slots * 3 {
		c.grow()
	}
	if is_inline {
		c.insert_raw(key, val_in, ext_in)
		return true
	}
	off := c.token_arena.len
	for i := 0; i < n; i++ {
		c.token_arena << ids[i]
	}
	val_sp := (u64(n) & u64(0x7F)) | short_cache_val_spill | (u64(off) << 32)
	ext_sp := u64(n)
	c.insert_raw(key, val_sp, ext_sp)
	return true
}
