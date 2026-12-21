module tokenizer

import strings

pub const pair_rank_none = u32(0xffffffff)
pub const pair_slot_empty = u64(0xffffffffffffffff)
pub const default_dense_prefix = 2048
pub const pair_id_bits = u32(21)
pub const pair_id_mask = u64((u64(1) << 21) - 1)
pub const short_merge_max = 15
pub const small_merge_max = 32

const pair_fib_mult = u64(0x9E3779B97F4A7C15)

// ============================================================================
// Unicode & BPE Parity Primitives
// ============================================================================

// is_unicode_combining_mark returns true for Unicode General Category M (Mn, Mc, Me)
// code points so combining marks join letter runs instead of punctuation runs.
@[inline]
pub fn is_unicode_combining_mark(r rune) bool {
	cp := u32(r)
	if cp < 0x0300 {
		return false
	}
	// Combining Diacritical Marks (Mn)
	if cp <= 0x036F {
		return true
	}
	// Cyrillic combining marks
	if cp >= 0x0483 && cp <= 0x0489 {
		return true
	}
	// Hebrew points & accents
	if (cp >= 0x0591 && cp <= 0x05BD) || cp == 0x05BF || cp == 0x05C1 || cp == 0x05C2
		|| cp == 0x05C4 || cp == 0x05C5 || cp == 0x05C7 {
		return true
	}
	// Arabic harakat & koranic annotation marks
	if (cp >= 0x0610 && cp <= 0x061A) || (cp >= 0x064B && cp <= 0x065F) || cp == 0x0670
		|| (cp >= 0x06D6 && cp <= 0x06DC) || (cp >= 0x06DF && cp <= 0x06E4) || cp == 0x06E7
		|| cp == 0x06E8 || (cp >= 0x06EA && cp <= 0x06ED) {
		return true
	}
	// Devanagari vowel signs & marks (Mn + Mc)
	if (cp >= 0x0900 && cp <= 0x0903) || (cp >= 0x093A && cp <= 0x094F)
		|| (cp >= 0x0951 && cp <= 0x0957) || cp == 0x0962 || cp == 0x0963 {
		return true
	}
	// Bengali marks
	if (cp >= 0x0981 && cp <= 0x0983) || cp == 0x09BC || (cp >= 0x09BE && cp <= 0x09C4)
		|| cp == 0x09C7 || cp == 0x09C8 || (cp >= 0x09CB && cp <= 0x09CD) || cp == 0x09D7
		|| cp == 0x09E2 || cp == 0x09E3 {
		return true
	}
	// Thai combining marks
	if cp == 0x0E31 || (cp >= 0x0E34 && cp <= 0x0E3A) || (cp >= 0x0E47 && cp <= 0x0E4E) {
		return true
	}
	// Combining Diacritical Marks Extended / Supplement / Symbols (Mn + Me)
	if (cp >= 0x1AB0 && cp <= 0x1AFF) || (cp >= 0x1DC0 && cp <= 0x1DFF)
		|| (cp >= 0x20D0 && cp <= 0x20FF) {
		return true
	}
	// CJK / Kana combining marks
	if (cp >= 0x302A && cp <= 0x302F) || cp == 0x3099 || cp == 0x309A {
		return true
	}
	// Variation Selectors & Combining Half Marks
	if (cp >= 0xFE00 && cp <= 0xFE0F) || (cp >= 0xFE20 && cp <= 0xFE2F) {
		return true
	}
	// Variation Selectors Supplement
	if cp >= 0xE0100 && cp <= 0xE01EF {
		return true
	}
	return false
}

@[inline]
pub fn is_letter_or_mark(r rune) bool {
	return is_letter(r) || is_unicode_combining_mark(r)
}

@[inline]
pub fn is_punct_excluding_marks(r rune) bool {
	return !is_ws(r) && !is_letter_or_mark(r) && !is_number(r)
}

// fold_contraction_rune performs ASCII case-folding plus U+017F (LATIN SMALL LETTER LONG S) -> 's'.
@[inline]
fn fold_contraction_rune(r rune) rune {
	if r == rune(0x017F) {
		return `s`
	}
	return rune_ascii_lower(r)
}

// match_contraction_folded matches case-insensitive English contractions
// (?i:'s|'t|'re|'ve|'m|'ll|'d) including Unicode U+017F folding to 's'.
pub fn match_contraction_folded(runes []rune, i int) int {
	if i < 0 || i >= runes.len || runes[i] != `'` {
		return 0
	}
	if i + 2 < runes.len {
		c1 := fold_contraction_rune(runes[i + 1])
		c2 := fold_contraction_rune(runes[i + 2])
		if (c1 == `r` && c2 == `e`) || (c1 == `v` && c2 == `e`) || (c1 == `l` && c2 == `l`) {
			return 3
		}
	}
	if i + 1 < runes.len {
		c1 := fold_contraction_rune(runes[i + 1])
		if c1 == `s` || c1 == `t` || c1 == `m` || c1 == `d` {
			return 2
		}
	}
	return 0
}

// pretokenize_unicode_marks implements the combining-mark-aware BPE pretokenizer regex:
// (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{M}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
pub fn pretokenize_unicode_marks(text string) []string {
	if text.len == 0 {
		return []string{}
	}
	runes := text.runes()
	mut pieces := []string{}
	mut i := 0
	for i < runes.len {
		clen := match_contraction_folded(runes, i)
		if clen > 0 {
			pieces << runes_to_str(runes, i, i + clen)
			i += clen
			continue
		}
		r := runes[i]
		// Letter/mark run: [\p{L}\p{M}]+
		if is_letter_or_mark(r) {
			mut j := i + 1
			for j < runes.len && is_letter_or_mark(runes[j]) {
				j++
			}
			pieces << runes_to_str(runes, i, j)
			i = j
			continue
		}
		// Optional single non-[\r\n\p{L}\p{M}\p{N}] prefix + [\p{L}\p{M}]+
		if r != `\r` && r != `\n` && !is_number(r) && i + 1 < runes.len
			&& is_letter_or_mark(runes[i + 1]) {
			mut j := i + 2
			for j < runes.len && is_letter_or_mark(runes[j]) {
				j++
			}
			pieces << runes_to_str(runes, i, j)
			i = j
			continue
		}
		// Single Unicode number: \p{N}
		if is_number(r) {
			pieces << r.str()
			i++
			continue
		}
		// Optional single space + punctuation/symbol run (excluding \p{M}) + trailing [\r\n]*
		if is_punct_excluding_marks(r)
			|| (r == ` ` && i + 1 < runes.len && is_punct_excluding_marks(runes[i + 1])) {
			mut j := if r == ` ` { i + 1 } else { i }
			for j < runes.len && is_punct_excluding_marks(runes[j]) {
				j++
			}
			for j < runes.len && (runes[j] == `\r` || runes[j] == `\n`) {
				j++
			}
			pieces << runes_to_str(runes, i, j)
			i = j
			continue
		}
		// Whitespace runs: \s*[\r\n]+ | \s+(?!\S) | \s+
		mut ws_end := i + 1
		mut last_nl := if r == `\r` || r == `\n` { i + 1 } else { -1 }
		for ws_end < runes.len && is_ws(runes[ws_end]) {
			if runes[ws_end] == `\r` || runes[ws_end] == `\n` {
				last_nl = ws_end + 1
			}
			ws_end++
		}
		if last_nl > 0 {
			pieces << runes_to_str(runes, i, last_nl)
			i = last_nl
			continue
		}
		if ws_end < runes.len && ws_end - i > 1 {
			pieces << runes_to_str(runes, i, ws_end - 1)
			i = ws_end - 1
			continue
		}
		pieces << runes_to_str(runes, i, ws_end)
		i = ws_end
	}
	return pieces
}

// is_ascii_only returns true iff every byte in s is < 0x80 (zero allocations).
@[inline]
pub fn is_ascii_only(s string) bool {
	unsafe {
		ptr := s.str
		for i := 0; i < s.len; i++ {
			if ptr[i] >= 0x80 {
				return false
			}
		}
	}
	return true
}

@[inline]
fn canonical_combining_class(r rune) u8 {
	cp := u32(r)
	if cp < 0x0300 {
		return 0
	}
	return match cp {
		0x0334...0x0338 { u8(1) }
		0x031B { u8(216) }
		0x0327, 0x0328 { u8(202) }
		0x0316...0x0319, 0x031C...0x0320, 0x0323...0x0326, 0x0329...0x0333 { u8(220) }
		0x0300...0x0314, 0x033D...0x0344, 0x0346, 0x034A...0x034C { u8(230) }
		0x0315, 0x031A { u8(232) }
		0x0345 { u8(240) }
		else { u8(0) }
	}
}

fn canonical_compose_pair(base rune, comb rune) rune {
	b := u32(base)
	c := u32(comb)
	// Hangul L + V -> LV syllable
	if b >= 0x1100 && b <= 0x1112 && c >= 0x1161 && c <= 0x1175 {
		l_idx := b - 0x1100
		v_idx := c - 0x1161
		return rune(0xAC00 + (l_idx * 21 + v_idx) * 28)
	}
	// Hangul LV + T -> LVT syllable
	if b >= 0xAC00 && b <= 0xD7A3 && ((b - 0xAC00) % 28) == 0 && c >= 0x11A8 && c <= 0x11C2 {
		t_idx := c - 0x11A7
		return rune(b + t_idx)
	}
	// Latin canonical compositions (grave, acute, circumflex, tilde, diaeresis, ring, cedilla, macron, breve, dot, caron)
	match c {
		0x0300 {
			return match b {
				`A` { rune(0x00C0) }
				`E` { rune(0x00C8) }
				`I` { rune(0x00CC) }
				`O` { rune(0x00D2) }
				`U` { rune(0x00D9) }
				`a` { rune(0x00E0) }
				`e` { rune(0x00E8) }
				`i` { rune(0x00EC) }
				`o` { rune(0x00F2) }
				`u` { rune(0x00F9) }
				else { rune(0) }
			}
		}
		0x0301 {
			return match b {
				`A` { rune(0x00C1) }
				`E` { rune(0x00C9) }
				`I` { rune(0x00CD) }
				`O` { rune(0x00D3) }
				`U` { rune(0x00DA) }
				`Y` { rune(0x00DD) }
				`a` { rune(0x00E1) }
				`e` { rune(0x00E9) }
				`i` { rune(0x00ED) }
				`o` { rune(0x00F3) }
				`u` { rune(0x00FA) }
				`y` { rune(0x00FD) }
				`C` { rune(0x0106) }
				`c` { rune(0x0107) }
				`N` { rune(0x0143) }
				`n` { rune(0x0144) }
				`S` { rune(0x015A) }
				`s` { rune(0x015B) }
				`Z` { rune(0x0179) }
				`z` { rune(0x017A) }
				0x00E7 { rune(0x1E09) }
				else { rune(0) }
			}
		}
		0x0302 {
			return match b {
				`A` { rune(0x00C2) }
				`E` { rune(0x00CA) }
				`I` { rune(0x00CE) }
				`O` { rune(0x00D4) }
				`U` { rune(0x00DB) }
				`a` { rune(0x00E2) }
				`e` { rune(0x00EA) }
				`i` { rune(0x00EE) }
				`o` { rune(0x00F4) }
				`u` { rune(0x00FB) }
				else { rune(0) }
			}
		}
		0x0303 {
			return match b {
				`A` { rune(0x00C3) }
				`N` { rune(0x00D1) }
				`O` { rune(0x00D5) }
				`a` { rune(0x00E3) }
				`n` { rune(0x00F1) }
				`o` { rune(0x00F5) }
				else { rune(0) }
			}
		}
		0x0308 {
			return match b {
				`A` { rune(0x00C4) }
				`E` { rune(0x00CB) }
				`I` { rune(0x00CF) }
				`O` { rune(0x00D6) }
				`U` { rune(0x00DC) }
				`a` { rune(0x00E4) }
				`e` { rune(0x00EB) }
				`i` { rune(0x00EF) }
				`o` { rune(0x00F6) }
				`u` { rune(0x00FC) }
				`y` { rune(0x00FF) }
				else { rune(0) }
			}
		}
		0x030A {
			return match b {
				`A` { rune(0x00C5) }
				`a` { rune(0x00E5) }
				else { rune(0) }
			}
		}
		0x030C {
			return match b {
				`C` { rune(0x010C) }
				`c` { rune(0x010D) }
				`S` { rune(0x0160) }
				`s` { rune(0x0161) }
				`Z` { rune(0x017D) }
				`z` { rune(0x017E) }
				else { rune(0) }
			}
		}
		0x0327 {
			return match b {
				`C` { rune(0x00C7) }
				`c` { rune(0x00E7) }
				else { rune(0) }
			}
		}
		else {
			return rune(0)
		}
	}
}

// is_nfc_fast checks whether `s` is already in Unicode NFC form, with a zero-alloc ASCII fast path.
pub fn is_nfc_fast(s string) bool {
	if is_ascii_only(s) {
		return true
	}
	runes := s.runes()
	mut prev_ccc := u8(0)
	for i := 0; i < runes.len; i++ {
		r := runes[i]
		ccc := canonical_combining_class(r)
		if ccc != 0 && prev_ccc > ccc {
			return false
		}
		if i > 0 && canonical_compose_pair(runes[i - 1], r) != rune(0) {
			return false
		}
		prev_ccc = ccc
	}
	return true
}

// normalize_nfc_fast returns `s` unchanged on ASCII or already-NFC input; otherwise performs
// canonical combining-class ordering and canonical composition.
pub fn normalize_nfc_fast(s string) string {
	if is_ascii_only(s) || is_nfc_fast(s) {
		return s
	}
	mut runes := s.runes()
	// Step 1: Canonical ordering (stable sort of non-zero CCC runs).
	mut i := 0
	for i < runes.len {
		if canonical_combining_class(runes[i]) == 0 {
			i++
			continue
		}
		start := i
		for i < runes.len && canonical_combining_class(runes[i]) != 0 {
			i++
		}
		// Insertion sort preserves relative order of equal CCC values.
		for a := start + 1; a < i; a++ {
			cur := runes[a]
			cur_ccc := canonical_combining_class(cur)
			mut b := a - 1
			for b >= start && canonical_combining_class(runes[b]) > cur_ccc {
				runes[b + 1] = runes[b]
				b--
			}
			runes[b + 1] = cur
		}
	}
	// Step 2: Canonical composition against starter rune.
	mut out := []rune{cap: runes.len}
	mut starter_idx := -1
	mut last_ccc := u8(0)
	for r in runes {
		ccc := canonical_combining_class(r)
		if starter_idx >= 0 && (last_ccc == 0 || last_ccc < ccc) {
			comp := canonical_compose_pair(out[starter_idx], r)
			if comp != rune(0) {
				out[starter_idx] = comp
				continue
			}
		}
		if ccc == 0 {
			starter_idx = out.len
			last_ccc = 0
		} else {
			last_ccc = ccc
		}
		out << r
	}
	mut sb := strings.new_builder(s.len)
	for r in out {
		sb.write_rune(r)
	}
	return sb.str()
}

// AddedTokenSpec defines an atomic added/special token with lstrip/rstrip boundary controls.
pub struct AddedTokenSpec {
pub:
	content string
	id      u32
	lstrip  bool
	rstrip  bool
	special bool
}

// SplitAddedSegment represents either a plain text span or a matched atomic added token.
pub struct SplitAddedSegment {
pub:
	text     string
	is_added bool
	token_id u32
}

fn trim_trailing_unicode_ws(s string) string {
	if s.len == 0 {
		return s
	}
	runes := s.runes()
	mut end := runes.len
	for end > 0 && is_ws(runes[end - 1]) {
		end--
	}
	if end == runes.len {
		return s
	}
	if end == 0 {
		return ''
	}
	return runes_to_str(runes, 0, end)
}

fn trim_leading_unicode_ws_byte_offset(s string, start int) int {
	if start >= s.len {
		return s.len
	}
	rem := s[start..]
	runes := rem.runes()
	mut skip := 0
	for skip < runes.len && is_ws(runes[skip]) {
		skip++
	}
	if skip == 0 {
		return start
	}
	trimmed_prefix := runes_to_str(runes, 0, skip)
	return start + trimmed_prefix.len
}

// ============================================================================
// Two-Level PairRankTable (Dense Prefix Grid + 63-Bit Flat Open-Addressed Table)
// ============================================================================

pub struct PairMergeEntry {
pub:
	left      u32
	right     u32
	rank      u32
	merged_id u32
}

pub struct PairRankTable {
pub:
	dense_prefix int
	dense_shift  u32
	slot_mask    u64
	slot_shift   u32
	num_pairs    int
pub mut:
	dense          []u32
	slots          []u64
	rank_to_merged []u32
}

@[inline]
fn is_power_of_two_int(n int) bool {
	return n > 0 && (n & (n - 1)) == 0
}

@[inline]
fn log2_pow2_u32(n int) u32 {
	mut s := u32(0)
	mut v := n
	for v > 1 {
		v >>= 1
		s++
	}
	return s
}

@[inline]
fn next_pow2_at_least(n int) int {
	mut cap := 16
	for cap < n {
		cap <<= 1
	}
	return cap
}

// new_pair_rank_table builds a two-level PairRankTable with the default 2048x2048 dense grid.
pub fn new_pair_rank_table(entries []PairMergeEntry) !PairRankTable {
	return new_pair_rank_table_with_dense(entries, default_dense_prefix)
}

// new_pair_rank_table_with_dense builds a two-level PairRankTable with a configurable power-of-two dense prefix.
// Level 1: dense_prefix x dense_prefix flat u32 grid (single shift-or load).
// Level 2: 63-bit packed open-addressed u64 flat table at <= 0.5 load factor using Fibonacci hashing.
pub fn new_pair_rank_table_with_dense(entries []PairMergeEntry, dense_prefix int) !PairRankTable {
	if !is_power_of_two_int(dense_prefix) || dense_prefix > 4096 {
		return error('dense_prefix must be a power of two in [1, 4096]')
	}
	dense_shift := log2_pow2_u32(dense_prefix)
	max_valid_id := u32((u64(1) << pair_id_bits) - 1)
	mut max_rank := u32(0)
	mut tail_count := 0
	for e in entries {
		if e.left > max_valid_id || e.right > max_valid_id || e.rank > max_valid_id
			|| e.merged_id > max_valid_id {
			return error('pair token IDs and ranks must fit in 21 bits (< 2,097,152)')
		}
		if e.rank > max_rank {
			max_rank = e.rank
		}
		if ((e.left | e.right) >> dense_shift) != 0 {
			tail_count++
		}
	}
	dense_len := dense_prefix * dense_prefix
	mut dense := []u32{len: dense_len, init: pair_rank_none}

	// Size Level 2 table for <= 0.5 load factor (minimum 16 slots).
	slot_cap := next_pow2_at_least(if tail_count > 0 { tail_count * 2 + 1 } else { 16 })
	slot_mask := u64(slot_cap - 1)
	slot_shift := u32(64) - log2_pow2_u32(slot_cap)
	mut slots := []u64{len: slot_cap, init: pair_slot_empty}

	r2m_len := if entries.len > 0 { int(max_rank) + 1 } else { 0 }
	mut rank_to_merged := []u32{len: r2m_len, init: pair_rank_none}

	mut inserted := 0
	unsafe {
		mut dense_ptr := &u32(dense.data)
		mut slots_ptr := &u64(slots.data)
		mut r2m_ptr := &u32(rank_to_merged.data)
		for e in entries {
			if r2m_ptr[e.rank] == pair_rank_none {
				r2m_ptr[e.rank] = e.merged_id
			}
			if ((e.left | e.right) >> dense_shift) == 0 {
				d_idx := (int(e.left) << dense_shift) | int(e.right)
				cur_rank := dense_ptr[d_idx]
				if cur_rank == pair_rank_none {
					dense_ptr[d_idx] = e.rank
					inserted++
				} else if e.rank < cur_rank {
					dense_ptr[d_idx] = e.rank
				}
				continue
			}
			// Ordered Hashing: keep probe chains sorted by key (Essential Algorithms, Rod Stephens, Ch. 8 p. 180).
			mut cur_key := (u64(e.left) << pair_id_bits) | u64(e.right)
			mut cur_packed := (cur_key << pair_id_bits) | u64(e.rank)
			mut idx := (cur_key * pair_fib_mult) >> slot_shift
			for {
				cur := slots_ptr[idx]
				if cur == pair_slot_empty {
					slots_ptr[idx] = cur_packed
					inserted++
					break
				}
				existing_key := cur >> pair_id_bits
				if existing_key == cur_key {
					if u32(cur_packed & pair_id_mask) < u32(cur & pair_id_mask) {
						slots_ptr[idx] = cur_packed
					}
					break
				}
				if existing_key > cur_key {
					slots_ptr[idx] = cur_packed
					cur_packed = cur
					cur_key = existing_key
				}
				idx = (idx + 1) & slot_mask
			}
		}
	}
	return PairRankTable{
		dense_prefix:   dense_prefix
		dense_shift:    dense_shift
		slot_mask:      slot_mask
		slot_shift:     slot_shift
		num_pairs:      inserted
		dense:          dense
		slots:          slots
		rank_to_merged: rank_to_merged
	}
}

// pair_rank_table_from_map constructs a PairRankTable directly from BpeTokenizer.pair_merges.
pub fn pair_rank_table_from_map(pair_merges map[u64]u64, dense_prefix int) !PairRankTable {
	mut entries := []PairMergeEntry{cap: pair_merges.len}
	for k, v in pair_merges {
		entries << PairMergeEntry{
			left:      u32(k >> 32)
			right:     u32(k & 0xffffffff)
			rank:      u32(v >> 32)
			merged_id: u32(v & 0xffffffff)
		}
	}
	if dense_prefix == default_dense_prefix {
		return new_pair_rank_table(entries)
	}
	return new_pair_rank_table_with_dense(entries, dense_prefix)
}

// lookup_rank returns the merge rank for pair (a, b), or pair_rank_none if unmergeable.
@[inline]
pub fn (t &PairRankTable) lookup_rank(a u32, b u32) u32 {
	dshift := t.dense_shift
	if ((a | b) >> dshift) == 0 {
		return unsafe { (&u32(t.dense.data))[(int(a) << dshift) | int(b)] }
	}
	key := (u64(a) << pair_id_bits) | u64(b)
	mask := t.slot_mask
	mut idx := (key * pair_fib_mult) >> t.slot_shift
	unsafe {
		slots_ptr := &u64(t.slots.data)
		for {
			slot := slots_ptr[idx]
			slot_key := slot >> pair_id_bits
			if slot_key == key {
				return u32(slot & pair_id_mask)
			}
			// Ordered Hashing early-exit: probe chain is sorted ascending by key.
			if slot == pair_slot_empty || slot_key > key {
				return pair_rank_none
			}
			idx = (idx + 1) & mask
		}
	}
	return pair_rank_none
}

// lookup_merged maps a merge rank back to its merged token ID.
@[inline]
pub fn (t &PairRankTable) lookup_merged(rank u32) u32 {
	if rank < u32(t.rank_to_merged.len) {
		return unsafe { (&u32(t.rank_to_merged.data))[rank] }
	}
	return rank
}

// ============================================================================
// Three-Tier BPE Merge Core
// ============================================================================

// bpe_merge_short_fixed executes a zero-heap-allocation stack-resident BPE merge for n <= 15
// from a fixed-size [16]u32 input buffer, writing merged token IDs into `out` and returning the count.
pub fn bpe_merge_short_fixed(t &PairRankTable, init_ids [16]u32, n int, mut out [16]u32) int {
	if n <= 0 {
		return 0
	}
	if n == 1 {
		out[0] = init_ids[0]
		return 1
	}
	limit := if n <= 16 { n } else { 16 }
	mut symbols := [16]u32{}
	mut ranks := [16]u32{}
	mut next_idx := [16]u8{}
	mut prev_idx := [16]u8{}
	sentinel := u8(0xff)

	for i := 0; i < limit; i++ {
		symbols[i] = init_ids[i]
		prev_idx[i] = if i > 0 { u8(i - 1) } else { sentinel }
		next_idx[i] = if i + 1 < limit { u8(i + 1) } else { sentinel }
	}
	for i := 0; i < limit - 1; i++ {
		ranks[i] = t.lookup_rank(symbols[i], symbols[i + 1])
	}
	ranks[limit - 1] = pair_rank_none

	for {
		mut best_rank := pair_rank_none
		mut best_pos := sentinel
		mut p := u8(0)
		for p != sentinel {
			r := ranks[p]
			if r < best_rank {
				best_rank = r
				best_pos = p
			}
			p = next_idx[p]
		}
		if best_rank == pair_rank_none || best_pos == sentinel {
			break
		}
		right := next_idx[best_pos]
		if right == sentinel {
			break
		}
		merged := t.lookup_merged(best_rank)
		left := prev_idx[best_pos]
		new_right := next_idx[right]

		symbols[best_pos] = merged
		next_idx[best_pos] = new_right
		if new_right != sentinel {
			prev_idx[new_right] = best_pos
			ranks[best_pos] = t.lookup_rank(merged, symbols[new_right])
		} else {
			ranks[best_pos] = pair_rank_none
		}
		ranks[right] = pair_rank_none
		if left != sentinel {
			ranks[left] = t.lookup_rank(symbols[left], merged)
		}
	}

	mut count := 0
	mut cur := u8(0)
	for cur != sentinel {
		out[count] = symbols[cur]
		count++
		cur = next_idx[cur]
	}
	return count
}

// bpe_merge_short_into executes a zero-heap-allocation stack-resident BPE merge for n <= 15,
// writing the merged token IDs into `out` and returning the final count.
pub fn bpe_merge_short_into(t &PairRankTable, init_ids []u32, mut out [16]u32) int {
	n := init_ids.len
	if n == 0 || n > 16 {
		return 0
	}
	if n == 1 {
		out[0] = init_ids[0]
		return 1
	}
	mut symbols := [16]u32{}
	mut ranks := [16]u32{}
	mut next_idx := [16]u8{}
	mut prev_idx := [16]u8{}
	sentinel := u8(0xff)

	for i := 0; i < n; i++ {
		symbols[i] = init_ids[i]
		prev_idx[i] = if i > 0 { u8(i - 1) } else { sentinel }
		next_idx[i] = if i + 1 < n { u8(i + 1) } else { sentinel }
	}
	for i := 0; i < n - 1; i++ {
		ranks[i] = t.lookup_rank(symbols[i], symbols[i + 1])
	}
	ranks[n - 1] = pair_rank_none

	for {
		mut best_rank := pair_rank_none
		mut best_pos := sentinel
		mut p := u8(0)
		for p != sentinel {
			r := ranks[p]
			if r < best_rank {
				best_rank = r
				best_pos = p
			}
			p = next_idx[p]
		}
		if best_rank == pair_rank_none || best_pos == sentinel {
			break
		}
		right := next_idx[best_pos]
		if right == sentinel {
			break
		}
		merged := t.lookup_merged(best_rank)
		left := prev_idx[best_pos]
		new_right := next_idx[right]

		symbols[best_pos] = merged
		next_idx[best_pos] = new_right
		if new_right != sentinel {
			prev_idx[new_right] = best_pos
			ranks[best_pos] = t.lookup_rank(merged, symbols[new_right])
		} else {
			ranks[best_pos] = pair_rank_none
		}
		ranks[right] = pair_rank_none
		if left != sentinel {
			ranks[left] = t.lookup_rank(symbols[left], merged)
		}
	}

	mut count := 0
	mut cur := u8(0)
	for cur != sentinel {
		out[count] = symbols[cur]
		count++
		cur = next_idx[cur]
	}
	return count
}

// bpe_merge_short_stack runs the stack-resident n <= 16 BPE merge and returns the resulting slice.
pub fn bpe_merge_short_stack(t &PairRankTable, init_ids []u32) []u32 {
	if init_ids.len > 16 {
		return bpe_merge_tiered(t, init_ids)
	}
	mut buf := [16]u32{}
	cnt := bpe_merge_short_into(t, init_ids, mut buf)
	mut res := []u32{len: cnt}
	for i := 0; i < cnt; i++ {
		res[i] = buf[i]
	}
	return res
}

// bpe_merge_small_stack runs the stack-resident 16 <= n <= 32 BPE merge with pre-surgery neighbor prefetch.
pub fn bpe_merge_small_stack(t &PairRankTable, init_ids []u32) []u32 {
	n := init_ids.len
	if n <= 1 {
		return init_ids.clone()
	}
	if n > 32 {
		mut scratch := BpeMergeScratch{}
		return scratch.merge(t, init_ids)
	}
	mut symbols := [32]u32{}
	mut ranks := [32]u32{}
	mut next_idx := [32]u8{}
	mut prev_idx := [32]u8{}
	sentinel := u8(0xff)

	for i := 0; i < n; i++ {
		symbols[i] = init_ids[i]
		prev_idx[i] = if i > 0 { u8(i - 1) } else { sentinel }
		next_idx[i] = if i + 1 < n { u8(i + 1) } else { sentinel }
	}
	for i := 0; i < n - 1; i++ {
		ranks[i] = t.lookup_rank(symbols[i], symbols[i + 1])
	}
	ranks[n - 1] = pair_rank_none

	for {
		mut best_rank := pair_rank_none
		mut best_pos := sentinel
		mut p := u8(0)
		for p != sentinel {
			r := ranks[p]
			if r < best_rank {
				best_rank = r
				best_pos = p
			}
			p = next_idx[p]
		}
		if best_rank == pair_rank_none || best_pos == sentinel {
			break
		}
		right := next_idx[best_pos]
		if right == sentinel {
			break
		}
		merged := t.lookup_merged(best_rank)
		left := prev_idx[best_pos]
		new_right := next_idx[right]

		symbols[best_pos] = merged
		next_idx[best_pos] = new_right
		if new_right != sentinel {
			prev_idx[new_right] = best_pos
			ranks[best_pos] = t.lookup_rank(merged, symbols[new_right])
		} else {
			ranks[best_pos] = pair_rank_none
		}
		ranks[right] = pair_rank_none
		if left != sentinel {
			ranks[left] = t.lookup_rank(symbols[left], merged)
		}
	}

	mut out := []u32{cap: n}
	mut cur := u8(0)
	for cur != sentinel {
		out << symbols[cur]
		cur = next_idx[cur]
	}
	return out
}

// BpeMergeScratch holds reusable buffers for n > 32 heap-based BPE merges (zero per-pretoken allocs once warmed).
pub struct BpeMergeScratch {
pub mut:
	symbols  []u32
	ranks    []u32
	next_idx []int
	prev_idx []int
	alive    []bool
	heap     []u64
}

@[inline]
fn packed_heap_sift_down(mut h []u64, start int) {
	mut i := start
	n := h.len
	unsafe {
		mut ptr := &u64(h.data)
		val := ptr[i]
		for {
			l := i * 2 + 1
			if l >= n {
				break
			}
			r := l + 1
			mut smallest := l
			mut smallest_val := ptr[l]
			if r < n && ptr[r] < smallest_val {
				smallest = r
				smallest_val = ptr[r]
			}
			if smallest_val < val {
				ptr[i] = smallest_val
				i = smallest
			} else {
				break
			}
		}
		ptr[i] = val
	}
}

@[inline]
fn packed_heap_push(mut h []u64, item u64) {
	h << item
	mut i := h.len - 1
	unsafe {
		mut ptr := &u64(h.data)
		for i > 0 {
			parent := (i - 1) >> 1
			pval := ptr[parent]
			if item < pval {
				ptr[i] = pval
				i = parent
			} else {
				break
			}
		}
		ptr[i] = item
	}
}

@[inline]
fn packed_heap_pop(mut h []u64) u64 {
	top := unsafe { (&u64(h.data))[0] }
	last := h.pop()
	if h.len > 0 {
		unsafe {
			(&u64(h.data))[0] = last
		}
		packed_heap_sift_down(mut h, 0)
	}
	return top
}

// merge runs O(n) bottom-up heapify + packed u64 min-heap BPE merge reusing scratch buffers.
pub fn (mut s BpeMergeScratch) merge(t &PairRankTable, init_ids []u32) []u32 {
	n := init_ids.len
	if n <= 1 {
		return init_ids.clone()
	}
	s.symbols.clear()
	s.ranks.clear()
	s.next_idx.clear()
	s.prev_idx.clear()
	s.alive.clear()
	s.heap.clear()

	for i := 0; i < n; i++ {
		s.symbols << init_ids[i]
		s.ranks << pair_rank_none
		s.prev_idx << i - 1
		s.next_idx << if i + 1 < n { i + 1 } else { -1 }
		s.alive << true
	}
	unsafe {
		mut symbols_ptr := &u32(s.symbols.data)
		mut ranks_ptr := &u32(s.ranks.data)
		mut next_ptr := &int(s.next_idx.data)
		mut prev_ptr := &int(s.prev_idx.data)
		mut alive_ptr := &bool(s.alive.data)

		for i := 0; i < n - 1; i++ {
			rk := t.lookup_rank(symbols_ptr[i], symbols_ptr[i + 1])
			ranks_ptr[i] = rk
			if rk != pair_rank_none {
				s.heap << ((u64(rk) << 32) | u64(u32(i)))
			}
		}
		// O(n) bottom-up Floyd heapify
		if s.heap.len > 1 {
			for idx := (s.heap.len >> 1) - 1; idx >= 0; idx-- {
				packed_heap_sift_down(mut s.heap, idx)
			}
		}

		for s.heap.len > 0 {
			top := packed_heap_pop(mut s.heap)
			rk := u32(top >> 32)
			pos := int(top & 0xffffffff)
			if !alive_ptr[pos] || ranks_ptr[pos] != rk {
				continue
			}
			right := next_ptr[pos]
			if right < 0 || !alive_ptr[right] {
				continue
			}
			merged := t.lookup_merged(rk)
			left := prev_ptr[pos]
			new_right := next_ptr[right]

			symbols_ptr[pos] = merged
			alive_ptr[right] = false
			ranks_ptr[right] = pair_rank_none
			next_ptr[pos] = new_right
			if new_right >= 0 {
				prev_ptr[new_right] = pos
				nrk := t.lookup_rank(merged, symbols_ptr[new_right])
				ranks_ptr[pos] = nrk
				if nrk != pair_rank_none {
					packed_heap_push(mut s.heap, (u64(nrk) << 32) | u64(u32(pos)))
				}
			} else {
				ranks_ptr[pos] = pair_rank_none
			}
			if left >= 0 {
				lrk := t.lookup_rank(symbols_ptr[left], merged)
				ranks_ptr[left] = lrk
				if lrk != pair_rank_none {
					packed_heap_push(mut s.heap, (u64(lrk) << 32) | u64(u32(left)))
				}
			}
		}

		mut out := []u32{cap: n}
		mut cur := 0
		for cur >= 0 {
			out << symbols_ptr[cur]
			cur = next_ptr[cur]
		}
		return out
	}
}

// bpe_merge_tiered dispatches across the three tiers:
// n <= 15 (short stack), 16 <= n <= 32 (small stack), n > 32 (packed heap).
pub fn bpe_merge_tiered(t &PairRankTable, init_ids []u32) []u32 {
	if init_ids.len <= 1 {
		return init_ids.clone()
	}
	if init_ids.len <= short_merge_max {
		return bpe_merge_short_stack(t, init_ids)
	}
	if init_ids.len <= small_merge_max {
		return bpe_merge_small_stack(t, init_ids)
	}
	mut scratch := BpeMergeScratch{}
	return scratch.merge(t, init_ids)
}

// bpe_merge_tiered_with_scratch dispatches across the three tiers using a caller-owned scratch buffer.
pub fn bpe_merge_tiered_with_scratch(t &PairRankTable, init_ids []u32, mut scratch BpeMergeScratch) []u32 {
	if init_ids.len <= 1 {
		return init_ids.clone()
	}
	if init_ids.len <= short_merge_max {
		return bpe_merge_short_stack(t, init_ids)
	}
	if init_ids.len <= small_merge_max {
		return bpe_merge_small_stack(t, init_ids)
	}
	return scratch.merge(t, init_ids)
}

// encode_pretoken_with_ignore_merges supports whole-word vocabularies where `ignore_merges == true`
// checks `vocab[pretoken]` before invoking byte-level BPE merging.
pub fn encode_pretoken_with_ignore_merges(vocab map[string]u32, table &PairRankTable, byte_id [256]u32, has_byte_id [256]bool, pretoken string, ignore_merges bool) []u32 {
	if pretoken.len == 0 {
		return []u32{}
	}
	if ignore_merges {
		if id := vocab[pretoken] {
			return [id]
		}
	}
	mut ids := []u32{cap: pretoken.len}
	for i := 0; i < pretoken.len; i++ {
		b := pretoken[i]
		if has_byte_id[b] {
			ids << byte_id[b]
		}
	}
	return bpe_merge_tiered(table, ids)
}

// ============================================================================
// Leftmost-Longest Aho-Corasick Added-Token Automaton
// ============================================================================

pub struct AddedTokenAcNode {
pub mut:
	next      [256]int
	depth     int
	dict_link int = -1
	match_id  u32
	is_match  bool
}

pub struct AddedTokenAutomaton {
pub mut:
	nodes       []AddedTokenAcNode
	has_entries bool
}

// new_added_token_automaton compiles an added-token map into a byte-indexed DFA
// supporting O(N) leftmost-longest matching with a fast root-state skip loop.
pub fn new_added_token_automaton(added map[string]u32) AddedTokenAutomaton {
	if added.len == 0 {
		return AddedTokenAutomaton{
			nodes:       []AddedTokenAcNode{}
			has_entries: false
		}
	}
	mut nodes := []AddedTokenAcNode{cap: added.len * 8 + 1}
	nodes << AddedTokenAcNode{
		depth:     0
		dict_link: -1
	}
	mut any_added := false
	for tok, id in added {
		if tok.len == 0 {
			continue
		}
		any_added = true
		mut cur := 0
		for i := 0; i < tok.len; i++ {
			b := tok[i]
			mut nxt := nodes[cur].next[b]
			if nxt == 0 {
				nxt = nodes.len
				nodes << AddedTokenAcNode{
					depth:     nodes[cur].depth + 1
					dict_link: -1
				}
				nodes[cur].next[b] = nxt
			}
			cur = nxt
		}
		nodes[cur].is_match = true
		nodes[cur].match_id = id
	}
	if !any_added {
		return AddedTokenAutomaton{
			nodes:       []AddedTokenAcNode{}
			has_entries: false
		}
	}
	mut fail := []int{len: nodes.len, init: 0}
	mut queue := []int{cap: nodes.len}
	for b := 0; b < 256; b++ {
		v := nodes[0].next[b]
		if v > 0 {
			fail[v] = 0
			queue << v
		}
	}
	mut q_head := 0
	for q_head < queue.len {
		u := queue[q_head]
		q_head++
		fu := fail[u]
		for b := 0; b < 256; b++ {
			v := nodes[u].next[b]
			if v > 0 {
				fv := nodes[fu].next[b]
				fail[v] = fv
				nodes[v].dict_link = if nodes[fv].is_match { fv } else { nodes[fv].dict_link }
				queue << v
			} else {
				nodes[u].next[b] = nodes[fu].next[b]
			}
		}
	}
	return AddedTokenAutomaton{
		nodes:       nodes
		has_entries: true
	}
}

// find_next_leftmost_longest finds the earliest-starting, and among ties longest,
// added-token match in `text[start..]`. Returns (-1, -1, 0) if no match exists.
pub fn (ac &AddedTokenAutomaton) find_next_leftmost_longest(text string, start int) (int, int, u32) {
	if !ac.has_entries || start >= text.len || ac.nodes.len == 0 {
		return -1, -1, u32(0)
	}
	mut state := 0
	mut best_start := -1
	mut best_end := -1
	mut best_id := u32(0)
	mut i := start
	unsafe {
		nodes_ptr := &AddedTokenAcNode(ac.nodes.data)
		text_ptr := text.str
		tlen := text.len
		for i < tlen {
			if state == 0 && best_start < 0 {
				for i < tlen && nodes_ptr[0].next[text_ptr[i]] == 0 {
					i++
				}
				if i >= tlen {
					break
				}
			}
			state = nodes_ptr[state].next[text_ptr[i]]
			st_node := &nodes_ptr[state]
			out_node := if st_node.is_match { state } else { st_node.dict_link }
			if out_node >= 0 {
				on := &nodes_ptr[out_node]
				m_start := (i + 1) - on.depth
				m_end := i + 1
				if best_start < 0 || m_start < best_start
					|| (m_start == best_start && m_end > best_end) {
					best_start = m_start
					best_end = m_end
					best_id = on.match_id
				}
			}
			if best_start >= 0 {
				cur_start := (i + 1) - st_node.depth
				if cur_start > best_start {
					return best_start, best_end, best_id
				}
			}
			i++
		}
	}
	if best_start >= 0 {
		return best_start, best_end, best_id
	}
	return -1, -1, u32(0)
}
