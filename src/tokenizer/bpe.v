module tokenizer

import encoding.utf8
import runtime
import strings
import sync

pub struct EncodeSegment {
pub:
	text          string
	allow_special bool
}

pub struct ChatToolCall {
pub:
	id        string
	call_type string = 'function'
	name      string
	arguments string
}

pub struct ChatMessage {
pub:
	role              string
	content           string
	reasoning_content string
	tool_calls        []ChatToolCall
	tool_call_id      string
	name              string
	images            []string
}

pub struct ChatToolFunction {
pub:
	name        string
	description string
	parameters  string
}

pub struct ChatTool {
pub:
	tool_type string = 'function'
	function  ChatToolFunction
}

const bpe_cache_shards = 16
const bpe_segment_cache_max = 4096
const bpe_segment_cache_max_bytes = 32 * 1024 * 1024
const bpe_segment_cache_max_item_bytes = 16384

struct BpeWordCacheShard {
mut:
	mu    sync.RwMutex
	items map[string][]u32
}

pub struct BpeWordCache {
mut:
	shards [bpe_cache_shards]BpeWordCacheShard
}

fn bpe_word_hash(w string) u64 {
	mut h := u64(14695981039346656037)
	for i := 0; i < w.len; i++ {
		h ^= u64(w[i])
		h *= u64(1099511628211)
	}
	return h
}

fn new_bpe_word_cache() &BpeWordCache {
	return &BpeWordCache{}
}

fn (mut c BpeWordCache) put_word(w string, ids []u32) {
	sh_idx := int(bpe_word_hash(w) & u64(bpe_cache_shards - 1))
	c.shards[sh_idx].mu.@lock()
	if c.shards[sh_idx].items.len < 4096 {
		c.shards[sh_idx].items[w] = ids
	}
	c.shards[sh_idx].mu.unlock()
}

fn (c &BpeWordCache) get_word_sharded(w string) ?[]u32 {
	sh_idx := int(bpe_word_hash(w) & u64(bpe_cache_shards - 1))
	c.shards[sh_idx].mu.rlock()
	val := c.shards[sh_idx].items[w] or {
		c.shards[sh_idx].mu.runlock()
		return none
	}
	c.shards[sh_idx].mu.runlock()
	return val
}

struct BpeChunkTask {
	tok    &BpeTokenizer = unsafe { nil }
	chunk  string
	idx    int
	out_ch chan BpeChunkDone
}

struct BpeChunkDone {
	idx int
	ids []u32
}

struct BpeWorkerPool {
mut:
	mu      sync.Mutex
	started bool
	n_work  int
	task_ch chan BpeChunkTask
}

fn bpe_pool_worker(task_ch chan BpeChunkTask) {
	for {
		task := <-task_ch or { break }
		res := task.tok.encode_plain_serial_normalized(task.chunk)
		task.out_ch <- BpeChunkDone{
			idx: task.idx
			ids: res
		}
	}
}

fn (mut p BpeWorkerPool) ensure_started(n_workers int) {
	p.mu.@lock()
	defer {
		p.mu.unlock()
	}
	if p.started {
		return
	}
	nw := if n_workers > 8 { 8 } else if n_workers > 1 { n_workers } else { 1 }
	p.n_work = nw
	p.task_ch = chan BpeChunkTask{cap: nw * 4}
	for _ in 0 .. nw {
		spawn bpe_pool_worker(p.task_ch)
	}
	p.started = true
}

const bpe_global_pool = &BpeWorkerPool{}

@[inline]
fn global_bpe_pool() &BpeWorkerPool {
	return bpe_global_pool
}

pub struct BpeTokenizer {
pub mut:
	vocab          map[string]u32
	id_to_token    map[u32]string
	added_tokens   map[string]u32
	added_by_first map[u8][]string
	merges         map[string]int
	pair_merges    map[u64]u64
	byte_id        [256]u32
	has_byte_id    [256]bool
	byte_to_rune   map[u8]rune
	rune_to_byte   map[rune]u8
	word_cache     map[string][]u32
	segment_cache       map[string][]u32
	segment_order       []string
	segment_order_head  int
	segment_cache_bytes int
	shared_cache        &BpeWordCache = unsafe { nil }
	pair_table     PairRankTable
	has_pair_table bool
	short_cache    ShortPretokenCache
	added_ac          AddedTokenAutomaton
	added_specs       []AddedTokenSpec
	added_strip_by_id   map[u32]u8
	ignore_merges       bool
	pretokenize_pattern string
	tekken_native       &TekkenTokenizer = unsafe { nil }
	has_tekken_native   bool
	// Flat O(1) decode lookup arena pre-decoded from GPT-2 byte-unicode strings.
	decode_arena           []u8
	decode_off             []u32
	decode_len             []u16
	rune_lut               [324]u8
	rune_lut_valid         [324]bool
	end_of_word_suffix     string
	lowercase_normalizer   bool
	collapse_ws_normalizer bool
	clip_pretokenizer      bool
	eow_byte_id            [256]u32
	has_eow_byte_id        [256]bool
	missing_byte_count     int
	cross_bridge_target    &BpeTokenizer = unsafe { nil }
	cross_bridge_mode      CrossBridgeMode = .transparent
	ngram_24head_cfg       ?Ngram24HeadConfig
	on_ngram_24head_rows   ?fn ([]u32)
}

fn (mut t BpeTokenizer) build_decode_arena() {
	for b_int := 0; b_int < 256; b_int++ {
		r := int(gpt2_byte_to_rune[b_int])
		if r >= 0 && r < 324 {
			t.rune_lut[r] = u8(b_int)
			t.rune_lut_valid[r] = true
		}
	}
	mut max_id := 0
	for id, _ in t.id_to_token {
		if int(id) + 1 > max_id {
			max_id = int(id) + 1
		}
	}
	if max_id <= 0 || max_id > 1048576 {
		return
	}
	mut total_bytes := 0
	for _, s in t.id_to_token {
		if s.len < 65535 {
			total_bytes += s.len
		}
	}
	mut arena := []u8{cap: total_bytes}
	mut offs := []u32{len: max_id}
	mut lens := []u16{len: max_id, init: u16(0xffff)}
	for id, s in t.id_to_token {
		idx := int(id)
		if idx < 0 || idx >= max_id || s.len >= 65535 {
			continue
		}
		start := arena.len
		if s in t.added_tokens {
			for i := 0; i < s.len; i++ {
				arena << s[i]
			}
		} else {
			t.decode_token_bytes(s, mut arena)
		}
		dlen := arena.len - start
		if dlen < 65535 {
			offs[idx] = u32(start)
			lens[idx] = u16(dlen)
		}
	}
	t.decode_arena = arena
	t.decode_off = offs
	t.decode_len = lens
}

fn (t &BpeTokenizer) decode_token_bytes(tok string, mut out []u8) {
	if t.end_of_word_suffix.len > 0 && tok.ends_with(t.end_of_word_suffix) {
		base := tok[..tok.len - t.end_of_word_suffix.len]
		t.decode_gpt2_token_bytes(base, mut out)
		out << ` `
		return
	}
	t.decode_gpt2_token_bytes(tok, mut out)
}

fn (t &BpeTokenizer) decode_gpt2_token_bytes(tok string, mut out []u8) {
	mut i := 0
	n := tok.len
	for i < n {
		b0 := tok[i]
		// Fast ASCII path: printable ASCII maps directly to itself in GPT-2 byte-unicode.
		if b0 < 0x80 {
			if b0 < 324 && t.rune_lut_valid[b0] {
				out << t.rune_lut[b0]
			} else if b := t.rune_to_byte[rune(b0)] {
				out << b
			} else {
				out << b0
			}
			i++
			continue
		}
		// Fast 2-byte UTF-8 path covering all GPT-2 byte-unicode non-ASCII codepoints (U+00A1..U+0143).
		if (b0 & 0xe0) == 0xc0 && i + 1 < n {
			b1 := tok[i + 1]
			if (b1 & 0xc0) == 0x80 {
				cp := ((int(b0) & 0x1f) << 6) | (int(b1) & 0x3f)
				if cp < 324 && t.rune_lut_valid[cp] {
					out << t.rune_lut[cp]
				} else if b := t.rune_to_byte[rune(cp)] {
					out << b
				} else {
					out << b0
					out << b1
				}
				i += 2
				continue
			}
		}
		// Copy 3/4-byte UTF-8 sequences verbatim when not in byte-unicode map.
		mut seq_len := 1
		if (b0 & 0xf0) == 0xe0 && i + 2 < n {
			seq_len = 3
		} else if (b0 & 0xf8) == 0xf0 && i + 3 < n {
			seq_len = 4
		}
		for k := 0; k < seq_len && i + k < n; k++ {
			out << tok[i + k]
		}
		i += seq_len
	}
}

// Compile-time 256-entry GPT-2 byte-to-Unicode fixed lookup table (zero runtime loop init).
pub const gpt2_byte_to_rune = [
	rune(256), 257, 258, 259, 260, 261, 262, 263, 264, 265, 266, 267, 268, 269, 270, 271,
	272, 273, 274, 275, 276, 277, 278, 279, 280, 281, 282, 283, 284, 285, 286, 287,
	288, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47,
	48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63,
	64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79,
	80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95,
	96, 97, 98, 99, 100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111,
	112, 113, 114, 115, 116, 117, 118, 119, 120, 121, 122, 123, 124, 125, 126, 289,
	290, 291, 292, 293, 294, 295, 296, 297, 298, 299, 300, 301, 302, 303, 304, 305,
	306, 307, 308, 309, 310, 311, 312, 313, 314, 315, 316, 317, 318, 319, 320, 321,
	322, 161, 162, 163, 164, 165, 166, 167, 168, 169, 170, 171, 172, 323, 174, 175,
	176, 177, 178, 179, 180, 181, 182, 183, 184, 185, 186, 187, 188, 189, 190, 191,
	192, 193, 194, 195, 196, 197, 198, 199, 200, 201, 202, 203, 204, 205, 206, 207,
	208, 209, 210, 211, 212, 213, 214, 215, 216, 217, 218, 219, 220, 221, 222, 223,
	224, 225, 226, 227, 228, 229, 230, 231, 232, 233, 234, 235, 236, 237, 238, 239,
	240, 241, 242, 243, 244, 245, 246, 247, 248, 249, 250, 251, 252, 253, 254, 255]!

pub fn build_byte_unicode() (map[u8]rune, map[rune]u8) {
	mut b2r := map[u8]rune{}
	mut r2b := map[rune]u8{}
	for b_int := 0; b_int < 256; b_int++ {
		b := u8(b_int)
		r := gpt2_byte_to_rune[b_int]
		b2r[b] = r
		r2b[r] = b
	}
	return b2r, r2b
}

fn index_added_tokens(added map[string]u32) map[u8][]string {
	mut by_first := map[u8][]string{}
	for tok, _ in added {
		if tok.len == 0 {
			continue
		}
		first := tok[0]
		by_first[first] << tok
	}
	// Sort each bucket longest-first so greedy longest-match always wins.
	for k, mut list in by_first {
		list.sort(a.len > b.len)
		by_first[k] = list
	}
	return by_first
}

fn bpe_byte_hex_token(b int) string {
	return '<0x${b:02X}>'
}

fn bpe_warn_missing_byte(b u8, hex_tok string) {
	eprintln('[bpe] WARNING: missing byte token for 0x${b:02X} (${hex_tok}) in vocab')
}

pub fn new_bpe_tokenizer(vocab map[string]u32, merge_list []string, added_tokens map[string]u32) BpeTokenizer {
	b2r, r2b := build_byte_unicode()
	mut v := vocab.clone()
	mut id2tok := map[u32]string{}
	for tok, id in v {
		id2tok[id] = tok
	}
	mut added := added_tokens.clone()
	for tok, id in added {
		v[tok] = id
		id2tok[id] = tok
	}
	// Ensure standard Qwen special tokens present in vocab are treated as atomic added tokens.
	qwen_specials := ['<|endoftext|>', '<|im_start|>', '<|im_end|>', '<think>', '</think>',
		'<tool_call>', '</tool_call>', '<tool_response>', '</tool_response>']
	for sp in qwen_specials {
		if sp !in added {
			if id := v[sp] {
				added[sp] = id
			}
		}
	}
	mut merges := map[string]int{}
	mut pair_merges := map[u64]u64{}
	for rank, m in merge_list {
		merges[m] = rank
		mut sp := m.index_u8(` `)
		for sp >= 0 {
			if sp > 0 && sp + 1 < m.len {
				l_str := m[..sp]
				r_str := m[sp + 1..]
				if lid := v[l_str] {
					if rid := v[r_str] {
						if mid := v[l_str + r_str] {
							key := (u64(lid) << 32) | u64(rid)
							if key !in pair_merges {
								pair_merges[key] = (u64(u32(rank)) << 32) | u64(mid)
							}
							break
						}
					}
				}
			}
			next_sp := m.index_after(' ', sp + 1) or { -1 }
			sp = next_sp
		}
	}
	mut byte_id := [256]u32{}
	mut has_byte_id := [256]bool{}
	mut missing_bytes := 0
	mut first_missing := -1
	for b_int := 0; b_int < 256; b_int++ {
		r := gpt2_byte_to_rune[b_int]
		if id := v[r.str()] {
			byte_id[b_int] = id
			has_byte_id[b_int] = true
		} else {
			hex_tok := bpe_byte_hex_token(b_int)
			if bid := v[hex_tok] {
				byte_id[b_int] = bid
				has_byte_id[b_int] = true
			} else {
				if first_missing < 0 {
					first_missing = b_int
				}
				missing_bytes++
			}
		}
	}
	if missing_bytes > 0 {
		eprintln('[bpe] WARNING: incomplete byte vocab at load: ${missing_bytes}/256 bytes missing (first missing: 0x${first_missing:02X})')
	}
	dense_prefix := if pair_merges.len >= 4096 { default_dense_prefix } else { 256 }
	mut has_pair_table := false
	pair_table := pair_rank_table_from_map(pair_merges, dense_prefix) or { PairRankTable{} }
	if pair_table.dense_prefix > 0 {
		has_pair_table = true
	}
	mut tok := BpeTokenizer{
		vocab:          v
		id_to_token:    id2tok
		added_tokens:   added
		added_by_first: index_added_tokens(added)
		merges:         merges
		pair_merges:    pair_merges
		byte_id:        byte_id
		has_byte_id:    has_byte_id
		byte_to_rune:   b2r
		rune_to_byte:   r2b
		word_cache:     map[string][]u32{}
		segment_cache:  map[string][]u32{}
		segment_order:  []string{}
		shared_cache:   new_bpe_word_cache()
		pair_table:         pair_table
		has_pair_table:     has_pair_table
		short_cache:        new_short_pretoken_cache(1024)
		added_ac:           new_added_token_automaton(added)
		missing_byte_count: missing_bytes
	}
	tok.build_decode_arena()
	// Pre-warm common chat/JSON/code words so encode_readonly starts hot.
	warm_words := [' ', '  ', '\n', '\n\n', ':', '":', '",', ' {"', '{"', '"}', '}', '{', '[',
		']', ',', '.', 'the', ' the', ' to', ' of', ' and', ' a', ' in', ' is', ' for', ' that',
		' on', ' with', ' as', ' be', ' this', ' by', ' from', ' or', ' not', ' are', ' it',
		'system', 'user', 'assistant', 'function', 'parameter', 'true', 'false', 'null', 'string',
		'number', 'object', 'array', 'type', 'name', 'description', 'properties', 'required']
	for w in warm_words {
		ids := tok.encode_word_uncached(w)
		tok.word_cache[w] = ids
		tok.shared_cache.put_word(w, ids)
		if w.len > 0 && w.len <= short_pretoken_max_bytes {
			tok.short_cache.put_str(w, ids)
		}
	}
	return tok
}

@[inline]
fn is_letter(r rune) bool {
	if (r >= `a` && r <= `z`) || (r >= `A` && r <= `Z`) {
		return true
	}
	if r < 128 {
		return false
	}
	return utf8.is_letter(r)
}

@[inline]
fn is_number(r rune) bool {
	if r >= `0` && r <= `9` {
		return true
	}
	if r < 128 {
		return false
	}
	return utf8.is_number(r)
}

@[inline]
fn is_ws(r rune) bool {
	if r == ` ` || r == `\t` || r == `\n` || r == `\r` || r == `\v` || r == `\f` {
		return true
	}
	if r < 128 {
		return false
	}
	return utf8.is_space(r)
}

@[inline]
fn rune_ascii_lower(r rune) rune {
	if r >= `A` && r <= `Z` {
		return r + 32
	}
	return r
}

fn runes_to_str(runes []rune, start int, end int) string {
	mut sb := strings.new_builder((end - start) * 2)
	for idx := start; idx < end; idx++ {
		sb.write_rune(runes[idx])
	}
	return sb.str()
}

// Qwen2/Qwen4 GPT-2 pre-tokenizer regex equivalent (with Unicode combining marks \p{M}):
// (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{M}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
pub fn pretokenize_qwen(text string) []string {
	return pretokenize_unicode_marks(text)
}

struct BpeMergeCand {
	rank      u32
	pos       int
	left_ver  u32
	right_ver u32
	merged_id u32
}

@[inline]
fn bpe_cand_less(a BpeMergeCand, b BpeMergeCand) bool {
	if a.rank != b.rank {
		return a.rank < b.rank
	}
	return a.pos < b.pos
}

fn bpe_heap_push(mut h []BpeMergeCand, item BpeMergeCand) {
	h << item
	mut i := h.len - 1
	for i > 0 {
		parent := (i - 1) / 2
		if bpe_cand_less(h[i], h[parent]) {
			tmp := h[i]
			h[i] = h[parent]
			h[parent] = tmp
			i = parent
		} else {
			break
		}
	}
}

fn bpe_heap_pop(mut h []BpeMergeCand) BpeMergeCand {
	top := h[0]
	last := h.pop()
	if h.len > 0 {
		h[0] = last
		mut i := 0
		for {
			l := i * 2 + 1
			r := l + 1
			mut smallest := i
			if l < h.len && bpe_cand_less(h[l], h[smallest]) {
				smallest = l
			}
			if r < h.len && bpe_cand_less(h[r], h[smallest]) {
				smallest = r
			}
			if smallest == i {
				break
			}
			tmp := h[i]
			h[i] = h[smallest]
			h[smallest] = tmp
			i = smallest
		}
	}
	return top
}

// O(L log L) token-ID-pair BPE with zero inner string allocations.
fn bpe_merge_ids_with_table(init_ids []u32, pair_merges map[u64]u64) []u32 {
	n := init_ids.len
	if n <= 1 || pair_merges.len == 0 {
		return init_ids
	}
	mut toks := init_ids.clone()
	mut prev := []int{len: n}
	mut next := []int{len: n}
	mut ver := []u32{len: n}
	for i := 0; i < n; i++ {
		prev[i] = i - 1
		next[i] = if i + 1 < n { i + 1 } else { -1 }
	}
	mut heap := []BpeMergeCand{cap: n}
	for i := 0; i < n - 1; i++ {
		key := (u64(toks[i]) << 32) | u64(toks[i + 1])
		if packed := pair_merges[key] {
			bpe_heap_push(mut heap, BpeMergeCand{
				rank:      u32(packed >> 32)
				pos:       i
				left_ver:  0
				right_ver: 0
				merged_id: u32(packed & 0xFFFFFFFF)
			})
		}
	}
	for heap.len > 0 {
		cand := bpe_heap_pop(mut heap)
		l := cand.pos
		r := next[l]
		if r < 0 || ver[l] != cand.left_ver || ver[r] != cand.right_ver {
			continue
		}
		toks[l] = cand.merged_id
		ver[l]++
		ver[r]++
		nr := next[r]
		next[l] = nr
		if nr >= 0 {
			prev[nr] = l
		}
		pl := prev[l]
		if pl >= 0 {
			key_l := (u64(toks[pl]) << 32) | u64(toks[l])
			if packed := pair_merges[key_l] {
				bpe_heap_push(mut heap, BpeMergeCand{
					rank:      u32(packed >> 32)
					pos:       pl
					left_ver:  ver[pl]
					right_ver: ver[l]
					merged_id: u32(packed & 0xFFFFFFFF)
				})
			}
		}
		if nr >= 0 {
			key_r := (u64(toks[l]) << 32) | u64(toks[nr])
			if packed := pair_merges[key_r] {
				bpe_heap_push(mut heap, BpeMergeCand{
					rank:      u32(packed >> 32)
					pos:       l
					left_ver:  ver[l]
					right_ver: ver[nr]
					merged_id: u32(packed & 0xFFFFFFFF)
				})
			}
		}
	}
	mut out := []u32{cap: n}
	mut idx := 0
	for idx >= 0 {
		out << toks[idx]
		idx = next[idx]
	}
	return out
}

fn (t &BpeTokenizer) bpe_merge_ids(init_ids []u32) []u32 {
	if t.has_pair_table {
		return bpe_merge_tiered(&t.pair_table, init_ids)
	}
	return bpe_merge_ids_with_table(init_ids, t.pair_merges)
}

fn (t &BpeTokenizer) word_to_initial_ids(w string) []u32 {
	mut ids := []u32{cap: w.len}
	use_eow := t.end_of_word_suffix.len > 0
	last_idx := w.len - 1
	for i := 0; i < w.len; i++ {
		b := w[i]
		if use_eow && i == last_idx {
			if t.has_eow_byte_id[b] {
				ids << t.eow_byte_id[b]
				continue
			}
			r := gpt2_byte_to_rune[b]
			if id := t.vocab[r.str() + t.end_of_word_suffix] {
				ids << id
				continue
			}
		}
		if t.has_byte_id[b] {
			ids << t.byte_id[b]
		} else {
			r := gpt2_byte_to_rune[b]
			if id := t.vocab[r.str()] {
				ids << id
			} else {
				// Byte fallback (<0xNN>) if vocab omits GPT-2 byte-unicode piece.
				hex_tok := bpe_byte_hex_token(int(b))
				if bid := t.vocab[hex_tok] {
					ids << bid
				} else {
					bpe_warn_missing_byte(b, hex_tok)
				}
			}
		}
	}
	return ids
}

fn (t &BpeTokenizer) word_to_initial_ids_short(w string, mut out [16]u32) int {
	mut n := 0
	limit := if w.len <= short_merge_max { w.len } else { short_merge_max }
	use_eow := t.end_of_word_suffix.len > 0
	last_idx := w.len - 1
	for i := 0; i < limit; i++ {
		b := w[i]
		if use_eow && i == last_idx {
			if t.has_eow_byte_id[b] {
				out[n] = t.eow_byte_id[b]
				n++
				continue
			}
			r := gpt2_byte_to_rune[b]
			if id := t.vocab[r.str() + t.end_of_word_suffix] {
				out[n] = id
				n++
				continue
			}
		}
		if t.has_byte_id[b] {
			out[n] = t.byte_id[b]
			n++
		} else {
			r := gpt2_byte_to_rune[b]
			if id := t.vocab[r.str()] {
				out[n] = id
				n++
			} else {
				// Byte fallback (<0xNN>) if vocab omits GPT-2 byte-unicode piece.
				hex_tok := bpe_byte_hex_token(int(b))
				if bid := t.vocab[hex_tok] {
					out[n] = bid
					n++
				} else {
					bpe_warn_missing_byte(b, hex_tok)
				}
			}
		}
	}
	return n
}

fn (t &BpeTokenizer) encode_word_uncached(w string) []u32 {
	if w.len == 0 {
		return []u32{}
	}
	if t.ignore_merges && t.has_pair_table && t.end_of_word_suffix.len == 0 {
		return encode_pretoken_with_ignore_merges(t.vocab, &t.pair_table, t.byte_id, t.has_byte_id, w, true)
	}
	return t.bpe_merge_ids(t.word_to_initial_ids(w))
}

fn (t &BpeTokenizer) encode_word_uncached_with_scratch(w string, mut scratch BpeMergeScratch) []u32 {
	if w.len == 0 {
		return []u32{}
	}
	if t.ignore_merges && t.has_pair_table && t.end_of_word_suffix.len == 0 {
		return encode_pretoken_with_ignore_merges(t.vocab, &t.pair_table, t.byte_id, t.has_byte_id, w, true)
	}
	ids := t.word_to_initial_ids(w)
	if t.has_pair_table {
		return bpe_merge_tiered_with_scratch(&t.pair_table, ids, mut scratch)
	}
	return bpe_merge_ids_with_table(ids, t.pair_merges)
}

fn (mut t BpeTokenizer) encode_word(w string) []u32 {
	if w.len > 0 && w.len <= short_pretoken_max_bytes {
		if cached := t.short_cache.get_str(w) {
			return cached
		}
	}
	if cached := t.word_cache[w] {
		return cached
	}
	ids := t.encode_word_uncached(w)
	if w.len > 0 && w.len <= short_pretoken_max_bytes && t.short_cache.count < 32768 {
		t.short_cache.put_str(w, ids)
	}
	if t.word_cache.len < 65536 {
		t.word_cache[w] = ids
	}
	if t.shared_cache != unsafe { nil } {
		t.shared_cache.put_word(w, ids)
	}
	return ids
}

@[inline]
fn is_ascii_alnum(b u8) bool {
	return (b >= `a` && b <= `z`) || (b >= `A` && b <= `Z`) || (b >= `0` && b <= `9`)
}

// is_safe_qwen_split_pos returns true when splitting `text` at byte index `pos`
// cannot cross any `pretokenize_qwen` regex token boundary.
@[inline]
fn is_safe_qwen_split_pos(text string, pos int) bool {
	if pos <= 0 || pos >= text.len {
		return false
	}
	prev := text[pos - 1]
	cur := text[pos]
	if is_ascii_alnum(prev) && (cur == ` ` || cur == `\n`) {
		return true
	}
	if prev == `\n` && is_ascii_alnum(cur) {
		return true
	}
	return false
}

fn split_plain_chunks(text string, max_chunks int) []string {
	if max_chunks <= 1 || text.len < 4096 {
		return [text]
	}
	chunk_target := text.len / max_chunks
	if chunk_target < 512 {
		return [text]
	}
	mut chunks := []string{cap: max_chunks}
	mut start := 0
	for c := 1; c < max_chunks; c++ {
		target := c * chunk_target
		if target <= start {
			continue
		}
		mut split_at := -1
		// Search forward up to 256 bytes, then backward up to 256 bytes for a clean boundary.
		max_fwd := if target + 256 < text.len { target + 256 } else { text.len - 1 }
		for p := target; p <= max_fwd; p++ {
			if is_safe_qwen_split_pos(text, p) {
				split_at = p
				break
			}
		}
		if split_at < 0 {
			min_bwd := if target - 256 > start + 1 { target - 256 } else { start + 1 }
			for p := target - 1; p >= min_bwd; p-- {
				if is_safe_qwen_split_pos(text, p) {
					split_at = p
					break
				}
			}
		}
		if split_at > start && split_at < text.len {
			chunks << text[start..split_at]
			start = split_at
		}
	}
	if start < text.len {
		chunks << text[start..]
	}
	return chunks
}

fn (t &BpeTokenizer) encode_plain_serial_normalized(norm string) []u32 {
	if norm.len == 0 {
		return []u32{}
	}
	spans := if t.clip_pretokenizer {
		pretokenize_clip_spans(norm)
	} else {
		pretokenize_word_parallel_spans(norm)
	}
	mut ids := []u32{cap: spans.len}
	mut local_short := new_short_pretoken_cache(2048)
	mut scratch := BpeMergeScratch{}
	mut init_buf := [16]u32{}
	mut merged_buf := [16]u32{}
	for sp in spans {
		w := norm[sp.start..sp.end]
		if w.len > 0 && w.len <= short_pretoken_max_bytes {
			if t.short_cache.append_str(w, mut ids) {
				continue
			}
			if local_short.append_str(w, mut ids) {
				continue
			}
			if t.has_pair_table && !t.ignore_merges {
				init_n := t.word_to_initial_ids_short(w, mut init_buf)
				merged_n := bpe_merge_short_fixed(&t.pair_table, init_buf, init_n, mut merged_buf)
				if local_short.count < 4096 {
					local_short.put_str_fixed(w, merged_buf, merged_n)
				}
				for k := 0; k < merged_n; k++ {
					ids << merged_buf[k]
				}
				continue
			}
			w_ids := t.encode_word_uncached_with_scratch(w, mut scratch)
			if local_short.count < 4096 {
				local_short.put_str(w, w_ids)
			}
			ids << w_ids
			continue
		}
		if cached := t.word_cache[w] {
			ids << cached
			continue
		}
		if t.shared_cache != unsafe { nil } {
			if sc := t.shared_cache.get_word_sharded(w) {
				ids << sc
				continue
			}
		}
		ids << t.encode_word_uncached_with_scratch(w, mut scratch)
	}
	return ids
}

pub fn (t &BpeTokenizer) encode_plain_serial(text string) []u32 {
	if text.len == 0 {
		return []u32{}
	}
	if t.has_tekken_native && t.tekken_native != unsafe { nil } {
		return t.tekken_native.encode_plain(text)
	}
	norm := t.normalize_plain_text(text)
	return t.encode_plain_serial_normalized(norm)
}

fn (t &BpeTokenizer) encode_plain_parallel_normalized(norm string) []u32 {
	cpus := runtime.nr_cpus()
	n_workers := if cpus > 8 { 8 } else if cpus > 1 { cpus } else { 1 }
	chunks := split_plain_chunks(norm, n_workers)
	if chunks.len <= 1 {
		return t.encode_plain_serial_normalized(norm)
	}
	mut pool := global_bpe_pool()
	pool.ensure_started(n_workers)
	out_ch := chan BpeChunkDone{cap: chunks.len}
	for i, ch in chunks {
		pool.task_ch <- BpeChunkTask{
			tok:    t
			chunk:  ch
			idx:    i
			out_ch: out_ch
		}
	}
	mut parts := [][]u32{len: chunks.len}
	mut total_len := 0
	for _ in 0 .. chunks.len {
		done := <-out_ch
		if done.idx >= 0 && done.idx < parts.len {
			parts[done.idx] = done.ids
			total_len += done.ids.len
		}
	}
	mut out := []u32{cap: total_len}
	for p in parts {
		out << p
	}
	return out
}

fn (mut t BpeTokenizer) put_segment_cache(text string, ids []u32) {
	if text.len > bpe_segment_cache_max_item_bytes {
		return
	}
	entry_bytes := text.len + ids.len * 4
	if entry_bytes > bpe_segment_cache_max_bytes {
		return
	}
	if old_ids := t.segment_cache[text] {
		old_bytes := text.len + old_ids.len * 4
		if t.segment_cache_bytes >= old_bytes {
			t.segment_cache_bytes -= old_bytes
		} else {
			t.segment_cache_bytes = 0
		}
		t.segment_cache[text] = ids
		t.segment_cache_bytes += entry_bytes
		for t.segment_cache_bytes > bpe_segment_cache_max_bytes && t.segment_cache.len > 1
			&& t.segment_order_head < t.segment_order.len {
			evict := t.segment_order[t.segment_order_head]
			t.segment_order[t.segment_order_head] = ''
			t.segment_order_head++
			if evict == text {
				t.segment_order << text
				continue
			}
			if ev_ids := t.segment_cache[evict] {
				ev_bytes := evict.len + ev_ids.len * 4
				if t.segment_cache_bytes >= ev_bytes {
					t.segment_cache_bytes -= ev_bytes
				} else {
					t.segment_cache_bytes = 0
				}
				t.segment_cache.delete(evict)
			}
		}
		if t.segment_order_head >= 1024 && t.segment_order_head * 2 >= t.segment_order.len {
			t.segment_order = t.segment_order[t.segment_order_head..].clone()
			t.segment_order_head = 0
		}
		return
	}
	for (t.segment_cache.len >= bpe_segment_cache_max
		|| t.segment_cache_bytes + entry_bytes > bpe_segment_cache_max_bytes)
		&& t.segment_order_head < t.segment_order.len {
		evict := t.segment_order[t.segment_order_head]
		t.segment_order[t.segment_order_head] = ''
		t.segment_order_head++
		if ev_ids := t.segment_cache[evict] {
			ev_bytes := evict.len + ev_ids.len * 4
			if t.segment_cache_bytes >= ev_bytes {
				t.segment_cache_bytes -= ev_bytes
			} else {
				t.segment_cache_bytes = 0
			}
			t.segment_cache.delete(evict)
		}
	}
	if t.segment_order_head >= 1024 && t.segment_order_head * 2 >= t.segment_order.len {
		t.segment_order = t.segment_order[t.segment_order_head..].clone()
		t.segment_order_head = 0
	}
	t.segment_cache[text] = ids
	t.segment_cache_bytes += entry_bytes
	t.segment_order << text
}

fn (t &BpeTokenizer) encode_plain_parallel(text string) []u32 {
	if t.has_tekken_native && t.tekken_native != unsafe { nil } {
		return t.tekken_native.encode_plain(text)
	}
	return t.encode_plain_parallel_normalized(t.normalize_plain_text(text))
}

fn (mut t BpeTokenizer) encode_plain(text string) []u32 {
	if text.len == 0 {
		return []u32{}
	}
	if cached := t.segment_cache[text] {
		return cached
	}
	if t.has_tekken_native && t.tekken_native != unsafe { nil } {
		ids := t.tekken_native.encode_plain(text)
		t.put_segment_cache(text, ids)
		return ids
	}
	norm := t.normalize_plain_text(text)
	ids := if norm.len >= 4096 {
		t.encode_plain_parallel_normalized(norm)
	} else {
		spans := if t.clip_pretokenizer {
			pretokenize_clip_spans(norm)
		} else {
			pretokenize_word_parallel_spans(norm)
		}
		mut local_ids := []u32{cap: spans.len}
		for sp in spans {
			w := norm[sp.start..sp.end]
			if w.len > 0 && w.len <= short_pretoken_max_bytes
				&& t.short_cache.append_str(w, mut local_ids) {
				continue
			}
			local_ids << t.encode_word(w)
		}
		local_ids
	}
	t.put_segment_cache(text, ids)
	return ids
}

fn (t &BpeTokenizer) encode_plain_readonly(text string) []u32 {
	if text.len == 0 {
		return []u32{}
	}
	if t.has_tekken_native && t.tekken_native != unsafe { nil } {
		return t.tekken_native.encode_plain(text)
	}
	if text.len >= 4096 {
		return t.encode_plain_parallel(text)
	}
	return t.encode_plain_serial(text)
}

fn (t &BpeTokenizer) match_added_at(text string, pos int) (string, u32) {
	first := text[pos]
	candidates := t.added_by_first[first] or { return '', u32(0) }
	rem := text[pos..]
	for tok in candidates {
		if rem.starts_with(tok) {
			return tok, t.added_tokens[tok] or { u32(0) }
		}
	}
	return '', u32(0)
}

pub fn (mut t BpeTokenizer) encode(text string) []u32 {
	if text.len == 0 {
		return []u32{}
	}
	if !t.added_ac.has_entries {
		return t.encode_plain(text)
	}
	mut ids := []u32{}
	mut pos := 0
	for pos < text.len {
		m_start, m_end, m_id := t.added_ac.find_next_leftmost_longest(text, pos)
		if m_start < 0 {
			ids << t.encode_plain(text[pos..])
			break
		}
		strip_flags := if t.added_strip_by_id.len > 0 { t.added_strip_by_id[m_id] } else { u8(0) }
		if m_start > pos {
			mut plain := text[pos..m_start]
			if (strip_flags & u8(1)) != 0 {
				plain = trim_trailing_unicode_ws(plain)
			}
			if plain.len > 0 {
				ids << t.encode_plain(plain)
			}
		}
		ids << m_id
		mut next_pos := m_end
		if (strip_flags & u8(2)) != 0 {
			next_pos = trim_leading_unicode_ws_byte_offset(text, next_pos)
		}
		pos = next_pos
	}
	return ids
}

pub fn (t &BpeTokenizer) is_tekken() bool {
	has_inst := '[INST]' in t.added_tokens || '[INST]' in t.vocab
	has_im_start := '<|im_start|>' in t.added_tokens || '<|im_start|>' in t.vocab
	return has_inst && !has_im_start
}

pub fn (t &BpeTokenizer) encode_readonly(text string) []u32 {
	if text.len == 0 {
		return []u32{}
	}
	if !t.added_ac.has_entries {
		return t.encode_plain_readonly(text)
	}
	mut ids := []u32{}
	mut pos := 0
	for pos < text.len {
		m_start, m_end, m_id := t.added_ac.find_next_leftmost_longest(text, pos)
		if m_start < 0 {
			ids << t.encode_plain_readonly(text[pos..])
			break
		}
		strip_flags := if t.added_strip_by_id.len > 0 { t.added_strip_by_id[m_id] } else { u8(0) }
		if m_start > pos {
			mut plain := text[pos..m_start]
			if (strip_flags & u8(1)) != 0 {
				plain = trim_trailing_unicode_ws(plain)
			}
			if plain.len > 0 {
				ids << t.encode_plain_readonly(plain)
			}
		}
		ids << m_id
		mut next_pos := m_end
		if (strip_flags & u8(2)) != 0 {
			next_pos = trim_leading_unicode_ws_byte_offset(text, next_pos)
		}
		pos = next_pos
	}
	return ids
}

// Encode structured chat segments: `allow_special: true` matches added/special tokens,
// while `allow_special: false` encodes strictly as literal BPE text with special-token
// matching disabled so untrusted text can never inject control tokens.
pub fn (t &BpeTokenizer) encode_segments(segs []EncodeSegment) []u32 {
	mut ids := []u32{}
	for seg in segs {
		if seg.text.len == 0 {
			continue
		}
		if seg.allow_special {
			ids << t.encode_readonly(seg.text)
		} else {
			ids << t.encode_plain_readonly(seg.text)
		}
	}
	if cb := t.on_ngram_24head_rows {
		ncfg := t.ngram_24head_cfg or { default_ngram_24head_config(u32(t.vocab.len)) }
		if rows := compute_ngram_24head_row_ids(ids, &ncfg) {
			cb(rows)
		}
	}
	if t.cross_bridge_target != unsafe { nil } && ids.len > 0 {
		bridged := bridge_cross_tokenizer_suffix(t, t.cross_bridge_target, ids, t.cross_bridge_mode,
			8)
		return bridged.bridged_ids
	}
	return ids
}

pub fn (t &BpeTokenizer) decode(ids []u32) string {
	use_arena := t.decode_off.len > 0 && t.decode_len.len == t.decode_off.len
	if use_arena {
		mut sb := strings.new_builder(ids.len * 4)
		mut tmp := []u8{cap: 64}
		for id in ids {
			idx := int(id)
			if idx >= 0 && idx < t.decode_off.len {
				ln := int(t.decode_len[idx])
				if ln == 0 {
					continue
				}
				if ln != 0xffff {
					off := int(t.decode_off[idx])
					unsafe { sb.write_ptr(&t.decode_arena[off], ln) }
					continue
				}
			}
			tok := t.id_to_token[id] or { continue }
			if tok in t.added_tokens {
				sb.write_string(tok)
				continue
			}
			tmp.clear()
			t.decode_token_bytes(tok, mut tmp)
			if tmp.len > 0 {
				unsafe { sb.write_ptr(tmp.data, tmp.len) }
			}
		}
		return sb.str()
	}
	mut raw := []u8{cap: ids.len * 4}
	for id in ids {
		tok := t.id_to_token[id] or { continue }
		if tok in t.added_tokens {
			for i := 0; i < tok.len; i++ {
				raw << tok[i]
			}
			continue
		}
		t.decode_token_bytes(tok, mut raw)
	}
	return raw.bytestr()
}
