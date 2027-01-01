module tokenizer

import encoding.utf8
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
const bpe_word_cache_max_item_bytes = 256
const bpe_word_cache_max_bytes = 8 * 1024 * 1024
const bpe_word_cache_max_items = 65536
const bpe_word_cache_shard_max_bytes = 1 * 1024 * 1024
const bpe_word_cache_shard_max_items = 4096

struct BpeWordCacheShard {
mut:
	mu    sync.RwMutex
	items map[string][]u32
	order []string
	head  int
	bytes int
}

fn bpe_word_map_put(mut items map[string][]u32, mut order []string, head_in int, bytes_in int, w string, ids []u32, max_items int, max_bytes int) (int, int) {
	mut head := head_in
	mut bytes := bytes_in
	if w.len == 0 || w.len > bpe_word_cache_max_item_bytes || max_items <= 0 || max_bytes <= 0 {
		return head, bytes
	}
	entry_bytes := w.len + ids.len * 4
	if entry_bytes > max_bytes {
		return head, bytes
	}
	if items.len == 0 && bytes != 0 {
		bytes = 0
		order.clear()
		head = 0
	}
	mut existed := false
	if old := items[w] {
		existed = true
		old_bytes := w.len + old.len * 4
		if bytes >= old_bytes {
			bytes -= old_bytes
		} else {
			bytes = 0
		}
	}
	mut over_items := if existed { items.len > max_items } else { items.len >= max_items }
	for over_items || (bytes + entry_bytes > max_bytes && items.len > 0) {
		if head >= order.len {
			break
		}
		ev := order[head]
		head++
		if ev == w && existed {
			existed = false
			items.delete(w)
			over_items = items.len >= max_items
			continue
		}
		if ev_ids := items[ev] {
			ev_bytes := ev.len + ev_ids.len * 4
			if bytes >= ev_bytes {
				bytes -= ev_bytes
			} else {
				bytes = 0
			}
			items.delete(ev)
		}
		over_items = if existed { items.len > max_items } else { items.len >= max_items }
	}
	if head >= 512 && head * 2 >= order.len {
		order = order[head..].clone()
		head = 0
	}
	over_items = if existed { items.len > max_items } else { items.len >= max_items }
	if over_items || bytes + entry_bytes > max_bytes {
		if existed {
			items.delete(w)
		}
		return head, bytes
	}
	items[w] = ids
	bytes += entry_bytes
	if !existed {
		order << w
	}
	return head, bytes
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
	if w.len == 0 || w.len > bpe_word_cache_max_item_bytes {
		return
	}
	entry_bytes := w.len + ids.len * 4
	if entry_bytes > bpe_word_cache_shard_max_bytes {
		return
	}
	sh_idx := int(bpe_word_hash(w) & u64(bpe_cache_shards - 1))
	c.shards[sh_idx].mu.@lock()
	c.shards[sh_idx].head, c.shards[sh_idx].bytes = bpe_word_map_put(mut c.shards[sh_idx].items, mut c.shards[sh_idx].order, c.shards[sh_idx].head, c.shards[sh_idx].bytes, w, ids, bpe_word_cache_shard_max_items, bpe_word_cache_shard_max_bytes)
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

fn (mut p BpeWorkerPool) ensure_started(n_workers int) int {
	p.mu.@lock()
	defer {
		p.mu.unlock()
	}
	if p.started {
		return p.n_work
	}
	nw := if n_workers > 8 {
		8
	} else if n_workers > 1 {
		n_workers
	} else {
		1
	}
	p.n_work = nw
	p.task_ch = chan BpeChunkTask{cap: nw * 4}
	for _ in 0 .. nw {
		spawn bpe_pool_worker(p.task_ch)
	}
	p.started = true
	return p.n_work
}

const bpe_global_pool = &BpeWorkerPool{}

@[inline]
fn global_bpe_pool() &BpeWorkerPool {
	return bpe_global_pool
}

pub struct BpeTokenizer {
pub mut:
	vocab               map[string]u32
	id_to_token         map[u32]string
	added_tokens        map[string]u32
	added_by_first      map[u8][]string
	merges              map[string]int
	pair_merges         map[u64]u64
	byte_id             [256]u32
	has_byte_id         [256]bool
	byte_to_rune        map[u8]rune
	rune_to_byte        map[rune]u8
	word_cache          map[string][]u32
	word_cache_order    []string
	word_cache_head     int
	word_cache_bytes    int
	segment_cache       map[string][]u32
	segment_order       []string
	segment_order_head  int
	segment_cache_bytes int
	shared_cache        &BpeWordCache = unsafe { nil }
	pair_table          PairRankTable
	has_pair_table      bool
	short_cache         ShortPretokenCache
	added_ac            AddedTokenAutomaton
	added_specs         []AddedTokenSpec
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
	cross_bridge_target    &BpeTokenizer   = unsafe { nil }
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
	rune(256),
	257,
	258,
	259,
	260,
	261,
	262,
	263,
	264,
	265,
	266,
	267,
	268,
	269,
	270,
	271,
	272,
	273,
	274,
	275,
	276,
	277,
	278,
	279,
	280,
	281,
	282,
	283,
	284,
	285,
	286,
	287,
	288,
	33,
	34,
	35,
	36,
	37,
	38,
	39,
	40,
	41,
	42,
	43,
	44,
	45,
	46,
	47,
	48,
	49,
	50,
	51,
	52,
	53,
	54,
	55,
	56,
	57,
	58,
	59,
	60,
	61,
	62,
	63,
	64,
	65,
	66,
	67,
	68,
	69,
	70,
	71,
	72,
	73,
	74,
	75,
	76,
	77,
	78,
	79,
	80,
	81,
	82,
	83,
	84,
	85,
	86,
	87,
	88,
	89,
	90,
	91,
	92,
	93,
	94,
	95,
	96,
	97,
	98,
	99,
	100,
	101,
	102,
	103,
	104,
	105,
	106,
	107,
	108,
	109,
	110,
	111,
	112,
	113,
	114,
	115,
	116,
	117,
	118,
	119,
	120,
	121,
	122,
	123,
	124,
	125,
	126,
	289,
	290,
	291,
	292,
	293,
	294,
	295,
	296,
	297,
	298,
	299,
	300,
	301,
	302,
	303,
	304,
	305,
	306,
	307,
	308,
	309,
	310,
	311,
	312,
	313,
	314,
	315,
	316,
	317,
	318,
	319,
	320,
	321,
	322,
	161,
	162,
	163,
	164,
	165,
	166,
	167,
	168,
	169,
	170,
	171,
	172,
	323,
	174,
	175,
	176,
	177,
	178,
	179,
	180,
	181,
	182,
	183,
	184,
	185,
	186,
	187,
	188,
	189,
	190,
	191,
	192,
	193,
	194,
	195,
	196,
	197,
	198,
	199,
	200,
	201,
	202,
	203,
	204,
	205,
	206,
	207,
	208,
	209,
	210,
	211,
	212,
	213,
	214,
	215,
	216,
	217,
	218,
	219,
	220,
	221,
	222,
	223,
	224,
	225,
	226,
	227,
	228,
	229,
	230,
	231,
	232,
	233,
	234,
	235,
	236,
	237,
	238,
	239,
	240,
	241,
	242,
	243,
	244,
	245,
	246,
	247,
	248,
	249,
	250,
	251,
	252,
	253,
	254,
	255,
]!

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
		vocab:              v
		id_to_token:        id2tok
		added_tokens:       added
		added_by_first:     index_added_tokens(added)
		merges:             merges
		pair_merges:        pair_merges
		byte_id:            byte_id
		has_byte_id:        has_byte_id
		byte_to_rune:       b2r
		rune_to_byte:       r2b
		word_cache:         map[string][]u32{}
		segment_cache:      map[string][]u32{}
		segment_order:      []string{}
		shared_cache:       new_bpe_word_cache()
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
		' on', ' with', ' as', ' be', ' this', ' by', ' from', ' or', ' not', ' are', ' it', 'system',
		'user', 'assistant', 'function', 'parameter', 'true', 'false', 'null', 'string', 'number',
		'object', 'array', 'type', 'name', 'description', 'properties', 'required']
	for w in warm_words {
		ids := tok.encode_word_uncached(w)
		tok.word_cache_head, tok.word_cache_bytes = bpe_word_map_put(mut tok.word_cache, mut tok.word_cache_order, tok.word_cache_head, tok.word_cache_bytes, w, ids, bpe_word_cache_max_items, bpe_word_cache_max_bytes)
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
