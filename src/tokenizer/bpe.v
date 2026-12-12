module tokenizer

import encoding.utf8
import json2
import os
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

pub struct BpeWordCache {
pub mut:
	mu    sync.RwMutex
	items map[string][]u32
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
	segment_cache  map[string][]u32
	shared_cache   &BpeWordCache = unsafe { nil }
	pair_table     PairRankTable
	has_pair_table bool
	short_cache    ShortPretokenCache
	added_ac       AddedTokenAutomaton
	added_specs    []AddedTokenSpec
	ignore_merges  bool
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
		sp := m.index_u8(` `)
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
					}
				}
			}
		}
	}
	mut byte_id := [256]u32{}
	mut has_byte_id := [256]bool{}
	for b_int := 0; b_int < 256; b_int++ {
		r := gpt2_byte_to_rune[b_int]
		if id := v[r.str()] {
			byte_id[b_int] = id
			has_byte_id[b_int] = true
		}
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
		shared_cache:   &BpeWordCache{
			items: map[string][]u32{}
		}
		pair_table:     pair_table
		has_pair_table: has_pair_table
		short_cache:    new_short_pretoken_cache(1024)
		added_ac:       new_added_token_automaton(added)
	}
	// Pre-warm common chat/JSON/code words so encode_readonly starts hot.
	warm_words := [' ', '  ', '\n', '\n\n', ':', '":', '",', ' {"', '{"', '"}', '}', '{', '[',
		']', ',', '.', 'the', ' the', ' to', ' of', ' and', ' a', ' in', ' is', ' for', ' that',
		' on', ' with', ' as', ' be', ' this', ' by', ' from', ' or', ' not', ' are', ' it',
		'system', 'user', 'assistant', 'function', 'parameter', 'true', 'false', 'null', 'string',
		'number', 'object', 'array', 'type', 'name', 'description', 'properties', 'required']
	for w in warm_words {
		ids := tok.encode_word_uncached(w)
		tok.word_cache[w] = ids
		tok.shared_cache.items[w] = ids
		if w.len > 0 && w.len <= short_pretoken_max_bytes {
			tok.short_cache.put_str(w, ids)
		}
	}
	return tok
}

struct TokJsonScanner {
	s string
mut:
	p int
}

@[inline]
fn (mut j TokJsonScanner) skip_ws() {
	for j.p < j.s.len {
		c := j.s[j.p]
		if c == ` ` || c == `\n` || c == `\r` || c == `\t` {
			j.p++
		} else {
			break
		}
	}
}

fn (mut j TokJsonScanner) read_hex4() !u32 {
	if j.p + 4 > j.s.len {
		return error('truncated \\u escape')
	}
	mut v := u32(0)
	for k := 0; k < 4; k++ {
		c := j.s[j.p + k]
		v <<= 4
		if c >= `0` && c <= `9` {
			v |= u32(c - `0`)
		} else if c >= `a` && c <= `f` {
			v |= u32(c - `a` + 10)
		} else if c >= `A` && c <= `F` {
			v |= u32(c - `A` + 10)
		} else {
			return error('invalid hex in \\u escape')
		}
	}
	j.p += 4
	return v
}

fn (mut j TokJsonScanner) read_str() !string {
	j.skip_ws()
	if j.p >= j.s.len || j.s[j.p] != `"` {
		return error('expected string at offset ${j.p}')
	}
	j.p++
	start := j.p
	// Fast path: scan unescaped slice first
	mut has_esc := false
	for j.p < j.s.len {
		c := j.s[j.p]
		if c == `"` {
			res := j.s[start..j.p]
			j.p++
			return res
		}
		if c == `\\` {
			has_esc = true
			break
		}
		j.p++
	}
	if !has_esc {
		return error('unterminated string')
	}
	mut sb := strings.new_builder(64)
	sb.write_string(j.s[start..j.p])
	for j.p < j.s.len {
		c := j.s[j.p]
		j.p++
		if c == `"` {
			return sb.str()
		}
		if c != `\\` {
			sb.write_u8(c)
			continue
		}
		if j.p >= j.s.len {
			return error('unterminated escape')
		}
		esc := j.s[j.p]
		j.p++
		match esc {
			`"`, `\\`, `/` { sb.write_u8(esc) }
			`b` { sb.write_u8(0x08) }
			`f` { sb.write_u8(0x0c) }
			`n` { sb.write_u8(`\n`) }
			`r` { sb.write_u8(`\r`) }
			`t` { sb.write_u8(`\t`) }
			`u` {
				cp := j.read_hex4()!
				if cp >= 0xD800 && cp <= 0xDBFF && j.p + 6 <= j.s.len && j.s[j.p] == `\\` && j.s[j.p + 1] == `u` {
					saved_p := j.p
					j.p += 2
					low := j.read_hex4()!
					if low >= 0xDC00 && low <= 0xDFFF {
						full := 0x10000 + (((cp - 0xD800) << 10) | (low - 0xDC00))
						sb.write_rune(rune(full))
					} else {
						j.p = saved_p
						sb.write_rune(rune(0xFFFD))
					}
				} else if cp >= 0xD800 && cp <= 0xDFFF {
					sb.write_rune(rune(0xFFFD))
				} else {
					sb.write_rune(rune(cp))
				}
			}
			else { sb.write_u8(esc) }
		}
	}
	return error('unterminated string')
}

fn (mut j TokJsonScanner) read_int() !int {
	j.skip_ws()
	mut neg := false
	if j.p < j.s.len && j.s[j.p] == `-` {
		neg = true
		j.p++
	}
	mut v := 0
	mut digits := 0
	for j.p < j.s.len && j.s[j.p] >= `0` && j.s[j.p] <= `9` {
		v = v * 10 + int(j.s[j.p] - `0`)
		j.p++
		digits++
	}
	if digits == 0 {
		return error('expected integer at offset ${j.p}')
	}
	return if neg { -v } else { v }
}

fn (mut j TokJsonScanner) read_f64() !f64 {
	j.skip_ws()
	start := j.p
	for j.p < j.s.len {
		c := j.s[j.p]
		if (c >= `0` && c <= `9`) || c == `-` || c == `+` || c == `.` || c == `e` || c == `E` {
			j.p++
		} else {
			break
		}
	}
	if j.p == start {
		return error('expected number at offset ${j.p}')
	}
	return j.s[start..j.p].f64()
}

fn (mut j TokJsonScanner) skip_val() ! {
	j.skip_ws()
	if j.p >= j.s.len {
		return error('unexpected EOF')
	}
	c := j.s[j.p]
	if c == `"` {
		_ = j.read_str()!
		return
	}
	if c == `{` || c == `[` {
		open_c := c
		close_c := if c == `{` { u8(`}`) } else { u8(`]`) }
		mut depth := 1
		j.p++
		for j.p < j.s.len && depth > 0 {
			ch := j.s[j.p]
			if ch == `"` {
				_ = j.read_str()!
				continue
			}
			if ch == open_c {
				depth++
			} else if ch == close_c {
				depth--
			}
			j.p++
		}
		return
	}
	for j.p < j.s.len {
		ch := j.s[j.p]
		if ch == `,` || ch == `}` || ch == `]` || ch == ` ` || ch == `\n` || ch == `\r` || ch == `\t` {
			break
		}
		j.p++
	}
}

pub fn load_bpe_tokenizer(path string) !BpeTokenizer {
	txt := os.read_file(path)!
	mut j := TokJsonScanner{ s: txt }
	j.skip_ws()
	if j.p >= j.s.len || j.s[j.p] != `{` {
		return error('tokenizer.json root is not an object')
	}
	j.p++

	mut vocab := map[string]u32{}
	mut merge_list := []string{}
	mut added := map[string]u32{}
	mut added_specs := []AddedTokenSpec{}
	mut has_strip_spec := false
	mut ignore_merges := false
	mut saw_vocab := false

	for {
		j.skip_ws()
		if j.p >= j.s.len {
			break
		}
		if j.s[j.p] == `}` {
			j.p++
			break
		}
		if j.s[j.p] == `,` {
			j.p++
			continue
		}
		key := j.read_str()!
		j.skip_ws()
		if j.p >= j.s.len || j.s[j.p] != `:` {
			return error('expected : after key ${key}')
		}
		j.p++
		if key == 'added_tokens' {
			j.skip_ws()
			if j.p < j.s.len && j.s[j.p] == `[` {
				j.p++
				for {
					j.skip_ws()
					if j.p >= j.s.len || j.s[j.p] == `]` {
						if j.p < j.s.len { j.p++ }
						break
					}
					if j.s[j.p] == `,` {
						j.p++
						continue
					}
					if j.s[j.p] == `{` {
						j.p++
						mut tok_str := ''
						mut tok_id := -1
						mut tok_lstrip := false
						mut tok_rstrip := false
						for {
							j.skip_ws()
							if j.p >= j.s.len || j.s[j.p] == `}` {
								if j.p < j.s.len { j.p++ }
								break
							}
							if j.s[j.p] == `,` {
								j.p++
								continue
							}
							ak := j.read_str()!
							j.skip_ws()
							if j.p < j.s.len && j.s[j.p] == `:` { j.p++ }
							if ak == 'content' {
								tok_str = j.read_str()!
							} else if ak == 'id' {
								tok_id = j.read_int()!
							} else if ak == 'lstrip' {
								j.skip_ws()
								if j.p + 4 <= j.s.len && j.s[j.p..j.p + 4] == 'true' {
									tok_lstrip = true
									j.p += 4
								} else {
									j.skip_val()!
								}
							} else if ak == 'rstrip' {
								j.skip_ws()
								if j.p + 4 <= j.s.len && j.s[j.p..j.p + 4] == 'true' {
									tok_rstrip = true
									j.p += 4
								} else {
									j.skip_val()!
								}
							} else {
								j.skip_val()!
							}
						}
						if tok_str.len > 0 && tok_id >= 0 {
							added[tok_str] = u32(tok_id)
							if tok_lstrip || tok_rstrip {
								has_strip_spec = true
							}
							added_specs << AddedTokenSpec{
								content: tok_str
								id:      u32(tok_id)
								lstrip:  tok_lstrip
								rstrip:  tok_rstrip
							}
						}
					} else {
						j.skip_val()!
					}
				}
			} else {
				j.skip_val()!
			}
		} else if key == 'model' {
			j.skip_ws()
			if j.p >= j.s.len || j.s[j.p] != `{` {
				return error('tokenizer.json model is not an object')
			}
			j.p++
			for {
				j.skip_ws()
				if j.p >= j.s.len || j.s[j.p] == `}` {
					if j.p < j.s.len { j.p++ }
					break
				}
				if j.s[j.p] == `,` {
					j.p++
					continue
				}
				mk := j.read_str()!
				j.skip_ws()
				if j.p < j.s.len && j.s[j.p] == `:` { j.p++ }
				if mk == 'vocab' {
					j.skip_ws()
					if j.p >= j.s.len || j.s[j.p] != `{` {
						return error('tokenizer.json model.vocab is not an object')
					}
					j.p++
					saw_vocab = true
					for {
						j.skip_ws()
						if j.p >= j.s.len || j.s[j.p] == `}` {
							if j.p < j.s.len { j.p++ }
							break
						}
						if j.s[j.p] == `,` {
							j.p++
							continue
						}
						vk := j.read_str()!
						j.skip_ws()
						if j.p < j.s.len && j.s[j.p] == `:` { j.p++ }
						vid := j.read_int()!
						vocab[vk] = u32(vid)
					}
				} else if mk == 'merges' {
					j.skip_ws()
					if j.p < j.s.len && j.s[j.p] == `[` {
						j.p++
						for {
							j.skip_ws()
							if j.p >= j.s.len || j.s[j.p] == `]` {
								if j.p < j.s.len { j.p++ }
								break
							}
							if j.s[j.p] == `,` {
								j.p++
								continue
							}
							if j.s[j.p] == `"` {
								merge_list << j.read_str()!
							} else if j.s[j.p] == `[` {
								j.p++
								mut pair := []string{cap: 2}
								for {
									j.skip_ws()
									if j.p >= j.s.len || j.s[j.p] == `]` {
										if j.p < j.s.len { j.p++ }
										break
									}
									if j.s[j.p] == `,` {
										j.p++
										continue
									}
									pair << j.read_str()!
								}
								if pair.len >= 2 {
									merge_list << '${pair[0]} ${pair[1]}'
								}
							} else {
								j.skip_val()!
							}
						}
					} else {
						j.skip_val()!
					}
				} else if mk == 'ignore_merges' {
					j.skip_ws()
					if j.p + 4 <= j.s.len && j.s[j.p..j.p + 4] == 'true' {
						ignore_merges = true
						j.p += 4
					} else {
						j.skip_val()!
					}
				} else {
					j.skip_val()!
				}
			}
		} else {
			j.skip_val()!
		}
	}
	if !saw_vocab {
		return error('tokenizer.json missing model.vocab')
	}
	mut tok := new_bpe_tokenizer(vocab, merge_list, added)
	if has_strip_spec {
		tok.added_specs = added_specs
	}
	tok.ignore_merges = ignore_merges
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
	for i := 0; i < w.len; i++ {
		b := w[i]
		if t.has_byte_id[b] {
			ids << t.byte_id[b]
		} else {
			r := gpt2_byte_to_rune[b]
			if id := t.vocab[r.str()] {
				ids << id
			} else {
				// Byte fallback (<0xNN>) if vocab omits GPT-2 byte-unicode piece.
				hex_tok := '<0x${b:02X}>'
				if bid := t.vocab[hex_tok] {
					ids << bid
				}
			}
		}
	}
	return ids
}

fn (t &BpeTokenizer) encode_word_uncached(w string) []u32 {
	if w.len == 0 {
		return []u32{}
	}
	if t.ignore_merges && t.has_pair_table {
		return encode_pretoken_with_ignore_merges(t.vocab, &t.pair_table, t.byte_id, t.has_byte_id, w, true)
	}
	return t.bpe_merge_ids(t.word_to_initial_ids(w))
}

fn (t &BpeTokenizer) encode_word_uncached_with_scratch(w string, mut scratch BpeMergeScratch) []u32 {
	if w.len == 0 {
		return []u32{}
	}
	if t.ignore_merges && t.has_pair_table {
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
		t.shared_cache.mu.@lock()
		if t.shared_cache.items.len < 65536 {
			t.shared_cache.items[w] = ids
		}
		t.shared_cache.mu.unlock()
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
	spans := pretokenize_word_parallel_spans(norm)
	mut ids := []u32{cap: spans.len}
	mut local_short := new_short_pretoken_cache(128)
	mut scratch := BpeMergeScratch{}
	for sp in spans {
		w := norm[sp.start..sp.end]
		if w.len > 0 && w.len <= short_pretoken_max_bytes {
			if t.short_cache.append_str(w, mut ids) {
				continue
			}
			if local_short.append_str(w, mut ids) {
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
		ids << t.encode_word_uncached_with_scratch(w, mut scratch)
	}
	return ids
}

pub fn (t &BpeTokenizer) encode_plain_serial(text string) []u32 {
	if text.len == 0 {
		return []u32{}
	}
	norm := normalize_nfc_fast(text)
	return t.encode_plain_serial_normalized(norm)
}

fn encode_chunk_worker(t &BpeTokenizer, chunk string) []u32 {
	return t.encode_plain_serial_normalized(chunk)
}

fn (t &BpeTokenizer) encode_plain_parallel_normalized(norm string) []u32 {
	cpus := runtime.nr_cpus()
	n_workers := if cpus > 8 { 8 } else if cpus > 1 { cpus } else { 1 }
	chunks := split_plain_chunks(norm, n_workers)
	if chunks.len <= 1 {
		return t.encode_plain_serial_normalized(norm)
	}
	mut threads := []thread []u32{cap: chunks.len}
	for ch in chunks {
		threads << spawn encode_chunk_worker(t, ch)
	}
	mut total_len := 0
	mut parts := [][]u32{cap: chunks.len}
	for th in threads {
		res := th.wait()
		total_len += res.len
		parts << res
	}
	mut out := []u32{cap: total_len}
	for p in parts {
		out << p
	}
	return out
}

fn (t &BpeTokenizer) encode_plain_parallel(text string) []u32 {
	return t.encode_plain_parallel_normalized(normalize_nfc_fast(text))
}

fn (mut t BpeTokenizer) encode_plain(text string) []u32 {
	if text.len == 0 {
		return []u32{}
	}
	if cached := t.segment_cache[text] {
		return cached
	}
	norm := normalize_nfc_fast(text)
	ids := if norm.len >= 4096 {
		t.encode_plain_parallel_normalized(norm)
	} else {
		spans := pretokenize_word_parallel_spans(norm)
		mut local_ids := []u32{cap: spans.len}
		for sp in spans {
			local_ids << t.encode_word(norm[sp.start..sp.end])
		}
		local_ids
	}
	if text.len <= 262144 {
		if t.segment_cache.len >= 4096 {
			t.segment_cache.clear()
		}
		t.segment_cache[text] = ids
	}
	return ids
}

fn (t &BpeTokenizer) encode_word_readonly(w string) []u32 {
	if w.len > 0 && w.len <= short_pretoken_max_bytes {
		if cached := t.short_cache.get_str(w) {
			return cached
		}
	}
	if cached := t.word_cache[w] {
		return cached
	}
	return t.encode_word_uncached(w)
}

fn (t &BpeTokenizer) encode_plain_readonly(text string) []u32 {
	if text.len == 0 {
		return []u32{}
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

fn (t &BpeTokenizer) next_added_candidate(text string, start int) int {
	m_start, _, _ := t.added_ac.find_next_leftmost_longest(text, start)
	if m_start >= 0 {
		return m_start
	}
	return text.len
}

pub fn (mut t BpeTokenizer) encode(text string) []u32 {
	if text.len == 0 {
		return []u32{}
	}
	if t.added_specs.len > 0 {
		mut ids := []u32{}
		for seg in split_with_added_tokens(text, t.added_specs) {
			if seg.is_added {
				ids << seg.token_id
			} else if seg.text.len > 0 {
				ids << t.encode_plain(seg.text)
			}
		}
		return ids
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
		if m_start > pos {
			ids << t.encode_plain(text[pos..m_start])
		}
		ids << m_id
		pos = m_end
	}
	return ids
}

pub fn (t &BpeTokenizer) encode_readonly(text string) []u32 {
	if text.len == 0 {
		return []u32{}
	}
	if t.added_specs.len > 0 {
		mut ids := []u32{}
		for seg in split_with_added_tokens(text, t.added_specs) {
			if seg.is_added {
				ids << seg.token_id
			} else if seg.text.len > 0 {
				ids << t.encode_plain_readonly(seg.text)
			}
		}
		return ids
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
		if m_start > pos {
			ids << t.encode_plain_readonly(text[pos..m_start])
		}
		ids << m_id
		pos = m_end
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
	return ids
}

pub fn (t &BpeTokenizer) decode(ids []u32) string {
	mut raw := []u8{cap: ids.len * 4}
	for id in ids {
		tok := t.id_to_token[id] or { continue }
		if tok in t.added_tokens {
			raw << tok.bytes()
			continue
		}
		for r in tok.runes() {
			if b := t.rune_to_byte[r] {
				raw << b
			} else {
				raw << r.str().bytes()
			}
		}
	}
	return raw.bytestr()
}

pub fn format_tools_declaration(tools []ChatTool) string {
	if tools.len == 0 {
		return ''
	}
	mut sb := strings.new_builder(1024)
	sb.write_string('# Tools\n\nYou have access to the following functions:\n\n<tools>\n')
	for tool in tools {
		params := if tool.function.parameters.len > 0 { tool.function.parameters } else { '{}' }
		desc_esc := json2.encode(tool.function.description)
		name_esc := json2.encode(tool.function.name)
		ttype_esc := json2.encode(if tool.tool_type.len > 0 { tool.tool_type } else { 'function' })
		sb.write_string('{"type": ${ttype_esc}, "function": {"name": ${name_esc}, "description": ${desc_esc}, "parameters": ${params}}}\n')
	}
	sb.write_string('</tools>\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n<tool_call>\n<function=example_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n- Required parameters MUST be specified\n- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n</IMPORTANT>')
	return sb.str()
}

fn format_tool_call_xml(tc ChatToolCall) string {
	mut sb := strings.new_builder(256)
	sb.write_string('<tool_call>\n<function=')
	sb.write_string(tc.name)
	sb.write_string('>\n')
	trimmed_args := tc.arguments.trim_space()
	if trimmed_args.len > 0 {
		if parsed := json2.decode[json2.Any](trimmed_args) {
			if parsed is map[string]json2.Any {
				arg_map := parsed as map[string]json2.Any
				if arg_map.len > 0 {
					mut keys := arg_map.keys()
					keys.sort()
					for k in keys {
						v := arg_map[k] or { json2.Any('') }
						val_str := match v {
							string { v }
							else { v.json_str() }
						}
						sb.write_string('<parameter=')
						sb.write_string(k)
						sb.write_string('>\n')
						sb.write_string(val_str)
						sb.write_string('\n</parameter>\n')
					}
				}
			} else {
				sb.write_string('<parameter=raw>\n')
				sb.write_string(tc.arguments)
				sb.write_string('\n</parameter>\n')
			}
		} else {
			sb.write_string('<parameter=raw>\n')
			sb.write_string(tc.arguments)
			sb.write_string('\n</parameter>\n')
		}
	}
	sb.write_string('</function>\n</tool_call>')
	return sb.str()
}

fn strip_think_block(s string) string {
	if start_idx := s.index('<think>') {
		if end_idx := s.index_after('</think>', start_idx + 7) {
			prefix := s[..start_idx]
			suffix := s[end_idx + 8..].trim_left(' \n\r\t')
			if prefix.len == 0 {
				return suffix
			}
			if suffix.len == 0 {
				return prefix.trim_right(' \n\r\t')
			}
			return prefix.trim_right(' \n\r\t') + '\n' + suffix
		}
	}
	return s
}

fn render_custom_template_single_pass(tpl string, sys_txt string, tools_block string, user_txt string, conv_txt string, enable_thinking bool) string {
	mut sb := strings.new_builder(tpl.len + conv_txt.len + 64)
	mut i := 0
	for i < tpl.len {
		if tpl[i] == `{` && i + 1 < tpl.len && tpl[i + 1] == `{` {
			if close := tpl.index_after('}}', i + 2) {
				tag := tpl[i + 2..close].trim_space()
				match tag {
					'system' {
						sb.write_string(sys_txt)
						i = close + 2
						continue
					}
					'tools' {
						sb.write_string(tools_block)
						i = close + 2
						continue
					}
					'user' {
						sb.write_string(user_txt)
						i = close + 2
						continue
					}
					'messages' {
						sb.write_string(conv_txt)
						i = close + 2
						continue
					}
					'enable_thinking' {
						sb.write_string(if enable_thinking { 'true' } else { 'false' })
						i = close + 2
						continue
					}
					else {}
				}
			}
		}
		sb.write_u8(tpl[i])
		i++
	}
	return sb.str()
}

fn escape_chat_control_tags(s string) string {
	if !s.contains('<|im_start|>') && !s.contains('<|im_end|>') {
		return s
	}
	return s.replace('<|im_start|>', '<\\|im_start\\|>').replace('<|im_end|>', '<\\|im_end\\|>')
}

fn push_segment(mut segs []EncodeSegment, text string, allow_special bool) {
	if text.len == 0 {
		return
	}
	if segs.len > 0 && segs[segs.len - 1].allow_special == allow_special {
		prev := segs[segs.len - 1].text
		segs[segs.len - 1] = EncodeSegment{
			text:          prev + text
			allow_special: allow_special
		}
		return
	}
	segs << EncodeSegment{
		text:          text
		allow_special: allow_special
	}
}

// Structured chat renderer returning EncodeSegment slices so untrusted user/tool/assistant
// text is encoded with `allow_special: false` and can NEVER inject `<|im_end|>`,
// `<|im_start|>`, `<tool_call>`, or `<|image_pad|>`.
pub fn render_chat_segments(msgs []ChatMessage, tools []ChatTool, enable_thinking bool, preserve_thinking bool, custom_template string) []EncodeSegment {
	mut segs := []EncodeSegment{}
	tools_block := format_tools_declaration(tools)
	if custom_template.len > 0 && !custom_template.contains('{%') {
		mut sys_txt := ''
		mut user_txt := ''
		for m in msgs {
			if (m.role == 'system' || m.role == 'developer') && sys_txt.len == 0 {
				sys_txt = m.content
			}
			if m.role == 'user' {
				user_txt = m.content
			}
		}
		mut i := 0
		mut lit_start := 0
		for i < custom_template.len {
			if custom_template[i] == `{` && i + 1 < custom_template.len && custom_template[i + 1] == `{` {
				if close := custom_template.index_after('}}', i + 2) {
					tag := custom_template[i + 2..close].trim_space()
					if tag in ['system', 'tools', 'user', 'messages', 'enable_thinking'] {
						if i > lit_start {
							push_segment(mut segs, custom_template[lit_start..i], true)
						}
						match tag {
							'system' {
								push_segment(mut segs, sys_txt, false)
							}
							'tools' {
								push_segment(mut segs, tools_block, true)
							}
							'user' {
								push_segment(mut segs, user_txt, false)
							}
							'messages' {
								for m in msgs {
									push_segment(mut segs, '<|im_start|>${m.role}\n', true)
									push_segment(mut segs, m.content, false)
									push_segment(mut segs, '<|im_end|>\n', true)
								}
							}
							'enable_thinking' {
								push_segment(mut segs, if enable_thinking { 'true' } else { 'false' }, true)
							}
							else {}
						}
						i = close + 2
						lit_start = i
						continue
					}
				}
			}
			i++
		}
		if lit_start < custom_template.len {
			push_segment(mut segs, custom_template[lit_start..], true)
		}
		return segs
	}

	mut last_query_idx := -1
	for i := msgs.len - 1; i >= 0; i-- {
		if msgs[i].role == 'user' {
			last_query_idx = i
			break
		}
	}

	mut start_idx := 0
	if msgs.len > 0 && (msgs[0].role == 'system' || msgs[0].role == 'developer') {
		push_segment(mut segs, '<|im_start|>system\n', true)
		push_segment(mut segs, msgs[0].content, false)
		if tools_block.len > 0 {
			if msgs[0].content.len > 0 {
				push_segment(mut segs, '\n\n', true)
			}
			push_segment(mut segs, tools_block, true)
		}
		push_segment(mut segs, '<|im_end|>\n', true)
		start_idx = 1
	} else if tools_block.len > 0 {
		push_segment(mut segs, '<|im_start|>system\n', true)
		push_segment(mut segs, tools_block, true)
		push_segment(mut segs, '<|im_end|>\n', true)
	}

	mut i := start_idx
	for i < msgs.len {
		m := msgs[i]
		if m.role == 'tool' {
			push_segment(mut segs, '<|im_start|>user', true)
			for i < msgs.len && msgs[i].role == 'tool' {
				push_segment(mut segs, '\n<tool_response>\n', true)
				push_segment(mut segs, msgs[i].content, false)
				push_segment(mut segs, '\n</tool_response>', true)
				i++
			}
			push_segment(mut segs, '<|im_end|>\n', true)
			continue
		}
		if m.role == 'assistant' {
			push_segment(mut segs, '<|im_start|>assistant\n', true)
			keep_think := preserve_thinking || i > last_query_idx
			mut content := m.content
			mut reasoning := m.reasoning_content
			if !keep_think {
				content = strip_think_block(content)
				reasoning = ''
			} else if reasoning.len == 0 {
				if start_t := content.index('<think>') {
					if end_t := content.index_after('</think>', start_t + 7) {
						reasoning = content[start_t + 7..end_t].trim('\n')
						prefix := content[..start_t]
						suffix := content[end_t + 8..].trim_left('\n')
						if prefix.len == 0 {
							content = suffix
						} else if suffix.len == 0 {
							content = prefix.trim_right('\n')
						} else {
							content = prefix.trim_right('\n') + '\n' + suffix
						}
					}
				}
			}
			if reasoning.len > 0 {
				push_segment(mut segs, '<think>\n', true)
				push_segment(mut segs, reasoning, false)
				push_segment(mut segs, '\n</think>\n\n', true)
			}
			push_segment(mut segs, content, false)
			if m.tool_calls.len > 0 {
				for idx, tc in m.tool_calls {
					if content.len > 0 || idx > 0 {
						push_segment(mut segs, '\n', true)
					}
					push_segment(mut segs, format_tool_call_xml(tc), true)
				}
			}
			push_segment(mut segs, '<|im_end|>\n', true)
			i++
			continue
		}
		eff_role := if m.role == 'developer' { 'system' } else { m.role }
		push_segment(mut segs, '<|im_start|>${eff_role}\n', true)
		push_segment(mut segs, m.content, false)
		push_segment(mut segs, '<|im_end|>\n', true)
		i++
	}

	push_segment(mut segs, '<|im_start|>assistant\n', true)
	push_segment(mut segs, if enable_thinking { '<think>\n' } else { '<think>\n\n</think>\n\n' }, true)
	return segs
}

// Qwen4 Jinja-equivalent chat prompt renderer supporting tools, thinking controls,
// historical thinking stripping (`preserve_thinking`), tool_calls, and tool responses.
// Escapes literal `<|im_start|>`/`<|im_end|>` in untrusted user/tool content.
pub fn render_chat_prompt(messages []ChatMessage, tools []ChatTool, enable_thinking bool, preserve_thinking bool, custom_template string) string {
	tools_block := format_tools_declaration(tools)
	// Custom placeholder template: single-pass substitution; Jinja control tags (`{%`)
	// fall through cleanly to the built-in Qwen4 template renderer.
	if custom_template.len > 0 && !custom_template.contains('{%') {
		mut sys_txt := ''
		mut user_txt := ''
		mut conv_sb := strings.new_builder(512)
		for m in messages {
			safe_content := if m.role == 'user' || m.role == 'tool' {
				escape_chat_control_tags(m.content)
			} else {
				m.content
			}
			if (m.role == 'system' || m.role == 'developer') && sys_txt.len == 0 {
				sys_txt = safe_content
			}
			if m.role == 'user' {
				user_txt = safe_content
			}
			conv_sb.write_string('<|im_start|>')
			conv_sb.write_string(m.role)
			conv_sb.write_string('\n')
			conv_sb.write_string(safe_content)
			conv_sb.write_string('<|im_end|>\n')
		}
		return render_custom_template_single_pass(custom_template, sys_txt, tools_block, user_txt, conv_sb.str(), enable_thinking)
	}

	segs := render_chat_segments(messages, tools, enable_thinking, preserve_thinking, custom_template)
	has_sys := messages.len > 0 && (messages[0].role == 'system' || messages[0].role == 'developer')
	mut sb := strings.new_builder(1024)
	for seg_idx, seg in segs {
		if seg.allow_special || (has_sys && seg_idx == 1 && seg.text == messages[0].content) {
			sb.write_string(seg.text)
		} else {
			sb.write_string(escape_chat_control_tags(seg.text))
		}
	}
	return sb.str()
}

pub struct GenerationDefaults {
pub:
	temperature        f32 = -1.0
	top_p              f32 = -1.0
	top_k              int = -1
	repetition_penalty f32 = -1.0
	eos_token_ids      []u32
}

// load_generation_config reads HuggingFace generation_config.json from model_dir
// when present, returning sentinel defaults (-1 / empty) for any absent fields.
pub fn load_generation_config(model_dir string) GenerationDefaults {
	if model_dir.len == 0 {
		return GenerationDefaults{}
	}
	cfg_path := os.join_path(model_dir, 'generation_config.json')
	txt := os.read_file(cfg_path) or { return GenerationDefaults{} }
	raw := json2.decode[json2.Any](txt) or { return GenerationDefaults{} }
	if raw !is map[string]json2.Any {
		return GenerationDefaults{}
	}
	m := raw.as_map()
	mut temp := f32(-1.0)
	if v := m['temperature'] {
		temp = f32(v.f64())
	}
	mut top_p := f32(-1.0)
	if v := m['top_p'] {
		top_p = f32(v.f64())
	}
	mut top_k := -1
	if v := m['top_k'] {
		top_k = v.int()
	}
	mut rep_pen := f32(-1.0)
	if v := m['repetition_penalty'] {
		rep_pen = f32(v.f64())
	}
	mut eos_ids := []u32{}
	if v := m['eos_token_id'] {
		if v is []json2.Any {
			for item in v.as_array() {
				iv := item.int()
				if iv >= 0 {
					eos_ids << u32(iv)
				}
			}
		} else {
			iv := v.int()
			if iv >= 0 {
				eos_ids << u32(iv)
			}
		}
	}
	return GenerationDefaults{
		temperature:        temp
		top_p:              top_p
		top_k:              top_k
		repetition_penalty: rep_pen
		eos_token_ids:      eos_ids
	}
}
