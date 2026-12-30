module tokenizer

import encoding.base64
import json2
import os
import strings

pub const tekken_default_num_special_tokens = 1000

pub struct TekkenConfig {
pub:
	pattern                    string
	num_vocab_tokens           int
	default_vocab_size         int
	default_num_special_tokens int    = tekken_default_num_special_tokens
	version                    string = 'v15'
}

pub struct TekkenTokenizer {
pub mut:
	config             TekkenConfig
	num_special_tokens int = tekken_default_num_special_tokens
	special_to_id      map[string]u32
	id_to_special      map[u32]string
	special_by_first   map[u8][]string
	bytes_to_rank      map[string]int
	rank_to_bytes      map[int][]u8
	// Flat O(1) decode lookup arena indexed directly by token id.
	decode_arena []u8
	decode_off   []u32
	decode_len   []u16
}

fn (mut t TekkenTokenizer) build_decode_arena() {
	mut max_id := t.num_special_tokens
	for id, _ in t.id_to_special {
		if int(id) + 1 > max_id {
			max_id = int(id) + 1
		}
	}
	for rank, _ in t.rank_to_bytes {
		if rank >= 0 {
			tid := t.num_special_tokens + rank + 1
			if tid > max_id {
				max_id = tid
			}
		}
	}
	if max_id <= 0 || max_id > 1048576 {
		return
	}
	mut total_bytes := 0
	for _, s in t.id_to_special {
		if s.len < 65535 {
			total_bytes += s.len
		}
	}
	for _, raw in t.rank_to_bytes {
		if raw.len < 65535 {
			total_bytes += raw.len
		}
	}
	mut arena := []u8{cap: total_bytes}
	mut offs := []u32{len: max_id}
	mut lens := []u16{len: max_id}
	for id, s in t.id_to_special {
		idx := int(id)
		if idx >= 0 && idx < max_id {
			if s.len < 65535 {
				offs[idx] = u32(arena.len)
				lens[idx] = u16(s.len)
				for i := 0; i < s.len; i++ {
					arena << s[i]
				}
			} else {
				lens[idx] = u16(0xffff)
			}
		}
	}
	for rank, raw in t.rank_to_bytes {
		idx := t.num_special_tokens + rank
		if rank >= 0 && idx >= 0 && idx < max_id {
			if raw.len < 65535 {
				offs[idx] = u32(arena.len)
				lens[idx] = u16(raw.len)
				arena << raw
			} else {
				lens[idx] = u16(0xffff)
			}
		}
	}
	t.decode_arena = arena
	t.decode_off = offs
	t.decode_len = lens
}

fn tekken_v15_default_specials() map[u32]string {
	return {
		u32(0):  '<unk>'
		u32(1):  '<s>'
		u32(2):  '</s>'
		u32(3):  '[INST]'
		u32(4):  '[/INST]'
		u32(5):  '[AVAILABLE_TOOLS]'
		u32(6):  '[/AVAILABLE_TOOLS]'
		u32(7):  '[TOOL_RESULTS]'
		u32(8):  '[/TOOL_RESULTS]'
		u32(9):  '[TOOL_CALLS]'
		u32(10): '[IMG]'
		u32(11): '<pad>'
		u32(12): '[IMG_BREAK]'
		u32(13): '[IMG_END]'
		u32(17): '[SYSTEM_PROMPT]'
		u32(18): '[/SYSTEM_PROMPT]'
		u32(19): '[TOOL_CONTENT]'
		u32(32): '[ARGS]'
		u32(33): '[CALL_ID]'
		u32(34): '[THINK]'
		u32(35): '[/THINK]'
		u32(36): '[MODEL_SETTINGS]'
		u32(37): '[/MODEL_SETTINGS]'
	}
}

pub fn load_tekken_tokenizer(path string) !TekkenTokenizer {
	check_tokenizer_file_size(path)!
	txt := os.read_file(path)!
	return parse_tekken_json(txt)
}

fn tekken_err_sp_rank_oob(rank int, num_special int) IError {
	return error('tekken.json special_token rank ${rank} out of bounds [0, ${num_special})')
}

fn tekken_err_dup_sp_rank(rank int, tstr string, prev string) IError {
	return error('tekken.json duplicate special_token rank ${rank} for "${tstr}" (already used by "${prev}")')
}

fn tekken_err_vocab_rank_oob(rank int, idx int) IError {
	return error('tekken.json invalid vocab rank ${rank} at index ${idx}')
}

fn tekken_err_vocab_id_oob(tok_id i64) IError {
	return error('tekken.json vocab token id ${tok_id} exceeds max_tokenizer_id ${max_tokenizer_id}')
}

fn tekken_err_dup_vocab_rank(rank int, idx int) IError {
	return error('tekken.json duplicate vocab rank ${rank} at index ${idx}')
}

fn tekken_err_b64_len(idx int) IError {
	return error('tekken.json invalid token_bytes base64 length at index ${idx}')
}

fn tekken_err_b64_char(idx int) IError {
	return error('tekken.json invalid token_bytes base64 char at index ${idx}')
}

fn tekken_warn_missing_byte(b u8) {
	eprintln('[tekken] WARNING: byte 0x${b:02x} missing from vocab, emitting <unk> (0)')
}

struct TekkenChunkSpan {
	start int
	len   int
}

const mistral_control_tag_escapes = [
	ControlTagEscapePair{'[INST]', '[\\INST]'},
	ControlTagEscapePair{'[/INST]', '[\\/INST]'},
	ControlTagEscapePair{'[THINK]', '[\\THINK]'},
	ControlTagEscapePair{'[/THINK]', '[\\/THINK]'},
	ControlTagEscapePair{'[SYSTEM_PROMPT]', '[\\SYSTEM_PROMPT]'},
	ControlTagEscapePair{'[/SYSTEM_PROMPT]', '[\\/SYSTEM_PROMPT]'},
	ControlTagEscapePair{'[AVAILABLE_TOOLS]', '[\\AVAILABLE_TOOLS]'},
	ControlTagEscapePair{'[/AVAILABLE_TOOLS]', '[\\/AVAILABLE_TOOLS]'},
	ControlTagEscapePair{'[TOOL_CALLS]', '[\\TOOL_CALLS]'},
	ControlTagEscapePair{'[TOOL_RESULTS]', '[\\TOOL_RESULTS]'},
	ControlTagEscapePair{'[/TOOL_RESULTS]', '[\\/TOOL_RESULTS]'},
	ControlTagEscapePair{'[CALL_ID]', '[\\CALL_ID]'},
	ControlTagEscapePair{'[ARGS]', '[\\ARGS]'},
	ControlTagEscapePair{'[TOOL_CONTENT]', '[\\TOOL_CONTENT]'},
	ControlTagEscapePair{'<s>', '<\\s>'},
	ControlTagEscapePair{'</s>', '<\\/s>'},
]

fn parse_tekken_json(txt string) !TekkenTokenizer {
	root := json2.decode[json2.Any](txt)!.as_map()
	cfg_map := if 'config' in root {
		root['config'] or { json2.Any(map[string]json2.Any{}) }.as_map()
	} else {
		map[string]json2.Any{}
	}
	num_special := if 'default_num_special_tokens' in cfg_map {
		v := (cfg_map['default_num_special_tokens'] or { json2.Any(tekken_default_num_special_tokens) }).int()
		if v <= 0 || v > max_tokenizer_id {
			return error('tekken.json invalid default_num_special_tokens ${v} (must be in [1, ${max_tokenizer_id}])')
		}
		v
	} else {
		tekken_default_num_special_tokens
	}
	cfg := TekkenConfig{
		pattern:                    (cfg_map['pattern'] or { json2.Any('') }).str()
		num_vocab_tokens:           (cfg_map['num_vocab_tokens'] or { json2.Any(0) }).int()
		default_vocab_size:         (cfg_map['default_vocab_size'] or { json2.Any(0) }).int()
		default_num_special_tokens: num_special
		version:                    if 'version' in cfg_map {
			(cfg_map['version'] or { json2.Any('v15') }).str()
		} else {
			'v15'
		}
	}

	if !is_supported_tekken_pattern(cfg.pattern) {
		return error('tekken.json unsupported pretokenize pattern: ${cfg.pattern}')
	}

	mut special_to_id := map[string]u32{}
	mut id_to_special := tekken_v15_default_specials()
	if 'special_tokens' in root {
		sp_arr := root['special_tokens'] or { json2.Any([]json2.Any{}) }.as_array()
		mut seen_sp_ranks := map[int]string{}
		for item in sp_arr {
			sm := item.as_map()
			rank := (sm['rank'] or { json2.Any(-1) }).int()
			tstr := (sm['token_str'] or { json2.Any('') }).str()
			if rank < 0 || rank >= num_special {
				return tekken_err_sp_rank_oob(rank, num_special)
			}
			if tstr.len == 0 {
				continue
			}
			if prev := seen_sp_ranks[rank] {
				if prev != tstr {
					return tekken_err_dup_sp_rank(rank, tstr, prev)
				}
			}
			seen_sp_ranks[rank] = tstr
			id_to_special[u32(rank)] = tstr
		}
	}
	for id, tstr in id_to_special {
		if tstr.len > 0 {
			special_to_id[tstr] = id
		}
	}

	mut bytes_to_rank := map[string]int{}
	mut rank_to_bytes := map[int][]u8{}
	if 'vocab' !in root {
		return error('tekken.json missing vocab array')
	}
	vocab_arr := root['vocab'] or { json2.Any([]json2.Any{}) }.as_array()
	if vocab_arr.len > max_tokenizer_vocab_entries {
		return error('tekken.json vocab entry count ${vocab_arr.len} exceeds cap (${max_tokenizer_vocab_entries})')
	}
	for idx, item in vocab_arr {
		vm := item.as_map()
		rank := if 'rank' in vm {
			(vm['rank'] or { json2.Any(idx) }).int()
		} else {
			idx
		}
		if rank < 0 || rank > max_tokenizer_id {
			return tekken_err_vocab_rank_oob(rank, idx)
		}
		if i64(num_special) + i64(rank) > i64(max_tokenizer_id) {
			return tekken_err_vocab_id_oob(i64(num_special) + i64(rank))
		}
		if rank in rank_to_bytes {
			return tekken_err_dup_vocab_rank(rank, idx)
		}
		b64 := (vm['token_bytes'] or { json2.Any('') }).str()
		if b64.len == 0 || b64.len > 8192 || b64.len % 4 != 0 {
			if b64.len == 0 {
				continue
			}
			return tekken_err_b64_len(idx)
		}
		for bi, ch in b64.bytes() {
			ok := (ch >= `A` && ch <= `Z`) || (ch >= `a` && ch <= `z`) || (ch >= `0` && ch <= `9`)
				|| ch == `+` || ch == `/` || (ch == `=` && bi >= b64.len - 2)
			if !ok {
				return tekken_err_b64_char(idx)
			}
		}
		raw := base64.decode(b64)
		if raw.len == 0 {
			continue
		}
		key := raw.bytestr()
		bytes_to_rank[key] = rank
		rank_to_bytes[rank] = raw
	}

	mut tk := TekkenTokenizer{
		config:             cfg
		num_special_tokens: num_special
		special_to_id:      special_to_id
		id_to_special:      id_to_special
		special_by_first:   index_added_tokens(special_to_id)
		bytes_to_rank:      bytes_to_rank
		rank_to_bytes:      rank_to_bytes
	}
	tk.build_decode_arena()
	return tk
}

struct TkMergeCand {
	rank      int
	left_idx  int
	left_ver  u32
	right_ver u32
}

@[inline]
fn tk_cand_less(a TkMergeCand, b TkMergeCand) bool {
	if a.rank != b.rank {
		return a.rank < b.rank
	}
	return a.left_idx < b.left_idx
}

fn tk_heap_push(mut h []TkMergeCand, item TkMergeCand) {
	h << item
	mut i := h.len - 1
	for i > 0 {
		parent := (i - 1) >> 1
		if tk_cand_less(h[i], h[parent]) {
			h[i], h[parent] = h[parent], h[i]
			i = parent
		} else {
			break
		}
	}
}

fn tk_heap_pop(mut h []TkMergeCand) TkMergeCand {
	top := h[0]
	last := h.pop()
	if h.len > 0 {
		h[0] = last
		mut i := 0
		for {
			l := i * 2 + 1
			r := l + 1
			mut smallest := i
			if l < h.len && tk_cand_less(h[l], h[smallest]) {
				smallest = l
			}
			if r < h.len && tk_cand_less(h[r], h[smallest]) {
				smallest = r
			}
			if smallest == i {
				break
			}
			h[i], h[smallest] = h[smallest], h[i]
			i = smallest
		}
	}
	return top
}

const tk_rank_none = 2147483647
const tk_short_bpe_max = 32

fn (t &TekkenTokenizer) emit_piece_ids(s string, mut out []u32) {
	if rank := t.bytes_to_rank[s] {
		out << u32(t.num_special_tokens + rank)
		return
	}
	for i := 0; i < s.len; i++ {
		if rank := t.bytes_to_rank[s[i..i + 1]] {
			out << u32(t.num_special_tokens + rank)
		} else {
			tekken_warn_missing_byte(s[i])
			out << u32(0) // <unk>
		}
	}
}

// encode_slice_bpe performs exact tiktoken/Tekken direct byte-rank BPE on a single
// pretokenized chunk, using a stack-allocated loop for <= 32 bytes and an O(n log n)
// doubly-linked min-heap for longer chunks.
fn (t &TekkenTokenizer) encode_slice_bpe(s string, mut out []u32) {
	if s.len == 0 {
		return
	}
	if rank := t.bytes_to_rank[s] {
		out << u32(t.num_special_tokens + rank)
		return
	}
	if s.len == 1 {
		eprintln('[tekken] WARNING: byte 0x${s[0]:02x} missing from vocab, emitting <unk> (0)')
		out << u32(0) // <unk>
		return
	}
	if s.len <= tk_short_bpe_max {
		mut starts := [33]int{}
		mut n_parts := s.len
		for i := 0; i <= n_parts; i++ {
			starts[i] = i
		}
		mut adj := [32]int{}
		for i := 0; i < n_parts - 1; i++ {
			adj[i] = t.bytes_to_rank[s[starts[i]..starts[i + 2]]] or { tk_rank_none }
		}
		for n_parts > 1 {
			mut best_idx := -1
			mut best_rank := tk_rank_none
			for i := 0; i < n_parts - 1; i++ {
				if adj[i] < best_rank {
					best_rank = adj[i]
					best_idx = i
				}
			}
			if best_idx < 0 {
				break
			}
			// Collapse part best_idx and best_idx + 1 by deleting starts[best_idx + 1].
			for i := best_idx + 1; i < n_parts; i++ {
				starts[i] = starts[i + 1]
			}
			for i := best_idx; i < n_parts - 2; i++ {
				adj[i] = adj[i + 1]
			}
			n_parts--
			if best_idx > 0 {
				adj[best_idx - 1] = t.bytes_to_rank[s[starts[best_idx - 1]..starts[best_idx + 1]]] or {
					tk_rank_none
				}
			}
			if best_idx < n_parts - 1 {
				adj[best_idx] = t.bytes_to_rank[s[starts[best_idx]..starts[best_idx + 2]]] or {
					tk_rank_none
				}
			}
		}
		for i := 0; i < n_parts; i++ {
			t.emit_piece_ids(s[starts[i]..starts[i + 1]], mut out)
		}
		return
	}

	// O(n log n) doubly-linked min-heap for chunks > 32 bytes.
	n := s.len
	mut part_start := []int{len: n}
	mut part_end := []int{len: n}
	mut prev := []int{len: n}
	mut next := []int{len: n}
	mut ver := []u32{len: n}
	mut alive := []bool{len: n, init: true}
	for i := 0; i < n; i++ {
		part_start[i] = i
		part_end[i] = i + 1
		prev[i] = i - 1
		next[i] = if i + 1 < n { i + 1 } else { -1 }
	}
	mut heap := []TkMergeCand{cap: n}
	for i := 0; i < n - 1; i++ {
		if rank := t.bytes_to_rank[s[i..i + 2]] {
			tk_heap_push(mut heap, TkMergeCand{
				rank:      rank
				left_idx:  i
				left_ver:  0
				right_ver: 0
			})
		}
	}
	for heap.len > 0 {
		c := tk_heap_pop(mut heap)
		l := c.left_idx
		if !alive[l] || ver[l] != c.left_ver {
			continue
		}
		r := next[l]
		if r < 0 || !alive[r] || ver[r] != c.right_ver {
			continue
		}
		nr := next[r]
		part_end[l] = part_end[r]
		alive[r] = false
		ver[l]++
		next[l] = nr
		if nr >= 0 {
			prev[nr] = l
		}
		pl := prev[l]
		if pl >= 0 && alive[pl] {
			if rank := t.bytes_to_rank[s[part_start[pl]..part_end[l]]] {
				tk_heap_push(mut heap, TkMergeCand{
					rank:      rank
					left_idx:  pl
					left_ver:  ver[pl]
					right_ver: ver[l]
				})
			}
		}
		if nr >= 0 && alive[nr] {
			if rank := t.bytes_to_rank[s[part_start[l]..part_end[nr]]] {
				tk_heap_push(mut heap, TkMergeCand{
					rank:      rank
					left_idx:  l
					left_ver:  ver[l]
					right_ver: ver[nr]
				})
			}
		}
	}
	mut idx := 0
	for idx >= 0 {
		t.emit_piece_ids(s[part_start[idx]..part_end[idx]], mut out)
		idx = next[idx]
	}
}

// encode_plain_checked pretokenizes text with config.pattern and returns an error on unsupported patterns.
pub fn (t &TekkenTokenizer) encode_plain_checked(text string) ![]u32 {
	if text.len == 0 {
		return []u32{}
	}
	spans := pretokenize_tekken_spans(text, t.config.pattern)!
	mut out := []u32{cap: spans.len}
	mut chunk_cache := map[string]TekkenChunkSpan{}
	for sp in spans {
		chunk := text[sp.start..sp.end]
		if rank := t.bytes_to_rank[chunk] {
			out << u32(t.num_special_tokens + rank)
			continue
		}
		if cached := chunk_cache[chunk] {
			for ci := 0; ci < cached.len; ci++ {
				out << out[cached.start + ci]
			}
			continue
		}
		before := out.len
		t.encode_slice_bpe(chunk, mut out)
		if chunk.len <= 64 && chunk_cache.len < 4096 {
			chunk_cache[chunk] = TekkenChunkSpan{
				start: before
				len:   out.len - before
			}
		}
	}
	return out
}

// encode_plain pretokenizes text with config.pattern and encodes each chunk via direct byte-rank BPE
// without special-token matching or NFC normalization.
pub fn (t &TekkenTokenizer) encode_plain(text string) []u32 {
	return t.encode_plain_checked(text) or { panic('tekken encode_plain: ${err}') }
}

pub fn (t &TekkenTokenizer) encode(text string) []u32 {
	if text.len == 0 {
		return []u32{}
	}
	mut out := []u32{}
	mut pos := 0
	mut seg_start := 0
	for pos < text.len {
		ch := text[pos]
		mut matched_tok := ''
		if cands := t.special_by_first[ch] {
			for sp in cands {
				if pos + sp.len <= text.len && text[pos..pos + sp.len] == sp {
					matched_tok = sp
					break
				}
			}
		}
		if matched_tok.len > 0 {
			if pos > seg_start {
				out << t.encode_plain(text[seg_start..pos])
			}
			out << t.special_to_id[matched_tok]
			pos += matched_tok.len
			seg_start = pos
		} else {
			pos++
		}
	}
	if seg_start < text.len {
		out << t.encode_plain(text[seg_start..])
	}
	return out
}

// Encode structured chat segments: `allow_special: true` matches Tekken special tokens,
// while `allow_special: false` encodes strictly as raw BPE bytes so untrusted fields
// can never inject `[INST]`, `[/INST]`, `[TOOL_CALLS]`, `[SYSTEM_PROMPT]`, `</s>`, etc.
pub fn (t &TekkenTokenizer) encode_segments(segs []EncodeSegment) []u32 {
	mut ids := []u32{}
	for seg in segs {
		if seg.text.len == 0 {
			continue
		}
		if seg.allow_special {
			ids << t.encode(seg.text)
		} else {
			ids << t.encode_plain(seg.text)
		}
	}
	return ids
}

pub fn (t &TekkenTokenizer) decode(ids []u32, skip_special bool) string {
	mut sb := strings.new_builder(ids.len * 4)
	use_arena := t.decode_off.len > 0 && t.decode_len.len == t.decode_off.len
	for id in ids {
		idx := int(id)
		if idx < 0 {
			continue
		}
		if idx < t.num_special_tokens {
			if !skip_special {
				if use_arena && idx < t.decode_off.len {
					ln := int(t.decode_len[idx])
					if ln != 0xffff {
						if ln > 0 {
							off := int(t.decode_off[idx])
							unsafe { sb.write_ptr(&t.decode_arena[off], ln) }
						}
						continue
					}
				}
				if sp := t.id_to_special[id] {
					sb.write_string(sp)
				}
			}
			continue
		}
		if use_arena && idx < t.decode_off.len {
			ln := int(t.decode_len[idx])
			if ln != 0xffff {
				if ln > 0 {
					off := int(t.decode_off[idx])
					unsafe { sb.write_ptr(&t.decode_arena[off], ln) }
				}
				continue
			}
		}
		rank := idx - t.num_special_tokens
		if raw := t.rank_to_bytes[rank] {
			if raw.len > 0 {
				unsafe { sb.write_ptr(raw.data, raw.len) }
			}
		}
	}
	return sb.str()
}

fn tekken_bytes_to_gpt2_str(raw []u8) string {
	mut sb := strings.new_builder(raw.len * 2)
	for b in raw {
		sb.write_rune(gpt2_byte_to_rune[b])
	}
	return sb.str()
}

pub fn (t &TekkenTokenizer) to_bpe_tokenizer() BpeTokenizer {
	mut vocab := map[string]u32{}
	mut ranks := t.rank_to_bytes.keys()
	ranks.sort()
	for r in ranks {
		raw := t.rank_to_bytes[r]
		vocab[tekken_bytes_to_gpt2_str(raw)] = u32(t.num_special_tokens + r)
	}
	mut merges := []string{}
	for r in ranks {
		raw := t.rank_to_bytes[r]
		if raw.len < 2 {
			continue
		}
		mut best_k := -1
		mut best_max := 2147483647
		mut best_lr := 2147483647
		mut best_rr := 2147483647
		for k := 1; k < raw.len; k++ {
			lr := t.bytes_to_rank[raw[..k].bytestr()] or { continue }
			rr := t.bytes_to_rank[raw[k..].bytestr()] or { continue }
			if lr < r && rr < r {
				mx := if lr > rr { lr } else { rr }
				if mx < best_max
					|| (mx == best_max && (lr < best_lr || (lr == best_lr && rr < best_rr))) {
					best_max = mx
					best_lr = lr
					best_rr = rr
					best_k = k
				}
			}
		}
		if best_k > 0 {
			l_str := tekken_bytes_to_gpt2_str(raw[..best_k])
			r_str := tekken_bytes_to_gpt2_str(raw[best_k..])
			merges << l_str + ' ' + r_str
		}
	}
	mut tok := new_bpe_tokenizer(vocab, merges, t.special_to_id)
	if t.config.pattern.len > 0 {
		tok.pretokenize_pattern = t.config.pattern
	}
	tok.tekken_native = &TekkenTokenizer{
		config:             t.config
		num_special_tokens: t.num_special_tokens
		special_to_id:      t.special_to_id.clone()
		id_to_special:      t.id_to_special.clone()
		special_by_first:   t.special_by_first.clone()
		bytes_to_rank:      t.bytes_to_rank.clone()
		rank_to_bytes:      t.rank_to_bytes.clone()
		decode_arena:       t.decode_arena.clone()
		decode_off:         t.decode_off.clone()
		decode_len:         t.decode_len.clone()
	}
	tok.has_tekken_native = true
	return tok
}

pub fn load_tekken_as_bpe(path string) !BpeTokenizer {
	tk := load_tekken_tokenizer(path)!
	return tk.to_bpe_tokenizer()
}

fn normalize_mistral_reasoning_effort(effort string) string {
	e := effort.to_lower().trim_space()
	return match e {
		'low', 'high', 'max' { e }
		'xhigh' { 'high' }
		else { '' }
	}
}

fn format_mistral_available_tools_json(tools []ChatTool) string {
	if tools.len == 0 {
		return ''
	}
	mut sb := strings.new_builder(tools.len * 192 + 16)
	sb.write_u8(`[`)
	for i, tool in tools {
		if i > 0 {
			sb.write_u8(`,`)
		}
		raw_params := tool.function.parameters.trim_space()
		params := if raw_params.len > 0 {
			if parsed := json2.decode[json2.Any](raw_params) {
				json2.encode(parsed)
			} else {
				'{}'
			}
		} else {
			'{}'
		}
		desc_esc := json2.encode(tool.function.description)
		name_esc := json2.encode(tool.function.name)
		ttype_esc := json2.encode(if tool.tool_type.len > 0 { tool.tool_type } else { 'function' })
		sb.write_string('{"type":')
		sb.write_string(ttype_esc)
		sb.write_string(',"function":{"name":')
		sb.write_string(name_esc)
		sb.write_string(',"description":')
		sb.write_string(desc_esc)
		sb.write_string(',"parameters":')
		sb.write_string(params)
		sb.write_string('}}')
	}
	sb.write_u8(`]`)
	return sb.str()
}

// Structured Mistral v15 chat renderer returning EncodeSegment slices so all untrusted
// message, system/developer, reasoning, tool declaration, and tool call/result fields are
// encoded with `allow_special: false` and can never inject special tokens.
// Merges all `system`/`developer` messages into a single leading `[SYSTEM_PROMPT]...[/SYSTEM_PROMPT]`.
pub fn render_mistral_v15_chat_segments(messages []ChatMessage, tools []ChatTool, enable_thinking bool, preserve_thinking bool, reasoning_effort string, add_generation_prompt bool) []EncodeSegment {
	mut segs := []EncodeSegment{cap: messages.len * 4 + 8}
	push_segment(mut segs, '<s>', true)
	eff := normalize_mistral_reasoning_effort(reasoning_effort)
	if eff.len > 0 {
		push_segment(mut segs, '[MODEL_SETTINGS]{"reasoning_effort":"${eff}"}[/MODEL_SETTINGS]',
			true)
	}
	if tools.len > 0 {
		push_segment(mut segs, '[AVAILABLE_TOOLS]', true)
		push_segment(mut segs, format_mistral_available_tools_json(tools), false)
		push_segment(mut segs, '[/AVAILABLE_TOOLS]', true)
	}
	mut sys_parts := []string{}
	for msg in messages {
		if msg.role == 'system' || msg.role == 'developer' {
			if msg.content.len > 0 {
				sys_parts << msg.content
			}
		}
	}
	if sys_parts.len > 0 {
		push_segment(mut segs, '[SYSTEM_PROMPT]', true)
		for idx, part in sys_parts {
			if idx > 0 {
				push_segment(mut segs, '\n\n', false)
			}
			push_segment(mut segs, part, false)
		}
		push_segment(mut segs, '[/SYSTEM_PROMPT]', true)
	}
	mut last_query_idx := -1
	for i := messages.len - 1; i >= 0; i-- {
		if messages[i].role == 'user' {
			last_query_idx = i
			break
		}
	}
	for i, msg in messages {
		match msg.role {
			'system', 'developer' {
				continue
			}
			'user' {
				push_segment(mut segs, '[INST]', true)
				push_segment(mut segs, msg.content, false)
				push_segment(mut segs, '[/INST]', true)
			}
			'assistant' {
				keep_think := preserve_thinking || i > last_query_idx
				if keep_think && msg.reasoning_content.len > 0 {
					push_segment(mut segs, '[THINK]', true)
					push_segment(mut segs, msg.reasoning_content, false)
					push_segment(mut segs, '[/THINK]', true)
				}
				assistant_content := if keep_think {
					msg.content
				} else {
					strip_mistral_think_blocks(msg.content)
				}
				if assistant_content.len > 0 || keep_think {
					push_segment(mut segs, assistant_content, false)
				}
				for tc in msg.tool_calls {
					args_json := if tc.arguments.trim_space().len > 0 {
						tc.arguments.trim_space()
					} else {
						'{}'
					}
					push_segment(mut segs, '[TOOL_CALLS]', true)
					push_segment(mut segs, tc.name, false)
					if tc.id.len > 0 {
						push_segment(mut segs, '[CALL_ID]', true)
						push_segment(mut segs, tc.id, false)
					}
					push_segment(mut segs, '[ARGS]', true)
					push_segment(mut segs, args_json, false)
				}
				push_segment(mut segs, '</s>', true)
			}
			'tool' {
				push_segment(mut segs, '[TOOL_RESULTS][CALL_ID]', true)
				push_segment(mut segs, msg.tool_call_id, false)
				push_segment(mut segs, '[TOOL_CONTENT]', true)
				push_segment(mut segs, msg.content, false)
				push_segment(mut segs, '[/TOOL_RESULTS]', true)
			}
			else {
				push_segment(mut segs, '[INST]', true)
				push_segment(mut segs, msg.content, false)
				push_segment(mut segs, '[/INST]', true)
			}
		}
	}
	if add_generation_prompt && !enable_thinking {
		push_segment(mut segs, '[THINK][/THINK]', true)
	}
	return segs
}

fn strip_delimited_block(s string, open_tag string, close_tag string) string {
	mut out := s
	for {
		start_idx := out.index(open_tag) or { break }
		end_idx := out.index_after(close_tag, start_idx + open_tag.len) or { break }
		prefix := out[..start_idx]
		suffix := out[end_idx + close_tag.len..].trim_left(' \n\r\t')
		if prefix.len == 0 {
			out = suffix
		} else if suffix.len == 0 {
			out = prefix.trim_right(' \n\r\t')
		} else {
			out = prefix.trim_right(' \n\r\t') + '\n' + suffix
		}
	}
	return out
}

fn strip_mistral_think_blocks(s string) string {
	if s.index_u8(`[`) < 0 && s.index_u8(`<`) < 0 {
		return s
	}
	return strip_delimited_block(strip_delimited_block(s, '[THINK]', '[/THINK]'), '<think>',
		'</think>').trim_space()
}

fn escape_mistral_control_tags(s string) string {
	if s.index_u8(`[`) < 0 && s.index_u8(`<`) < 0 {
		return s
	}
	mut out := s
	for pair in mistral_control_tag_escapes {
		if out.contains(pair.tag) {
			out = out.replace(pair.tag, pair.esc)
		}
	}
	return out
}

fn render_mistral_v15_chat_prompt_full(messages []ChatMessage, tools []ChatTool, enable_thinking bool, preserve_thinking bool, reasoning_effort string, add_generation_prompt bool) string {
	segs := render_mistral_v15_chat_segments(messages, tools, enable_thinking, preserve_thinking,
		reasoning_effort, add_generation_prompt)
	mut total := 0
	for seg in segs {
		total += seg.text.len
	}
	mut sb := strings.new_builder(total)
	for seg in segs {
		if seg.allow_special {
			sb.write_string(seg.text)
		} else {
			sb.write_string(escape_mistral_control_tags(seg.text))
		}
	}
	return sb.str()
}
