module tokenizer

import cognition
import encoding.utf8
import json2
import os
import strings

pub type ParsedToolCall = cognition.ParsedToolCall
pub type StreamDelta = cognition.StreamDelta
pub type StreamParser = cognition.StreamParser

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

pub struct BpeTokenizer {
pub mut:
	vocab          map[string]u32
	id_to_token    map[u32]string
	added_tokens   map[string]u32
	added_by_first map[u8][]string
	merges         map[string]int
	byte_to_rune   map[u8]rune
	rune_to_byte   map[rune]u8
	word_cache     map[string][]u32
	// SentencePiece (EG2) mode. When is_spiece, encode_plain runs Viterbi over
	// the trained unigram trie instead of BPE merges. Trie nodes are parallel
	// vectors: children[node][byte] -> child node, terminal[node] = vocab id
	// (u32 max = not terminal). sp_byte_id maps raw bytes covered only by
	// <0xNN> byte pieces. sp_unk_id is <unk>.
pub mut:
	is_spiece        bool
	sp_children      []map[u8]int
	sp_terminal      []u32
	sp_piece_score   []f64
	sp_byte_id       map[u8]u32
	sp_unk_id        u32
}

pub fn build_byte_unicode() (map[u8]rune, map[rune]u8) {
	mut b2r := map[u8]rune{}
	mut r2b := map[rune]u8{}
	mut bs := []u8{}
	for b in u8(33) .. u8(127) {
		bs << b
	}
	for b in u8(161) .. u8(173) {
		bs << b
	}
	for b in u8(174) .. u8(255) {
		bs << b
	}
	bs << u8(255)
	mut cs := []rune{}
	for b in bs {
		cs << rune(b)
	}
	mut n := 0
	for b_int := 0; b_int < 256; b_int++ {
		b := u8(b_int)
		if b !in bs {
			bs << b
			cs << rune(256 + n)
			n++
		}
	}
	for i, b in bs {
		r := cs[i]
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
	for rank, m in merge_list {
		merges[m] = rank
	}
	return BpeTokenizer{
		vocab:          v
		id_to_token:    id2tok
		added_tokens:   added
		added_by_first: index_added_tokens(added)
		merges:         merges
		byte_to_rune:   b2r
		rune_to_byte:   r2b
		word_cache:     map[string][]u32{}
	}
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
				if cp >= 0xD800 && cp <= 0xDBFF && j.p + 2 <= j.s.len && j.s[j.p] == `\\` && j.s[j.p + 1] == `u` {
					j.p += 2
					low := j.read_hex4()!
					full := 0x10000 + (((cp - 0xD800) << 10) | (low - 0xDC00))
					sb.write_rune(rune(full))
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
			if j.s[j.p] == `[` {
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
							} else {
								j.skip_val()!
							}
						}
						if tok_str.len > 0 && tok_id >= 0 {
							added[tok_str] = u32(tok_id)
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
			if j.s[j.p] != `{` {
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
					if j.s[j.p] != `{` {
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
					if j.s[j.p] == `[` {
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
	return new_bpe_tokenizer(vocab, merge_list, added)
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
fn is_punct_or_sym(r rune) bool {
	return !is_ws(r) && !is_letter(r) && !is_number(r)
}

@[inline]
fn rune_ascii_lower(r rune) rune {
	if r >= `A` && r <= `Z` {
		return r + 32
	}
	return r
}

fn match_contraction(runes []rune, i int) int {
	if runes[i] != `\`` && runes[i] != `'` {
		return 0
	}
	if runes[i] != `'` {
		return 0
	}
	if i + 2 < runes.len {
		c1 := rune_ascii_lower(runes[i + 1])
		c2 := rune_ascii_lower(runes[i + 2])
		if (c1 == `r` && c2 == `e`) || (c1 == `v` && c2 == `e`) || (c1 == `l` && c2 == `l`) {
			return 3
		}
	}
	if i + 1 < runes.len {
		c1 := rune_ascii_lower(runes[i + 1])
		if c1 == `s` || c1 == `t` || c1 == `m` || c1 == `d` {
			return 2
		}
	}
	return 0
}

fn runes_to_str(runes []rune, start int, end int) string {
	mut sb := strings.new_builder((end - start) * 2)
	for idx := start; idx < end; idx++ {
		sb.write_rune(runes[idx])
	}
	return sb.str()
}

// Qwen2/Qwen4 GPT-2 pre-tokenizer regex equivalent:
// (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
pub fn pretokenize_qwen(text string) []string {
	if text.len == 0 {
		return []string{}
	}
	runes := text.runes()
	mut pieces := []string{}
	mut i := 0
	for i < runes.len {
		// 1. English contractions
		clen := match_contraction(runes, i)
		if clen > 0 {
			pieces << runes_to_str(runes, i, i + clen)
			i += clen
			continue
		}
		r := runes[i]
		// 2a. Letter run
		if is_letter(r) {
			mut j := i + 1
			for j < runes.len && is_letter(runes[j]) {
				j++
			}
			pieces << runes_to_str(runes, i, j)
			i = j
			continue
		}
		// 2b. Optional single non-[\r\n\p{L}\p{N}] prefix + letter run
		if r != `\r` && r != `\n` && !is_number(r) && i + 1 < runes.len && is_letter(runes[i + 1]) {
			mut j := i + 2
			for j < runes.len && is_letter(runes[j]) {
				j++
			}
			pieces << runes_to_str(runes, i, j)
			i = j
			continue
		}
		// 3. Single digit / Unicode number
		if is_number(r) {
			pieces << r.str()
			i++
			continue
		}
		// 4. Optional single space + punctuation/symbol run + trailing [\r\n]*
		if is_punct_or_sym(r) || (r == ` ` && i + 1 < runes.len && is_punct_or_sym(runes[i + 1])) {
			mut j := if r == ` ` { i + 1 } else { i }
			for j < runes.len && is_punct_or_sym(runes[j]) {
				j++
			}
			for j < runes.len && (runes[j] == `\r` || runes[j] == `\n`) {
				j++
			}
			pieces << runes_to_str(runes, i, j)
			i = j
			continue
		}
		// 5/6/7. Whitespace runs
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
		// No newline in whitespace run: `\s+(?!\S)` leaves 1 char for branch 2b/4 when applicable.
		if ws_end < runes.len && ws_end - i > 1 {
			next_r := runes[ws_end]
			prev_r := runes[ws_end - 1]
			if is_letter(next_r) || (prev_r == ` ` && is_punct_or_sym(next_r)) {
				pieces << runes_to_str(runes, i, ws_end - 1)
				i = ws_end - 1
				continue
			}
		}
		pieces << runes_to_str(runes, i, ws_end)
		i = ws_end
	}
	return pieces
}

fn (t &BpeTokenizer) bpe_word(token string) []string {
	if token.len == 0 {
		return []string{}
	}
	mut word := []string{}
	for r in token.runes() {
		word << r.str()
	}
	if word.len <= 1 {
		return word
	}
	for word.len > 1 {
		mut best_rank := 2147483647
		mut best_idx := -1
		for i := 0; i < word.len - 1; i++ {
			pair := '${word[i]} ${word[i + 1]}'
			if rank := t.merges[pair] {
				if rank < best_rank {
					best_rank = rank
					best_idx = i
				}
			}
		}
		if best_idx < 0 {
			break
		}
		merged := word[best_idx] + word[best_idx + 1]
		word[best_idx] = merged
		word.delete(best_idx + 1)
	}
	return word
}

fn (t &BpeTokenizer) encode_word_uncached(w string) []u32 {
	mut sb := strings.new_builder(w.len * 2)
	for b in w.bytes() {
		r := t.byte_to_rune[b] or { rune(b) }
		sb.write_rune(r)
	}
	pieces := t.bpe_word(sb.str())
	mut ids := []u32{cap: pieces.len}
	for p in pieces {
		if id := t.vocab[p] {
			ids << id
		}
	}
	return ids
}

fn (mut t BpeTokenizer) encode_word(w string) []u32 {
	if cached := t.word_cache[w] {
		return cached
	}
	ids := t.encode_word_uncached(w)
	if t.word_cache.len < 65536 {
		t.word_cache[w] = ids
	}
	return ids
}

fn (mut t BpeTokenizer) encode_plain(text string) []u32 {
	if text.len == 0 {
		return []u32{}
	}
	words := pretokenize_qwen(text)
	mut ids := []u32{cap: words.len}
	for w in words {
		ids << t.encode_word(w)
	}
	return ids
}

fn (t &BpeTokenizer) encode_plain_readonly(text string) []u32 {
	if text.len == 0 {
		return []u32{}
	}
	words := pretokenize_qwen(text)
	mut ids := []u32{cap: words.len}
	for w in words {
		if cached := t.word_cache[w] {
			ids << cached
		} else {
			ids << t.encode_word_uncached(w)
		}
	}
	return ids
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
	for i := start; i < text.len; i++ {
		if text[i] in t.added_by_first {
			return i
		}
	}
	return text.len
}

pub fn (mut t BpeTokenizer) encode(text string) []u32 {
	mut ids := []u32{}
	mut pos := 0
	for pos < text.len {
		matched_tok, matched_id := t.match_added_at(text, pos)
		if matched_tok.len > 0 {
			ids << matched_id
			pos += matched_tok.len
			continue
		}
		next_pos := t.next_added_candidate(text, pos + 1)
		if t.is_spiece {
			ids << sp_encode_plain(&t, text[pos..next_pos])
		} else {
			ids << t.encode_plain(text[pos..next_pos])
		}
		pos = next_pos
	}
	return ids
}

pub fn (t &BpeTokenizer) encode_readonly(text string) []u32 {
	mut ids := []u32{}
	mut pos := 0
	for pos < text.len {
		matched_tok, matched_id := t.match_added_at(text, pos)
		if matched_tok.len > 0 {
			ids << matched_id
			pos += matched_tok.len
			continue
		}
		next_pos := t.next_added_candidate(text, pos + 1)
		ids << t.encode_plain_readonly(text[pos..next_pos])
		pos = next_pos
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
	if tc.arguments.len > 0 {
		parsed := json2.decode[json2.Any](tc.arguments) or { json2.Any(tc.arguments) }
		arg_map := parsed.as_map()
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
	if end_idx := s.index('</think>') {
		return s[end_idx + 8..].trim_left(' \n\r\t')
	}
	return s
}

// Qwen4 Jinja-equivalent chat prompt renderer supporting tools, thinking controls,
// historical thinking stripping (`preserve_thinking`), tool_calls, and tool responses.
pub fn render_chat_prompt(messages []ChatMessage, tools []ChatTool, enable_thinking bool, preserve_thinking bool, custom_template string) string {
	tools_block := format_tools_declaration(tools)
	if custom_template.len > 0 && !custom_template.contains('{%') {
		mut out := custom_template
		mut sys_txt := ''
		mut user_txt := ''
		mut conv_sb := strings.new_builder(512)
		for m in messages {
			if m.role == 'system' && sys_txt.len == 0 {
				sys_txt = m.content
			}
			if m.role == 'user' {
				user_txt = m.content
			}
			conv_sb.write_string('<|im_start|>')
			conv_sb.write_string(m.role)
			conv_sb.write_string('\n')
			conv_sb.write_string(m.content)
			conv_sb.write_string('<|im_end|>\n')
		}
		out = out.replace('{{system}}', sys_txt)
		out = out.replace('{{tools}}', tools_block)
		out = out.replace('{{user}}', user_txt)
		out = out.replace('{{messages}}', conv_sb.str())
		out = out.replace('{{enable_thinking}}', if enable_thinking { 'true' } else { 'false' })
		return out
	}

	mut last_query_idx := -1
	for i := messages.len - 1; i >= 0; i-- {
		if messages[i].role == 'user' {
			last_query_idx = i
			break
		}
	}

	mut sb := strings.new_builder(1024)
	mut start_idx := 0
	if messages.len > 0 && messages[0].role == 'system' {
		sb.write_string('<|im_start|>system\n')
		sb.write_string(messages[0].content)
		if tools_block.len > 0 {
			if messages[0].content.len > 0 {
				sb.write_string('\n\n')
			}
			sb.write_string(tools_block)
		}
		sb.write_string('<|im_end|>\n')
		start_idx = 1
	} else if tools_block.len > 0 {
		sb.write_string('<|im_start|>system\n')
		sb.write_string(tools_block)
		sb.write_string('<|im_end|>\n')
	}

	mut i := start_idx
	for i < messages.len {
		m := messages[i]
		if m.role == 'tool' {
			// Group consecutive tool responses into a single user turn with <tool_response> blocks.
			sb.write_string('<|im_start|>user')
			for i < messages.len && messages[i].role == 'tool' {
				sb.write_string('\n<tool_response>\n')
				sb.write_string(messages[i].content)
				sb.write_string('\n</tool_response>')
				i++
			}
			sb.write_string('<|im_end|>\n')
			continue
		}
		if m.role == 'assistant' {
			sb.write_string('<|im_start|>assistant\n')
			keep_think := preserve_thinking || i > last_query_idx
			mut content := m.content
			mut reasoning := m.reasoning_content
			if !keep_think {
				content = strip_think_block(content)
				reasoning = ''
			} else if reasoning.len == 0 {
				// Extract embedded <think> if caller passed raw content.
				if start_t := content.index('<think>') {
					if end_t := content.index_after('</think>', start_t) {
						reasoning = content[start_t + 7..end_t].trim('\n')
						content = content[end_t + 8..].trim_left('\n')
					}
				}
			}
			if reasoning.len > 0 {
				sb.write_string('<think>\n')
				sb.write_string(reasoning)
				sb.write_string('\n</think>\n\n')
			}
			sb.write_string(content)
			if m.tool_calls.len > 0 {
				for idx, tc in m.tool_calls {
					if content.len > 0 || idx > 0 {
						sb.write_string('\n')
					}
					sb.write_string(format_tool_call_xml(tc))
				}
			}
			sb.write_string('<|im_end|>\n')
			i++
			continue
		}
		sb.write_string('<|im_start|>')
		sb.write_string(m.role)
		sb.write_string('\n')
		sb.write_string(m.content)
		sb.write_string('<|im_end|>\n')
		i++
	}

	sb.write_string('<|im_start|>assistant\n')
	if !enable_thinking {
		sb.write_string('<think>\n\n</think>\n\n')
	}
	return sb.str()
}

pub fn parse_assistant_output(text string) (string, string, []ParsedToolCall) {
	mut p := StreamParser{}
	mut deltas := p.feed(text)
	deltas << p.flush()
	mut content := strings.new_builder(text.len)
	mut reasoning := strings.new_builder(text.len)
	mut tool_calls := []ParsedToolCall{}
	for d in deltas {
		if d.content.len > 0 {
			content.write_string(d.content)
		}
		if d.reasoning.len > 0 {
			reasoning.write_string(d.reasoning)
		}
		if tc := d.tool_call {
			tool_calls << tc
		}
	}
	return content.str(), reasoning.str(), tool_calls
}
