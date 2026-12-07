module tokenizer

import json2
import os
import strings

pub struct ChatMessage {
pub:
	role    string
	content string
}

pub struct BpeTokenizer {
pub mut:
	vocab        map[string]u32
	id_to_token  map[u32]string
	added_tokens map[string]u32
	merges       map[string]int
	byte_to_rune map[u8]rune
	rune_to_byte map[rune]u8
	word_cache   map[string][]u32
}

fn build_byte_unicode() (map[u8]rune, map[rune]u8) {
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

struct HfAddedToken {
	id      u32
	content string
}

struct HfModelJson {
	vocab  map[string]u32
	merges []string
}

struct HfTokenizerJson {
	added_tokens []HfAddedToken
	model        HfModelJson
}

pub fn load_bpe_tokenizer(path string) !BpeTokenizer {
	txt := os.read_file(path)!
	parsed := json2.decode[HfTokenizerJson](txt)!
	b2r, r2b := build_byte_unicode()
	mut vocab := map[string]u32{}
	mut id2tok := map[u32]string{}
	mut added := map[string]u32{}
	mut merges := map[string]int{}

	for tok, id in parsed.model.vocab {
		vocab[tok] = id
		id2tok[id] = tok
	}
	for rank, item in parsed.model.merges {
		merges[item] = rank
	}
	for item in parsed.added_tokens {
		if item.content.len > 0 {
			added[item.content] = item.id
			vocab[item.content] = item.id
			id2tok[item.id] = item.content
		}
	}
	return BpeTokenizer{
		vocab: vocab
		id_to_token: id2tok
		added_tokens: added
		merges: merges
		byte_to_rune: b2r
		rune_to_byte: r2b
		word_cache: map[string][]u32{}
	}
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
	for {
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
		mut next := []string{cap: word.len - 1}
		mut i := 0
		for i < word.len {
			if i == best_idx {
				next << (word[i] + word[i + 1])
				i += 2
			} else {
				next << word[i]
				i++
			}
		}
		word = next.clone()
		if word.len == 1 {
			break
		}
	}
	return word
}

fn (t &BpeTokenizer) encode_word(w string) []u32 {
	if cached := t.word_cache[w] {
		return cached
	}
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

fn (t &BpeTokenizer) encode_plain(text string) []u32 {
	if text.len == 0 {
		return []u32{}
	}
	// Pre-split on spaces/newlines (keeping leading space on word like GPT-2/Qwen BPE)
	mut ids := []u32{}
	mut start := 0
	for i := 0; i < text.len; i++ {
		ch := text[i]
		if i > start && (ch == ` ` || ch == `\n`) {
			ids << t.encode_word(text[start..i])
			start = i
		}
	}
	if start < text.len {
		ids << t.encode_word(text[start..])
	}
	return ids
}

pub fn (t &BpeTokenizer) encode(text string) []u32 {
	mut ids := []u32{}
	mut pos := 0
	for pos < text.len {
		mut matched_tok := ''
		mut matched_id := u32(0)
		for tok, id in t.added_tokens {
			if tok.len > matched_tok.len && text[pos..].starts_with(tok) {
				matched_tok = tok
				matched_id = id
			}
		}
		if matched_tok.len > 0 {
			ids << matched_id
			pos += matched_tok.len
			continue
		}
		mut next_special := text.len
		for tok, _ in t.added_tokens {
			idx := text.index_after(tok, pos) or { -1 }
			if idx >= 0 && idx < next_special {
				next_special = idx
			}
		}
		ids << t.encode_plain(text[pos..next_special])
		pos = next_special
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

pub fn render_chat_prompt(messages []ChatMessage, enable_thinking bool, tools_xml string) string {
	mut sb := strings.new_builder(1024)
	for i, m in messages {
		sb.write_string('<|im_start|>')
		sb.write_string(m.role)
		sb.write_string('\n')
		if i == 0 && m.role == 'system' && tools_xml.len > 0 {
			sb.write_string(m.content)
			sb.write_string('\n\n')
			sb.write_string(tools_xml)
		} else {
			sb.write_string(m.content)
		}
		sb.write_string('<|im_end|>\n')
	}
	sb.write_string('<|im_start|>assistant\n')
	if !enable_thinking {
		sb.write_string('<think>\n\n</think>\n\n')
	}
	return sb.str()
}
