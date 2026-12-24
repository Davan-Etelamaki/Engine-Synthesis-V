module model

import os
import x.json2

pub struct BPETokenizer {
pub:
	vocab        map[string]int
	id_to_tok    []string
	merges       map[string]int
	special_toks map[string]int
	special_keys []string
	byte_enc     []string // len 256: byte -> UTF-8 string of GPT-2 unicode char
	byte_dec     map[string]u8
	eos_id       int
	im_end_id    int
	im_start_id  int
}

fn build_gpt2_byte_tables() ([]string, map[string]u8) {
	mut bs := []int{cap: 256}
	for b in 33 .. 127 {
		bs << b
	}
	for b in 161 .. 173 {
		bs << b
	}
	for b in 174 .. 256 {
		bs << b
	}
	mut cs := bs.clone()
	mut n := 0
	for b in 0 .. 256 {
		if b !in bs {
			bs << b
			cs << 256 + n
			n++
		}
	}
	mut enc := []string{len: 256}
	mut dec := map[string]u8{}
	for i in 0 .. 256 {
		r := rune(cs[i])
		s := r.str()
		enc[bs[i]] = s
		dec[s] = u8(bs[i])
	}
	return enc, dec
}

fn load_bpe_tokenizer(model_dir string) !BPETokenizer {
	vocab_path := os.join_path(model_dir, 'vocab.json')
	merges_path := os.join_path(model_dir, 'merges.txt')
	cfg_path := os.join_path(model_dir, 'tokenizer_config.json')

	vtxt := os.read_file(vocab_path)!
	vocab := json2.decode[map[string]int](vtxt)!
	mut max_id := 0
	for _, id in vocab {
		if id > max_id {
			max_id = id
		}
	}

	mut special_toks := map[string]int{}
	// Core Qwen3.5 special tokens (verified from tokenizer_config.json)
	special_toks['<|endoftext|>'] = 248044
	special_toks['<|im_start|>'] = 248045
	special_toks['<|im_end|>'] = 248046
	special_toks['<think>'] = 248068
	special_toks['</think>'] = 248069
	if 248069 > max_id {
		max_id = 248069
	}
	_ = cfg_path

	mut id_to_tok := []string{len: max_id + 1}
	for k, id in vocab {
		if id >= 0 && id < id_to_tok.len {
			id_to_tok[id] = k
		}
	}
	for k, id in special_toks {
		if id >= 0 && id < id_to_tok.len {
			id_to_tok[id] = k
		}
	}

	mut merges := map[string]int{}
	mtxt := os.read_file(merges_path)!
	mut rank := 0
	for line in mtxt.split_into_lines() {
		if line.len == 0 || line.starts_with('#version') {
			continue
		}
		merges[line] = rank
		rank++
	}

	// Sort special keys longest-first for greedy prefix matching
	mut skeys := special_toks.keys()
	skeys.sort_with_compare(fn (a &string, b &string) int {
		if a.len > b.len {
			return -1
		}
		if a.len < b.len {
			return 1
		}
		return 0
	})

	byte_enc, byte_dec := build_gpt2_byte_tables()
	return BPETokenizer{
		vocab: vocab
		id_to_tok: id_to_tok
		merges: merges
		special_toks: special_toks
		special_keys: skeys
		byte_enc: byte_enc
		byte_dec: byte_dec
		eos_id: special_toks['<|endoftext|>'] or { 248044 }
		im_end_id: special_toks['<|im_end|>'] or { 248046 }
		im_start_id: special_toks['<|im_start|>'] or { 248045 }
	}
}

fn is_ascii_letter(c u8) bool {
	return (c >= `a` && c <= `z`) || (c >= `A` && c <= `Z`)
}

fn is_ascii_digit(c u8) bool {
	return c >= `0` && c <= `9`
}

fn is_space_char(c u8) bool {
	return c == ` ` || c == `\t` || c == `\n` || c == `\r`
}

// Qwen2/3.5-compatible pre-tokenizer: splits contractions, word+leading-space, single digits,
// punctuation runs, and newlines/whitespace runs.
fn pretokenize_chunk(s string) []string {
	mut out := []string{}
	mut i := 0
	n := s.len
	for i < n {
		c := s[i]
		// Contractions: 's 't 're 've 'm 'll 'd
		if c == `'` && i + 1 < n {
			c1 := s[i + 1]
			if c1 == `s` || c1 == `t` || c1 == `m` || c1 == `d` || c1 == `S` || c1 == `T` || c1 == `M` || c1 == `D` {
				out << s[i..i + 2]
				i += 2
				continue
			}
			if i + 2 < n {
				sub2 := s[i + 1..i + 3].to_lower()
				if sub2 == 're' || sub2 == 've' || sub2 == 'll' {
					out << s[i..i + 3]
					i += 3
					continue
				}
			}
		}
		// Single digit (Qwen2/3.5 splits each digit separately!)
		if is_ascii_digit(c) {
			out << s[i..i + 1]
			i++
			continue
		}
		// Newlines
		if c == `\n` || c == `\r` {
			start := i
			for i < n && (s[i] == `\n` || s[i] == `\r`) {
				i++
			}
			out << s[start..i]
			continue
		}
		// Leading single space + word
		if c == ` ` && i + 1 < n && is_ascii_letter(s[i + 1]) {
			start := i
			i++
			for i < n && is_ascii_letter(s[i]) {
				i++
			}
			out << s[start..i]
			continue
		}
		// Word without leading space
		if is_ascii_letter(c) {
			start := i
			for i < n && is_ascii_letter(s[i]) {
				i++
			}
			out << s[start..i]
			continue
		}
		// Whitespace run
		if c == ` ` || c == `\t` {
			start := i
			for i < n && (s[i] == ` ` || s[i] == `\t`) {
				i++
			}
			// If followed by a letter and run len > 1, leave last space for the word
			if i - start > 1 && i < n && is_ascii_letter(s[i]) {
				out << s[start..i - 1]
				i--
			} else {
				out << s[start..i]
			}
			continue
		}
		// Leading space + punctuation
		if c == ` ` && i + 1 < n && !is_space_char(s[i + 1]) && !is_ascii_digit(s[i + 1]) {
			start := i
			i++
			for i < n && !is_space_char(s[i]) && !is_ascii_letter(s[i]) && !is_ascii_digit(s[i]) {
				i++
			}
			out << s[start..i]
			continue
		}
		// Punctuation / non-ASCII run
		start := i
		for i < n && !is_space_char(s[i]) && !is_ascii_letter(s[i]) && !is_ascii_digit(s[i]) {
			i++
		}
		out << s[start..i]
	}
	return out
}

fn (t &BPETokenizer) bpe_encode_piece(piece string) []int {
	if piece.len == 0 {
		return []int{}
	}
	mut syms := []string{cap: piece.len}
	for b in piece.bytes() {
		syms << t.byte_enc[b]
	}
	mut next := []string{cap: syms.len}
	for syms.len >= 2 {
		mut best_rank := 1 << 30
		mut best_idx := -1
		for i in 0 .. syms.len - 1 {
			pair := '${syms[i]} ${syms[i + 1]}'
			if r := t.merges[pair] {
				if r < best_rank {
					best_rank = r
					best_idx = i
				}
			}
		}
		if best_idx < 0 {
			break
		}
		merged := syms[best_idx] + syms[best_idx + 1]
		next.clear()
		mut i := 0
		for i < syms.len {
			if i == best_idx {
				next << merged
				i += 2
			} else {
				next << syms[i]
				i++
			}
		}
		syms.clear()
		syms << next
	}
	mut ids := []int{cap: syms.len}
	for s in syms {
		if id := t.vocab[s] {
			ids << id
		}
	}
	return ids
}

fn (t &BPETokenizer) encode(text string) []int {
	mut ids := []int{}
	mut i := 0
	mut seg_start := 0
	for i < text.len {
		mut matched_key := ''
		mut matched_id := -1
		if text[i] == `<` {
			for sk in t.special_keys {
				if i + sk.len <= text.len && text[i..i + sk.len] == sk {
					matched_key = sk
					matched_id = t.special_toks[sk]
					break
				}
			}
		}
		if matched_id >= 0 {
			if i > seg_start {
				for piece in pretokenize_chunk(text[seg_start..i]) {
					ids << t.bpe_encode_piece(piece)
				}
			}
			ids << matched_id
			i += matched_key.len
			seg_start = i
		} else {
			i++
		}
	}
	if seg_start < text.len {
		for piece in pretokenize_chunk(text[seg_start..]) {
			ids << t.bpe_encode_piece(piece)
		}
	}
	return ids
}

fn (t &BPETokenizer) decode(ids []int) string {
	mut bytes_out := []u8{cap: ids.len * 4}
	for id in ids {
		if id < 0 || id >= t.id_to_tok.len {
			continue
		}
		tok := t.id_to_tok[id]
		if tok in t.special_toks {
			bytes_out << tok.bytes()
			continue
		}
		for r in tok.runes() {
			rs := r.str()
			if b := t.byte_dec[rs] {
				bytes_out << b
			} else {
				bytes_out << rs.bytes()
			}
		}
	}
	return bytes_out.bytestr()
}
