module tokenizer

import os
import strings

pub const spiece_underline = '\u2581' // U+2581 LOWER ONE EIGHTH BLOCK (UTF-8: 0xE2 0x96 0x81)
pub const eg2_bos_id = u32(2)
pub const eg2_eos_id = u32(1)
pub const eg2_unk_id = u32(3)
pub const eg2_pad_id = u32(0)

const unigram_byte_fb_sentinel = u32(0xFFFFFFFF)

pub struct UnigramPiece {
pub:
	token string
	score f64
}

pub struct UnigramTokenizer {
pub mut:
	pieces         []UnigramPiece
	vocab          map[string]u32
	added_tokens   map[string]u32
	added_by_first map[u8][]string
	byte_tokens    [256]u32
	has_byte_tok   [256]bool
	max_piece_len  int
	bos_id         u32  = eg2_bos_id
	eos_id         u32  = eg2_eos_id
	unk_id         u32  = eg2_unk_id
	pad_id         u32  = eg2_pad_id
	add_dummy_pfx  bool = true
	is_bpe         bool
	pair_merges    map[u64]u64
}

// EG2 retrieval prefix helpers (model card contract).
pub fn eg2_format_query(query string) string {
	return 'task: search result | query: ' + query
}

pub fn eg2_format_document(title string, content string) string {
	t := if title.len > 0 { title } else { 'none' }
	return 'title: ' + t + ' | text: ' + content
}

pub fn new_unigram_tokenizer_from_pieces(pieces []UnigramPiece) UnigramTokenizer {
	mut tok := UnigramTokenizer{
		pieces:         pieces
		vocab:          map[string]u32{}
		added_tokens:   map[string]u32{}
		added_by_first: map[u8][]string{}
	}
	for i, p in pieces {
		id := u32(i)
		if p.token == '<bos>' || p.token == '<s>' {
			tok.bos_id = id
			continue
		} else if p.token == '<eos>' || p.token == '</s>' {
			tok.eos_id = id
			continue
		} else if p.token == '<unk>' {
			tok.unk_id = id
			continue
		} else if p.token == '<pad>' {
			tok.pad_id = id
			continue
		} else if p.token.len == 6 && p.token.starts_with('<0x') && p.token.ends_with('>') {
			if b := parse_hex_byte(p.token[3..5]) {
				tok.byte_tokens[b] = id
				tok.has_byte_tok[b] = true
				continue
			}
		}
		// Only normal non-control, non-byte pieces participate in Viterbi matching.
		if p.token.len > 0 {
			tok.vocab[p.token] = id
			if p.token.len > tok.max_piece_len {
				tok.max_piece_len = p.token.len
			}
		}
	}
	return tok
}

fn parse_hex_byte(s string) ?u8 {
	if s.len != 2 {
		return none
	}
	hi := hex_nibble(s[0]) or { return none }
	lo := hex_nibble(s[1]) or { return none }
	return u8((hi << 4) | lo)
}

fn hex_nibble(c u8) ?u8 {
	if c >= `0` && c <= `9` {
		return c - `0`
	}
	if c >= `A` && c <= `F` {
		return c - `A` + 10
	}
	if c >= `a` && c <= `f` {
		return c - `a` + 10
	}
	return none
}

fn unigram_err_expected_colon(ctx string, key string) IError {
	return error('expected : after ${ctx}key ${key}')
}

fn unigram_err_expected_at(what string, pos int) IError {
	return error('expected ${what} at ${pos}')
}

// Load a HuggingFace `tokenizer.json` with a SentencePiece Unigram `"model": { "vocab": [[piece, score], ...] }`.
pub fn load_unigram_tokenizer(path string) !UnigramTokenizer {
	check_tokenizer_file_size(path)!
	raw := os.read_file(path)!
	mut j := TokJsonScanner{
		s: raw
	}
	j.skip_ws()
	if j.p >= j.s.len || j.s[j.p] != `{` {
		return error('unigram tokenizer.json root is not an object')
	}
	j.p++

	mut pieces := []UnigramPiece{cap: 65536}
	mut bpe_vocab := map[string]u32{}
	mut bpe_max_id := u32(0)
	mut is_bpe := false
	mut merges_l := []string{cap: 65536}
	mut merges_r := []string{cap: 65536}
	mut added := map[string]u32{}
	mut has_unk_id := false
	mut parsed_unk_id := u32(0)
	mut saw_vocab := false

	for {
		j.skip_ws()
		if j.p >= j.s.len {
			return error('unexpected EOF in unigram tokenizer.json object')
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
			return unigram_err_expected_colon('', key)
		}
		j.p++
		if key == 'added_tokens' {
			j.skip_ws()
			if j.p < j.s.len && j.s[j.p] == `[` {
				j.p++
				for {
					j.skip_ws()
					if j.p >= j.s.len {
						return error('unexpected EOF in unigram tokenizer.json added_tokens array')
					}
					if j.s[j.p] == `]` {
						j.p++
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
							if j.p >= j.s.len {
								return error('unexpected EOF in unigram tokenizer.json added_tokens object')
							}
							if j.s[j.p] == `}` {
								j.p++
								break
							}
							if j.s[j.p] == `,` {
								j.p++
								continue
							}
							ak := j.read_str()!
							j.skip_ws()
							if j.p >= j.s.len || j.s[j.p] != `:` {
								return unigram_err_expected_colon('added_tokens ', ak)
							}
							j.p++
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
			if j.p >= j.s.len || j.s[j.p] != `{` {
				return error('unigram tokenizer.json model is not an object')
			}
			j.p++
			for {
				j.skip_ws()
				if j.p >= j.s.len {
					return error('unexpected EOF in unigram tokenizer.json model object')
				}
				if j.s[j.p] == `}` {
					j.p++
					break
				}
				if j.s[j.p] == `,` {
					j.p++
					continue
				}
				mk := j.read_str()!
				j.skip_ws()
				if j.p >= j.s.len || j.s[j.p] != `:` {
					return unigram_err_expected_colon('model ', mk)
				}
				j.p++
				if mk == 'vocab' {
					j.skip_ws()
					if j.p < j.s.len && j.s[j.p] == `[` {
						j.p++
						saw_vocab = true
						for {
							j.skip_ws()
							if j.p >= j.s.len {
								return error('unexpected EOF in unigram tokenizer.json vocab array')
							}
							if j.s[j.p] == `]` {
								j.p++
								break
							}
							if j.s[j.p] == `,` {
								j.p++
								continue
							}
							if j.s[j.p] != `[` {
								return unigram_err_expected_at('"[" for unigram vocab entry', j.p)
							}
							j.p++
							tok_str := j.read_str()!
							j.skip_ws()
							if j.p >= j.s.len || j.s[j.p] != `,` {
								return unigram_err_expected_at('"," after unigram token', j.p)
							}
							j.p++
							score := j.read_f64()!
							j.skip_ws()
							if j.p >= j.s.len || j.s[j.p] != `]` {
								return unigram_err_expected_at('"]" after unigram score', j.p)
							}
							j.p++
							pieces << UnigramPiece{
								token: tok_str
								score: score
							}
						}
					} else if j.p < j.s.len && j.s[j.p] == `{` {
						j.p++
						is_bpe = true
						saw_vocab = true
						for {
							j.skip_ws()
							if j.p >= j.s.len {
								return error('unexpected EOF in unigram tokenizer.json BPE vocab object')
							}
							if j.s[j.p] == `}` {
								j.p++
								break
							}
							if j.s[j.p] == `,` {
								j.p++
								continue
							}
							vk := j.read_str()!
							j.skip_ws()
							if j.p >= j.s.len || j.s[j.p] != `:` {
								return unigram_err_expected_colon('vocab ', vk)
							}
							j.p++
							vid := j.read_int()!
							if vid >= 0 {
								uid := u32(vid)
								bpe_vocab[vk] = uid
								if uid > bpe_max_id {
									bpe_max_id = uid
								}
							}
						}
					} else {
						return error('unigram "vocab" must be a JSON array or BPE object')
					}
				} else if mk == 'merges' {
					j.skip_ws()
					if j.p < j.s.len && j.s[j.p] == `[` {
						j.p++
						for {
							j.skip_ws()
							if j.p >= j.s.len {
								return error('unexpected EOF in unigram tokenizer.json merges array')
							}
							if j.s[j.p] == `]` {
								j.p++
								break
							}
							if j.s[j.p] == `,` {
								j.p++
								continue
							}
							if j.s[j.p] == `[` {
								j.p++
								l_str := j.read_str()!
								j.skip_ws()
								if j.p >= j.s.len {
									return error('unexpected EOF in unigram tokenizer.json merges pair')
								}
								if j.s[j.p] != `,` {
									return unigram_err_expected_at('"," in unigram merges pair', j.p)
								}
								j.p++
								r_str := j.read_str()!
								j.skip_ws()
								if j.p >= j.s.len {
									return error('unexpected EOF in unigram tokenizer.json merges pair')
								}
								if j.s[j.p] != `]` {
									return unigram_err_expected_at('"]" in unigram merges pair', j.p)
								}
								j.p++
								merges_l << l_str
								merges_r << r_str
							} else if j.s[j.p] == `"` {
								m_str := j.read_str()!
								sp := m_str.index_u8(` `)
								if sp > 0 && sp + 1 < m_str.len {
									merges_l << m_str[..sp]
									merges_r << m_str[sp + 1..]
								}
							} else {
								j.skip_val()!
							}
						}
					} else {
						j.skip_val()!
					}
				} else if mk == 'unk_id' {
					j.skip_ws()
					if j.p < j.s.len && ((j.s[j.p] >= `0` && j.s[j.p] <= `9`) || j.s[j.p] == `-`) {
						uid := j.read_int()!
						if uid >= 0 {
							parsed_unk_id = u32(uid)
							has_unk_id = true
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
	j.skip_ws()
	if j.p < j.s.len {
		return error('unexpected trailing bytes in unigram tokenizer.json at offset ${j.p}')
	}

	if !saw_vocab || (!is_bpe && pieces.len == 0) || (is_bpe && bpe_vocab.len == 0) {
		return error('unigram tokenizer.json missing or empty "vocab"')
	}
	if is_bpe {
		if bpe_max_id > u32(1_048_576) {
			return error('unigram tokenizer.json BPE max id ${bpe_max_id} exceeds limit 1048576')
		}
		pieces = []UnigramPiece{len: int(bpe_max_id) + 1}
		for vk, vid in bpe_vocab {
			pieces[int(vid)] = UnigramPiece{
				token: vk
				score: 0.0
			}
		}
	}
	mut tok := new_unigram_tokenizer_from_pieces(pieces)
	if is_bpe {
		tok.is_bpe = true
		tok.add_dummy_pfx = false
		mut pm := map[u64]u64{}
		for rank := 0; rank < merges_l.len; rank++ {
			l_str := merges_l[rank]
			r_str := merges_r[rank]
			if lid := bpe_vocab[l_str] {
				if rid := bpe_vocab[r_str] {
					if mid := bpe_vocab[l_str + r_str] {
						key := (u64(lid) << 32) | u64(rid)
						if key !in pm {
							pm[key] = (u64(u32(rank)) << 32) | u64(mid)
						}
					}
				}
			}
		}
		tok.pair_merges = pm
	}
	if has_unk_id {
		if u64(parsed_unk_id) >= u64(pieces.len) {
			return error('unigram tokenizer.json unk_id ${parsed_unk_id} out of bounds [0, ${pieces.len})')
		}
		tok.unk_id = parsed_unk_id
		tok.vocab.delete(pieces[int(parsed_unk_id)].token)
	}
	if added.len > 0 {
		tok.added_tokens = added
		tok.added_by_first = index_added_tokens(added)
		for atok, aid in added {
			// Ensure added/special tokens are not matched as normal Viterbi pieces.
			tok.vocab.delete(atok)
			if atok == '<bos>' || atok == '<s>' {
				tok.bos_id = aid
			} else if atok == '<eos>' || atok == '</s>' {
				tok.eos_id = aid
			} else if atok == '<unk>' {
				tok.unk_id = aid
			} else if atok == '<pad>' {
				tok.pad_id = aid
			}
		}
	}
	return tok
}

// Normalize input text for SentencePiece: prepend SPIECE_UNDERLINE (when enabled)
// and replace ASCII spaces with SPIECE_UNDERLINE.
pub fn (t &UnigramTokenizer) normalize_spiece_seg(text string, prepend_dummy bool) string {
	if text.len == 0 {
		return ''
	}
	mut sb := strings.new_builder(text.len + 16)
	if prepend_dummy {
		sb.write_string(spiece_underline)
	}
	for i := 0; i < text.len; i++ {
		if text[i] == ` ` {
			sb.write_string(spiece_underline)
		} else {
			sb.write_u8(text[i])
		}
	}
	return sb.str()
}

@[inline]
fn utf8_seq_len(b u8) int {
	if b < 0x80 {
		return 1
	}
	if (b & 0xE0) == 0xC0 {
		return 2
	}
	if (b & 0xF0) == 0xE0 {
		return 3
	}
	if (b & 0xF8) == 0xF0 {
		return 4
	}
	return 1
}

fn (t &UnigramTokenizer) match_added_at(text string, pos int) (string, u32) {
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

fn (t &UnigramTokenizer) next_added_at(text string, start int) int {
	for i := start; i < text.len; i++ {
		if text[i] in t.added_by_first {
			tok, _ := t.match_added_at(text, i)
			if tok.len > 0 {
				return i
			}
		}
	}
	return text.len
}

fn (t &UnigramTokenizer) encode_segment(text string, is_first_segment bool) []u32 {
	if text.len == 0 {
		return []u32{}
	}
	norm := t.normalize_spiece_seg(text, t.add_dummy_pfx && is_first_segment)
	n := norm.len
	if n == 0 {
		return []u32{}
	}

	// Build UTF-8 codepoint byte-offset boundaries so Viterbi never splits mid-codepoint.
	mut bounds := []int{cap: n + 1}
	mut pos := 0
	for pos < n {
		bounds << pos
		step := utf8_seq_len(norm[pos])
		pos += step
		if pos > n {
			pos = n
		}
	}
	bounds << n
	m := bounds.len - 1

	if t.is_bpe {
		mut init_ids := []u32{cap: m}
		for ci := 0; ci < m; ci++ {
			cp_start := bounds[ci]
			cp_end := bounds[ci + 1]
			cp := norm[cp_start..cp_end]
			if id := t.vocab[cp] {
				init_ids << id
			} else {
				mut all_bytes_present := true
				for bi := cp_start; bi < cp_end; bi++ {
					if !t.has_byte_tok[norm[bi]] {
						all_bytes_present = false
						break
					}
				}
				if all_bytes_present {
					for bi := cp_start; bi < cp_end; bi++ {
						init_ids << t.byte_tokens[norm[bi]]
					}
				} else {
					init_ids << t.unk_id
				}
			}
		}
		return bpe_merge_ids_with_table(init_ids, t.pair_merges)
	}

	neg_inf := -1.0e30
	mut best_score := []f64{len: m + 1, init: neg_inf}
	mut best_prev := []int{len: m + 1, init: -1}
	mut best_id := []u32{len: m + 1, init: t.unk_id}
	best_score[0] = 0.0

	max_len := if t.max_piece_len > 0 { t.max_piece_len } else { 64 }

	for ci := 0; ci < m; ci++ {
		if best_score[ci] <= neg_inf * 0.5 {
			continue
		}
		byte_start := bounds[ci]
		for cj := ci + 1; cj <= m; cj++ {
			byte_end := bounds[cj]
			if byte_end - byte_start > max_len {
				break
			}
			sub := norm[byte_start..byte_end]
			if id := t.vocab[sub] {
				piece_score := if int(id) < t.pieces.len { t.pieces[id].score } else { -10.0 }
				sc := best_score[ci] + piece_score
				if sc > best_score[cj] {
					best_score[cj] = sc
					best_prev[cj] = ci
					best_id[cj] = id
				}
			}
		}
		// Fallback on a single UTF-8 codepoint: use <0xNN> byte tokens only when ALL bytes
		// of the codepoint exist in the byte-token table; otherwise emit 1 <unk> per codepoint.
		// Always consider relaxing ci -> ci + 1 whenever the fallback score improves best_score[ci + 1].
		fb_score := best_score[ci] - 100.0
		if fb_score > best_score[ci + 1] {
			cp_start := bounds[ci]
			cp_end := bounds[ci + 1]
			mut all_bytes_present := true
			for bi := cp_start; bi < cp_end; bi++ {
				if !t.has_byte_tok[norm[bi]] {
					all_bytes_present = false
					break
				}
			}
			best_score[ci + 1] = fb_score
			best_prev[ci + 1] = ci
			if all_bytes_present {
				best_id[ci + 1] = unigram_byte_fb_sentinel
			} else {
				best_id[ci + 1] = t.unk_id
			}
		}
	}

	// Backtrack from m -> 0.
	mut rev := []u32{cap: m + 1}
	mut cur := m
	for cur > 0 {
		prev := best_prev[cur]
		if prev < 0 || prev >= cur {
			break
		}
		id := best_id[cur]
		if id == unigram_byte_fb_sentinel {
			cp_start := bounds[prev]
			cp_end := bounds[cur]
			for bi := cp_end - 1; bi >= cp_start; bi-- {
				rev << t.byte_tokens[norm[bi]]
			}
		} else {
			rev << id
		}
		cur = prev
	}

	mut out := []u32{len: rev.len}
	for k := 0; k < rev.len; k++ {
		out[k] = rev[rev.len - 1 - k]
	}
	return out
}

// Encode text using SentencePiece Unigram Viterbi dynamic programming with
// UTF-8 codepoint boundaries and `<0xNN>` byte fallback when present.
pub fn (t &UnigramTokenizer) encode(text string) []u32 {
	if text.len == 0 {
		return []u32{}
	}
	if t.added_tokens.len == 0 {
		return t.encode_segment(text, true)
	}
	mut out := []u32{}
	mut pos := 0
	for pos < text.len {
		matched_tok, matched_id := t.match_added_at(text, pos)
		if matched_tok.len > 0 {
			out << matched_id
			pos += matched_tok.len
			continue
		}
		next_pos := t.next_added_at(text, pos + 1)
		out << t.encode_segment(text[pos..next_pos], pos == 0)
		pos = next_pos
	}
	return out
}

// Encode with `<bos>` prefix and `<eos>` suffix (EG2 encode contract).
pub fn (t &UnigramTokenizer) encode_with_special(text string) []u32 {
	body := t.encode(text)
	mut out := []u32{cap: body.len + 2}
	out << t.bos_id
	out << body
	out << t.eos_id
	return out
}

// Decode token IDs back to UTF-8 text (handling SPIECE_UNDERLINE and <0xNN> byte tokens).
pub fn (t &UnigramTokenizer) decode(ids []u32) string {
	mut raw := []u8{cap: ids.len * 4}
	for id in ids {
		if id == t.bos_id || id == t.eos_id || id == t.pad_id {
			continue
		}
		idx := int(id)
		if idx < 0 || idx >= t.pieces.len {
			continue
		}
		tok := t.pieces[idx].token
		if tok.len == 6 && tok.starts_with('<0x') && tok.ends_with('>') {
			if b := parse_hex_byte(tok[3..5]) {
				raw << b
				continue
			}
		}
		for b in tok.bytes() {
			raw << b
		}
	}
	mut s := raw.bytestr()
	if t.add_dummy_pfx && s.starts_with(spiece_underline) {
		s = s[spiece_underline.len..]
	}
	return s.replace(spiece_underline, ' ')
}
