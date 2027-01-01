module tokenizer

import json2
import os
import strings

const max_tokenizer_json_bytes = u64(128 * 1024 * 1024)
const max_tokenizer_vocab_entries = 1_000_000
const max_tokenizer_id = 1_000_000

fn check_tokenizer_file_size(path string) ! {
	sz := os.file_size(path)
	if sz == 0 || sz > max_tokenizer_json_bytes {
		return error('tokenizer file ${path} size ${sz} out of bounds (max ${max_tokenizer_json_bytes} bytes)')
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
	mut v := i64(0)
	mut digits := 0
	mut overflow := false
	for j.p < j.s.len && j.s[j.p] >= `0` && j.s[j.p] <= `9` {
		d := i64(j.s[j.p] - `0`)
		if v > (i64(2147483648) - d) / 10 {
			overflow = true
			break
		}
		v = v * 10 + d
		j.p++
		digits++
	}
	if overflow {
		return error('integer overflow at offset ${j.p}')
	}
	if digits == 0 {
		return error('expected integer at offset ${j.p}')
	}
	if !neg && v > i64(2147483647) {
		return error('integer overflow at offset ${j.p}')
	}
	return if neg { int(-v) } else { int(v) }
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
		if depth != 0 {
			return error('unterminated JSON container at offset ${j.p}')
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

fn bpe_err_expected_colon(key string) IError {
	return error('expected : after key ${key}')
}

fn bpe_err_added_id_oob(tok_id int, tok_str string) IError {
	return error('added_token id ${tok_id} out of bounds [0, ${max_tokenizer_id}] for token "${tok_str}"')
}

fn bpe_err_added_cap() IError {
	return error('added_tokens entry count exceeds cap (${max_tokenizer_vocab_entries})')
}

fn bpe_err_dup_added_id(tok_id int, tok_str string, prev_tok string) IError {
	return error('duplicate added_token id ${tok_id} for "${tok_str}" (already used by "${prev_tok}")')
}

fn bpe_err_conflict_added_id(tok_str string, prev_id u32, uid u32) IError {
	return error('conflicting added_token ids for "${tok_str}": ${prev_id} vs ${uid}')
}

fn bpe_err_vocab_id_oob(vid int, vk string) IError {
	return error('vocab token id ${vid} out of bounds [0, ${max_tokenizer_id}] for token "${vk}"')
}

fn bpe_err_vocab_cap() IError {
	return error('vocab entry count exceeds cap (${max_tokenizer_vocab_entries})')
}

fn bpe_err_invalid_section_json(section string, err IError) IError {
	return error('tokenizer.json invalid ${section} JSON: ${err}')
}

fn bpe_err_added_vocab_collision(atok string, aid u32, vtok string) IError {
	return error('added_token "${atok}" id ${aid} collides with vocab token "${vtok}"')
}

fn bpe_err_added_vocab_conflict(atok string, aid u32, vid u32) IError {
	return error('added_token "${atok}" id ${aid} conflicts with vocab id ${vid}')
}

pub fn load_bpe_tokenizer(path string) !BpeTokenizer {
	if os.is_dir(path) {
		tok_json := os.join_path(path, 'tokenizer.json')
		if os.is_file(tok_json) {
			return load_bpe_tokenizer(tok_json)
		}
		tekken_json := os.join_path(path, 'tekken.json')
		if os.is_file(tekken_json) {
			return load_tekken_as_bpe(tekken_json)
		}
		return error('no tokenizer.json or tekken.json found in ${path}')
	}
	if path.ends_with('tekken.json') && os.is_file(path) {
		return load_tekken_as_bpe(path)
	}
	if !os.is_file(path) && os.file_name(path) == 'tokenizer.json' {
		tekken_fallback := os.join_path(os.dir(path), 'tekken.json')
		if os.is_file(tekken_fallback) {
			return load_tekken_as_bpe(tekken_fallback)
		}
	}
	check_tokenizer_file_size(path)!
	txt := os.read_file(path)!
	mut j := TokJsonScanner{ s: txt }
	j.skip_ws()
	if j.p >= j.s.len || j.s[j.p] != `{` {
		return error('tokenizer.json root is not an object')
	}
	j.p++

	mut vocab := map[string]u32{}
	mut merge_list := []string{}
	mut merge_pair := []string{cap: 2}
	mut added := map[string]u32{}
	mut added_id_to_tok := map[u32]string{}
	mut added_specs := []AddedTokenSpec{}
	mut has_strip_spec := false
	mut ignore_merges := false
	mut end_of_word_suffix := ''
	mut lowercase_normalizer := false
	mut collapse_ws_normalizer := false
	mut clip_pretokenizer := false
	mut saw_vocab := false

	for {
		j.skip_ws()
		if j.p >= j.s.len {
			return error('unexpected EOF in tokenizer.json object')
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
			return bpe_err_expected_colon(key)
		}
		j.p++
		if key == 'added_tokens' {
			j.skip_ws()
			if j.p < j.s.len && j.s[j.p] == `[` {
				j.p++
				for {
					j.skip_ws()
					if j.p >= j.s.len {
						return error('unexpected EOF in tokenizer.json added_tokens array')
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
						mut has_tok_id := false
						mut tok_lstrip := false
						mut tok_rstrip := false
						for {
							j.skip_ws()
							if j.p >= j.s.len {
								return error('unexpected EOF in tokenizer.json added_tokens object')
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
							if j.p < j.s.len && j.s[j.p] == `:` { j.p++ }
							if ak == 'content' {
								tok_str = j.read_str()!
							} else if ak == 'id' {
								tok_id = j.read_int()!
								has_tok_id = true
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
						if tok_str.len > 0 && has_tok_id {
							if tok_id < 0 || tok_id > max_tokenizer_id {
								return bpe_err_added_id_oob(tok_id, tok_str)
							}
							if tok_str !in added && added.len >= max_tokenizer_vocab_entries {
								return bpe_err_added_cap()
							}
							uid := u32(tok_id)
							if prev_tok := added_id_to_tok[uid] {
								if prev_tok != tok_str {
									return bpe_err_dup_added_id(tok_id, tok_str, prev_tok)
								}
							}
							if prev_id := added[tok_str] {
								if prev_id != uid {
									return bpe_err_conflict_added_id(tok_str, prev_id, uid)
								}
							}
							added[tok_str] = uid
							added_id_to_tok[uid] = tok_str
							if tok_lstrip || tok_rstrip {
								has_strip_spec = true
							}
							added_specs << AddedTokenSpec{
								content: tok_str
								id:      uid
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
				if j.p >= j.s.len {
					return error('unexpected EOF in tokenizer.json model object')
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
						if j.p >= j.s.len {
							return error('unexpected EOF in tokenizer.json model.vocab object')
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
						if j.p < j.s.len && j.s[j.p] == `:` { j.p++ }
						vid := j.read_int()!
						if vid < 0 || vid > max_tokenizer_id {
							return bpe_err_vocab_id_oob(vid, vk)
						}
						if vocab.len >= max_tokenizer_vocab_entries {
							return bpe_err_vocab_cap()
						}
						vocab[vk] = u32(vid)
					}
				} else if mk == 'merges' {
					j.skip_ws()
					if j.p < j.s.len && j.s[j.p] == `[` {
						j.p++
						for {
							j.skip_ws()
							if j.p >= j.s.len {
								return error('unexpected EOF in tokenizer.json model.merges array')
							}
							if j.s[j.p] == `]` {
								j.p++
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
								merge_pair.clear()
								for {
									j.skip_ws()
									if j.p >= j.s.len {
										return error('unexpected EOF in tokenizer.json model.merges pair')
									}
									if j.s[j.p] == `]` {
										j.p++
										break
									}
									if j.s[j.p] == `,` {
										j.p++
										continue
									}
									merge_pair << j.read_str()!
								}
								if merge_pair.len >= 2 {
									merge_list << merge_pair[0] + ' ' + merge_pair[1]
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
				} else if mk == 'end_of_word_suffix' {
					j.skip_ws()
					if j.p < j.s.len && j.s[j.p] == `"` {
						end_of_word_suffix = j.read_str()!
					} else {
						j.skip_val()!
					}
				} else {
					j.skip_val()!
				}
			}
		} else if key == 'normalizer' {
			j.skip_ws()
			start := j.p
			j.skip_val()!
			slice := j.s[start..j.p]
			if slice != 'null' {
				raw := json2.decode[json2.Any](slice) or {
					return bpe_err_invalid_section_json('normalizer', err)
				}
				lowercase_normalizer, collapse_ws_normalizer = detect_clip_normalizer(raw)
			}
		} else if key == 'pre_tokenizer' {
			j.skip_ws()
			start := j.p
			j.skip_val()!
			slice := j.s[start..j.p]
			if slice != 'null' {
				raw := json2.decode[json2.Any](slice) or {
					return bpe_err_invalid_section_json('pre_tokenizer', err)
				}
				clip_pretokenizer = detect_clip_pretokenizer(raw)
			}
		} else {
			j.skip_val()!
		}
	}
	if !saw_vocab {
		return error('tokenizer.json missing model.vocab')
	}
	mut vocab_id_to_tok := map[u32]string{}
	for vtok, vid in vocab {
		vocab_id_to_tok[vid] = vtok
	}
	for atok, aid in added {
		if vtok := vocab_id_to_tok[aid] {
			if vtok != atok {
				return bpe_err_added_vocab_collision(atok, aid, vtok)
			}
		}
		if vid := vocab[atok] {
			if vid != aid {
				return bpe_err_added_vocab_conflict(atok, aid, vid)
			}
		}
	}
	mut tok := new_bpe_tokenizer(vocab, merge_list, added)
	if has_strip_spec {
		tok.added_specs = added_specs
		for sp in tok.added_specs {
			mut flags := u8(0)
			if sp.lstrip {
				flags |= u8(1)
			}
			if sp.rstrip {
				flags |= u8(2)
			}
			if flags != 0 {
				tok.added_strip_by_id[sp.id] = flags
			}
		}
	}
	tok.ignore_merges = ignore_merges
	tok.end_of_word_suffix = end_of_word_suffix
	tok.lowercase_normalizer = lowercase_normalizer
	tok.collapse_ws_normalizer = collapse_ws_normalizer
	tok.clip_pretokenizer = clip_pretokenizer
	if end_of_word_suffix.len > 0 {
		tok.build_eow_tables()
		tok.build_decode_arena()
	}
	return tok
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
	if !os.is_file(cfg_path) {
		return GenerationDefaults{}
	}
	cfg_sz := os.file_size(cfg_path)
	if cfg_sz > u64(16 * 1024 * 1024) {
		eprintln('[tokenizer] warning: generation_config.json exceeds 16 MiB cap: ${cfg_path}')
		return GenerationDefaults{}
	}
	txt := os.read_file(cfg_path) or {
		eprintln('[tokenizer] warning: failed to read ${cfg_path}: ${err}')
		return GenerationDefaults{}
	}
	raw := json2.decode[json2.Any](txt) or {
		eprintln('[tokenizer] warning: invalid JSON in ${cfg_path}: ${err}')
		return GenerationDefaults{}
	}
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
