module tokenizer

import encoding.utf8
import json2
import strings

fn (mut t BpeTokenizer) build_eow_tables() {
	t.eow_byte_id = [256]u32{}
	t.has_eow_byte_id = [256]bool{}
	if t.end_of_word_suffix.len == 0 {
		return
	}
	for b_int := 0; b_int < 256; b_int++ {
		r := gpt2_byte_to_rune[b_int]
		if id := t.vocab[r.str() + t.end_of_word_suffix] {
			t.eow_byte_id[b_int] = id
			t.has_eow_byte_id[b_int] = true
		}
	}
	// Purge non-EOW warm_words populated before end_of_word_suffix was applied.
	t.word_cache.clear()
	t.word_cache_order.clear()
	t.word_cache_head = 0
	t.word_cache_bytes = 0
	t.short_cache.clear()
	t.shared_cache = new_bpe_word_cache()
}

fn (t &BpeTokenizer) normalize_plain_text(text string) string {
	nfc := normalize_nfc_fast(text)
	if !t.lowercase_normalizer && !t.collapse_ws_normalizer {
		return nfc
	}
	return apply_bpe_normalizer(nfc, t.lowercase_normalizer, t.collapse_ws_normalizer)
}

fn apply_bpe_normalizer(text string, lowercase bool, collapse_ws bool) string {
	if text.len == 0 || (!lowercase && !collapse_ws) {
		return text
	}
	mut cur := text
	if collapse_ws {
		mut needs_collapse := false
		mut i := 0
		for i < cur.len {
			r, l := decode_utf8_at(cur, i)
			if is_ws(r) {
				if r != ` ` {
					needs_collapse = true
					break
				}
				if i + l < cur.len {
					r2, _ := decode_utf8_at(cur, i + l)
					if is_ws(r2) {
						needs_collapse = true
						break
					}
				}
			}
			i += l
		}
		if needs_collapse {
			mut sb := strings.new_builder(cur.len)
			mut in_ws := false
			mut pos := 0
			for pos < cur.len {
				r, l := decode_utf8_at(cur, pos)
				if is_ws(r) {
					if !in_ws {
						sb.write_u8(` `)
						in_ws = true
					}
				} else {
					in_ws = false
					sb.write_string(cur[pos..pos + l])
				}
				pos += l
			}
			cur = sb.str()
		}
	}
	if lowercase {
		mut has_upper := false
		for i := 0; i < cur.len; i++ {
			b := cur[i]
			if (b >= `A` && b <= `Z`) || b >= 0x80 {
				has_upper = true
				break
			}
		}
		if has_upper {
			cur = utf8.to_lower(cur)
		}
	}
	return cur
}

// pretokenize_clip_spans scans text for HuggingFace CLIP's Split pre-tokenizer:
// 's|'t|'re|'ve|'m|'ll|'d|[\p{L}]+|[\p{N}]|[^\s\p{L}\p{N}]+
// with behavior="Removed", invert=true (all Unicode whitespace removed).
fn pretokenize_clip_spans(norm string) []ByteSpan {
	n := norm.len
	if n == 0 {
		return []ByteSpan{}
	}
	mut spans := []ByteSpan{cap: n / 4 + 1}
	mut pos := 0
	for pos < n {
		r0, l0 := decode_utf8_at(norm, pos)
		if is_ws(r0) {
			pos += l0
			continue
		}
		// Match contractions first: 's|'t|'re|'ve|'m|'ll|'d
		if r0 == `'` && pos + 1 < n {
			c1 := norm[pos + 1]
			if c1 == `s` || c1 == `t` || c1 == `m` || c1 == `d` {
				spans << ByteSpan{
					start: pos
					end:   pos + 2
				}
				pos += 2
				continue
			}
			if pos + 2 < n {
				c2 := norm[pos + 2]
				if (c1 == `r` && c2 == `e`) || (c1 == `v` && c2 == `e`)
					|| (c1 == `l` && c2 == `l`) {
					spans << ByteSpan{
						start: pos
						end:   pos + 3
					}
					pos += 3
					continue
				}
			}
		}
		// [\p{L}]+
		if is_letter(r0) {
			mut end := pos + l0
			for end < n {
				rn, ln := decode_utf8_at(norm, end)
				if !is_letter(rn) {
					break
				}
				end += ln
			}
			spans << ByteSpan{
				start: pos
				end:   end
			}
			pos = end
			continue
		}
		// [\p{N}] (single Unicode number rune)
		if is_number(r0) {
			spans << ByteSpan{
				start: pos
				end:   pos + l0
			}
			pos += l0
			continue
		}
		// [^\s\p{L}\p{N}]+
		mut end := pos + l0
		for end < n {
			rn, ln := decode_utf8_at(norm, end)
			if is_ws(rn) || is_letter(rn) || is_number(rn) {
				break
			}
			end += ln
		}
		spans << ByteSpan{
			start: pos
			end:   end
		}
		pos = end
	}
	return spans
}

fn detect_clip_normalizer(raw json2.Any) (bool, bool) {
	if raw !is map[string]json2.Any {
		return false, false
	}
	m := raw.as_map()
	typ := (m['type'] or { json2.Any('') }).str()
	if typ == 'Lowercase' {
		return true, false
	}
	if typ == 'Replace' {
		content := (m['content'] or { json2.Any('') }).str()
		if content == ' ' {
			pat := m['pattern'] or { json2.Any('') }
			if pat is map[string]json2.Any {
				pm := pat.as_map()
				rx := (pm['Regex'] or { json2.Any('') }).str()
				if rx == '\\s+' {
					return false, true
				}
			}
		}
		return false, false
	}
	if typ == 'Sequence' {
		norms := m['normalizers'] or { return false, false }
		if norms is []json2.Any {
			mut lc := false
			mut cw := false
			for item in norms.as_array() {
				ilc, icw := detect_clip_normalizer(item)
				lc = lc || ilc
				cw = cw || icw
			}
			return lc, cw
		}
	}
	return false, false
}

fn detect_clip_pretokenizer(raw json2.Any) bool {
	if raw !is map[string]json2.Any {
		return false
	}
	m := raw.as_map()
	typ := (m['type'] or { json2.Any('') }).str()
	if typ == 'Split' {
		behavior := (m['behavior'] or { json2.Any('') }).str()
		invert := (m['invert'] or { json2.Any(false) }).bool()
		if behavior == 'Removed' && invert {
			pat := m['pattern'] or { json2.Any('') }
			if pat is map[string]json2.Any {
				pm := pat.as_map()
				rx := (pm['Regex'] or { json2.Any('') }).str()
				if rx.contains("'s|'t|'re|'ve|'m|'ll|'d") {
					return true
				}
			}
		}
		return false
	}
	if typ == 'Sequence' {
		pts := m['pretokenizers'] or { return false }
		if pts is []json2.Any {
			for item in pts.as_array() {
				if detect_clip_pretokenizer(item) {
					return true
				}
			}
		}
	}
	return false
}
