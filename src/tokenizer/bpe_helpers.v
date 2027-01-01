module tokenizer

import runtime
import strings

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
	t.word_cache_head, t.word_cache_bytes = bpe_word_map_put(mut t.word_cache, mut t.word_cache_order, t.word_cache_head, t.word_cache_bytes, w, ids, bpe_word_cache_max_items, bpe_word_cache_max_bytes)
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
	n_workers := if cpus > 8 {
		8
	} else if cpus > 1 {
		cpus
	} else {
		1
	}
	chunks := split_plain_chunks(norm, n_workers)
	if chunks.len <= 1 {
		return t.encode_plain_serial_normalized(norm)
	}
	mut pool := global_bpe_pool()
	eff_workers := pool.ensure_started(n_workers)
	eff_chunks := if eff_workers < n_workers {
		split_plain_chunks(norm, eff_workers)
	} else {
		chunks
	}
	if eff_chunks.len <= 1 {
		return t.encode_plain_serial_normalized(norm)
	}
	out_ch := chan BpeChunkDone{cap: eff_chunks.len}
	for i, ch in eff_chunks {
		pool.task_ch <- BpeChunkTask{
			tok:    t
			chunk:  ch
			idx:    i
			out_ch: out_ch
		}
	}
	mut parts := [][]u32{len: eff_chunks.len}
	mut total_len := 0
	for _ in 0 .. eff_chunks.len {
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

pub fn (mut t BpeTokenizer) encode(text string) []u32 {
	if text.len == 0 {
		return []u32{}
	}
	if t.has_tekken_native && t.tekken_native != unsafe { nil } {
		return t.tekken_native.encode(text)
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
	return !has_im_start && (has_inst || t.pretokenize_pattern == tekken_v15_pattern)
}

pub fn (t &BpeTokenizer) encode_readonly(text string) []u32 {
	if text.len == 0 {
		return []u32{}
	}
	if t.has_tekken_native && t.tekken_native != unsafe { nil } {
		return t.tekken_native.encode(text)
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
	if t.has_tekken_native && t.tekken_native != unsafe { nil } {
		ids = t.tekken_native.encode_segments(segs)
	} else {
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
	if t.has_tekken_native && t.tekken_native != unsafe { nil } {
		return t.tekken_native.decode(ids, false)
	}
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
