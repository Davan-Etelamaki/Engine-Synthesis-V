module storage

import crypto.rand
import encoding.hex
import math
import os
import strings
import sync
import time
import x.json2

const memory_keywords = [
	'retrieve_stored_message',
	'search_stored_messages',
	'store_memory',
	'msg_store',
	'search_memory',
	'search_stored',
	'find_stored',
	'retrieve_stored',
	'save_memory',
	'recall_memory',
]

pub struct MemoryRecord {
pub mut:
	storage_key     string
	content         string
	title           string
	tags            []string
	conversation_id string
	record_type     string
	role            string
	stored_at       string
	stored_unix     i64
	accessed_unix   i64
	access_count    int
	ttl_sec         i64
	deleted         bool
	metadata        map[string]string
}

pub struct MemoryFilter {
pub mut:
	conversation_id string
	tag             string
	record_type     string
}

@[heap]
pub struct NativeMemoryStore {
pub mut:
	default_ttl_sec i64 = 86400
	max_entries     int = 10000
	max_bytes       i64 = 67108864
mut:
	mu         sync.RwMutex
	data_dir   string
	wal_path   string
	hot        map[string]MemoryRecord
	hot_bytes  i64
	offset_map map[string]i64
	wal_size   i64
}

pub fn new_native_memory_store(data_dir string) !&NativeMemoryStore {
	mut s := &NativeMemoryStore{
		data_dir: data_dir
		hot: map[string]MemoryRecord{}
		offset_map: map[string]i64{}
	}
	if data_dir != '' {
		os.mkdir_all(data_dir)!
		s.wal_path = os.join_path(data_dir, 'memories.jsonl')
		if os.exists(s.wal_path) {
			s.replay_wal_locked()!
		}
	}
	return s
}

pub fn (mut s NativeMemoryStore) store(rec MemoryRecord) !string {
	s.mu.lock()
	defer {
		s.mu.unlock()
	}
	key := validate_storage_key(rec.storage_key)!
	now := time.utc()
	now_unix := now.unix()
	mut r := rec
	r.storage_key = key
	r.conversation_id = sanitize_conversation_id(r.conversation_id)
	if r.record_type == '' {
		r.record_type = 'memory'
	}
	if r.stored_unix <= 0 {
		r.stored_unix = now_unix
	}
	if r.stored_at == '' {
		r.stored_at = format_iso8601_utc(now)
	}
	if r.accessed_unix <= 0 {
		r.accessed_unix = now_unix
	}
	if r.ttl_sec <= 0 {
		r.ttl_sec = s.default_ttl_sec
	}
	r.deleted = false

	if s.wal_path != '' {
		offset := s.append_wal_locked(r)!
		s.offset_map[key] = offset
	}
	s.put_hot_locked(r)
	s.evict_hot_locked()
	return key
}

pub fn (mut s NativeMemoryStore) retrieve(storage_key string) ?MemoryRecord {
	validate_storage_key(storage_key) or { return none }
	s.mu.lock()
	defer {
		s.mu.unlock()
	}
	now_unix := time.utc().unix()
	candidates := candidate_keys(storage_key)
	for key in candidates {
		if key in s.hot {
			mut rec := s.hot[key]
			if rec.deleted || is_expired(rec, now_unix) {
				continue
			}
			rec.accessed_unix = now_unix
			rec.access_count += 1
			s.hot[key] = rec
			return rec
		}
		if key in s.offset_map && s.wal_path != '' {
			offset := s.offset_map[key]
			mut rec := s.read_wal_at_locked(offset) or { continue }
			if rec.deleted || is_expired(rec, now_unix) {
				continue
			}
			rec.accessed_unix = now_unix
			rec.access_count += 1
			s.put_hot_locked(rec)
			s.evict_hot_locked()
			return rec
		}
	}
	return none
}

pub fn (mut s NativeMemoryStore) delete(storage_key string) bool {
	validate_storage_key(storage_key) or { return false }
	s.mu.lock()
	defer {
		s.mu.unlock()
	}
	candidates := candidate_keys(storage_key)
	for key in candidates {
		in_hot := key in s.hot
		in_cold := key in s.offset_map
		if in_hot || in_cold {
			if in_hot {
				s.hot_bytes -= estimate_record_bytes(s.hot[key])
				if s.hot_bytes < 0 {
					s.hot_bytes = 0
				}
				s.hot.delete(key)
			}
			if in_cold {
				s.offset_map.delete(key)
			}
			if s.wal_path != '' {
				tombstone := MemoryRecord{
					storage_key: key
					stored_unix: time.utc().unix()
					deleted: true
				}
				s.append_wal_locked(tombstone) or {}
			}
			return true
		}
	}
	return false
}

pub fn (mut s NativeMemoryStore) cleanup_expired(dry_run bool) int {
	s.mu.lock()
	defer {
		s.mu.unlock()
	}
	now_unix := time.utc().unix()
	all_recs := s.collect_all_records_locked()
	mut expired_keys := []string{}
	for rec in all_recs {
		if !rec.deleted && is_expired(rec, now_unix) {
			expired_keys << rec.storage_key
		}
	}
	if !dry_run {
		for key in expired_keys {
			if key in s.hot {
				s.hot_bytes -= estimate_record_bytes(s.hot[key])
				if s.hot_bytes < 0 {
					s.hot_bytes = 0
				}
				s.hot.delete(key)
			}
			if key in s.offset_map {
				s.offset_map.delete(key)
			}
			if s.wal_path != '' {
				tombstone := MemoryRecord{
					storage_key: key
					stored_unix: now_unix
					deleted: true
				}
				s.append_wal_locked(tombstone) or {}
			}
		}
	}
	return expired_keys.len
}

pub fn (mut s NativeMemoryStore) compact() !int {
	s.mu.lock()
	defer {
		s.mu.unlock()
	}
	if s.wal_path == '' {
		return 0
	}
	now_unix := time.utc().unix()
	all_recs := s.collect_all_records_locked()
	tmp_path := '${s.wal_path}.compact.tmp'
	mut f := os.create(tmp_path)!
	mut new_offsets := map[string]i64{}
	mut cur_offset := i64(0)
	mut kept := 0
	for rec in all_recs {
		if rec.deleted || is_expired(rec, now_unix) {
			continue
		}
		line := json2.encode(rec) + '\n'
		f.write_string(line)!
		new_offsets[rec.storage_key] = cur_offset
		cur_offset += i64(line.len)
		kept += 1
	}
	f.close()
	os.mv(tmp_path, s.wal_path)!
	s.offset_map = new_offsets.move()
	s.wal_size = cur_offset
	return kept
}

struct ScoredRecord {
	idx           int
	bm25          f64
	trigram       f64
	rrf           f64
	stored_unix   i64
	storage_key   string
}

pub fn (mut s NativeMemoryStore) search(query string, filter MemoryFilter, limit int) []MemoryRecord {
	s.mu.rlock()
	defer {
		s.mu.runlock()
	}
	lim := if limit <= 0 { 10 } else { limit }
	q_trimmed := query.trim_space()
	if q_trimmed.len == 0 {
		return []MemoryRecord{}
	}
	now_unix := time.utc().unix()
	candidates := s.collect_filtered_live_locked(filter, now_unix)
	if candidates.len == 0 {
		return []MemoryRecord{}
	}

	// Short query fallback: case-insensitive substring match
	if q_trimmed.len < 3 {
		q_low := q_trimmed.to_lower()
		mut matched := []MemoryRecord{}
		for rec in candidates {
			doc_text := build_doc_text(rec).to_lower()
			if doc_text.contains(q_low) {
				matched << rec
			}
		}
		matched.sort(a.stored_unix > b.stored_unix)
		if matched.len > lim {
			return matched[..lim]
		}
		return matched
	}

	// Tokenize query & extract query 3-grams
	q_tokens := tokenize_ascii(q_trimmed)
	q_trigrams := extract_trigrams(q_trimmed.to_lower())
	n_docs := candidates.len

	mut doc_texts := []string{cap: n_docs}
	mut doc_tokens := [][]string{cap: n_docs}
	mut total_len := 0
	for rec in candidates {
		dt := build_doc_text(rec).to_lower()
		doc_texts << dt
		toks := tokenize_ascii(dt)
		total_len += toks.len
		doc_tokens << toks
	}
	avgdl := if n_docs > 0 && total_len > 0 { f64(total_len) / f64(n_docs) } else { 1.0 }

	// Document frequency for each unique query token
	mut unique_q_tokens := []string{}
	mut q_seen := map[string]bool{}
	for qt in q_tokens {
		if qt !in q_seen {
			q_seen[qt] = true
			unique_q_tokens << qt
		}
	}
	mut df := map[string]int{}
	for toks in doc_tokens {
		mut doc_seen := map[string]bool{}
		for t in toks {
			if t in q_seen && t !in doc_seen {
				doc_seen[t] = true
				df[t] = df[t] + 1
			}
		}
	}

	// Compute BM25 (k1=1.2, b=0.75) and character 3-gram overlap
	k1 := 1.2
	b_param := 0.75
	mut bm25_scores := []f64{len: n_docs}
	mut tri_scores := []f64{len: n_docs}

	for i in 0 .. n_docs {
		// BM25
		if unique_q_tokens.len > 0 {
			toks := doc_tokens[i]
			dl := f64(toks.len)
			mut tf := map[string]int{}
			for t in toks {
				if t in q_seen {
					tf[t] = tf[t] + 1
				}
			}
			mut score := 0.0
			for qt in unique_q_tokens {
				freq := tf[qt]
				if freq == 0 {
					continue
				}
				doc_freq := f64(df[qt])
				idf := math.log((f64(n_docs) - doc_freq + 0.5) / (doc_freq + 0.5) + 1.0)
				num := f64(freq) * (k1 + 1.0)
				den := f64(freq) + k1 * (1.0 - b_param + b_param * (dl / avgdl))
				score += idf * (num / den)
			}
			bm25_scores[i] = score
		}

		// Character 3-gram overlap
		if q_trigrams.len > 0 {
			dt := doc_texts[i]
			mut hits := 0
			for tri in q_trigrams {
				if dt.contains(tri) {
					hits += 1
				}
			}
			tri_scores[i] = f64(hits) / f64(q_trigrams.len)
		}
	}

	// Collect matched indices
	mut matched_indices := []int{}
	for i in 0 .. n_docs {
		if bm25_scores[i] > 0.0 || tri_scores[i] > 0.0 {
			matched_indices << i
		}
	}
	if matched_indices.len == 0 {
		return []MemoryRecord{}
	}

	// Compute 1-based ranks for BM25 and trigram
	mut bm25_order := matched_indices.clone()
	bm25_order.sort_with_compare(fn [bm25_scores] (a &int, b &int) int {
		sa := bm25_scores[*a]
		sb := bm25_scores[*b]
		if sa > sb {
			return -1
		}
		if sa < sb {
			return 1
		}
		return 0
	})
	mut bm25_rank := map[int]int{}
	for rank_idx, doc_idx in bm25_order {
		bm25_rank[doc_idx] = rank_idx + 1
	}

	mut tri_order := matched_indices.clone()
	tri_order.sort_with_compare(fn [tri_scores] (a &int, b &int) int {
		sa := tri_scores[*a]
		sb := tri_scores[*b]
		if sa > sb {
			return -1
		}
		if sa < sb {
			return 1
		}
		return 0
	})
	mut tri_rank := map[int]int{}
	for rank_idx, doc_idx in tri_order {
		tri_rank[doc_idx] = rank_idx + 1
	}

	// RRF fusion with mild recency/access boost
	mut scored := []ScoredRecord{cap: matched_indices.len}
	for idx in matched_indices {
		rec := candidates[idx]
		mut rrf := 0.0
		if bm25_scores[idx] > 0.0 {
			rrf += 1.0 / (60.0 + f64(bm25_rank[idx]))
		}
		if tri_scores[idx] > 0.0 {
			rrf += 1.0 / (60.0 + f64(tri_rank[idx]))
		}
		age_days := math.max(0.0, f64(now_unix - rec.stored_unix) / 86400.0)
		recency_boost := 0.001 / (1.0 + age_days)
		access_boost := 0.0005 * math.log1p(f64(rec.access_count))
		scored << ScoredRecord{
			idx: idx
			bm25: bm25_scores[idx]
			trigram: tri_scores[idx]
			rrf: rrf + recency_boost + access_boost
			stored_unix: rec.stored_unix
			storage_key: rec.storage_key
		}
	}

	scored.sort_with_compare(fn (a &ScoredRecord, b &ScoredRecord) int {
		if a.rrf > b.rrf {
			return -1
		}
		if a.rrf < b.rrf {
			return 1
		}
		if a.stored_unix > b.stored_unix {
			return -1
		}
		if a.stored_unix < b.stored_unix {
			return 1
		}
		return 0
	})

	out_len := if scored.len > lim { lim } else { scored.len }
	mut out := []MemoryRecord{cap: out_len}
	for i in 0 .. out_len {
		out << candidates[scored[i].idx]
	}
	return out
}

pub fn (mut s NativeMemoryStore) list(filter MemoryFilter, limit int) []MemoryRecord {
	s.mu.rlock()
	defer {
		s.mu.runlock()
	}
	now_unix := time.utc().unix()
	mut res := s.collect_filtered_live_locked(filter, now_unix)
	res.sort_with_compare(fn (a &MemoryRecord, b &MemoryRecord) int {
		if a.stored_unix > b.stored_unix {
			return -1
		}
		if a.stored_unix < b.stored_unix {
			return 1
		}
		if a.storage_key > b.storage_key {
			return -1
		}
		if a.storage_key < b.storage_key {
			return 1
		}
		return 0
	})
	if limit > 0 && res.len > limit {
		return res[..limit]
	}
	return res
}

pub fn (mut s NativeMemoryStore) execute_memory_tool(name string, args_json string, conv_id string) string {
	args := parse_tool_args(args_json)
	match name {
		'retrieve_stored_message' {
			storage_key := get_str_arg(args, 'storage_key')
			if storage_key == '' {
				return '{"success":false,"error":"storage_key is required"}'
			}
			rec := s.retrieve(storage_key) or {
				return '{"success":false,"error":"no stored message for key \'${escape_json_str(storage_key)}\'"}'
			}
			return '{"success":true,"storage_key":"${escape_json_str(rec.storage_key)}","content":"${escape_json_str(rec.content)}","metadata":${encode_record_metadata_json(rec)}}'
		}
		'search_stored_messages' {
			query := get_str_arg(args, 'query')
			filter_conv := get_str_arg(args, 'conversation_id')
			raw_limit := get_int_arg(args, 'limit', 10)
			lim := clamp_int(raw_limit, 1, 50)
			matches := s.search(query, MemoryFilter{
				conversation_id: filter_conv
			}, lim)
			mut sb := strings.new_builder(256)
			sb.write_string('{"success":true,"count":${matches.len},"results":[')
			for i, rec in matches {
				if i > 0 {
					sb.write_u8(`,`)
				}
				snippet := if rec.content.len > 300 { rec.content[..300] } else { rec.content }
				sb.write_string('{"storage_key":"${escape_json_str(rec.storage_key)}","snippet":"${escape_json_str(snippet)}","metadata":${encode_record_metadata_json(rec)}}')
			}
			sb.write_string(']}')
			return sb.str()
		}
		'store_memory' {
			content := get_str_arg(args, 'content')
			if content.trim_space().len == 0 {
				return '{"success":false,"error":"content cannot be empty"}'
			}
			mut title := get_str_arg(args, 'title')
			if title.trim_space().len == 0 {
				title_len := if content.len < 60 { content.len } else { 60 }
				title = content[..title_len]
			}
			tags := get_str_array_arg(args, 'tags')
			key := 'memory_' + random_hex_12()
			rec := MemoryRecord{
				storage_key: key
				content: content
				title: title
				tags: tags
				conversation_id: conv_id
				record_type: 'memory'
			}
			stored_key := s.store(rec) or {
				return '{"success":false,"error":"${escape_json_str(err.msg())}"}'
			}
			return '{"success":true,"storage_key":"${escape_json_str(stored_key)}","message":"Memory stored."}'
		}
		'list_memories' {
			filter_conv := get_str_arg(args, 'conversation_id')
			filter_tag := get_str_arg(args, 'tag')
			raw_limit := get_int_arg(args, 'limit', 20)
			lim := clamp_int(raw_limit, 1, 100)
			matches := s.list(MemoryFilter{
				conversation_id: filter_conv
				tag: filter_tag
			}, lim)
			mut sb := strings.new_builder(256)
			sb.write_string('{"success":true,"count":${matches.len},"results":[')
			for i, rec in matches {
				if i > 0 {
					sb.write_u8(`,`)
				}
				snippet := if rec.content.len > 300 { rec.content[..300] } else { rec.content }
				sb.write_string('{"storage_key":"${escape_json_str(rec.storage_key)}","title":"${escape_json_str(rec.title)}","snippet":"${escape_json_str(snippet)}","stored_at":"${escape_json_str(rec.stored_at)}","metadata":${encode_record_metadata_json(rec)}}')
			}
			sb.write_string(']}')
			return sb.str()
		}
		'delete_memory' {
			storage_key := get_str_arg(args, 'storage_key')
			if storage_key == '' {
				return '{"success":false,"error":"storage_key is required"}'
			}
			deleted := s.delete(storage_key)
			del_str := if deleted { 'true' } else { 'false' }
			return '{"success":true,"storage_key":"${escape_json_str(storage_key)}","deleted":${del_str}}'
		}
		else {
			return '{"success":false,"error":"unknown memory tool: ${escape_json_str(name)}"}'
		}
	}
}

pub fn has_memory_tool_name(tool_names []string) bool {
	for raw in tool_names {
		lower := raw.to_lower()
		if lower.len == 0 {
			continue
		}
		for kw in memory_keywords {
			if lower.contains(kw) {
				return true
			}
		}
	}
	return false
}

// --- Internal helpers ---

fn sanitize_conversation_id(conv_id string) string {
	if conv_id.len == 0 {
		return 'unknown'
	}
	max_len := if conv_id.len > 200 { 200 } else { conv_id.len }
	mut sb := strings.new_builder(max_len)
	for i in 0 .. max_len {
		ch := conv_id[i]
		if (ch >= `A` && ch <= `Z`) || (ch >= `a` && ch <= `z`) || (ch >= `0` && ch <= `9`)
			|| ch == `_` || ch == `-` {
			sb.write_u8(ch)
		} else {
			sb.write_u8(`_`)
		}
	}
	res := sb.str()
	if res.len == 0 {
		return 'unknown'
	}
	return res
}

fn validate_storage_key(key string) !string {
	if key.len == 0 {
		return error('storage_key cannot be empty')
	}
	if key.starts_with('/') {
		return error('storage_key cannot start with /')
	}
	if key.contains('..') {
		return error('storage_key cannot contain ..')
	}
	for b in key.bytes() {
		if b == 0 {
			return error('storage_key cannot contain null byte')
		}
	}
	return key
}

fn candidate_keys(storage_key string) []string {
	if storage_key.starts_with('msg:') {
		return [storage_key]
	}
	return [storage_key, 'msg:' + storage_key]
}

fn is_expired(rec MemoryRecord, now_unix i64) bool {
	return rec.ttl_sec > 0 && rec.stored_unix > 0 && now_unix >= rec.stored_unix + rec.ttl_sec
}

fn format_iso8601_utc(t time.Time) string {
	return '${t.year:04d}-${t.month:02d}-${t.day:02d}T${t.hour:02d}:${t.minute:02d}:${t.second:02d}Z'
}

fn estimate_record_bytes(rec MemoryRecord) i64 {
	mut total := i64(128) + i64(rec.storage_key.len) + i64(rec.content.len) + i64(rec.title.len)
		+ i64(rec.conversation_id.len) + i64(rec.record_type.len) + i64(rec.role.len)
		+ i64(rec.stored_at.len)
	for t in rec.tags {
		total += i64(t.len) + 16
	}
	for k, v in rec.metadata {
		total += i64(k.len) + i64(v.len) + 32
	}
	return total
}

fn (mut s NativeMemoryStore) put_hot_locked(rec MemoryRecord) {
	if rec.storage_key in s.hot {
		s.hot_bytes -= estimate_record_bytes(s.hot[rec.storage_key])
		if s.hot_bytes < 0 {
			s.hot_bytes = 0
		}
	}
	s.hot[rec.storage_key] = rec
	s.hot_bytes += estimate_record_bytes(rec)
}

fn (mut s NativeMemoryStore) evict_hot_locked() {
	for s.hot.len > s.max_entries || (s.max_bytes > 0 && s.hot_bytes > s.max_bytes && s.hot.len > 1) {
		mut victim_key := ''
		mut oldest_access := i64(0)
		mut oldest_stored := i64(0)
		mut first := true
		for k, v in s.hot {
			if first || v.accessed_unix < oldest_access
				|| (v.accessed_unix == oldest_access && v.stored_unix < oldest_stored) {
				first = false
				victim_key = k
				oldest_access = v.accessed_unix
				oldest_stored = v.stored_unix
			}
		}
		if victim_key == '' {
			break
		}
		s.hot_bytes -= estimate_record_bytes(s.hot[victim_key])
		if s.hot_bytes < 0 {
			s.hot_bytes = 0
		}
		s.hot.delete(victim_key)
	}
}

fn (mut s NativeMemoryStore) append_wal_locked(rec MemoryRecord) !i64 {
	line := json2.encode(rec) + '\n'
	offset := s.wal_size
	mut f := os.open_append(s.wal_path)!
	defer {
		f.close()
	}
	f.write_string(line)!
	s.wal_size += i64(line.len)
	return offset
}

fn (s &NativeMemoryStore) read_wal_at_locked(offset i64) !MemoryRecord {
	mut f := os.open(s.wal_path)!
	defer {
		f.close()
	}
	f.seek(offset, .start)!
	mut buf := []u8{len: 4096}
	mut line_bytes := []u8{}
	for {
		n := f.read(mut buf) or { break }
		if n <= 0 {
			break
		}
		mut found_nl := false
		for i in 0 .. n {
			if buf[i] == `\n` {
				found_nl = true
				break
			}
			line_bytes << buf[i]
		}
		if found_nl {
			break
		}
	}
	if line_bytes.len == 0 {
		return error('empty WAL record at offset ${offset}')
	}
	return json2.decode[MemoryRecord](line_bytes.bytestr())!
}

fn (mut s NativeMemoryStore) replay_wal_locked() ! {
	raw := os.read_file(s.wal_path)!
	s.wal_size = i64(raw.len)
	mut pos := 0
	for pos < raw.len {
		line_start := pos
		mut nl := raw.index_after('\n', pos) or { raw.len }
		line := raw[line_start..nl].trim_space()
		pos = if nl < raw.len { nl + 1 } else { raw.len }
		if line.len == 0 {
			continue
		}
		rec := json2.decode[MemoryRecord](line) or { continue }
		if rec.storage_key == '' {
			continue
		}
		if rec.deleted {
			if rec.storage_key in s.hot {
				s.hot_bytes -= estimate_record_bytes(s.hot[rec.storage_key])
				if s.hot_bytes < 0 {
					s.hot_bytes = 0
				}
				s.hot.delete(rec.storage_key)
			}
			s.offset_map.delete(rec.storage_key)
		} else {
			s.offset_map[rec.storage_key] = i64(line_start)
			s.put_hot_locked(rec)
			s.evict_hot_locked()
		}
	}
}

fn (s &NativeMemoryStore) collect_all_records_locked() []MemoryRecord {
	mut out := []MemoryRecord{cap: s.hot.len + s.offset_map.len}
	mut seen := map[string]bool{}
	for k, v in s.hot {
		seen[k] = true
		out << v
	}
	if s.wal_path != '' {
		for k, off in s.offset_map {
			if k in seen {
				continue
			}
			rec := s.read_wal_at_locked(off) or { continue }
			seen[k] = true
			out << rec
		}
	}
	return out
}

fn (s &NativeMemoryStore) collect_filtered_live_locked(filter MemoryFilter, now_unix i64) []MemoryRecord {
	all := s.collect_all_records_locked()
	mut out := []MemoryRecord{}
	san_conv := if filter.conversation_id != '' {
		sanitize_conversation_id(filter.conversation_id)
	} else {
		''
	}
	for rec in all {
		if rec.deleted || is_expired(rec, now_unix) {
			continue
		}
		if filter.conversation_id != '' && rec.conversation_id != filter.conversation_id
			&& rec.conversation_id != san_conv {
			continue
		}
		if filter.record_type != '' && rec.record_type != filter.record_type {
			continue
		}
		if filter.tag != '' {
			mut has_tag := false
			for t in rec.tags {
				if t == filter.tag {
					has_tag = true
					break
				}
			}
			if !has_tag {
				continue
			}
		}
		out << rec
	}
	return out
}

fn build_doc_text(rec MemoryRecord) string {
	mut sb := strings.new_builder(rec.title.len + rec.content.len + 32)
	if rec.title.len > 0 {
		sb.write_string(rec.title)
		sb.write_u8(` `)
	}
	sb.write_string(rec.content)
	for t in rec.tags {
		sb.write_u8(` `)
		sb.write_string(t)
	}
	return sb.str()
}

fn tokenize_ascii(text string) []string {
	mut tokens := []string{}
	mut cur := strings.new_builder(32)
	for b in text.bytes() {
		if b >= `A` && b <= `Z` {
			cur.write_u8(b + 32)
		} else if (b >= `a` && b <= `z`) || (b >= `0` && b <= `9`) {
			cur.write_u8(b)
		} else if cur.len > 0 {
			tokens << cur.str()
			cur = strings.new_builder(32)
		}
	}
	if cur.len > 0 {
		tokens << cur.str()
	}
	return tokens
}

fn extract_trigrams(text string) []string {
	if text.len < 3 {
		return []string{}
	}
	mut seen := map[string]bool{}
	mut out := []string{}
	for i in 0 .. text.len - 2 {
		tri := text[i..i + 3]
		if tri !in seen {
			seen[tri] = true
			out << tri
		}
	}
	return out
}

fn parse_tool_args(args_json string) map[string]json2.Any {
	trimmed := args_json.trim_space()
	if trimmed.len == 0 {
		return map[string]json2.Any{}
	}
	raw := json2.decode[json2.Any](trimmed) or { return map[string]json2.Any{} }
	return raw.as_map()
}

fn get_str_arg(args map[string]json2.Any, key string) string {
	val := args[key] or { return '' }
	return val.str()
}

fn get_int_arg(args map[string]json2.Any, key string, default_val int) int {
	val := args[key] or { return default_val }
	if val is int {
		return val
	}
	if val is i64 {
		return int(val)
	}
	if val is f64 {
		return int(val)
	}
	if val is string {
		return val.int()
	}
	return default_val
}

fn get_str_array_arg(args map[string]json2.Any, key string) []string {
	val := args[key] or { return []string{} }
	arr := val.as_array()
	mut out := []string{cap: arr.len}
	for item in arr {
		s := item.str().trim_space()
		if s.len > 0 {
			out << s
		}
	}
	return out
}

fn clamp_int(val int, lo int, hi int) int {
	if val < lo {
		return lo
	}
	if val > hi {
		return hi
	}
	return val
}

fn random_hex_12() string {
	b := rand.bytes(6) or {
		now := time.utc().unix_nano()
		mut fallback := []u8{len: 6}
		for i in 0 .. 6 {
			fallback[i] = u8((now >> (i * 8)) & 0xff)
		}
		fallback
	}
	return hex.encode(b)
}

fn escape_json_str(s string) string {
	mut sb := strings.new_builder(s.len + 8)
	for b in s.bytes() {
		match b {
			`"` { sb.write_string('\\"') }
			`\\` { sb.write_string('\\\\') }
			`\n` { sb.write_string('\\n') }
			`\r` { sb.write_string('\\r') }
			`\t` { sb.write_string('\\t') }
			else {
				if b < 0x20 {
					sb.write_string('\\u00${b:02x}')
				} else {
					sb.write_u8(b)
				}
			}
		}
	}
	return sb.str()
}

fn encode_record_metadata_json(rec MemoryRecord) string {
	mut sb := strings.new_builder(128)
	sb.write_u8(`{`)
	mut first := true
	if rec.title.len > 0 {
		sb.write_string('"title":"${escape_json_str(rec.title)}"')
		first = false
	}
	if rec.tags.len > 0 {
		if !first {
			sb.write_u8(`,`)
		}
		sb.write_string('"tags":[')
		for i, t in rec.tags {
			if i > 0 {
				sb.write_u8(`,`)
			}
			sb.write_string('"${escape_json_str(t)}"')
		}
		sb.write_u8(`]`)
		first = false
	}
	if rec.conversation_id.len > 0 {
		if !first {
			sb.write_u8(`,`)
		}
		sb.write_string('"conversation_id":"${escape_json_str(rec.conversation_id)}"')
		first = false
	}
	if rec.record_type.len > 0 {
		if !first {
			sb.write_u8(`,`)
		}
		sb.write_string('"record_type":"${escape_json_str(rec.record_type)}"')
		first = false
	}
	if rec.stored_at.len > 0 {
		if !first {
			sb.write_u8(`,`)
		}
		sb.write_string('"stored_at":"${escape_json_str(rec.stored_at)}"')
		first = false
	}
	for k, v in rec.metadata {
		if k in ['title', 'tags', 'conversation_id', 'record_type', 'stored_at'] {
			continue
		}
		if !first {
			sb.write_u8(`,`)
		}
		sb.write_string('"${escape_json_str(k)}":"${escape_json_str(v)}"')
		first = false
	}
	sb.write_u8(`}`)
	return sb.str()
}
