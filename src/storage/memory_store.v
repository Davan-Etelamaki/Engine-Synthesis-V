module storage

import crypto.rand
import encoding.hex
import math
import os
import storage.wal_codec
import strings
import sync
import sys
import time
import x.json2

const memory_store_max_wal_line_bytes = 16 * 1024 * 1024
const memory_store_max_wal_file_bytes = u64(256 * 1024 * 1024)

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
	// key_prefix matches an exact tenant/namespace prefix delimited by '/' (appends '/' if omitted).
	key_prefix string
}

struct RetiredWalFd {
mut:
	fd        int
	in_flight int
}

@[heap]
pub struct NativeMemoryStore {
pub mut:
	default_ttl_sec i64 = 86400
	max_entries     int = 10000
	max_bytes       i64 = 67108864
mut:
	mu                    sync.RwMutex
	compact_mu            &sync.Mutex = sync.new_mutex()
	wal_ref_mu            &sync.Mutex = sync.new_mutex()
	data_dir              string
	wal_path              string
	wal_fd                int = -1
	wal_fd_gen            u64
	wal_fd_in_flight      int
	wal_fd_retired        map[u64]RetiredWalFd
	closed                bool
	compact_delta_replays u64
	hot                   map[string]MemoryRecord
	hot_bytes             i64
	lru_prev              map[string]string
	lru_next              map[string]string
	lru_head              string
	lru_tail              string
	offset_map            map[string]i64
	wal_size              i64
	wal_valve             WalCompactionValve = new_wal_compaction_valve(default_wal_valve_min_growth_bytes, 2, 1)
}

fn checked_close(fd int, label string) {
	if sys.close(fd) != 0 {
		eprintln('[memory_store] close failed for ${label} (fd=${fd}, errno=${sys.last_errno()})')
	}
}

fn checked_chmod(path string, mode u32, label string) {
	if sys.chmod(path, mode) != 0 {
		eprintln('[memory_store] chmod 0o${mode:o} failed for ${label} ${path} (errno=${sys.last_errno()})')
	}
}

pub fn new_native_memory_store(data_dir string) !&NativeMemoryStore {
	mut s := &NativeMemoryStore{
		data_dir:       data_dir
		wal_fd:         -1
		hot:            map[string]MemoryRecord{}
		lru_prev:       map[string]string{}
		lru_next:       map[string]string{}
		offset_map:     map[string]i64{}
		wal_fd_retired: map[u64]RetiredWalFd{}
	}
	if data_dir != '' {
		os.mkdir_all(data_dir)!
		checked_chmod(data_dir, u32(0o700), 'data_dir')
		s.wal_path = os.join_path(data_dir, 'memories.jsonl')
		if os.exists(s.wal_path) {
			checked_chmod(s.wal_path, u32(0o600), 'wal')
			s.replay_wal_locked()!
		}
		s.open_wal_fd_locked()!
	}
	return s
}

fn (mut s NativeMemoryStore) retire_wal_fd_locked() {
	s.wal_ref_mu.@lock()
	if s.wal_fd >= 0 {
		if s.wal_fd_in_flight > 0 {
			s.wal_fd_retired[s.wal_fd_gen] = RetiredWalFd{
				fd:        s.wal_fd
				in_flight: s.wal_fd_in_flight
			}
			s.wal_fd_in_flight = 0
		} else {
			checked_close(s.wal_fd, 'wal')
		}
		s.wal_fd = -1
		s.wal_fd_gen++
	}
	s.wal_ref_mu.unlock()
}

fn (mut s NativeMemoryStore) release_wal_fd_pin(pin_gen u64) {
	s.wal_ref_mu.@lock()
	if pin_gen == s.wal_fd_gen {
		if s.wal_fd_in_flight > 0 {
			s.wal_fd_in_flight--
		}
	} else if mut ret := s.wal_fd_retired[pin_gen] {
		ret.in_flight--
		if ret.in_flight <= 0 {
			checked_close(ret.fd, 'wal_retired')
			s.wal_fd_retired.delete(pin_gen)
		} else {
			s.wal_fd_retired[pin_gen] = ret
		}
	}
	s.wal_ref_mu.unlock()
}

pub fn (mut s NativeMemoryStore) close() {
	s.mu.lock()
	defer {
		s.mu.unlock()
	}
	s.closed = true
	s.retire_wal_fd_locked()
}

fn (mut s NativeMemoryStore) open_wal_fd_locked() ! {
	if s.wal_path == '' {
		return
	}
	s.retire_wal_fd_locked()
	fd := sys.open_mode(s.wal_path,
		sys.o_rdwr | sys.o_creat | sys.o_append | disk_open_safe_flags, u32(0o600))
	if fd < 0 {
		return error('failed to open memory store WAL ${s.wal_path} (errno=${sys.last_errno()})')
	}
	if sys.chmod(s.wal_path, u32(0o600)) != 0 {
		ch_err := sys.last_errno()
		checked_close(fd, 'wal')
		return error('failed to enforce 0600 permissions on memory store WAL ${s.wal_path} (errno=${ch_err})')
	}
	s.wal_ref_mu.@lock()
	s.wal_fd = fd
	s.wal_fd_gen++
	s.wal_fd_in_flight = 0
	s.wal_ref_mu.unlock()
}

pub fn (mut s NativeMemoryStore) store(rec MemoryRecord) !string {
	s.mu.lock()
	key := wal_codec.validate_storage_key(rec.storage_key) or {
		s.mu.unlock()
		return err
	}
	now := time.utc()
	now_unix := now.unix()
	mut r := rec
	r.storage_key = key
	r.conversation_id = wal_codec.sanitize_conversation_id(r.conversation_id)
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

	if s.closed {
		s.mu.unlock()
		return error('memory store is closed')
	}
	if s.wal_path != '' && s.wal_valve.aborted {
		msg := '${wal_valve_abort_code}: ${s.wal_valve.abort_reason}'
		s.mu.unlock()
		return error(msg)
	}
	if s.wal_path != '' && s.wal_valve.writers_paused {
		for _ in 0 .. 2 {
			s.mu.unlock()
			_ = s.compact() or { return err }
			s.mu.lock()
			if s.closed {
				s.mu.unlock()
				return error('memory store is closed')
			}
			if s.wal_valve.aborted {
				msg := '${wal_valve_abort_code}: ${s.wal_valve.abort_reason}'
				s.mu.unlock()
				return error(msg)
			}
			if !s.wal_valve.writers_paused {
				break
			}
		}
		if s.wal_valve.writers_paused {
			msg := '${wal_valve_abort_code}: WAL writers paused pending compaction'
			s.mu.unlock()
			return error(msg)
		}
	}
	if s.wal_path != '' {
		offset := s.append_wal_locked(r) or {
			s.mu.unlock()
			return err
		}
		s.offset_map[key] = offset
	}
	s.put_hot_locked(&r)
	s.evict_hot_locked()
	valve_state := if s.wal_path != '' {
		s.wal_valve.gate_writer(u64(s.wal_size)) or {
			s.mu.unlock()
			return err
		}
	} else {
		WalValveState.normal
	}
	s.mu.unlock()
	if valve_state in [.force_truncate, .pause_writers] {
		purged := s.cleanup_expired(false)
		if purged > 0 {
			eprintln('[memory_store] purged ${purged} expired record(s) before compaction')
		}
		mut compact_failed := false
		mut compact_err := ''
		_ = s.compact() or {
			compact_failed = true
			compact_err = err.msg()
			if valve_state == .pause_writers {
				eprintln('[memory_store] WARN: baseline-relative WAL compaction failed: ${err}')
			}
			0
		}
		if compact_failed || valve_state == .force_truncate {
			s.mu.lock()
			cur_sz := u64(s.wal_size)
			s.wal_valve.record_truncate_result(!compact_failed, cur_sz, cur_sz) or {
				s.mu.unlock()
				return err
			}
			s.mu.unlock()
			if compact_failed {
				return error(compact_err)
			}
		}
	}
	return key
}

pub fn (mut s NativeMemoryStore) retrieve(storage_key string) ?MemoryRecord {
	wal_codec.validate_storage_key(storage_key) or {
		eprintln('[memory_store] WARN: retrieve invalid storage key: ${err}')
		return none
	}
	now_unix := time.utc().unix()
	candidates := candidate_keys(storage_key)
	for _ in 0 .. 8 {
		s.mu.rlock()
		mut cold_key := ''
		mut cold_off := i64(-1)
		mut wal_path := ''
		mut wal_fd := -1
		for key in candidates {
			if key in s.hot {
				mut rec := s.hot[key]
				if rec.deleted || is_expired(rec, now_unix) {
					continue
				}
				s.mu.runlock()
				s.mu.lock()
				if cur := s.hot[key] {
					if !cur.deleted && !is_expired(cur, now_unix) {
						mut upd := cur
						upd.accessed_unix = now_unix
						upd.access_count += 1
						s.hot[key] = upd
						s.lru_touch_locked(key)
						s.mu.unlock()
						return upd
					}
				}
				s.mu.unlock()
				return rec
			}
			if key in s.offset_map && s.wal_path != '' {
				cold_key = key
				cold_off = s.offset_map[key]
				wal_path = s.wal_path
				wal_fd = s.wal_fd
				break
			}
		}
		if cold_off < 0 || wal_path == '' {
			s.mu.runlock()
			return none
		}
		mut wal_pin_gen := u64(0)
		mut wal_pinned := false
		s.wal_ref_mu.@lock()
		wal_fd = s.wal_fd
		wal_pin_gen = s.wal_fd_gen
		if wal_fd >= 0 {
			s.wal_fd_in_flight++
			wal_pinned = true
		}
		s.wal_ref_mu.unlock()
		s.mu.runlock()
		mut rec := read_wal_at_unlocked(wal_path, wal_fd, cold_off) or {
			if wal_pinned {
				s.release_wal_fd_pin(wal_pin_gen)
			}
			eprintln('[memory_store] WARN: retrieve read_wal_at_unlocked failed offset=${cold_off}: ${err}')
			return none
		}
		if wal_pinned {
			s.release_wal_fd_pin(wal_pin_gen)
		}
		rec.accessed_unix = now_unix
		rec.access_count += 1
		promote := !rec.deleted && !is_expired(rec, now_unix)
		retry, found := s.commit_cold_retrieve(cold_key, cold_off, wal_pin_gen, now_unix, promote,
			&rec)
		if found != none {
			return found
		}
		if !retry {
			return none
		}
	}
	return none
}

fn (mut s NativeMemoryStore) delete_for_conv(storage_key string, conv_id string) bool {
	wal_codec.validate_storage_key(storage_key) or {
		eprintln('[memory_store] WARN: delete invalid storage key: ${err}')
		return false
	}
	s.mu.lock()
	defer {
		s.mu.unlock()
	}
	candidates := candidate_keys(storage_key)
	mut matched := []string{cap: candidates.len}
	for key in candidates {
		in_hot := key in s.hot
		in_cold := key in s.offset_map
		if !in_hot && !in_cold {
			continue
		}
		if conv_id != '' {
			if rec := s.hot[key] {
				if !record_matches_conv(&rec, conv_id) {
					continue
				}
			} else if off := s.offset_map[key] {
				cold_rec := s.read_wal_at_locked(off) or {
					eprintln('[memory_store] WARN: delete_for_conv read cold failed offset=${off}: ${err}')
					continue
				}
				if !record_matches_conv(&cold_rec, conv_id) {
					continue
				}
			}
		}
		matched << key
	}
	if matched.len == 0 {
		return false
	}
	if s.wal_path != '' {
		now_unix := time.utc().unix()
		mut tombstones := []MemoryRecord{cap: matched.len}
		for key in matched {
			tombstones << MemoryRecord{
				storage_key: key
				stored_unix: now_unix
				deleted:     true
			}
		}
		offs := s.append_wal_batch_locked(tombstones) or {
			eprintln('[memory_store] delete tombstone WAL batch write failed for ${storage_key}: ${err}')
			return false
		}
		if offs.len != tombstones.len {
			eprintln('[memory_store] delete tombstone WAL count mismatch for ${storage_key}: wrote=${offs.len} expected=${tombstones.len}')
			return false
		}
	}
	for key in matched {
		if key in s.hot {
			s.remove_hot_locked(key)
		}
		if key in s.offset_map {
			s.offset_map.delete(key)
		}
	}
	return true
}

pub fn (mut s NativeMemoryStore) delete(storage_key string) bool {
	return s.delete_for_conv(storage_key, '')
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
	if !dry_run && expired_keys.len > 0 {
		if s.wal_path != '' {
			mut tombstones := []MemoryRecord{cap: expired_keys.len}
			for key in expired_keys {
				tombstones << MemoryRecord{
					storage_key: key
					stored_unix: now_unix
					deleted:     true
				}
			}
			offs := s.append_wal_batch_locked(tombstones) or {
				eprintln('[memory_store] cleanup_expired batched tombstone WAL write failed: ${err}')
				return 0
			}
			if offs.len != tombstones.len {
				eprintln('[memory_store] cleanup_expired tombstone WAL count mismatch: wrote=${offs.len} expected=${tombstones.len}')
				return 0
			}
		}
		for key in expired_keys {
			if key in s.hot {
				s.remove_hot_locked(key)
			}
			if key in s.offset_map {
				s.offset_map.delete(key)
			}
		}
	}
	return expired_keys.len
}

pub fn (mut s NativeMemoryStore) compact() !int {
	// Serialize compactions (lock order: compact_mu -> mu -> wal_ref_mu) so delta-WAL replay
	// always reads the exact file snapshotted at snap_wal_size.
	s.compact_mu.@lock()
	defer {
		s.compact_mu.unlock()
	}
	s.mu.rlock()
	wal_path := s.wal_path
	data_dir := s.data_dir
	if s.closed || wal_path == '' {
		s.mu.runlock()
		return 0
	}
	if s.wal_valve.aborted {
		msg := '${wal_valve_abort_code}: ${s.wal_valve.abort_reason}'
		s.mu.runlock()
		return error(msg)
	}
	snap_wal_size := s.wal_size
	now_unix := time.utc().unix()
	all_recs := s.collect_all_records_strict_locked() or {
		s.mu.runlock()
		return err
	}
	s.mu.runlock()

	tmp_path := unique_temp_path('${wal_path}.compact')
	fd := sys.open_mode(tmp_path, sys.o_wronly | sys.o_creat | sys.o_excl | disk_open_safe_flags,
		u32(0o600))
	if fd < 0 {
		return error('failed to open memory store compact tmp ${tmp_path} (errno=${sys.last_errno()})')
	}
	mut close_tmp := true
	mut rm_tmp := true
	defer {
		if close_tmp {
			checked_close(fd, 'compact_tmp')
		}
		if rm_tmp {
			remove_tmp_checked(tmp_path, 'memory_store_compact_tmp')
		}
	}
	mut sb := strings.new_builder(4096)
	mut new_offsets := map[string]i64{}
	mut cur_offset := i64(0)
	for rec in all_recs {
		if rec.deleted || is_expired(rec, now_unix) {
			continue
		}
		line := wal_codec.frame_wal_record(json2.encode(rec))!
		sb.write_string(line)
		new_offsets[rec.storage_key] = cur_offset
		cur_offset += i64(line.len)
	}
	payload := sb.str()
	if payload.len > 0 {
		wn := pwrite_all(fd, payload.str, payload.len, 0)
		if wn != payload.len {
			return error('short write on memory store compact tmp ${tmp_path}: ${wn}/${payload.len}')
		}
		if sys.fdatasync(fd) != 0 && sys.fsync(fd) != 0 {
			return error('fsync failed on memory store compact tmp ${tmp_path} (errno=${sys.last_errno()})')
		}
	}
	// Reacquire write lock, replay any WAL delta appended after snap_wal_size, and swap atomically.
	s.mu.lock()
	defer {
		s.mu.unlock()
	}
	if s.closed {
		return 0
	}
	if s.wal_valve.aborted {
		return error('${wal_valve_abort_code}: ${s.wal_valve.abort_reason}')
	}
	if s.wal_size < snap_wal_size {
		return error('memory store WAL shrank during compact (${s.wal_size} < ${snap_wal_size})')
	}
	mut delta_written := false
	if s.wal_size > snap_wal_size {
		delta := s.read_wal_range_locked(snap_wal_size, s.wal_size)!
		if delta.len > 0 {
			if delta[delta.len - 1] != `\n` {
				return error('incomplete trailing record in memory store WAL delta')
			}
			apply_wal_delta_offsets(delta.bytestr(), cur_offset, mut new_offsets)!
			wn := pwrite_all(fd, delta.data, delta.len, u64(cur_offset))
			if wn != delta.len {
				return error('short write on memory store compact delta ${tmp_path}: ${wn}/${delta.len}')
			}
			cur_offset += i64(delta.len)
			delta_written = true
			s.compact_delta_replays++
		}
	}
	if cur_offset > 0 {
		advise_dontneed(fd, 0, cur_offset, 'memory_store_compact_tmp')
	}
	if delta_written && sys.fdatasync(fd) != 0 && sys.fsync(fd) != 0 {
		return error('fsync failed on memory store compact tmp ${tmp_path} (errno=${sys.last_errno()})')
	}
	close_tmp = false
	if sys.close(fd) != 0 {
		return error('close failed on memory store compact tmp ${tmp_path} (errno=${sys.last_errno()})')
	}
	rm_tmp = false
	return s.finish_compact_swap_locked(tmp_path, wal_path, data_dir, mut new_offsets, cur_offset)
}

fn (s &NativeMemoryStore) read_wal_range_locked(start i64, end i64) ![]u8 {
	total := end - start
	if total <= 0 {
		return []u8{}
	}
	if u64(total) > memory_store_max_wal_file_bytes {
		return error('WAL delta ${total} exceeds cap ${memory_store_max_wal_file_bytes}')
	}
	mut fd := s.wal_fd
	mut opened_tmp := false
	if fd < 0 {
		fd = sys.open(s.wal_path, sys.o_rdonly | disk_open_safe_flags)
		if fd < 0 {
			return error('failed to open WAL ${s.wal_path} for delta read (errno=${sys.last_errno()})')
		}
		opened_tmp = true
	}
	defer {
		if opened_tmp {
			checked_close(fd, 'wal_delta_tmp')
		}
	}
	mut buf := []u8{len: int(total)}
	mut got := 0
	for got < int(total) {
		n := sys.pread(fd, unsafe { voidptr(u64(buf.data) + u64(got)) }, u64(int(total) - got),
			start + i64(got))
		if n < 0 {
			if sys.last_errno() == sys.eintr {
				continue
			}
			return error('pread failed on WAL delta (errno=${sys.last_errno()})')
		}
		if n == 0 {
			return error('unexpected EOF reading WAL delta at ${start + i64(got)}/${end}')
		}
		got += int(n)
	}
	return buf
}

fn apply_wal_delta_offsets(delta_str string, base_offset i64, mut offsets map[string]i64) ! {
	mut pos := 0
	for pos < delta_str.len {
		nl := delta_str.index_after('\n', pos) or { delta_str.len }
		raw_line := delta_str[pos..nl]
		line_start := pos
		pos = if nl < delta_str.len { nl + 1 } else { delta_str.len }
		payload, _ := wal_codec.parse_wal_record_line(raw_line) or {
			return error('corrupt WAL delta frame at offset ${base_offset + i64(line_start)}: ${err}')
		}
		if payload.len == 0 {
			continue
		}
		rec := json2.decode[MemoryRecord](payload) or {
			return error('corrupt WAL delta record at offset ${base_offset + i64(line_start)}: ${err}')
		}
		if rec.storage_key != '' {
			wal_codec.validate_storage_key(rec.storage_key) or {
				return error('invalid storage_key in WAL delta record at offset ${base_offset + i64(line_start)}: ${err}')
			}
			if rec.deleted {
				offsets.delete(rec.storage_key)
			} else {
				offsets[rec.storage_key] = base_offset + i64(line_start)
			}
		}
	}
}

fn (mut s NativeMemoryStore) finish_compact_swap_locked(tmp_path string, wal_path string, data_dir string, mut new_offsets map[string]i64, cur_offset i64) !int {
	os.rename(tmp_path, wal_path) or {
		remove_tmp_checked(tmp_path, 'memory_store_compact_tmp')
		return error('rename failed on memory store compact ${tmp_path} -> ${wal_path}: ${err}')
	}
	checked_chmod(wal_path, u32(0o600), 'wal')
	s.offset_map = new_offsets.move()
	s.wal_size = cur_offset
	s.wal_valve.record_compacted(u64(cur_offset))
	mut dir_sync_failed := false
	mut dir_sync_msg := ''
	fsync_parent_dir(data_dir) or {
		dir_sync_failed = true
		dir_sync_msg = err.msg()
	}
	if !s.closed {
		s.open_wal_fd_locked()!
	}
	if dir_sync_failed {
		return error(dir_sync_msg)
	}
	return s.offset_map.len
}

struct ScoredRecord {
	idx         int
	bm25        f64
	trigram     f64
	rrf         f64
	stored_unix i64
	storage_key string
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
	if q_trimmed.len < 3 {
		q_low := q_trimmed.to_lower()
		mut matched := candidates.filter(build_doc_text(it).to_lower().contains(q_low))
		matched.sort(a.stored_unix > b.stored_unix)
		return if matched.len > lim { matched[..lim] } else { matched }
	}
	q_tokens := wal_codec.tokenize_ascii(q_trimmed)
	q_trigrams := wal_codec.extract_trigrams(q_trimmed.to_lower())
	n_docs := candidates.len
	mut doc_texts := []string{cap: n_docs}
	mut doc_tokens := [][]string{cap: n_docs}
	mut total_len := 0
	for rec in candidates {
		dt := build_doc_text(rec).to_lower()
		toks := wal_codec.tokenize_ascii(dt)
		doc_texts << dt
		doc_tokens << toks
		total_len += toks.len
	}
	avgdl := if n_docs > 0 && total_len > 0 { f64(total_len) / f64(n_docs) } else { 1.0 }
	mut q_seen := map[string]bool{}
	mut unique_q_tokens := []string{}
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
				df[t]++
			}
		}
	}
	// Compute BM25 (k1=1.2, b=0.75) and character 3-gram overlap.
	mut bm25_scores := []f64{len: n_docs}
	mut tri_scores := []f64{len: n_docs}
	for i in 0 .. n_docs {
		if unique_q_tokens.len > 0 {
			toks := doc_tokens[i]
			mut tf := map[string]int{}
			for t in toks {
				if t in q_seen {
					tf[t]++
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
				score += idf * (f64(freq) * 2.2 / (f64(freq) + 1.2 * (0.25 + 0.75 * (f64(toks.len) / avgdl))))
			}
			bm25_scores[i] = score
		}
		if q_trigrams.len > 0 {
			dt := doc_texts[i]
			tri_scores[i] = f64(q_trigrams.filter(dt.contains(it)).len) / f64(q_trigrams.len)
		}
	}
	mut matched_indices := []int{}
	for i in 0 .. n_docs {
		if bm25_scores[i] > 0.0 || tri_scores[i] > 0.0 {
			matched_indices << i
		}
	}
	if matched_indices.len == 0 {
		return []MemoryRecord{}
	}
	bm25_rank := wal_codec.rank_desc(matched_indices, bm25_scores)
	tri_rank := wal_codec.rank_desc(matched_indices, tri_scores)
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
			idx:         idx
			bm25:        bm25_scores[idx]
			trigram:     tri_scores[idx]
			rrf:         rrf + recency_boost + access_boost
			stored_unix: rec.stored_unix
			storage_key: rec.storage_key
		}
	}

	scored.sort_with_compare(fn (a &ScoredRecord, b &ScoredRecord) int {
		if a.rrf != b.rrf {
			return if a.rrf > b.rrf { -1 } else { 1 }
		}
		return if a.stored_unix > b.stored_unix {
			-1
		} else if a.stored_unix < b.stored_unix {
			1
		} else {
			0
		}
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
		if a.stored_unix != b.stored_unix {
			return if a.stored_unix > b.stored_unix { -1 } else { 1 }
		}
		return if a.storage_key > b.storage_key {
			-1
		} else if a.storage_key < b.storage_key {
			1
		} else {
			0
		}
	})
	if limit > 0 && res.len > limit {
		return res[..limit]
	}
	return res
}

fn (mut s NativeMemoryStore) commit_cold_retrieve(cold_key string, cold_off i64, wal_pin_gen u64, now_unix i64, promote bool, rec &MemoryRecord) (bool, ?MemoryRecord) {
	s.mu.lock()
	defer {
		s.mu.unlock()
	}
	s.wal_ref_mu.@lock()
	cur_gen := s.wal_fd_gen
	s.wal_ref_mu.unlock()
	if promote && cur_gen == wal_pin_gen && cold_key in s.offset_map
		&& s.offset_map[cold_key] == cold_off {
		s.put_hot_locked(rec)
		s.evict_hot_locked()
		return false, *rec
	}
	if cur := s.hot[cold_key] {
		if !cur.deleted && !is_expired(cur, now_unix) {
			return false, cur
		}
	}
	return cur_gen != wal_pin_gen && cold_key in s.offset_map, none
}

fn record_matches_conv(rec &MemoryRecord, caller_conv string) bool {
	if caller_conv == '' {
		return true
	}
	san := wal_codec.sanitize_conversation_id(caller_conv)
	return rec.conversation_id == caller_conv || rec.conversation_id == san
}

pub fn (mut s NativeMemoryStore) execute_memory_tool(name string, args_json string, conv_id string) string {
	args := wal_codec.parse_tool_args(args_json)
	match name {
		'retrieve_stored_message' {
			storage_key := wal_codec.get_str_arg(args, 'storage_key')
			if storage_key == '' {
				return '{"success":false,"error":"storage_key is required"}'
			}
			rec := s.retrieve(storage_key) or {
				return '{"success":false,"error":"no stored message for key \'${wal_codec.escape_json_str(storage_key)}\'"}'
			}
			if conv_id != '' && !record_matches_conv(&rec, conv_id) {
				return '{"success":false,"error":"no stored message for key \'${wal_codec.escape_json_str(storage_key)}\'"}'
			}
			return '{"success":true,"storage_key":"${wal_codec.escape_json_str(rec.storage_key)}","content":"${wal_codec.escape_json_str(rec.content)}","metadata":${encode_record_metadata_json(rec)}}'
		}
		'search_stored_messages' {
			filter_conv := if conv_id != '' {
				conv_id
			} else {
				wal_codec.get_str_arg(args, 'conversation_id')
			}
			matches := s.search(wal_codec.get_str_arg(args, 'query'), MemoryFilter{ conversation_id: filter_conv },
				wal_codec.clamp_int(wal_codec.get_int_arg(args, 'limit', 10), 1, 50))
			items := matches.map('{"storage_key":"${wal_codec.escape_json_str(it.storage_key)}","snippet":"${wal_codec.escape_json_str(wal_codec.truncate_utf8_bytes(it.content, 300))}","metadata":${encode_record_metadata_json(it)}}')
			return '{"success":true,"count":${matches.len},"results":[${items.join(',')}]}'
		}
		'store_memory' {
			content := wal_codec.get_str_arg(args, 'content')
			if content.trim_space().len == 0 {
				return '{"success":false,"error":"content cannot be empty"}'
			}
			raw_title := wal_codec.get_str_arg(args, 'title')
			title := if raw_title.trim_space().len == 0 {
				wal_codec.truncate_utf8_bytes(content, 60)
			} else {
				raw_title
			}
			stored_key := s.store(MemoryRecord{
				storage_key:     'memory_' + random_hex_12()
				content:         content
				title:           title
				tags:            wal_codec.get_str_array_arg(args, 'tags')
				conversation_id: conv_id
				record_type:     'memory'
			}) or { return '{"success":false,"error":"${wal_codec.escape_json_str(err.msg())}"}' }
			return '{"success":true,"storage_key":"${wal_codec.escape_json_str(stored_key)}","message":"Memory stored."}'
		}
		'list_memories' {
			filter_conv := if conv_id != '' {
				conv_id
			} else {
				wal_codec.get_str_arg(args, 'conversation_id')
			}
			matches := s.list(MemoryFilter{
				conversation_id: filter_conv
				tag:             wal_codec.get_str_arg(args, 'tag')
			}, wal_codec.clamp_int(wal_codec.get_int_arg(args, 'limit', 20), 1, 100))
			items := matches.map('{"storage_key":"${wal_codec.escape_json_str(it.storage_key)}","title":"${wal_codec.escape_json_str(it.title)}","snippet":"${wal_codec.escape_json_str(wal_codec.truncate_utf8_bytes(it.content, 300))}","stored_at":"${wal_codec.escape_json_str(it.stored_at)}","metadata":${encode_record_metadata_json(it)}}')
			return '{"success":true,"count":${matches.len},"results":[${items.join(',')}]}'
		}
		'delete_memory' {
			storage_key := wal_codec.get_str_arg(args, 'storage_key')
			if storage_key == '' {
				return '{"success":false,"error":"storage_key is required"}'
			}
			deleted := s.delete_for_conv(storage_key, conv_id)
			del_str := if deleted { 'true' } else { 'false' }
			return '{"success":true,"storage_key":"${wal_codec.escape_json_str(storage_key)}","deleted":${del_str}}'
		}
		else {
			return '{"success":false,"error":"unknown memory tool: ${wal_codec.escape_json_str(name)}"}'
		}
	}
}

pub fn has_memory_tool_name(tool_names []string) bool {
	return wal_codec.has_memory_tool_name(tool_names)
}

// --- Internal helpers ---

fn candidate_keys(storage_key string) []string {
	return wal_codec.candidate_storage_keys(storage_key)
}

fn is_expired(rec MemoryRecord, now_unix i64) bool {
	return wal_codec.is_expired_unix(rec.stored_unix, rec.ttl_sec, now_unix)
}

fn format_iso8601_utc(t time.Time) string {
	return '${t.year:04d}-${t.month:02d}-${t.day:02d}T${t.hour:02d}:${t.minute:02d}:${t.second:02d}Z'
}

fn estimate_record_bytes(rec MemoryRecord) i64 {
	return wal_codec.estimate_record_fields_bytes(rec.storage_key, rec.content, rec.title,
		rec.conversation_id, rec.record_type, rec.role, rec.stored_at, rec.tags, rec.metadata)
}

fn (mut s NativeMemoryStore) lru_remove_locked(key string) {
	s.lru_head, s.lru_tail = wal_codec.lru_remove(mut s.lru_prev, mut s.lru_next, s.lru_head,
		s.lru_tail, key)
}

fn (mut s NativeMemoryStore) lru_touch_locked(key string) {
	s.lru_head, s.lru_tail = wal_codec.lru_touch(mut s.lru_prev, mut s.lru_next, s.lru_head,
		s.lru_tail, key)
}

fn (mut s NativeMemoryStore) remove_hot_locked(key string) {
	if old := s.hot[key] {
		rb := estimate_record_bytes(old)
		s.hot_bytes = if s.hot_bytes > rb { s.hot_bytes - rb } else { 0 }
		s.hot.delete(key)
	}
	s.lru_remove_locked(key)
}

fn (mut s NativeMemoryStore) put_hot_locked(rec &MemoryRecord) {
	if old := s.hot[rec.storage_key] {
		rb := estimate_record_bytes(old)
		s.hot_bytes = if s.hot_bytes > rb { s.hot_bytes - rb } else { 0 }
	}
	s.hot[rec.storage_key] = *rec
	s.hot_bytes += estimate_record_bytes(*rec)
	s.lru_touch_locked(rec.storage_key)
}

fn (mut s NativeMemoryStore) evict_hot_locked() {
	for s.hot.len > s.max_entries || (s.max_bytes > 0 && s.hot_bytes > s.max_bytes && s.hot.len > 1) {
		victim_key := s.lru_head
		if victim_key == '' {
			break
		}
		s.remove_hot_locked(victim_key)
	}
}

fn (mut s NativeMemoryStore) append_wal_batch_locked(recs []MemoryRecord) ![]i64 {
	if recs.len == 0 {
		return []i64{}
	}
	if s.wal_fd < 0 {
		s.open_wal_fd_locked()!
	}
	mut sb := strings.new_builder(recs.len * 128)
	mut offsets := []i64{cap: recs.len}
	mut cur := s.wal_size
	for rec in recs {
		offsets << cur
		line := wal_codec.frame_wal_record(json2.encode(rec))!
		sb.write_string(line)
		cur += i64(line.len)
	}
	payload := sb.str()
	mut written := 0
	for written < payload.len {
		n := sys.write(s.wal_fd, unsafe { voidptr(u64(payload.str) + u64(written)) }, u64(payload.len - written))
		if n < 0 {
			err_no := sys.last_errno()
			if err_no == sys.eintr {
				continue
			}
			return error('write failed on memory store WAL ${s.wal_path} (errno=${err_no})')
		}
		if n == 0 {
			return error('short write on memory store WAL ${s.wal_path}: ${written}/${payload.len}')
		}
		written += int(n)
	}
	if sys.fdatasync(s.wal_fd) != 0 && sys.fsync(s.wal_fd) != 0 {
		return error('fdatasync/fsync failed on memory store WAL ${s.wal_path} (errno=${sys.last_errno()})')
	}
	s.wal_size = cur
	return offsets
}

fn (mut s NativeMemoryStore) append_wal_locked(rec MemoryRecord) !i64 {
	offs := s.append_wal_batch_locked([rec])!
	return offs[0]
}

fn read_wal_at_unlocked(wal_path string, persistent_fd int, offset i64) !MemoryRecord {
	mut fd := persistent_fd
	mut opened_tmp := false
	if fd < 0 {
		fd = sys.open(wal_path, sys.o_rdonly | disk_open_safe_flags)
		if fd < 0 {
			return error('failed to open memory store WAL ${wal_path} (errno=${sys.last_errno()})')
		}
		opened_tmp = true
	}
	defer {
		if opened_tmp {
			checked_close(fd, 'wal_read_tmp')
		}
	}
	mut buf := []u8{len: 4096}
	mut line_bytes := []u8{}
	mut cur_off := offset
	max_raw_line := memory_store_max_wal_line_bytes + wal_codec.wal_frame_header_bytes
	for {
		n := sys.pread(fd, buf.data, u64(buf.len), cur_off)
		if n < 0 {
			err_no := sys.last_errno()
			if err_no == sys.eintr {
				continue
			}
			return error('pread failed on WAL at offset ${cur_off} (errno=${err_no})')
		}
		if n == 0 {
			break
		}
		mut found_nl := false
		for i in 0 .. int(n) {
			if buf[i] == `\n` {
				found_nl = true
				break
			}
			if line_bytes.len >= max_raw_line {
				return error('WAL record exceeds max line size ${max_raw_line} bytes at offset ${offset}')
			}
			line_bytes << buf[i]
		}
		if found_nl {
			break
		}
		cur_off += n
	}
	if line_bytes.len == 0 {
		return error('empty WAL record at offset ${offset}')
	}
	payload, _ := wal_codec.parse_wal_record_line(line_bytes.bytestr()) or {
		return error('corrupt WAL record at offset ${offset}: ${err}')
	}
	if payload.len == 0 {
		return error('empty WAL record at offset ${offset}')
	}
	return json2.decode[MemoryRecord](payload)!
}

fn (s &NativeMemoryStore) read_wal_at_locked(offset i64) !MemoryRecord {
	return read_wal_at_unlocked(s.wal_path, s.wal_fd, offset)
}

// replay_wal_locked replays WAL records into memory. New writes use ESW1
// per-record length+CRC32C framing and fail closed on any framing error,
// single-bit flip, truncation, or corrupt JSON. Legacy unframed JSONL lines
// starting with '{' remain readable for backward compatibility until compact()
// rewrites them as ESW1 frames, and still fail closed on corrupt JSON.
fn (mut s NativeMemoryStore) replay_wal_locked() ! {
	wal_sz := os.file_size(s.wal_path)
	if wal_sz > memory_store_max_wal_file_bytes {
		return error('WAL file ${s.wal_path} size ${wal_sz} exceeds cap ${memory_store_max_wal_file_bytes}')
	}
	raw := os.read_file(s.wal_path)!
	s.wal_size = i64(raw.len)
	max_raw_line := memory_store_max_wal_line_bytes + wal_codec.wal_frame_header_bytes
	mut pos := 0
	for pos < raw.len {
		line_start := pos
		mut nl := raw.index_after('\n', pos) or { raw.len }
		if nl - line_start > max_raw_line {
			return error('WAL line at offset ${line_start} exceeds cap ${max_raw_line}')
		}
		raw_line := raw[line_start..nl]
		pos = if nl < raw.len { nl + 1 } else { raw.len }
		payload, is_framed := wal_codec.parse_wal_record_line(raw_line) or {
			return error('corrupt WAL record frame at offset ${line_start}: ${err}')
		}
		if payload.len == 0 {
			continue
		}
		rec := json2.decode[MemoryRecord](payload) or {
			return error('corrupt WAL record JSON at offset ${line_start} (framed=${is_framed}): ${err}')
		}
		if rec.storage_key == '' {
			continue
		}
		wal_codec.validate_storage_key(rec.storage_key) or {
			eprintln('[memory_store] WARN: replay skipped invalid storage_key at offset=${line_start}: ${err}')
			continue
		}
		if rec.deleted {
			s.remove_hot_locked(rec.storage_key)
			s.offset_map.delete(rec.storage_key)
		} else {
			s.offset_map[rec.storage_key] = i64(line_start)
			s.put_hot_locked(&rec)
			s.evict_hot_locked()
		}
	}
}

fn (s &NativeMemoryStore) collect_all_records_strict_locked() ![]MemoryRecord {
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
			out << s.read_wal_at_locked(off)!
			seen[k] = true
		}
	}
	return out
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
			rec := s.read_wal_at_locked(off) or {
				eprintln('[memory_store] WARN: collect_all read_wal_at_locked failed offset=${off}: ${err}')
				continue
			}
			seen[k] = true
			out << rec
		}
	}
	return out
}

fn (s &NativeMemoryStore) collect_filtered_live_locked(filter MemoryFilter, now_unix i64) []MemoryRecord {
	mut tenant_prefix := ''
	if filter.key_prefix != '' {
		p_check := filter.key_prefix.trim_right('/')
		if p_check.len + 1 < filter.key_prefix.len {
			return []MemoryRecord{}
		}
		wal_codec.validate_storage_key(p_check) or { return []MemoryRecord{} }
		tenant_prefix = p_check + '/'
	}
	all := s.collect_all_records_locked()
	mut out := []MemoryRecord{}
	san_conv := if filter.conversation_id != '' {
		wal_codec.sanitize_conversation_id(filter.conversation_id)
	} else {
		''
	}
	for rec in all {
		if rec.deleted || is_expired(rec, now_unix) {
			continue
		}
		wal_codec.validate_storage_key(rec.storage_key) or {
			eprintln('[memory_store] WARN: list/search skipped invalid storage_key: ${err}')
			continue
		}
		if tenant_prefix != '' && !rec.storage_key.starts_with(tenant_prefix) {
			continue
		}
		if filter.conversation_id != '' && rec.conversation_id != filter.conversation_id
			&& rec.conversation_id != san_conv {
			continue
		}
		if filter.record_type != '' && rec.record_type != filter.record_type {
			continue
		}
		if filter.tag != '' && filter.tag !in rec.tags {
			continue
		}
		out << rec
	}
	return out
}

fn build_doc_text(rec MemoryRecord) string {
	mut parts := []string{cap: rec.tags.len + 2}
	if rec.title.len > 0 {
		parts << rec.title
	}
	parts << rec.content
	parts << rec.tags
	return parts.join(' ')
}

fn read_urandom_6() []u8 {
	fd := sys.open('/dev/urandom', sys.o_rdonly | disk_open_safe_flags)
	if fd < 0 {
		panic('memory_store: CSPRNG unavailable (crypto.rand and /dev/urandom failed)')
	}
	mut fallback := []u8{len: 6}
	mut got := 0
	for got < 6 {
		n := sys.read(fd, unsafe { voidptr(u64(fallback.data) + u64(got)) }, u64(6 - got))
		if n <= 0 {
			checked_close(fd, 'urandom')
			panic('memory_store: short read from /dev/urandom')
		}
		got += int(n)
	}
	checked_close(fd, 'urandom')
	return fallback
}

fn random_hex_12() string {
	b := rand.bytes(6) or { read_urandom_6() }
	return hex.encode(b)
}

fn encode_record_metadata_json(rec MemoryRecord) string {
	return wal_codec.encode_metadata_fields_json(rec.title, rec.tags, rec.conversation_id,
		rec.record_type, rec.stored_at, rec.metadata)
}
