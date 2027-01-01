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
const memory_store_max_offset_map_entries = 100000
const memory_store_compact_flush_bytes = 65536
const memory_store_replay_chunk_bytes = 65536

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
		s.check_offset_map_cap_locked(key, memory_store_max_offset_map_entries) or {
			s.mu.unlock()
			return err
		}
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

fn (s &NativeMemoryStore) check_compact_ready_locked(expected_wal string) !string {
	if s.closed || s.wal_path == '' {
		return ''
	}
	if expected_wal != '' && s.wal_path != expected_wal {
		return ''
	}
	if s.wal_valve.aborted {
		return error('${wal_valve_abort_code}: ${s.wal_valve.abort_reason}')
	}
	return s.wal_path
}

pub fn (mut s NativeMemoryStore) compact() !int {
	// Lock order: compact_mu -> mu -> wal_ref_mu (keeps delta replay on snap_wal_size).
	s.compact_mu.@lock()
	defer {
		s.compact_mu.unlock()
	}
	s.mu.rlock()
	data_dir := s.data_dir
	wal_path := s.check_compact_ready_locked('') or {
		s.mu.runlock()
		return err
	}
	s.mu.runlock()
	if wal_path == '' {
		return 0
	}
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
	mut st := CompactStreamState{
		fd:       fd
		tmp_path: tmp_path
		now_unix: time.utc().unix()
		buf:      []u8{cap: memory_store_compact_flush_bytes}
	}
	mut new_offsets := map[string]i64{}
	active, snap_wal_size := s.compact_stream_all(wal_path, mut st, mut new_offsets)!
	if !active {
		return 0
	}
	st.flush()!
	mut cur_offset := st.flushed
	if cur_offset > 0 && sys.fdatasync(fd) != 0 && sys.fsync(fd) != 0 {
		return error('fsync failed on memory store compact tmp ${tmp_path} (errno=${sys.last_errno()})')
	}
	// Reacquire write lock, replay any WAL delta appended after snap_wal_size, and swap atomically.
	s.mu.lock()
	defer { s.mu.unlock() }
	if s.check_compact_ready_locked(wal_path)! == '' {
		return 0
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
	pfx_ok, tenant_prefix, san_conv := resolve_filter_ctx(filter)
	if !pfx_ok {
		return []MemoryRecord{}
	}
	is_short := q_trimmed.len < 3
	q_low := if is_short { q_trimmed.to_lower() } else { '' }
	mut q_seen := map[string]bool{}
	mut q_trigrams := []string{}
	if !is_short {
		for qt in wal_codec.tokenize_ascii(q_trimmed) {
			q_seen[qt] = true
		}
		q_trigrams = wal_codec.extract_trigrams(q_trimmed.to_lower())
	}
	cand_cap := math.max(lim * 8, 256) // two-stage approx bound
	mut short_matched := []MemoryRecord{}
	mut candidates := []MemoryRecord{}
	mut cand_quick := []f64{}
	mut seen := map[string]bool{}
	for k, rec in s.hot {
		seen[k] = true
		search_accept_rec(rec, filter, tenant_prefix, san_conv, now_unix, is_short, q_low,
			q_seen, q_trigrams, lim, cand_cap, mut short_matched, mut candidates, mut cand_quick)
	}
	if s.wal_path != '' {
		for k, off in s.offset_map {
			rec := s.load_cold_unseen_locked(k, off, mut seen, 'search') or { continue }
			search_accept_rec(rec, filter, tenant_prefix, san_conv, now_unix, is_short, q_low,
				q_seen, q_trigrams, lim, cand_cap, mut short_matched, mut candidates, mut cand_quick)
		}
	}
	if is_short {
		return short_matched
	}
	if candidates.len == 0 {
		return []MemoryRecord{}
	}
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
	unique_q_tokens := q_seen.keys()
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
		if a.stored_unix != b.stored_unix {
			return if a.stored_unix > b.stored_unix { -1 } else { 1 }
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
	pfx_ok, tenant_prefix, san_conv := resolve_filter_ctx(filter)
	if !pfx_ok {
		return []MemoryRecord{}
	}
	mut res := []MemoryRecord{}
	mut seen := map[string]bool{}
	for k, rec in s.hot {
		seen[k] = true
		if !record_matches_filter(&rec, filter, tenant_prefix, san_conv, now_unix) {
			continue
		}
		insert_rec_bounded(mut res, rec, limit, true)
	}
	if s.wal_path != '' {
		for k, off in s.offset_map {
			rec := s.load_cold_unseen_locked(k, off, mut seen, 'list') or { continue }
			if record_matches_filter(&rec, filter, tenant_prefix, san_conv, now_unix) {
				insert_rec_bounded(mut res, rec, limit, true)
			}
		}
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

fn (s &NativeMemoryStore) check_offset_map_cap_locked(key string, max_entries int) ! {
	if key !in s.offset_map && s.offset_map.len >= max_entries {
		return error('memory store offset_map limit reached (${max_entries})')
	}
}

struct CompactStreamState {
	fd       int
	tmp_path string
	now_unix i64
mut:
	buf        []u8
	cur_offset i64
	flushed    i64
}

fn (mut st CompactStreamState) flush() ! {
	if st.buf.len == 0 {
		return
	}
	wn := pwrite_all(st.fd, st.buf.data, st.buf.len, u64(st.flushed))
	if wn != st.buf.len {
		return error('short write on memory store compact tmp ${st.tmp_path}: ${wn}/${st.buf.len}')
	}
	st.flushed += i64(st.buf.len)
	st.buf.clear()
}

fn (mut st CompactStreamState) emit(rec MemoryRecord, mut new_offsets map[string]i64) ! {
	if rec.deleted || is_expired(rec, st.now_unix) {
		return
	}
	line := wal_codec.frame_wal_record(json2.encode(rec))!
	st.buf << line.bytes()
	new_offsets[rec.storage_key] = st.cur_offset
	st.cur_offset += i64(line.len)
	if st.buf.len >= memory_store_compact_flush_bytes {
		st.flush()!
	}
}

fn (s &NativeMemoryStore) compact_stream_all(wal_path string, mut st CompactStreamState, mut new_offsets map[string]i64) !(bool, i64) {
	s.mu.rlock()
	defer { s.mu.runlock() }
	if s.check_compact_ready_locked(wal_path)! == '' {
		return false, 0
	}
	mut seen := map[string]bool{}
	for k, rec in s.hot {
		seen[k] = true
		st.emit(rec, mut new_offsets)!
	}
	for k, off in s.offset_map {
		if k !in seen {
			st.emit(s.read_wal_at_locked(off)!, mut new_offsets)!
			seen[k] = true
		}
	}
	return true, s.wal_size
}

fn (mut s NativeMemoryStore) replay_wal_line_locked(raw_line string, line_start i64, max_offset_entries int) ! {
	payload, is_framed := wal_codec.parse_wal_record_line(raw_line) or {
		return error('corrupt WAL record frame at offset ${line_start}: ${err}')
	}
	if payload.len == 0 {
		return
	}
	rec := json2.decode[MemoryRecord](payload) or {
		return error('corrupt WAL record JSON at offset ${line_start} (framed=${is_framed}): ${err}')
	}
	if rec.storage_key == '' {
		return
	}
	wal_codec.validate_storage_key(rec.storage_key) or {
		eprintln('[memory_store] WARN: replay skipped invalid storage_key at offset=${line_start}: ${err}')
		return
	}
	if rec.deleted {
		s.remove_hot_locked(rec.storage_key)
		s.offset_map.delete(rec.storage_key)
	} else {
		s.check_offset_map_cap_locked(rec.storage_key, max_offset_entries)!
		s.offset_map[rec.storage_key] = line_start
		s.put_hot_locked(&rec)
		s.evict_hot_locked()
	}
}

fn (mut s NativeMemoryStore) replay_wal_from_fd_locked(fd int, chunk_size int, max_offset_entries int) !i64 {
	max_raw_line := memory_store_max_wal_line_bytes + wal_codec.wal_frame_header_bytes
	mut buf := []u8{len: if chunk_size > 0 { chunk_size } else { memory_store_replay_chunk_bytes }}
	mut line_buf := []u8{}
	mut line_start := i64(0)
	mut file_off := i64(0)
	for {
		n := sys.read(fd, buf.data, u64(buf.len))
		if n < 0 {
			if sys.last_errno() == sys.eintr {
				continue
			}
			return error('read failed on WAL ${s.wal_path} at offset ${file_off} (errno=${sys.last_errno()})')
		}
		if n == 0 {
			break
		}
		for i in 0 .. int(n) {
			b := buf[i]
			if b == `\n` {
				s.replay_wal_line_locked(line_buf.bytestr(), line_start, max_offset_entries)!
				line_buf.clear()
				line_start = file_off + i64(i) + 1
				continue
			}
			if line_buf.len >= max_raw_line {
				return error('WAL line at offset ${line_start} exceeds cap ${max_raw_line}')
			}
			line_buf << b
		}
		file_off += n
	}
	if line_buf.len > 0 {
		s.replay_wal_line_locked(line_buf.bytestr(), line_start, max_offset_entries)!
	}
	return file_off
}

// replay_wal_locked streams ESW1-framed WAL records via a safe nofollow FD,
// failing closed on framing errors, bit flips, truncation, or corrupt JSON.
fn (mut s NativeMemoryStore) replay_wal_locked() ! {
	fd := sys.open(s.wal_path, sys.o_rdonly | disk_open_safe_flags)
	if fd < 0 {
		return error('safe open failed on WAL ${s.wal_path} (errno=${sys.last_errno()})')
	}
	defer {
		checked_close(fd, 'wal_replay')
	}
	st_rc, st := sys.fstat(fd)
	if st_rc != 0 {
		return error('fstat failed on WAL ${s.wal_path} (errno=${sys.last_errno()})')
	}
	if !st.is_reg() || st.size < 0 {
		return error('WAL path is not a regular file: ${s.wal_path}')
	}
	if u64(st.size) > memory_store_max_wal_file_bytes {
		return error('WAL file ${s.wal_path} size ${st.size} exceeds cap ${memory_store_max_wal_file_bytes}')
	}
	s.wal_size = s.replay_wal_from_fd_locked(fd, memory_store_replay_chunk_bytes,
		memory_store_max_offset_map_entries)!
}

fn (s &NativeMemoryStore) load_cold_unseen_locked(k string, off i64, mut seen map[string]bool, label string) ?MemoryRecord {
	if k in seen {
		return none
	}
	rec := s.read_wal_at_locked(off) or {
		eprintln('[memory_store] WARN: ${label} read_wal_at_locked failed offset=${off}: ${err}')
		return none
	}
	seen[k] = true
	return rec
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
			rec := s.load_cold_unseen_locked(k, off, mut seen, 'collect_all') or { continue }
			out << rec
		}
	}
	return out
}

fn search_accept_rec(rec MemoryRecord, filter MemoryFilter, tenant_prefix string, san_conv string, now_unix i64, is_short bool, q_low string, q_seen map[string]bool, q_trigrams []string, lim int, cand_cap int, mut short_matched []MemoryRecord, mut candidates []MemoryRecord, mut cand_quick []f64) {
	if !record_matches_filter(&rec, filter, tenant_prefix, san_conv, now_unix) {
		return
	}
	if is_short {
		if build_doc_text(rec).to_lower().contains(q_low) {
			insert_rec_bounded(mut short_matched, rec, lim, false)
		}
		return
	}
	qscore := search_quick_score(rec, q_seen, q_trigrams)
	if qscore > 0.0 {
		insert_search_candidate_bounded(mut candidates, mut cand_quick, rec, qscore, cand_cap)
	}
}

fn resolve_filter_ctx(filter MemoryFilter) (bool, string, string) {
	mut tenant_prefix := ''
	if filter.key_prefix != '' {
		p_check := filter.key_prefix.trim_right('/')
		if p_check.len + 1 < filter.key_prefix.len {
			return false, '', ''
		}
		wal_codec.validate_storage_key(p_check) or { return false, '', '' }
		tenant_prefix = p_check + '/'
	}
	san_conv := if filter.conversation_id != '' {
		wal_codec.sanitize_conversation_id(filter.conversation_id)
	} else {
		''
	}
	return true, tenant_prefix, san_conv
}

fn record_matches_filter(rec &MemoryRecord, filter MemoryFilter, tenant_prefix string, san_conv string, now_unix i64) bool {
	if rec.deleted || is_expired(*rec, now_unix) {
		return false
	}
	wal_codec.validate_storage_key(rec.storage_key) or {
		eprintln('[memory_store] WARN: list/search skipped invalid storage_key: ${err}')
		return false
	}
	if tenant_prefix != '' && !rec.storage_key.starts_with(tenant_prefix) {
		return false
	}
	if filter.conversation_id != '' && rec.conversation_id != filter.conversation_id
		&& rec.conversation_id != san_conv {
		return false
	}
	if filter.record_type != '' && rec.record_type != filter.record_type {
		return false
	}
	if filter.tag != '' && filter.tag !in rec.tags {
		return false
	}
	return true
}

fn rec_ranks_before(a_unix i64, a_key string, b_unix i64, b_key string, tie_by_key bool) bool {
	if a_unix != b_unix {
		return a_unix > b_unix
	}
	return tie_by_key && a_key > b_key
}

fn insert_rec_bounded(mut out []MemoryRecord, rec MemoryRecord, limit int, tie_by_key bool) {
	mut pos := out.len
	for i := 0; i < out.len; i++ {
		if rec_ranks_before(rec.stored_unix, rec.storage_key, out[i].stored_unix, out[i].storage_key, tie_by_key) {
			pos = i
			break
		}
	}
	if limit > 0 && pos >= limit {
		return
	}
	out.insert(pos, rec)
	if limit > 0 && out.len > limit {
		out.trim(limit)
	}
}

fn search_quick_score(rec MemoryRecord, q_seen map[string]bool, q_trigrams []string) f64 {
	dt := build_doc_text(rec).to_lower()
	mut tok_hits := 0
	mut seen_tok := map[string]bool{}
	for t in wal_codec.tokenize_ascii(dt) {
		if t in q_seen && t !in seen_tok {
			seen_tok[t] = true
			tok_hits++
		}
	}
	tri_hits := q_trigrams.filter(dt.contains(it)).len
	if tok_hits == 0 && tri_hits == 0 {
		return 0.0
	}
	tri_frac := if q_trigrams.len > 0 { f64(tri_hits) / f64(q_trigrams.len) } else { 0.0 }
	return f64(tok_hits) * 2.0 + tri_frac
}

fn search_cand_better(a_score f64, a_unix i64, a_key string, b_score f64, b_unix i64, b_key string) bool {
	if a_score != b_score {
		return a_score > b_score
	}
	return rec_ranks_before(a_unix, a_key, b_unix, b_key, true)
}

fn insert_search_candidate_bounded(mut cands []MemoryRecord, mut scores []f64, rec MemoryRecord, score f64, cap int) {
	if cands.len < cap {
		cands << rec
		scores << score
		return
	}
	mut worst := 0
	for i := 1; i < cands.len; i++ {
		if search_cand_better(scores[worst], cands[worst].stored_unix, cands[worst].storage_key, scores[i], cands[i].stored_unix, cands[i].storage_key) {
			worst = i
		}
	}
	if search_cand_better(score, rec.stored_unix, rec.storage_key, scores[worst], cands[worst].stored_unix, cands[worst].storage_key) {
		cands[worst] = rec
		scores[worst] = score
	}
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
