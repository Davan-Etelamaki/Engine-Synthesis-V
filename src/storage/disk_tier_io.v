module storage

import os
import storage.range_cache
import sys

pub fn (mut dt DiskTier) put_page(phash u64, data []u8) ! {
	dt.put_page_impl(phash, data, []u32{})!
}

pub fn (mut dt DiskTier) put_page_with_tokens(phash u64, data []u8, token_ids []u32) ! {
	dt.put_page_impl(phash, data, token_ids)!
}

pub fn (mut dt DiskTier) write_page(phash u64, data []u8) ! {
	dt.put_page_impl(phash, data, []u32{})!
}

fn o_direct_align_bytes() u64 {
	ps := sys.page_size()
	if ps > 4096 && (ps & (ps - 1)) == 0 {
		return u64(ps)
	}
	return u64(4096)
}

fn pwrite_all_errno(fd int, src voidptr, length int, offset u64) (int, int, bool) {
	mut written := 0
	for written < length {
		cur_ptr := unsafe { voidptr(u64(src) + u64(written)) }
		cur_len := length - written
		cur_off := offset + u64(written)
		n := sys.pwrite(fd, cur_ptr, u64(cur_len), i64(cur_off))
		if n < 0 {
			err_no := sys.last_errno()
			if err_no == sys.eintr {
				continue
			}
			return written, err_no, is_permanent_o_direct_unsupported(err_no, cur_ptr, cur_off,
				cur_len)
		}
		if n == 0 {
			return written, 0, false
		}
		written += int(n)
	}
	return written, 0, false
}

fn is_permanent_o_direct_unsupported(err_no int, ptr voidptr, off u64, length int) bool {
	if err_no == sys.eopnotsupp {
		return true
	}
	if err_no != sys.einval {
		return false
	}
	// EINVAL means FS O_DIRECT non-support only when failing buffer, offset, and length are page-aligned and non-negative.
	mask := o_direct_align_bytes() - 1
	return ptr != unsafe { nil } && (u64(ptr) & mask) == 0 && (off & mask) == 0
		&& (off >> 63) == 0 && length > 0 && (u64(length) & mask) == 0
}

fn (mut dt DiskTier) touch_page_loc_locked(phash u64, loc PageLoc, token_ids []u32) {
	toks := if token_ids.len > 0 { token_ids.clone() } else { loc.token_ids }
	dt.page_index[phash] = PageLoc{
		seg_id:      loc.seg_id
		offset:      loc.offset
		length:      loc.length
		last_access: dt.access_tick
		crc32:       loc.crc32
		has_crc:     loc.has_crc
		sha256_sum:  loc.sha256_sum
		token_ids:   toks
	}
	dt.lru_touch_locked(phash)
}

fn (mut dt DiskTier) put_page_impl(phash u64, data []u8, token_ids []u32) ! {
	dt.mu.@lock()
	dt.access_tick++
	if loc := dt.page_index[phash] {
		dt.touch_page_loc_locked(phash, loc, token_ids)
		dt.mu.unlock()
		return
	}
	limit := dt.max_bytes_limit()
	if limit == 0 {
		dt.mu.unlock()
		return
	}
	need := u64(data.len)
	if limit > 0 {
		if need > limit {
			dt.mu.unlock()
			return error('page size ${need} bytes exceeds DiskTier limit ${limit} bytes')
		}
		if dt.used_bytes + need > limit {
			deficit := (dt.used_bytes + need) - limit
			dt.evict_lru_locked(deficit)
		}
		// Cap physical segment disk usage by reclaiming oldest segments if fragmentation exceeds limit
		for dt.segments.len > 0 {
			cur_pad := align4k(dt.cur_seg_off) - dt.cur_seg_off
			if dt.physical_bytes_locked() + cur_pad + need <= limit {
				break
			}
			if !dt.evict_oldest_segment_locked() {
				break
			}
		}
		if dt.used_bytes + need > limit {
			dt.mu.unlock()
			return error('insufficient DiskTier space after LRU eviction')
		}
	}
	mut aligned_off := align4k(dt.cur_seg_off)
	if dt.segments.len > 0 && aligned_off + need > default_segment_max_bytes && dt.cur_seg_off > 0 {
		dt.cur_seg_id++
		dt.cur_seg_off = 0
		aligned_off = 0
	}
	seg_id := dt.cur_seg_id
	seg_path := dt.segment_path(seg_id)
	fd := dt.get_or_open_fd_locked(seg_id) or {
		dt.mu.unlock()
		return err
	}
	off := aligned_off
	use_direct := dt.use_o_direct
	verify_sha := dt.verify_sha256
	dt.cur_seg_off = aligned_off + need
	dt.used_bytes += need
	new_seg_size := dt.cur_seg_off
	dt.upsert_segment_locked(seg_id, seg_path, new_seg_size, true)
	dt.acquire_seg_ref_locked(seg_id)
	dt.mu.unlock()

	page_crc := if data.len > 0 { crc32c(data) } else { u32(0) }
	page_sha := if verify_sha { sha256_bytes32(data) } else { [32]u8{} }
	mut written := 0
	mut fell_back_direct := false
	mut permanent_no_direct := false
	if data.len > 0 {
		if use_direct {
			aligned_len_u64 := align4k(u64(data.len))
			aligned_len := if aligned_len_u64 <= u64(0x7fffffff) { int(aligned_len_u64) } else { 0 }
			mut abuf := voidptr(unsafe { nil })
			mut acap := 0
			if aligned_len > 0 {
				abuf, acap = dt.acquire_aligned_buf(aligned_len)
			}
			if abuf != unsafe { nil } && aligned_len > 0 {
				unsafe {
					sys.c_memcpy(abuf, data.data, u64(data.len))
					if aligned_len > data.len {
						sys.c_memset(voidptr(u64(abuf) + u64(data.len)), 0, u64(aligned_len - data.len))
					}
				}
				aw, _, aw_perm := pwrite_all_errno(fd, abuf, aligned_len, off)
				if aw == aligned_len {
					written = data.len
				} else {
					fell_back_direct = true
					permanent_no_direct = aw_perm
				}
				dt.release_aligned_buf(abuf, acap)
			} else {
				fell_back_direct = true
			}
			if fell_back_direct {
				bfd := sys.open_mode(seg_path, sys.o_rdwr | sys.o_creat | disk_open_safe_flags,
					u32(0o600))
				if bfd >= 0 {
					written = pwrite_all(bfd, data.data, data.len, off)
					if written == data.len {
						advise_dontneed(bfd, i64(off), i64(data.len), 'disk_tier_seg_fallback')
					}
					close_fd_warn(bfd, seg_path)
				}
			}
		} else {
			written = pwrite_all(fd, data.data, data.len, off)
			if written == data.len {
				sys.posix_fadvise(fd, i64(off), i64(data.len), disk_fadv_dontneed)
			}
		}
	}

	dt.mu.@lock()
	if permanent_no_direct {
		dt.disable_o_direct_locked(true)
	}
	dt.release_seg_ref_locked(seg_id)
	if written < data.len {
		if dt.used_bytes >= need {
			dt.used_bytes -= need
		} else {
			dt.used_bytes = 0
		}
		// Roll back or advance past the failed partial write region so no future write aliases it.
		if dt.cur_seg_id == seg_id {
			if dt.cur_seg_off == off + need {
				dt.cur_seg_off = off
			} else {
				dt.cur_seg_id++
				dt.cur_seg_off = 0
			}
		}
		// Quarantine failed segment if no committed pages reference it.
		if (dt.live_page_count[seg_id] or { 0 }) == 0 {
			dt.cleanup_dead_segments_locked()
		} else if dt.cur_seg_id == seg_id {
			dt.cur_seg_id++
			dt.cur_seg_off = 0
		}
		dt.mu.unlock()
		return error('short disk page write for ${phash}: ${written}/${data.len}')
	}
	dt.access_tick++
	if prev := dt.page_index[phash] {
		dt.dec_live_page_locked(prev.seg_id)
	}
	dt.page_index[phash] = PageLoc{
		seg_id:      seg_id
		offset:      off
		length:      data.len
		last_access: dt.access_tick
		crc32:       page_crc
		has_crc:     data.len > 0
		sha256_sum:  page_sha
		token_ids:   token_ids.clone()
	}
	dt.inc_live_page_locked(seg_id)
	dt.lru_touch_locked(phash)
	if dt.range_cache_active && need > 0 {
		dt.range_cache_invalidations += u64(dt.range_cache.invalidate_overlapping(seg_path, off,
			off + need))
		dt.range_cache_displacements += u64(dt.range_cache.record_displacement(seg_path, 1))
	}
	dt.flushed_pages++
	dt.writes++
	need_persist := dt.writes % disk_tier_persist_interval == 0 && dt.dir.len > 0
	dt.mu.unlock()
	// Never return a write error after committing in-memory page state; persist serialized outside dt.mu.
	if need_persist {
		dt.persist_index_serialized() or {
			eprintln('[disk_tier] WARN: index persistence deferred after committed write for ${phash}: ${err}')
		}
	}
}

// persist_index_serialized enforces lock order index_persist_mu -> mu:
// snapshots (and AEAD-encodes in memory) under dt.mu, releases dt.mu, then writes/fsyncs/renames
// serialized by index_persist_mu so older snapshots can never overwrite newer ones.
fn (mut dt DiskTier) persist_index_serialized() ! {
	dt.index_persist_mu.@lock()
	defer {
		dt.index_persist_mu.unlock()
	}
	dt.mu.@lock()
	index_dir := dt.dir
	if index_dir.len == 0 {
		dt.mu.unlock()
		return
	}
	mut raw := dt.snapshot_index_bytes_locked()
	if dt.aead.enabled {
		defer {
			shred_bytes(mut raw)
		}
		if dt.aead_load_blocked || dt.aead.aead_load_blocked {
			dt.mu.unlock()
			return error('DiskTier AEAD persist refused: aead_load_blocked is set')
		}
		if raw.len + cold_obj_envelope_overhead > idx_page_max_payload {
			dt.mu.unlock()
			return error('DiskTier AEAD index snapshot ${raw.len} B exceeds single idx_page limit ${idx_page_max_payload - cold_obj_envelope_overhead} B; refusing plaintext fallback')
		}
		page := encode_idx_page(mut dt.aead, 'disk_tier', 0, raw) or {
			dt.mu.unlock()
			return err
		}
		write_epoch := dt.aead.write_epoch
		write_gen := dt.aead.generation
		dt.mu.unlock()
		write_index_bytes_unlocked(index_dir, page)!
		write_index_epoch_sidecar(index_dir, write_epoch)!
		write_index_gen_sidecar(index_dir, write_gen, write_gen)!
		dt.mu.@lock()
		if dt.aead.generation == write_gen {
			dt.aead.read_generation = write_gen
		}
		if write_epoch > dt.aead.min_valid_epoch {
			dt.aead.min_valid_epoch = write_epoch
		}
		dt.mu.unlock()
		return
	}
	dt.mu.unlock()
	write_index_bytes_unlocked(index_dir, raw)!
}

fn (mut dt DiskTier) inc_live_page_locked(seg_id int) {
	dt.live_page_count[seg_id] = (dt.live_page_count[seg_id] or { 0 }) + 1
}

fn (mut dt DiskTier) dec_live_page_locked(seg_id int) {
	cur := dt.live_page_count[seg_id] or { 0 }
	if cur > 1 {
		dt.live_page_count[seg_id] = cur - 1
	} else {
		dt.live_page_count.delete(seg_id)
	}
}

fn (mut dt DiskTier) upsert_segment_locked(seg_id int, seg_path string, size_bytes u64, dirty bool) {
	seg := DiskSegment{
		seg_id:     seg_id
		path:       seg_path
		size_bytes: size_bytes
		dirty:      dirty
	}
	if idx := dt.seg_idx[seg_id] {
		if idx >= 0 && idx < dt.segments.len && dt.segments[idx].seg_id == seg_id {
			dt.segments[idx] = seg
			return
		}
	}
	dt.seg_idx[seg_id] = dt.segments.len
	dt.segments << seg
}

fn (mut dt DiskTier) drop_page_locked(phash u64, loc PageLoc, remove_lru bool) {
	dt.page_index.delete(phash)
	dt.dec_live_page_locked(loc.seg_id)
	if remove_lru {
		dt.lru_remove_locked(phash)
	}
	dt.used_bytes = if dt.used_bytes >= u64(loc.length) {
		dt.used_bytes - u64(loc.length)
	} else {
		0
	}
}

fn (mut dt DiskTier) purge_corrupt_segment_locked(bad_seg_id int) {
	mut drop_hashes := []u64{}
	for h, loc in dt.page_index {
		if loc.seg_id == bad_seg_id {
			drop_hashes << h
		}
	}
	for h in drop_hashes {
		if loc := dt.page_index[h] {
			dt.drop_page_locked(h, loc, true)
		}
	}
	dt.corrupt_purges++
	if dt.range_cache_active {
		dt.range_cache_invalidations += u64(dt.range_cache.invalidate_overlapping(dt.segment_path(bad_seg_id),
			0, ~u64(0)))
	}
	dt.cleanup_dead_segments_locked()
}

pub fn (mut dt DiskTier) get_page(phash u64) ![]u8 {
	return dt.get_page_verified(phash, []u32{})
}

pub fn (mut dt DiskTier) get_page_verified(phash u64, expected_tokens []u32) ![]u8 {
	dt.begin_demand_read()
	defer {
		dt.end_demand_read()
	}
	dt.mu.@lock()
	loc := dt.page_index[phash] or {
		dt.misses++
		dt.mu.unlock()
		return error('page hash ${phash} not on disk tier')
	}
	if expected_tokens.len > 0 && loc.token_ids.len > 0
		&& !tokens_equal_exact(loc.token_ids, expected_tokens) {
		dt.purge_corrupt_segment_locked(loc.seg_id)
		dt.misses++
		dt.mu.unlock()
		dt.persist_index_serialized() or {
			eprintln('[disk_tier] purge_corrupt_segment persist_index failed: ${err}')
		}
		return error('DiskTier token ID mismatch for page ${phash}: segment ${loc.seg_id} purged')
	}
	fd := dt.seg_fds[loc.seg_id] or { -1 }
	seg_path := dt.segment_path(loc.seg_id)
	use_direct := dt.use_o_direct
	verify_sha := dt.verify_sha256
	dt.acquire_seg_ref_locked(loc.seg_id)
	dt.mu.unlock()

	buf := dt.read_fd_or_path(phash, fd, seg_path, loc, use_direct, verify_sha) or {
		dt.mu.@lock()
		dt.release_seg_ref_locked(loc.seg_id)
		mut purged := false
		if err.msg().contains('mismatch') {
			dt.purge_corrupt_segment_locked(loc.seg_id)
			purged = true
		}
		dt.misses++
		dt.mu.unlock()
		if purged {
			dt.persist_index_serialized() or {
				eprintln('[disk_tier] purge_corrupt_segment persist_index failed: ${err}')
			}
		}
		return err
	}

	dt.mu.@lock()
	dt.release_seg_ref_locked(loc.seg_id)
	if cur := dt.page_index[phash] {
		dt.access_tick++
		dt.touch_page_loc_locked(phash, cur, []u32{})
	}
	dt.hits++
	dt.mu.unlock()
	return buf
}

pub fn (dt &DiskTier) read_page(phash u64) ![]u8 {
	mut mdt := unsafe { &DiskTier(dt) }
	mdt.mu.@lock()
	loc := mdt.page_index[phash] or {
		mdt.mu.unlock()
		return error('page hash ${phash} not on disk tier')
	}
	fd := mdt.seg_fds[loc.seg_id] or { -1 }
	seg_path := mdt.segment_path(loc.seg_id)
	use_direct := mdt.use_o_direct
	verify_sha := mdt.verify_sha256
	mdt.acquire_seg_ref_locked(loc.seg_id)
	mdt.mu.unlock()

	buf := mdt.read_fd_or_path(phash, fd, seg_path, loc, use_direct, verify_sha) or {
		mdt.mu.@lock()
		mdt.release_seg_ref_locked(loc.seg_id)
		mdt.mu.unlock()
		return err
	}

	mdt.mu.@lock()
	mdt.release_seg_ref_locked(loc.seg_id)
	mdt.mu.unlock()
	return buf
}

fn (mut dt DiskTier) invalidate_range_cache_unlocked(seg_path string, start u64, end u64) {
	affected := dt.range_cache.invalidate_overlapping(seg_path, start, end)
	if affected > 0 {
		dt.mu.@lock()
		dt.range_cache_invalidations += u64(affected)
		dt.mu.unlock()
	}
}

fn (mut dt DiskTier) read_fd_or_path(phash u64, existing_fd int, seg_path string, loc PageLoc, use_o_direct bool, verify_sha256 bool) ![]u8 {
	if loc.length <= 0 {
		return []u8{}
	}
	r_len_u64 := u64(loc.length)
	use_rc := !use_o_direct && dt.range_cache_active && r_len_u64 <= u64(64 * 1024)
		&& r_len_u64 <= dt.range_cache.max_total_bytes
		&& loc.offset <= ~u64(0) - r_len_u64
	r_end := if use_rc { loc.offset + r_len_u64 } else { u64(0) }
	mut buf := []u8{}
	mut from_cache := false
	if use_rc {
		missing := dt.range_cache.missing_spans(seg_path, loc.offset, r_end) or {
			[range_cache.ByteSpan{ start: loc.offset, end: r_end }]
		}
		if missing.len == 0 {
			cached, rem := dt.range_cache.read_range(seg_path, loc.offset, r_end) or {
				[]u8{}, [range_cache.ByteSpan{ start: loc.offset, end: r_end }]
			}
			if rem.len == 0 && cached.len == loc.length {
				buf = cached.clone()
				from_cache = true
			}
		}
	}
	if !from_cache {
		mut fd := existing_fd
		mut opened_tmp := false
		if fd < 0 {
			flags := if use_o_direct {
				sys.o_rdonly | disk_open_safe_flags | disk_o_direct
			} else {
				sys.o_rdonly | disk_open_safe_flags
			}
			fd = sys.open(seg_path, flags)
			if fd < 0 && use_o_direct {
				fd = sys.open(seg_path, sys.o_rdonly | disk_open_safe_flags)
			}
			if fd < 0 {
				return error('failed to open segment ${seg_path} for page ${phash}')
			}
			opened_tmp = true
		}
		defer {
			if opened_tmp {
				sys.close(fd)
			}
		}
		if use_rc {
			buf = dt.range_cache.read_through(seg_path, loc.offset, r_end, fn [fd] (ms u64, me u64) ![]u8 {
				want := int(me - ms)
				mut part := []u8{len: want}
				got := pread_all(fd, part.data, want, ms)
				if got != want {
					return error('short disk range read: ${got}/${want}')
				}
				return part
			}) or {
				return error('short disk page read for ${phash}: ${err}')
			}
		} else {
			buf = []u8{len: loc.length}
			mut total := 0
			if use_o_direct {
				aligned_len := int(align4k(u64(loc.length)))
				abuf, acap := dt.acquire_aligned_buf(aligned_len)
				if abuf != unsafe { nil } {
					total = pread_all(fd, abuf, aligned_len, loc.offset)
					if total >= loc.length {
						unsafe { sys.c_memcpy(buf.data, abuf, u64(loc.length)) }
					}
					dt.release_aligned_buf(abuf, acap)
				}
				if total < loc.length {
					// Fallback to buffered read if O_DIRECT read failed on alignment/FS.
					bfd := sys.open(seg_path, sys.o_rdonly | disk_open_safe_flags)
					if bfd >= 0 {
						total = pread_all(bfd, buf.data, loc.length, loc.offset)
						if sys.close(bfd) != 0 {
							eprintln('[disk_tier] WARN: close failed on buffered read fallback ${seg_path} (errno=${sys.last_errno()})')
						}
					}
				}
			} else {
				total = pread_all(fd, buf.data, loc.length, loc.offset)
			}
			if total < loc.length {
				return error('short disk page read for ${phash}: ${total}/${loc.length}')
			}
		}
	}
	if loc.has_crc || loc.crc32 != 0 {
		got_crc := crc32c(buf)
		if got_crc != loc.crc32 {
			if use_rc {
				dt.invalidate_range_cache_unlocked(seg_path, loc.offset, r_end)
			}
			return error('CRC32C mismatch for page ${phash}: expected ${loc.crc32:08x}, got ${got_crc:08x}')
		}
	}
	if verify_sha256 && loc.length > 0 {
		if !sha256_is_nonzero(loc.sha256_sum) {
			if use_rc {
				dt.invalidate_range_cache_unlocked(seg_path, loc.offset, r_end)
			}
			return error('missing SHA-256 digest for page ${phash} while verify_sha256 is enabled')
		}
		got_sha := sha256_bytes32(buf)
		if !sha256_equal(got_sha, loc.sha256_sum) {
			if use_rc {
				dt.invalidate_range_cache_unlocked(seg_path, loc.offset, r_end)
			}
			return error('SHA-256 mismatch for page ${phash}: segment ${loc.seg_id} corrupted')
		}
	}
	return buf
}

pub fn (dt &DiskTier) has_page(phash u64) bool {
	dt.mu.rlock()
	defer {
		dt.mu.runlock()
	}
	return phash in dt.page_index
}

pub fn (mut dt DiskTier) delete_page(phash u64) bool {
	dt.mu.@lock()
	defer {
		dt.mu.unlock()
	}
	loc := dt.page_index[phash] or { return false }
	dt.drop_page_locked(phash, loc, true)
	if dt.range_cache_active && loc.length > 0 {
		dt.range_cache_invalidations += u64(dt.range_cache.invalidate_overlapping(dt.segment_path(loc.seg_id),
			loc.offset, loc.offset + u64(loc.length)))
	}
	dt.cleanup_dead_segments_locked()
	return true
}

pub fn (mut dt DiskTier) evict_lru(target_bytes u64) int {
	dt.mu.@lock()
	defer {
		dt.mu.unlock()
	}
	return dt.evict_lru_locked(target_bytes)
}

fn (mut dt DiskTier) evict_lru_locked(target_bytes u64) int {
	if target_bytes == 0 || dt.page_index.len == 0 {
		return 0
	}
	mut freed := u64(0)
	mut evicted := 0
	for freed < target_bytes && dt.lru_len > 0 {
		oldest_hash := dt.lru_pop_head_locked()
		if loc := dt.page_index[oldest_hash] {
			dt.drop_page_locked(oldest_hash, loc, false)
			freed += u64(loc.length)
			evicted++
			dt.evictions++
		}
	}
	if evicted > 0 {
		dt.cleanup_dead_segments_locked()
	}
	return evicted
}

fn (mut dt DiskTier) cleanup_dead_segments_locked() {
	mut kept := []DiskSegment{cap: dt.segments.len}
	mut new_seg_idx := map[int]int{}
	for s in dt.segments {
		if (dt.live_page_count[s.seg_id] or { 0 }) > 0 {
			new_seg_idx[s.seg_id] = kept.len
			kept << s
		} else {
			in_flight := dt.in_flight_reads[s.seg_id] or { 0 }
			dt.drain_seg_fd_pair_locked(s.seg_id, in_flight > 0, 'dead')
			if in_flight > 0 {
				dt.deferred_unlink_paths[s.seg_id] = s.path
			} else if os.is_file(s.path) {
				remove_tmp_checked(s.path, 'disk_tier_dead_segment')
			}
			if dt.range_cache_active {
				dt.range_cache_invalidations += u64(dt.range_cache.invalidate_overlapping(s.path,
					0, ~u64(0)))
			}
			if s.seg_id == dt.cur_seg_id {
				dt.cur_seg_id++
				dt.cur_seg_off = 0
			}
		}
	}
	dt.segments = kept
	dt.seg_idx = new_seg_idx
}

struct DirtySegSnapshot {
	seg_id int
	path   string
	fd     int
}

pub fn (mut dt DiskTier) flush_all() !int {
	dt.mu.@lock()
	mut dirty_segs := []DirtySegSnapshot{}
	for s in dt.segments {
		if s.dirty {
			fd := dt.seg_fds[s.seg_id] or { -1 }
			dirty_segs << DirtySegSnapshot{
				seg_id: s.seg_id
				path:   s.path
				fd:     fd
			}
			dt.acquire_seg_ref_locked(s.seg_id)
		}
	}
	index_dir := dt.dir
	dt.mu.unlock()

	// Run fsync and serialized index persistence unlocked so concurrent readers/writers are not blocked.
	mut fsync_err := ''
	for ds in dirty_segs {
		if ds.fd >= 0 {
			if sys.fsync(ds.fd) != 0 {
				fsync_err = 'fsync failed on DiskTier segment ${ds.path} (errno=${sys.last_errno()})'
				break
			}
		} else if os.is_file(ds.path) {
			fd := sys.open(ds.path, sys.o_rdwr | disk_open_safe_flags)
			if fd < 0 {
				fsync_err = 'failed to open DiskTier segment for fsync ${ds.path} (errno=${sys.last_errno()})'
				break
			}
			fs_rc := sys.fsync(fd)
			fs_err := sys.last_errno()
			cl_rc := sys.close(fd)
			cl_err := sys.last_errno()
			if fs_rc != 0 || cl_rc != 0 {
				op := if fs_rc != 0 { 'fsync' } else { 'close' }
				code := if fs_rc != 0 { fs_err } else { cl_err }
				fsync_err = '${op} failed on DiskTier segment ${ds.path} (errno=${code})'
				break
			}
		}
	}
	if fsync_err.len == 0 && index_dir.len > 0 {
		dt.persist_index_serialized() or { fsync_err = err.msg() }
	}
	dt.mu.@lock()
	for ds in dirty_segs {
		if fsync_err.len == 0 {
			if idx := dt.seg_idx[ds.seg_id] {
				if idx >= 0 && idx < dt.segments.len && dt.segments[idx].seg_id == ds.seg_id {
					s := dt.segments[idx]
					dt.segments[idx] = DiskSegment{
						seg_id:     s.seg_id
						path:       s.path
						size_bytes: s.size_bytes
						dirty:      false
					}
				}
			}
		}
		dt.release_seg_ref_locked(ds.seg_id)
	}
	if fsync_err.len == 0 {
		dt.flushes++
	}
	seg_count := dt.segments.len
	dt.mu.unlock()
	if fsync_err.len > 0 {
		return error(fsync_err)
	}
	return seg_count
}

pub fn (mut dt DiskTier) flush_on_unload() int {
	flushed := dt.flush_all() or {
		eprintln('[disk_tier] flush_on_unload failed: ${err}')
		return 0
	}
	dt.mu.rlock()
	dir := dt.dir
	ns_hash := dt.namespace_hash
	mut active_hashes := []u64{cap: dt.page_index.len}
	for ph, _ in dt.page_index {
		active_hashes << ph
	}
	mut anchor_hashes := []u64{}
	for ph, is_anchor in dt.branch_anchors {
		if is_anchor && ph in dt.page_index {
			anchor_hashes << ph
		}
	}
	dt.mu.runlock()
	if dir.len > 0 && os.is_dir(dir) && active_hashes.len > 0 {
		snap_path := os.join_path(dir, 'boot_prefixes.odir')
		write_o_direct_snapshot_checked(snap_path, encode_u64_list_le(active_hashes)) or {
			eprintln('[disk_tier] flush_on_unload snapshot failed (${snap_path}): ${err}')
		}
		if anchor_hashes.len > 0 {
			spill_dir := os.join_path(dir, 'session_spill')
			os.mkdir_all(spill_dir) or {
				eprintln('[disk_tier] flush_on_unload mkdir failed (${spill_dir}): ${err}')
				return flushed
			}
			mut vault := new_session_spill_vault(spill_dir)
			model_fp := '${ns_hash:016x}'
			mut inputs := []SessionSpillInput{cap: anchor_hashes.len}
			for ph in anchor_hashes {
				if payload := dt.read_page(ph) {
					inputs << SessionSpillInput{
						session_id:        'anchor_${ph:016x}'
						model_fingerprint: model_fp
						token_ids:         []u32{}
						blocks:            [payload]
						format:            .q4state
						has_format:        true
					}
				}
			}
			if inputs.len > 0 {
				drained := vault.drain_on_sigterm(inputs) or {
					eprintln('[disk_tier] flush_on_unload anchor drain failed (${spill_dir}): ${err}')
					0
				}
				if drained > 0 {
					dt.mu.@lock()
					dt.anchor_spills_drained += u64(drained)
					dt.mu.unlock()
				}
				if drained < inputs.len {
					eprintln('[disk_tier] flush_on_unload anchor drain incomplete (${drained}/${inputs.len}) in ${spill_dir}')
				}
			}
		}
	}
	return flushed
}

pub fn (dt &DiskTier) stats() DiskTierStats {
	dt.mu.rlock()
	defer {
		dt.mu.runlock()
	}
	rc_stats := if dt.range_cache_active {
		dt.range_cache.stats()
	} else {
		range_cache.RangeCacheStats{}
	}
	return DiskTierStats{
		total_pages:               dt.page_index.len
		used_bytes:                dt.used_bytes
		max_bytes:                 dt.max_bytes_limit()
		segment_count:             dt.segments.len
		hits:                      dt.hits
		misses:                    dt.misses
		writes:                    dt.writes
		evictions:                 dt.evictions
		flushes:                   dt.flushes
		admit_after:               dt.admit_after
		admission_admitted:        dt.admission_admitted
		admission_rejected:        dt.admission_rejected
		branch_anchor_admits:      dt.branch_anchor_admits
		io_uring_reads:            dt.io_uring_reads
		io_uring_fallbacks:        dt.io_uring_fallbacks
		o_direct_fallback:         dt.o_direct_fallback
		range_cache_hits:          rc_stats.hits
		range_cache_bytes:         rc_stats.used_bytes
		range_cache_invalidations: dt.range_cache_invalidations
		range_cache_displacements: dt.range_cache_displacements
		anchor_spills_drained:     dt.anchor_spills_drained
		aead_enabled:              dt.aead.enabled
	}
}

pub fn (mut dt DiskTier) issue_prefetch(hashes []u64) &DiskPrefetchTicket {
	dt.begin_demand_read()
	mut jobs := []DiskPrefetchJob{cap: hashes.len}
	mut pinned_segs := []int{cap: hashes.len}
	dt.mu.@lock()
	for i, h in hashes {
		if loc := dt.page_index[h] {
			fd := dt.seg_fds[loc.seg_id] or { -1 }
			dt.acquire_seg_ref_locked(loc.seg_id)
			pinned_segs << loc.seg_id
			jobs << DiskPrefetchJob{
				idx:             i
				phash:           h
				fd:              fd
				path:            dt.segment_path(loc.seg_id)
				offset:          loc.offset
				length:          loc.length
				crc32:           loc.crc32
				expected_crc32c: loc.crc32
				has_crc:         loc.has_crc
				sha256_sum:      loc.sha256_sum
				use_o_direct:    dt.use_o_direct
				verify_sha256:   dt.verify_sha256
			}
		}
	}
	dt.mu.unlock()
	mut ticket := dt.prefetch_ring.issue_prefetch(jobs, hashes)
	ticket.seg_ids = pinned_segs
	return ticket
}

pub fn (mut dt DiskTier) finish_prefetch(t &DiskPrefetchTicket) [][]u8 {
	out := dt.prefetch_ring.finish_prefetch(t)
	dt.end_demand_read()
	if t.seg_ids.len > 0 {
		dt.mu.@lock()
		for seg_id in t.seg_ids {
			dt.release_seg_ref_locked(seg_id)
		}
		dt.mu.unlock()
	}
	return out
}

const disk_prefetch_chunk_bytes = u64(16) * 1024 * 1024
const disk_prefetch_total_bytes_cap = u64(128) * 1024 * 1024

fn prefetch_budget_bytes(len_u64 u64, use_o_direct bool) ?u64 {
	if !use_o_direct {
		return len_u64
	}
	if len_u64 > (~u64(0) / 2) - 4096 {
		return none
	}
	return u64(2) * align4k(len_u64)
}

pub fn (mut dt DiskTier) prefetch_sparse_pages(hashes []u64) int {
	warmed, _ := dt.prefetch_sparse_pages_bounded(hashes, disk_prefetch_chunk_bytes, disk_prefetch_total_bytes_cap)
	return warmed
}

fn (mut dt DiskTier) prefetch_sparse_pages_bounded(hashes []u64, chunk_bytes u64, max_total_bytes u64) (int, int) {
	if hashes.len == 0 || chunk_bytes == 0 || max_total_bytes == 0 {
		return 0, 0
	}
	eff_chunk := if chunk_bytes < max_total_bytes { chunk_bytes } else { max_total_bytes }
	mut chunks := [][]u64{}
	mut chunk_lens := [][]u64{}
	mut cur := []u64{}
	mut cur_lens := []u64{}
	mut cur_bytes := u64(0)
	mut cum_bytes := u64(0)
	mut seen := map[u64]bool{}
	dt.mu.@lock()
	for h in hashes {
		if seen[h] {
			continue
		}
		seen[h] = true
		loc := dt.page_index[h] or {
			dt.echo_stats.requested++
			dt.echo_stats.misses++
			dt.misses++
			continue
		}
		if loc.length <= 0 {
			dt.echo_stats.requested++
			dt.echo_stats.misses++
			dt.misses++
			continue
		}
		len_u64 := u64(loc.length)
		eff_bytes := prefetch_budget_bytes(len_u64, dt.use_o_direct) or {
			dt.echo_stats.requested++
			dt.echo_stats.misses++
			dt.misses++
			continue
		}
		if eff_bytes > eff_chunk {
			dt.echo_stats.requested++
			dt.echo_stats.misses++
			dt.misses++
			continue
		}
		if cum_bytes > max_total_bytes - eff_bytes {
			break
		}
		if cur.len > 0 && cur_bytes > eff_chunk - eff_bytes {
			chunks << cur
			chunk_lens << cur_lens
			cur = []u64{}
			cur_lens = []u64{}
			cur_bytes = 0
		}
		cur << h
		cur_lens << len_u64
		cur_bytes += eff_bytes
		cum_bytes += eff_bytes
	}
	if cur.len > 0 {
		chunks << cur
		chunk_lens << cur_lens
	}
	dt.mu.unlock()
	mut warmed := 0
	for ci, chunk in chunks {
		planned := chunk_lens[ci]
		mut pages, _ := dt.read_pages_batch_uring(chunk, planned)
		dt.mu.@lock()
		for i, h in chunk {
			dt.echo_stats.requested++
			planned_len := planned[i]
			if loc := dt.page_index[h] {
				if loc.length > 0 && u64(loc.length) == planned_len && i < pages.len
					&& pages[i].len == loc.length {
					dt.access_tick++
					dt.touch_page_loc_locked(h, loc, []u32{})
					dt.echo_stats.resident++
					warmed++
				} else {
					dt.echo_stats.misses++
				}
			} else {
				dt.echo_stats.misses++
			}
		}
		dt.mu.unlock()
		pages = [][]u8{}
	}
	return warmed, chunks.len
}

// ---- Admission Policy (admit_after + Branch-Point Anchors) ----

pub fn (mut dt DiskTier) set_admit_after(threshold int) {
	dt.mu.@lock()
	dt.admit_after = if threshold > 0 { threshold } else { 1 }
	dt.mu.unlock()
}

const max_admission_map_entries = 65536

fn (mut dt DiskTier) bump_admission_hit_locked(phash u64) u32 {
	if phash !in dt.admission_hits && dt.admission_hits.len >= max_admission_map_entries {
		for k, _ in dt.admission_hits {
			dt.admission_hits.delete(k)
			if dt.admission_hits.len < max_admission_map_entries {
				break
			}
		}
	}
	hits := (dt.admission_hits[phash] or { u32(0) }) + 1
	dt.admission_hits[phash] = hits
	return hits
}

pub fn (mut dt DiskTier) record_prefix_access(phash u64) u32 {
	if phash == 0 {
		return 0
	}
	dt.mu.@lock()
	hits := dt.bump_admission_hit_locked(phash)
	dt.mu.unlock()
	return hits
}

// should_admit_page gates NVMe writes using admit_after (default 2) so 1-shot
// prompts never thrash disk, while branch-point anchors admit immediately.
pub fn (mut dt DiskTier) should_admit_page(phash u64, is_branch_anchor bool) bool {
	if phash == 0 {
		return false
	}
	dt.mu.@lock()
	defer {
		dt.mu.unlock()
	}
	if phash in dt.page_index {
		return true
	}
	hits := dt.bump_admission_hit_locked(phash)
	if is_branch_anchor {
		if phash !in dt.branch_anchors && dt.branch_anchors.len >= max_admission_map_entries {
			for k, _ in dt.branch_anchors {
				dt.branch_anchors.delete(k)
				if dt.branch_anchors.len < max_admission_map_entries {
					break
				}
			}
		}
		dt.branch_anchors[phash] = true
		dt.branch_anchor_admits++
		dt.admission_admitted++
		return true
	}
	thresh := if dt.admit_after > 0 { u32(dt.admit_after) } else { u32(1) }
	if hits >= thresh {
		dt.admission_admitted++
		return true
	}
	dt.admission_rejected++
	return false
}

pub fn (dt &DiskTier) is_branch_anchor(phash u64) bool {
	dt.mu.rlock()
	defer {
		dt.mu.runlock()
	}
	return dt.branch_anchors[phash] or { false }
}

// detect_branch_point_anchors returns block indices along a prefix chain where
// hit count drops sharply (traffic branches off after block i).
pub fn detect_branch_point_anchors(prefix_hit_counts []u32, min_drop_ratio f64) []int {
	if prefix_hit_counts.len < 2 {
		return []int{}
	}
	mut anchors := []int{}
	for i := 0; i + 1 < prefix_hit_counts.len; i++ {
		cur := prefix_hit_counts[i]
		nxt := prefix_hit_counts[i + 1]
		if cur > nxt && cur > 0 {
			drop_ratio := f64(cur - nxt) / f64(cur)
			if min_drop_ratio <= 0.0 || drop_ratio >= min_drop_ratio {
				anchors << i
			}
		}
	}
	return anchors
}

pub fn (mut dt DiskTier) put_page_admitted(phash u64, data []u8, is_branch_anchor bool) !bool {
	if !dt.should_admit_page(phash, is_branch_anchor) {
		return false
	}
	dt.put_page(phash, data)!
	return true
}

pub fn (mut dt DiskTier) put_page_admitted_with_tokens(phash u64, data []u8, token_ids []u32, is_branch_anchor bool) !bool {
	if !dt.should_admit_page(phash, is_branch_anchor) {
		return false
	}
	dt.put_page_with_tokens(phash, data, token_ids)!
	return true
}
