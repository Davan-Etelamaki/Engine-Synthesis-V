module storage

import math
import os

#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/statvfs.h>
#include <unistd.h>

struct C.statvfs {
mut:
	f_bsize  u64
	f_frsize u64
	f_blocks u64
	f_bfree  u64
	f_bavail u64
}

fn C.statvfs(path &char, buf &C.statvfs) int
fn C.unlink(path &char) int
fn C.rename(oldpath &char, newpath &char) int

// ---- 1. O_DIRECT Unlinked NVMe KV Spill Store ----

pub const kv_spill_page_align_bytes = u64(4096)
pub const kv_spill_default_crc_window_bytes = u64(16 * 1024 * 1024)
pub const kv_spill_default_free_floor_bytes = u64(2) * u64(1024) * u64(1024) * u64(1024)

pub struct UnlinkedKvSpillConfig {
pub:
	dir              string
	min_free_bytes   u64 = kv_spill_default_free_floor_bytes
	crc_window_bytes u64 = kv_spill_default_crc_window_bytes
}

pub struct KvPageRun {
pub:
	start_offset u64
	byte_len     u64
	page_indices []int
}

pub struct KvSpillLayerSpan {
pub:
	rel_offset  u64
	byte_len    u64
	whole_crc32 u32
	window_crcs []u32
}

pub struct KvSpillPrefixHandle {
pub:
	prefix_id       u64
	file_offset     u64
	aligned_bytes   u64
	raw_bytes       u64
	record_crc32    u32
	layers          []KvSpillLayerSpan
	coalesced_runs  int
pub mut:
	poisoned        bool
}

pub struct UnlinkedKvSpillStore {
pub:
	dir              string
	min_free_bytes   u64
	crc_window_bytes u64
	using_o_direct   bool
pub mut:
	fd             int = -1
	next_offset    u64
	records        map[u64]KvSpillPrefixHandle
	poisoned_count int
	closed         bool
}

fn query_available_disk_bytes(dir string) !u64 {
	mut st := C.statvfs{}
	if C.statvfs(&char(dir.str), &st) != 0 {
		return error('statvfs failed for ${dir} (errno=${C.errno})')
	}
	blk_size := if st.f_frsize > 0 { st.f_frsize } else { st.f_bsize }
	if blk_size == 0 {
		return error('statvfs returned zero block size for ${dir}')
	}
	if st.f_bavail > u64(0xffffffffffffffff) / blk_size {
		return u64(0xffffffffffffffff)
	}
	return st.f_bavail * blk_size
}

fn compute_windowed_crcs(data []u8, window_bytes u64) []u32 {
	if data.len == 0 {
		return []u32{}
	}
	mut out := []u32{}
	mut off := 0
	win := int(window_bytes)
	for off < data.len {
		mut end := off + win
		if end > data.len {
			end = data.len
		}
		out << crc32c(data[off..end])
		off = end
	}
	return out
}

// Coalesces 4 KiB-aligned page offsets into maximal contiguous I/O runs.
pub fn coalesce_aligned_page_runs(page_offsets []u64, page_size u64) ![]KvPageRun {
	if page_size == 0 || page_size % kv_spill_page_align_bytes != 0 {
		return error('coalesce_aligned_page_runs: page_size ${page_size} must be a positive multiple of 4096')
	}
	if page_offsets.len == 0 {
		return []KvPageRun{}
	}
	mut order := []int{len: page_offsets.len}
	for i := 0; i < page_offsets.len; i++ {
		if page_offsets[i] % kv_spill_page_align_bytes != 0 {
			return error('coalesce_aligned_page_runs: offset ${page_offsets[i]} at index ${i} is not 4 KiB aligned')
		}
		order[i] = i
	}
	// Insertion sort indices by offset ascending (stable, zero extra allocations).
	for i := 1; i < order.len; i++ {
		key_idx := order[i]
		key_off := page_offsets[key_idx]
		mut j := i - 1
		for j >= 0 && page_offsets[order[j]] > key_off {
			order[j + 1] = order[j]
			j--
		}
		order[j + 1] = key_idx
	}
	mut runs := []KvPageRun{}
	mut cur_start := page_offsets[order[0]]
	mut cur_len := page_size
	mut cur_indices := [order[0]]
	for k := 1; k < order.len; k++ {
		idx := order[k]
		off := page_offsets[idx]
		cur_end := cur_start + cur_len
		if off < cur_end {
			return error('coalesce_aligned_page_runs: overlapping or duplicate page offset ${off}')
		}
		if off == cur_end {
			cur_len += page_size
			cur_indices << idx
		} else {
			runs << KvPageRun{
				start_offset: cur_start
				byte_len:     cur_len
				page_indices: cur_indices
			}
			cur_start = off
			cur_len = page_size
			cur_indices = [idx]
		}
	}
	runs << KvPageRun{
		start_offset: cur_start
		byte_len:     cur_len
		page_indices: cur_indices
	}
	return runs
}

// Opens an unlinked O_DIRECT (with buffered fallback on tmpfs/non-direct FS) NVMe KV spill store.
// The backing file is unlinked immediately after creation so crash/SIGKILL leaves zero orphan files.
pub fn open_unlinked_kv_spill_store(cfg UnlinkedKvSpillConfig) !&UnlinkedKvSpillStore {
	if cfg.dir.len == 0 || !os.is_dir(cfg.dir) {
		return error('open_unlinked_kv_spill_store: dir must be an existing directory')
	}
	win := if cfg.crc_window_bytes == 0 {
		kv_spill_default_crc_window_bytes
	} else {
		cfg.crc_window_bytes
	}
	if win % kv_spill_page_align_bytes != 0 || win > u64(0x7fffffff) {
		return error('open_unlinked_kv_spill_store: crc_window_bytes ${win} must be a 4 KiB-aligned positive <= 2 GiB value')
	}
	floor := if cfg.min_free_bytes == 0 {
		kv_spill_default_free_floor_bytes
	} else {
		cfg.min_free_bytes
	}
	avail := query_available_disk_bytes(cfg.dir)!
	if avail < floor {
		return error('open_unlinked_kv_spill_store: free disk ${avail} B below floor ${floor} B')
	}
	mut fd := -1
	mut using_direct := false
	pid := os.getpid()
	for attempt := 0; attempt < 32; attempt++ {
		path := os.join_path(cfg.dir, '.es_kv_spill_unlinked_${pid}_${random_hex_12()}_${attempt}.bin')
		fd = C.open(&char(path.str),
			C.O_RDWR | C.O_CREAT | C.O_EXCL | disk_open_safe_flags | disk_o_direct, u32(0o600))
		if fd >= 0 {
			using_direct = true
			if C.unlink(&char(path.str)) != 0 {
				if C.close(fd) != 0 {
					eprintln('[odirect_kv_spill] WARN: close failed after unlink error for ${path} (errno=${C.errno})')
				}
				return error('open_unlinked_kv_spill_store: unlink failed for ${path} (errno=${C.errno})')
			}
			break
		}
		// Retry without O_DIRECT if filesystem does not support direct I/O (e.g. tmpfs).
		if C.errno == C.EINVAL || C.errno == C.EOPNOTSUPP {
			fd = C.open(&char(path.str), C.O_RDWR | C.O_CREAT | C.O_EXCL | disk_open_safe_flags,
				u32(0o600))
			if fd >= 0 {
				using_direct = false
				if C.unlink(&char(path.str)) != 0 {
					if C.close(fd) != 0 {
						eprintln('[odirect_kv_spill] WARN: close failed after unlink error for ${path} (errno=${C.errno})')
					}
					return error('open_unlinked_kv_spill_store: unlink failed for ${path} (errno=${C.errno})')
				}
				break
			}
		}
		if C.errno != C.EEXIST {
			return error('open_unlinked_kv_spill_store: open failed in ${cfg.dir} (errno=${C.errno})')
		}
	}
	if fd < 0 {
		return error('open_unlinked_kv_spill_store: failed to create unique unlinked file in ${cfg.dir}')
	}
	return &UnlinkedKvSpillStore{
		dir:              cfg.dir
		min_free_bytes:   floor
		crc_window_bytes: win
		using_o_direct:   using_direct
		fd:               fd
		records:          map[u64]KvSpillPrefixHandle{}
	}
}

pub fn (mut s UnlinkedKvSpillStore) close() {
	if !s.closed && s.fd >= 0 {
		_ = C.close(s.fd)
		s.fd = -1
		s.closed = true
	}
	s.records.clear()
}

// Writes all layers of a prefix as a single 4 KiB-aligned coalesced run with whole-record
// and per-window CRC-32C checksums, refusing writes if free disk space would drop below the floor.
pub fn (mut s UnlinkedKvSpillStore) spill_prefix_layers(prefix_id u64, layers [][]u8) !KvSpillPrefixHandle {
	if s.closed || s.fd < 0 {
		return error('spill_prefix_layers: spill store is closed')
	}
	if layers.len == 0 {
		return error('spill_prefix_layers: layers must be non-empty')
	}
	mut raw_total := u64(0)
	mut spans := []KvSpillLayerSpan{cap: layers.len}
	for i, layer in layers {
		if layer.len == 0 {
			return error('spill_prefix_layers: layer ${i} is empty')
		}
		if u64(layer.len) > u64(0x7fffffff) - raw_total {
			return error('spill_prefix_layers: prefix payload exceeds 2 GiB record limit')
		}
		spans << KvSpillLayerSpan{
			rel_offset:  raw_total
			byte_len:    u64(layer.len)
			whole_crc32: crc32c(layer)
			window_crcs: compute_windowed_crcs(layer, s.crc_window_bytes)
		}
		raw_total += u64(layer.len)
	}
	aligned_total := align4k(raw_total)
	avail := query_available_disk_bytes(s.dir)!
	if avail < s.min_free_bytes || avail - s.min_free_bytes < aligned_total {
		return error('spill_prefix_layers: refusing spill of ${aligned_total} B (avail=${avail} B, floor=${s.min_free_bytes} B)')
	}
	// Verify coalesced 4 KiB page run layout for the write window.
	n_pages := int(aligned_total / kv_spill_page_align_bytes)
	mut page_offs := []u64{len: n_pages}
	file_off := align4k(s.next_offset)
	for p := 0; p < n_pages; p++ {
		page_offs[p] = file_off + u64(p) * kv_spill_page_align_bytes
	}
	runs := coalesce_aligned_page_runs(page_offs, kv_spill_page_align_bytes)!
	mut abuf := unsafe { nil }
	if C.posix_memalign(&abuf, kv_spill_page_align_bytes, aligned_total) != 0 || abuf == unsafe { nil } {
		return error('spill_prefix_layers: posix_memalign failed for ${aligned_total} B')
	}
	defer {
		C.free(abuf)
	}
	unsafe {
		C.memset(abuf, 0, aligned_total)
	}
	for i, layer in layers {
		unsafe {
			C.memcpy(voidptr(u64(abuf) + spans[i].rel_offset), layer.data, u64(layer.len))
		}
	}
	rec_crc := crc32c_ptr(unsafe { &u8(abuf) }, int(raw_total))
	mut written := u64(0)
	for written < aligned_total {
		rem := aligned_total - written
		chunk := if rem > s.crc_window_bytes { s.crc_window_bytes } else { rem }
		nw := pwrite_all(s.fd, unsafe { voidptr(u64(abuf) + written) }, int(chunk), file_off + written)
		if nw != int(chunk) {
			return error('spill_prefix_layers: short pwrite at offset ${file_off + written} (${nw}/${chunk})')
		}
		written += u64(nw)
	}
	if !s.using_o_direct {
		advise_dontneed(s.fd, i64(file_off), i64(aligned_total), 'unlinked_kv_spill')
	}
	s.next_offset = file_off + aligned_total
	handle := KvSpillPrefixHandle{
		prefix_id:      prefix_id
		file_offset:    file_off
		aligned_bytes:  aligned_total
		raw_bytes:      raw_total
		record_crc32:   rec_crc
		layers:         spans
		coalesced_runs: runs.len
		poisoned:       false
	}
	if prefix_id !in s.records && s.records.len >= 65536 {
		mut evict_id := u64(0)
		mut evict_off := u64(0xffffffffffffffff)
		mut found := false
		for pid, rec in s.records {
			if rec.poisoned || !found || rec.file_offset < evict_off {
				evict_id = pid
				evict_off = rec.file_offset
				found = true
				if rec.poisoned {
					break
				}
			}
		}
		if found {
			s.records.delete(evict_id)
		}
	}
	s.records[prefix_id] = handle
	return handle
}

fn (mut s UnlinkedKvSpillStore) poison_prefix(prefix_id u64) {
	if mut rec := s.records[prefix_id] {
		if !rec.poisoned {
			rec.poisoned = true
			s.records[prefix_id] = rec
			s.poisoned_count++
		}
	}
}

// Restores all layers of a spilled prefix atomically (all-or-nothing).
// If whole-record CRC or any per-window/layer CRC fails, poisons the prefix handle and returns an error.
pub fn (mut s UnlinkedKvSpillStore) restore_prefix_layers(prefix_id u64) ![][]u8 {
	if s.closed || s.fd < 0 {
		return error('restore_prefix_layers: spill store is closed')
	}
	rec := s.records[prefix_id] or {
		return error('restore_prefix_layers: unknown prefix_id 0x${prefix_id:016x}')
	}
	if rec.poisoned {
		return error('restore_prefix_layers: prefix 0x${prefix_id:016x} handle is poisoned')
	}
	mut abuf := unsafe { nil }
	if C.posix_memalign(&abuf, kv_spill_page_align_bytes, rec.aligned_bytes) != 0 || abuf == unsafe { nil } {
		return error('restore_prefix_layers: posix_memalign failed for ${rec.aligned_bytes} B')
	}
	defer {
		C.free(abuf)
	}
	mut total_read := u64(0)
	for total_read < rec.aligned_bytes {
		rem := rec.aligned_bytes - total_read
		chunk := if rem > s.crc_window_bytes { s.crc_window_bytes } else { rem }
		nr := pread_all(s.fd, unsafe { voidptr(u64(abuf) + total_read) }, int(chunk), rec.file_offset + total_read)
		if nr != int(chunk) {
			s.poison_prefix(prefix_id)
			return error('restore_prefix_layers: short pread on prefix 0x${prefix_id:016x} (${nr}/${chunk})')
		}
		total_read += u64(nr)
	}
	got_rec_crc := crc32c_ptr(unsafe { &u8(abuf) }, int(rec.raw_bytes))
	if got_rec_crc != rec.record_crc32 {
		s.poison_prefix(prefix_id)
		return error('restore_prefix_layers: whole-record CRC mismatch on prefix 0x${prefix_id:016x}')
	}
	// Stage every layer and verify both per-window and whole-layer CRCs before returning anything.
	mut staged := [][]u8{cap: rec.layers.len}
	for i, span in rec.layers {
		mut layer := []u8{len: int(span.byte_len)}
		unsafe {
			C.memcpy(layer.data, voidptr(u64(abuf) + span.rel_offset), span.byte_len)
		}
		got_wins := compute_windowed_crcs(layer, s.crc_window_bytes)
		if got_wins.len != span.window_crcs.len {
			s.poison_prefix(prefix_id)
			return error('restore_prefix_layers: layer ${i} window count mismatch on prefix 0x${prefix_id:016x}')
		}
		for w := 0; w < got_wins.len; w++ {
			if got_wins[w] != span.window_crcs[w] {
				s.poison_prefix(prefix_id)
				return error('restore_prefix_layers: layer ${i} window ${w} CRC mismatch on prefix 0x${prefix_id:016x}')
			}
		}
		if crc32c(layer) != span.whole_crc32 {
			s.poison_prefix(prefix_id)
			return error('restore_prefix_layers: layer ${i} whole CRC mismatch on prefix 0x${prefix_id:016x}')
		}
		staged << layer
	}
	return staged
}

// ---- 2. Atomic Cold Session Checkpoint ----

pub const cold_session_ckpt_magic = 'ESCSCKPT'
const cold_session_ckpt_version = u32(1)
pub const cold_ckpt_flag_bf16_gist = u32(1 << 0)
const cold_ckpt_valid_flags_mask = cold_ckpt_flag_bf16_gist
const cold_ckpt_min_header_bytes = 8 + 4 + 4 + 4 + 4 + 4 + 4 + 4 + 4 + 4 + 4 + 8 + 8 + 4 + 4

pub enum ColdCkptRopeLayout as u32 {
	neox             = 0
	interleaved      = 1
	yarn_neox        = 2
	yarn_interleaved = 3
}

pub struct ColdSessionCkptSpec {
pub:
	model_fp         string
	session_id       string
	num_layers       u32
	num_kv_heads     u32
	head_dim         u32
	seq_len          u32
	rope_layout      ColdCkptRopeLayout
	flags            u32
	max_decode_count u64 = u64(64 * 1024 * 1024)
}

pub struct ColdSessionCkptMeta {
pub:
	spec          ColdSessionCkptSpec
	elem_count    u64
	payload_bytes u64
	header_crc32  u32
	payload_crc32 u32
}

pub struct ColdSessionCkptData {
pub:
	meta      ColdSessionCkptMeta
	token_ids []u32
	kv_values []f32
}

fn checked_mul_u64(a u64, b u64) !u64 {
	if a == 0 || b == 0 {
		return u64(0)
	}
	if a > u64(0xffffffffffffffff) / b {
		return error('checked_mul_u64 overflow (${a} * ${b})')
	}
	return a * b
}

fn checked_ckpt_elem_count(num_layers u32, num_kv_heads u32, head_dim u32, seq_len u32) !u64 {
	if num_layers == 0 || num_kv_heads == 0 || head_dim == 0 || seq_len == 0 {
		return error('cold session ckpt shape dimensions must all be positive')
	}
	mut n := checked_mul_u64(u64(num_layers), u64(num_kv_heads))!
	n = checked_mul_u64(n, u64(head_dim))!
	n = checked_mul_u64(n, u64(seq_len))!
	return n
}

fn decode_rope_layout_checked(raw u32) !ColdCkptRopeLayout {
	return match raw {
		0 { ColdCkptRopeLayout.neox }
		1 { ColdCkptRopeLayout.interleaved }
		2 { ColdCkptRopeLayout.yarn_neox }
		3 { ColdCkptRopeLayout.yarn_interleaved }
		else { error('cold session ckpt: unsupported RoPE layout id ${raw}') }
	}
}

// Atomically writes a cold session checkpoint via mode 0600 .tmp.<pid> + fsync + rename.
// Supports optional BF16 gist compression (cold_ckpt_flag_bf16_gist) and enforces max_decode_count.
pub fn write_cold_session_ckpt_atomic(path string, spec ColdSessionCkptSpec, token_ids []u32, kv_values []f32) !ColdSessionCkptMeta {
	if path.len == 0 || spec.model_fp.len == 0 || spec.session_id.len == 0 {
		return error('write_cold_session_ckpt_atomic: path, model_fp, and session_id must be non-empty')
	}
	if (spec.flags & ~cold_ckpt_valid_flags_mask) != 0 {
		return error('write_cold_session_ckpt_atomic: unsupported flags 0x${spec.flags:08x}')
	}
	if spec.max_decode_count == 0 {
		return error('write_cold_session_ckpt_atomic: max_decode_count must be positive')
	}
	elem_count := checked_ckpt_elem_count(spec.num_layers, spec.num_kv_heads, spec.head_dim,
		spec.seq_len)!
	if elem_count > spec.max_decode_count || u64(token_ids.len) > spec.max_decode_count {
		return error('write_cold_session_ckpt_atomic: element or token count exceeds max_decode_count (${spec.max_decode_count})')
	}
	if u64(token_ids.len) != u64(spec.seq_len) {
		return error('write_cold_session_ckpt_atomic: token_ids len ${token_ids.len} != seq_len ${spec.seq_len}')
	}
	if u64(kv_values.len) != elem_count {
		return error('write_cold_session_ckpt_atomic: kv_values len ${kv_values.len} != shape product ${elem_count}')
	}
	use_bf16 := (spec.flags & cold_ckpt_flag_bf16_gist) != 0
	bpe := if use_bf16 { u64(2) } else { u64(4) }
	payload_bytes := checked_mul_u64(elem_count, bpe)!
	if payload_bytes > u64(0x7fffffff) {
		return error('write_cold_session_ckpt_atomic: payload_bytes ${payload_bytes} exceeds 2 GiB limit')
	}
	mut payload := []u8{len: int(payload_bytes)}
	for i := 0; i < kv_values.len; i++ {
		v := kv_values[i]
		if math.is_nan(f64(v)) || math.is_inf(f64(v), 0) {
			return error('write_cold_session_ckpt_atomic: non-finite kv value at index ${i}')
		}
		if use_bf16 {
			b16 := f32_to_bf16_rne(v)
			payload[i * 2] = u8(b16 & u16(0xff))
			payload[i * 2 + 1] = u8((b16 >> 8) & u16(0xff))
		} else {
			bits := math.f32_bits(v)
			payload[i * 4] = u8(bits & u32(0xff))
			payload[i * 4 + 1] = u8((bits >> 8) & u32(0xff))
			payload[i * 4 + 2] = u8((bits >> 16) & u32(0xff))
			payload[i * 4 + 3] = u8((bits >> 24) & u32(0xff))
		}
	}
	mut hdr := []u8{cap: cold_ckpt_min_header_bytes + spec.model_fp.len + spec.session_id.len + token_ids.len * 4}
	hdr << cold_session_ckpt_magic.bytes()
	append_u32_le(mut hdr, cold_session_ckpt_version)
	append_u32_le(mut hdr, spec.flags)
	append_u32_le(mut hdr, u32(spec.rope_layout))
	append_u32_le(mut hdr, spec.num_layers)
	append_u32_le(mut hdr, spec.num_kv_heads)
	append_u32_le(mut hdr, spec.head_dim)
	append_u32_le(mut hdr, spec.seq_len)
	append_u32_le(mut hdr, u32(spec.model_fp.len))
	hdr << spec.model_fp.bytes()
	append_u32_le(mut hdr, u32(spec.session_id.len))
	hdr << spec.session_id.bytes()
	append_u32_le(mut hdr, u32(token_ids.len))
	for tok in token_ids {
		append_u32_le(mut hdr, tok)
	}
	append_u64_le(mut hdr, elem_count)
	append_u64_le(mut hdr, payload_bytes)
	hdr_crc := crc32c(hdr)
	pay_crc := crc32c(payload)
	append_u32_le(mut hdr, hdr_crc)
	append_u32_le(mut hdr, pay_crc)

	mut full := []u8{cap: hdr.len + payload.len}
	full << hdr
	full << payload

	parent := os.dir(path)
	if parent.len > 0 && !os.is_dir(parent) {
		os.mkdir_all(parent)!
	}
	tmp_path := unique_temp_path(path)
	fd := C.open(&char(tmp_path.str), C.O_RDWR | C.O_CREAT | C.O_EXCL | disk_open_safe_flags,
		u32(0o600))
	if fd < 0 {
		return error('write_cold_session_ckpt_atomic: open failed for ${tmp_path} (errno=${C.errno})')
	}
	wn := pwrite_all(fd, full.data, full.len, 0)
	if wn != full.len {
		if C.close(fd) != 0 {
			eprintln('[odirect_kv_spill] WARN: close failed on ${tmp_path} (errno=${C.errno})')
		}
		remove_tmp_checked(tmp_path, 'cold_session_ckpt_tmp')
		return error('write_cold_session_ckpt_atomic: short write ${wn}/${full.len} on ${tmp_path}')
	}
	full_sha := sha256_bytes32(full)
	verify_cold_readback_sha256(fd, u64(full.len), full_sha, false, 'cold_session_ckpt_tmp') or {
		if C.close(fd) != 0 {
			eprintln('[odirect_kv_spill] WARN: close failed after readback error on ${tmp_path} (errno=${C.errno})')
		}
		remove_tmp_checked(tmp_path, 'cold_session_ckpt_tmp')
		return error('write_cold_session_ckpt_atomic: ${err}')
	}
	cl_rc := C.close(fd)
	if cl_rc != 0 {
		remove_tmp_checked(tmp_path, 'cold_session_ckpt_tmp')
		return error('write_cold_session_ckpt_atomic: close failed on ${tmp_path} (errno=${C.errno})')
	}
	atomic_install_or_exchange_file(tmp_path, path, 'cold_session_ckpt_tmp') or {
		if os.exists(tmp_path) {
			remove_tmp_checked(tmp_path, 'cold_session_ckpt_tmp')
		}
		return error('write_cold_session_ckpt_atomic: ${err}')
	}
	return ColdSessionCkptMeta{
		spec:          spec
		elem_count:    elem_count
		payload_bytes: payload_bytes
		header_crc32:  hdr_crc
		payload_crc32: pay_crc
	}
}

// Reads and validates the fixed 36-byte checkpoint header dimensions and RoPE
// layout so boot restore does not hardcode head_dim or tensor shape.
fn read_cold_session_ckpt_header_spec(path string) !ColdSessionCkptSpec {
	mut fd := C.open(&char(path.str), C.O_RDONLY | disk_open_safe_flags, u32(0))
	if fd < 0 {
		return error('read_cold_session_ckpt_header_spec: open failed for ${path}')
	}
	defer {
		_ = C.close(fd)
	}
	mut hdr := []u8{len: 36}
	nr := pread_all(fd, hdr.data, 36, 0)
	if nr < 36 {
		return error('read_cold_session_ckpt_header_spec: truncated header (${nr}/36 B)')
	}
	if hdr[0..8].bytestr() != cold_session_ckpt_magic {
		return error('read_cold_session_ckpt_header_spec: invalid magic')
	}
	ver := read_u32_le(hdr, 8)
	if ver != cold_session_ckpt_version {
		return error('read_cold_session_ckpt_header_spec: unsupported version ${ver}')
	}
	flags := read_u32_le(hdr, 12)
	if (flags & ~cold_ckpt_valid_flags_mask) != 0 {
		return error('read_cold_session_ckpt_header_spec: unknown flags 0x${flags:08x}')
	}
	rope_layout := decode_rope_layout_checked(read_u32_le(hdr, 16))!
	num_layers := read_u32_le(hdr, 20)
	num_kv_heads := read_u32_le(hdr, 24)
	head_dim := read_u32_le(hdr, 28)
	seq_len := read_u32_le(hdr, 32)
	_ = checked_ckpt_elem_count(num_layers, num_kv_heads, head_dim, seq_len)!
	return ColdSessionCkptSpec{
		num_layers:   num_layers
		num_kv_heads: num_kv_heads
		head_dim:     head_dim
		seq_len:      seq_len
		rope_layout:  rope_layout
		flags:        flags
	}
}

// Fail-closed verified cold session checkpoint reader: validates magic, version, flags,
// RoPE layout, tensor shape, fingerprints, max_decode_count bomb cap, and header+payload CRCs.
pub fn read_cold_session_ckpt_verified(path string, expected ColdSessionCkptSpec) !ColdSessionCkptData {
	if expected.max_decode_count == 0 {
		return error('read_cold_session_ckpt_verified: expected.max_decode_count must be positive')
	}
	raw := read_bytes_safe_nofollow(path)!
	raw_len := u64(raw.len)
	if raw_len < u64(cold_ckpt_min_header_bytes) {
		return error('read_cold_session_ckpt_verified: file truncated (${raw.len} B)')
	}
	if raw[0..8].bytestr() != cold_session_ckpt_magic {
		return error('read_cold_session_ckpt_verified: invalid magic')
	}
	ver := read_u32_le(raw, 8)
	if ver != cold_session_ckpt_version {
		return error('read_cold_session_ckpt_verified: unsupported version ${ver}')
	}
	flags := read_u32_le(raw, 12)
	if (flags & ~cold_ckpt_valid_flags_mask) != 0 {
		return error('read_cold_session_ckpt_verified: unknown flags 0x${flags:08x}')
	}
	rope_layout := decode_rope_layout_checked(read_u32_le(raw, 16))!
	if rope_layout != expected.rope_layout {
		return error('read_cold_session_ckpt_verified: RoPE layout mismatch (${rope_layout} != ${expected.rope_layout})')
	}
	num_layers := read_u32_le(raw, 20)
	num_kv_heads := read_u32_le(raw, 24)
	head_dim := read_u32_le(raw, 28)
	seq_len := read_u32_le(raw, 32)
	if num_layers != expected.num_layers || num_kv_heads != expected.num_kv_heads
		|| head_dim != expected.head_dim {
		return error('read_cold_session_ckpt_verified: shape mismatch (${num_layers}x${num_kv_heads}x${head_dim} != ${expected.num_layers}x${expected.num_kv_heads}x${expected.head_dim})')
	}
	if expected.seq_len > 0 && seq_len != expected.seq_len {
		return error('read_cold_session_ckpt_verified: seq_len mismatch (${seq_len} != ${expected.seq_len})')
	}
	mut pos := u64(36)
	if raw_len - pos < 4 {
		return error('read_cold_session_ckpt_verified: truncated model_fp length')
	}
	mfp_len := u64(read_u32_le(raw, int(pos)))
	pos += 4
	if mfp_len == 0 || mfp_len > raw_len - pos {
		return error('read_cold_session_ckpt_verified: invalid model_fp length ${mfp_len}')
	}
	model_fp := raw[int(pos)..int(pos + mfp_len)].bytestr()
	pos += mfp_len
	if expected.model_fp.len > 0 && model_fp != expected.model_fp {
		return error('read_cold_session_ckpt_verified: model_fp mismatch (${model_fp} != ${expected.model_fp})')
	}
	if raw_len - pos < 4 {
		return error('read_cold_session_ckpt_verified: truncated session_id length')
	}
	sid_len := u64(read_u32_le(raw, int(pos)))
	pos += 4
	if sid_len == 0 || sid_len > raw_len - pos {
		return error('read_cold_session_ckpt_verified: invalid session_id length ${sid_len}')
	}
	session_id := raw[int(pos)..int(pos + sid_len)].bytestr()
	pos += sid_len
	if expected.session_id.len > 0 && session_id != expected.session_id {
		return error('read_cold_session_ckpt_verified: session_id mismatch (${session_id} != ${expected.session_id})')
	}
	if raw_len - pos < 4 {
		return error('read_cold_session_ckpt_verified: truncated token_count')
	}
	tok_count := u64(read_u32_le(raw, int(pos)))
	pos += 4
	if tok_count != u64(seq_len) || tok_count > expected.max_decode_count {
		return error('read_cold_session_ckpt_verified: token_count ${tok_count} violates seq_len/max_decode_count')
	}
	tok_bytes := checked_mul_u64(tok_count, u64(4))!
	if raw_len - pos < tok_bytes + u64(24) {
		return error('read_cold_session_ckpt_verified: truncated token list or header tail')
	}
	mut toks := []u32{len: int(tok_count)}
	for i := 0; i < int(tok_count); i++ {
		toks[i] = read_u32_le(raw, int(pos))
		pos += 4
	}
	elem_count := read_u64_le(raw, int(pos))
	pos += 8
	payload_bytes := read_u64_le(raw, int(pos))
	pos += 8
	hdr_end := pos
	exp_hdr_crc := read_u32_le(raw, int(pos))
	pos += 4
	exp_pay_crc := read_u32_le(raw, int(pos))
	pos += 4
	if crc32c(raw[0..int(hdr_end)]) != exp_hdr_crc {
		return error('read_cold_session_ckpt_verified: header CRC32C mismatch')
	}
	// Enforce max_decode_count bomb cap and exact shape consistency BEFORE allocating decode buffer.
	if elem_count > expected.max_decode_count {
		return error('read_cold_session_ckpt_verified: elem_count ${elem_count} exceeds max_decode_count ${expected.max_decode_count}')
	}
	shape_elems := checked_ckpt_elem_count(num_layers, num_kv_heads, head_dim, seq_len)!
	if elem_count != shape_elems {
		return error('read_cold_session_ckpt_verified: elem_count ${elem_count} != shape product ${shape_elems}')
	}
	use_bf16 := (flags & cold_ckpt_flag_bf16_gist) != 0
	bpe := if use_bf16 { u64(2) } else { u64(4) }
	expected_payload := checked_mul_u64(elem_count, bpe)!
	if payload_bytes != expected_payload || raw_len - pos != payload_bytes {
		return error('read_cold_session_ckpt_verified: payload byte mismatch (hdr=${payload_bytes}, exp=${expected_payload}, rem=${raw_len - pos})')
	}
	payload := raw[int(pos)..int(pos + payload_bytes)]
	if crc32c(payload) != exp_pay_crc {
		return error('read_cold_session_ckpt_verified: payload CRC32C mismatch')
	}
	mut vals := []f32{len: int(elem_count)}
	for i := 0; i < int(elem_count); i++ {
		v := if use_bf16 {
			b16 := u16(payload[i * 2]) | (u16(payload[i * 2 + 1]) << 8)
			bf16_u16_to_f32(b16)
		} else {
			math.f32_from_bits(read_u32_le(payload, i * 4))
		}
		if math.is_nan(f64(v)) || math.is_inf(f64(v), 0) {
			return error('read_cold_session_ckpt_verified: decoded non-finite value at index ${i}')
		}
		vals[i] = v
	}
	return ColdSessionCkptData{
		meta:      ColdSessionCkptMeta{
			spec:          ColdSessionCkptSpec{
				model_fp:         model_fp
				session_id:       session_id
				num_layers:       num_layers
				num_kv_heads:     num_kv_heads
				head_dim:         head_dim
				seq_len:          seq_len
				rope_layout:      rope_layout
				flags:            flags
				max_decode_count: expected.max_decode_count
			}
			elem_count:    elem_count
			payload_bytes: payload_bytes
			header_crc32:  exp_hdr_crc
			payload_crc32: exp_pay_crc
		}
		token_ids: toks
		kv_values: vals
	}
}

// ---- 3. 101-Bit Unaligned Packed Sorted Index ----

pub const packed_index101_max_keys = 320
pub const packed_index101_key_bits = 101
pub const packed_index101_data_bytes = 4040 // 320 * 101 / 8 = 4040 B exact
pub const packed_index101_tail_slack_bytes = 8
pub const packed_index101_buf_bytes = packed_index101_data_bytes + packed_index101_tail_slack_bytes
pub const packed_key101_max_50bit = (u64(1) << 50) - u64(1)
const packed_key101_mask13 = (u64(1) << 13) - u64(1)
const packed_key101_mask37 = (u64(1) << 37) - u64(1)

pub struct PackedKey101 {
pub:
	offset u64 // 50-bit unsigned: [0, 2^50 - 1]
	bank   u64 // 50-bit unsigned: [0, 2^50 - 1]
	side   u8  // 1-bit: 0 or 1
}

// Fixed-capacity sorted set packing up to 320 101-bit keys with 8-byte tail slack
// for UB-free unaligned u64 loads/stores.
pub struct PackedSortedIndex101 {
pub mut:
	len int
	buf [4048]u8
}

fn validate_packed_key101(k PackedKey101) ! {
	if k.offset > packed_key101_max_50bit || k.bank > packed_key101_max_50bit || k.side > u8(1) {
		return error('PackedKey101 field out of range (offset=${k.offset}, bank=${k.bank}, side=${k.side})')
	}
}

@[inline]
fn cmp_packed_key101(a PackedKey101, b PackedKey101) int {
	if a.offset != b.offset {
		return if a.offset < b.offset { -1 } else { 1 }
	}
	if a.bank != b.bank {
		return if a.bank < b.bank { -1 } else { 1 }
	}
	if a.side != b.side {
		return if a.side < b.side { -1 } else { 1 }
	}
	return 0
}

@[inline]
fn load_u64_unaligned(base &u8, byte_off int) u64 {
	mut val := u64(0)
	unsafe {
		C.memcpy(&val, base + byte_off, u64(8))
	}
	return val
}

@[inline]
fn store_u64_unaligned(base &u8, byte_off int, val u64) {
	v := val
	unsafe {
		C.memcpy(base + byte_off, &v, u64(8))
	}
}

@[inline]
fn unpack_key101_from_buf(base &u8, slot int) PackedKey101 {
	bit_pos := slot * packed_index101_key_bits
	byte_pos := bit_pos >> 3
	s := u32(bit_pos & 7)
	w0 := load_u64_unaligned(base, byte_pos)
	w1 := load_u64_unaligned(base, byte_pos + 8)
	lo := if s == 0 { w0 } else { (w0 >> s) | (w1 << (u32(64) - s)) }
	hi := (w1 >> s) & packed_key101_mask37
	return PackedKey101{
		offset: ((lo >> 51) & packed_key101_mask13) | (hi << 13)
		bank:   (lo >> 1) & packed_key101_max_50bit
		side:   u8(lo & u64(1))
	}
}

@[inline]
fn pack_key101_into_buf(base &u8, slot int, k PackedKey101) {
	lo := u64(k.side & u8(1)) | ((k.bank & packed_key101_max_50bit) << 1) | ((k.offset & packed_key101_mask13) << 51)
	hi := (k.offset >> 13) & packed_key101_mask37
	bit_pos := slot * packed_index101_key_bits
	byte_pos := bit_pos >> 3
	s := u32(bit_pos & 7)
	mut w0 := load_u64_unaligned(base, byte_pos)
	mut w1 := load_u64_unaligned(base, byte_pos + 8)
	if s == 0 {
		w0 = lo
		w1 = (w1 & ~packed_key101_mask37) | hi
	} else {
		low_keep := (u64(1) << s) - u64(1)
		w0 = (w0 & low_keep) | (lo << s)
		w1_clear := (u64(1) << (s + u32(37))) - u64(1)
		w1 = (w1 & ~w1_clear) | (lo >> (u32(64) - s)) | (hi << s)
	}
	store_u64_unaligned(base, byte_pos, w0)
	store_u64_unaligned(base, byte_pos + 8, w1)
}

pub fn (idx &PackedSortedIndex101) get(i int) !PackedKey101 {
	if i < 0 || i >= idx.len {
		return error('PackedSortedIndex101.get: index ${i} out of bounds (len=${idx.len})')
	}
	return unpack_key101_from_buf(&idx.buf[0], i)
}

// O(log N) binary search returning the count of stored keys strictly less than `key`.
pub fn (idx &PackedSortedIndex101) rank_before(key PackedKey101) int {
	mut lo := 0
	mut hi := idx.len
	base := &idx.buf[0]
	for lo < hi {
		mid := lo + ((hi - lo) >> 1)
		cur := unpack_key101_from_buf(base, mid)
		if cmp_packed_key101(cur, key) < 0 {
			lo = mid + 1
		} else {
			hi = mid
		}
	}
	return lo
}

// Two-pass atomic O(m + n) sorted-set symmetric-difference merge.
// Pass 1 validates field bounds, strict ascending order (distinctness), and capacity <= 320
// BEFORE mutating a single byte; Pass 2 commits into a fresh buffer and swaps atomically.
pub fn (mut idx PackedSortedIndex101) apply_symdiff_atomic(delta []PackedKey101) !int {
	// Pass 1: validate delta bounds, strict ascending order/distinctness, and resulting cardinality.
	for k := 0; k < delta.len; k++ {
		validate_packed_key101(delta[k])!
		if k > 0 && cmp_packed_key101(delta[k - 1], delta[k]) >= 0 {
			return error('apply_symdiff_atomic: delta is not strictly sorted/distinct at index ${k}')
		}
	}
	base := &idx.buf[0]
	mut i := 0
	mut j := 0
	mut result_len := 0
	for i < idx.len && j < delta.len {
		a := unpack_key101_from_buf(base, i)
		c := cmp_packed_key101(a, delta[j])
		if c < 0 {
			result_len++
			i++
		} else if c > 0 {
			result_len++
			j++
		} else {
			// Equal keys cancel out in symmetric difference.
			i++
			j++
		}
	}
	result_len += (idx.len - i) + (delta.len - j)
	if result_len > packed_index101_max_keys {
		return error('apply_symdiff_atomic: merged cardinality ${result_len} exceeds capacity ${packed_index101_max_keys}')
	}

	// Pass 2: build merged sorted packed buffer without touching idx.buf until complete.
	mut next_buf := [4048]u8{}
	next_base := unsafe { &next_buf[0] }
	i = 0
	j = 0
	mut out_pos := 0
	for i < idx.len && j < delta.len {
		a := unpack_key101_from_buf(base, i)
		c := cmp_packed_key101(a, delta[j])
		if c < 0 {
			pack_key101_into_buf(next_base, out_pos, a)
			out_pos++
			i++
		} else if c > 0 {
			pack_key101_into_buf(next_base, out_pos, delta[j])
			out_pos++
			j++
		} else {
			i++
			j++
		}
	}
	for i < idx.len {
		pack_key101_into_buf(next_base, out_pos, unpack_key101_from_buf(base, i))
		out_pos++
		i++
	}
	for j < delta.len {
		pack_key101_into_buf(next_base, out_pos, delta[j])
		out_pos++
		j++
	}
	idx.buf = next_buf
	idx.len = out_pos
	return out_pos
}
