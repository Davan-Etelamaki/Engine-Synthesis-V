module storage

import crypto.sha256
import os

#include <fcntl.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

// ---- D7-11: Live Session NVMe Spill, .q4state Strict-Fingerprint Vault, O_DIRECT 16 MiB Snapshots & Boot Replay ----

pub const q4state_magic = 'Q4STATE1'
pub const o_direct_snapshot_chunk_bytes = u64(16 * 1024 * 1024)
pub const o_direct_snap_magic = 'ESODSNAP'

// Lossless byte-level RLE compressor for sparse/structured KV spill payloads.
pub fn spill_compress_rle(src []u8) []u8 {
	if src.len == 0 {
		return []u8{}
	}
	mut out := []u8{cap: src.len}
	mut i := 0
	for i < src.len {
		b := src[i]
		mut run := 1
		for i + run < src.len && src[i + run] == b && run < 255 {
			run++
		}
		if run >= 4 || b == 0xff {
			out << u8(0xff)
			out << u8(run)
			out << b
			i += run
		} else {
			out << b
			i++
		}
	}
	return out
}

pub fn spill_decompress_rle(src []u8, expected_len int) ![]u8 {
	mut out := []u8{cap: if expected_len > 0 { expected_len } else { src.len }}
	mut i := 0
	for i < src.len {
		if src[i] == 0xff {
			if i + 2 >= src.len {
				return error('truncated RLE escape sequence at offset ${i}')
			}
			run := int(src[i + 1])
			if run == 0 {
				return error('invalid zero-length RLE run at offset ${i}')
			}
			if expected_len >= 0 && (run > expected_len || out.len > expected_len - run) {
				return error('RLE decompression exceeds expected length ${expected_len} at offset ${i}')
			}
			val := src[i + 2]
			for _ in 0 .. run {
				out << val
			}
			i += 3
		} else {
			if expected_len >= 0 && out.len >= expected_len {
				return error('RLE decompression exceeds expected length ${expected_len} at offset ${i}')
			}
			out << src[i]
			i++
		}
	}
	if expected_len >= 0 && out.len != expected_len {
		return error('RLE decompressed len ${out.len} != expected ${expected_len}')
	}
	return out
}

pub struct SessionSpillInput {
pub:
	session_id        string
	model_fingerprint string
	token_ids         []u32
	blocks            [][]u8
}

pub struct SessionSpillRecord {
pub:
	session_id        string
	model_fingerprint string
	token_ids         []u32
	block_hashes      []u64
	reconstructed     [][]u8
	dedup_hits        int
}

pub struct SessionSpillVault {
pub:
	dir string
pub mut:
	block_store map[u64][]u8 // deduped compressed blocks keyed by 64-bit block checksum
	block_sha   map[u64][32]u8 // full SHA-256 digest to guard against 64-bit hash collisions
	block_lens  map[u64]int
	sessions    map[string]SessionSpillRecord
	dedup_saved u64
	spilled     u64
	restored    u64
}

pub fn new_session_spill_vault(dir string) SessionSpillVault {
	return SessionSpillVault{
		dir:         dir
		block_store: map[u64][]u8{}
		block_sha:   map[u64][32]u8{}
		block_lens:  map[u64]int{}
		sessions:    map[string]SessionSpillRecord{}
	}
}

fn spill_block_hash64(b []u8) u64 {
	d := sha256.sum(b)
	return read_u64_le(d, 0)
}

pub fn (mut v SessionSpillVault) spill_session(inp SessionSpillInput) !SessionSpillRecord {
	if inp.session_id.len == 0 {
		return error('spill_session requires non-empty session_id')
	}
	mut hashes := []u64{cap: inp.blocks.len}
	mut dedup_hits := 0
	for blk in inp.blocks {
		full_sha := sha256_bytes32(blk)
		mut h := u64(full_sha[0]) | (u64(full_sha[1]) << 8) | (u64(full_sha[2]) << 16) | (u64(full_sha[3]) << 24) | (u64(full_sha[4]) << 32) | (u64(full_sha[5]) << 40) | (u64(full_sha[6]) << 48) | (u64(full_sha[7]) << 56)
		if h in v.block_store {
			existing_sha := v.block_sha[h] or { [32]u8{} }
			existing_len := v.block_lens[h] or { -1 }
			if existing_len != blk.len || !sha256_equal(existing_sha, full_sha) {
				return error('SessionSpillVault 64-bit dedup hash collision detected for block 0x${h:016x}')
			}
			dedup_hits++
			v.dedup_saved += u64(blk.len)
		} else {
			v.block_store[h] = spill_compress_rle(blk)
			v.block_sha[h] = full_sha
			v.block_lens[h] = blk.len
		}
		hashes << h
	}
	rec := SessionSpillRecord{
		session_id:        inp.session_id
		model_fingerprint: inp.model_fingerprint
		token_ids:         inp.token_ids.clone()
		block_hashes:      hashes
		dedup_hits:        dedup_hits
	}
	v.sessions[inp.session_id] = rec
	v.spilled++
	return rec
}

// SIGTERM drain: spills all active live sessions atomically before shutdown.
pub fn (mut v SessionSpillVault) drain_on_sigterm(active_sessions []SessionSpillInput) !int {
	mut count := 0
	for s in active_sessions {
		v.spill_session(s)!
		count++
	}
	return count
}

// Boot auto-restore: restores only sessions matching `expected_model_fp` with exact block decompression.
pub fn (mut v SessionSpillVault) auto_restore_on_boot(expected_model_fp string) ![]SessionSpillRecord {
	mut out := []SessionSpillRecord{}
	for _, rec in v.sessions {
		if rec.model_fingerprint != expected_model_fp {
			continue
		}
		mut blocks := [][]u8{cap: rec.block_hashes.len}
		for h in rec.block_hashes {
			comp := v.block_store[h] or { return error('missing dedup block 0x${h:016x} for session ${rec.session_id}') }
			orig_len := v.block_lens[h] or { -1 }
			raw := spill_decompress_rle(comp, orig_len)!
			if spill_block_hash64(raw) != h {
				return error('corrupt dedup block 0x${h:016x} detected during boot restore')
			}
			blocks << raw
		}
		out << SessionSpillRecord{
			session_id:        rec.session_id
			model_fingerprint: rec.model_fingerprint
			token_ids:         rec.token_ids.clone()
			block_hashes:      rec.block_hashes.clone()
			reconstructed:     blocks
			dedup_hits:        rec.dedup_hits
		}
		v.restored++
	}
	return out
}

// Strict-fingerprint .q4state vault write & checked read (rejects model/tool/release drift or bit-flips).
pub fn write_q4state_vault(path string, model_fp string, tool_fp string, release_tag string, tokens []u32, payload []u8) ! {
	if path.len == 0 || model_fp.len == 0 || release_tag.len == 0 {
		return error('write_q4state_vault requires non-empty path, model_fp, and release_tag')
	}
	mut buf := []u8{}
	buf << q4state_magic.bytes()
	append_u32_le(mut buf, u32(model_fp.len))
	buf << model_fp.bytes()
	append_u32_le(mut buf, u32(tool_fp.len))
	buf << tool_fp.bytes()
	append_u32_le(mut buf, u32(release_tag.len))
	buf << release_tag.bytes()
	append_u32_le(mut buf, u32(tokens.len))
	for t in tokens {
		append_u32_le(mut buf, t)
	}
	append_u64_le(mut buf, u64(payload.len))
	append_u32_le(mut buf, crc32c(payload))
	digest := sha256_bytes32(payload)
	for b in digest {
		buf << b
	}
	buf << payload
	tmp_path := '${path}.${os.getpid()}.tmp'
	os.rm(tmp_path) or {}
	mut fd := C.open(&char(tmp_path.str), C.O_WRONLY | C.O_CREAT | C.O_EXCL, u32(0o600))
	if fd < 0 {
		return error('failed to open .q4state tmp file for exclusive write: ${tmp_path}')
	}
	wn := pwrite_all(fd, buf.data, buf.len, 0)
	if wn != buf.len {
		_ = C.close(fd)
		os.rm(tmp_path) or {}
		return error('short write on .q4state tmp file ${tmp_path}: ${wn}/${buf.len}')
	}
	fs_rc := C.fsync(fd)
	cl_rc := C.close(fd)
	if fs_rc != 0 {
		os.rm(tmp_path) or {}
		return error('fsync failed on .q4state tmp file ${tmp_path} (errno=${C.errno})')
	}
	if cl_rc != 0 {
		os.rm(tmp_path) or {}
		return error('close failed on .q4state tmp file ${tmp_path} (errno=${C.errno})')
	}
	os.mv(tmp_path, path)!
	fsync_parent_dir(os.dir(path))!
}

pub fn read_q4state_vault_checked(path string, expected_model_fp string, expected_tool_fp string, expected_release string) !([]u32, []u8) {
	raw := os.read_bytes(path)!
	raw_len := u64(raw.len)
	if raw_len < 8 + 16 + 8 + 4 + 32 {
		return error('.q4state vault truncated: ${raw.len} B')
	}
	if raw[0..8].bytestr() != q4state_magic {
		return error('invalid .q4state magic')
	}
	mut pos := u64(8)
	mlen_u64 := u64(read_u32_le(raw, int(pos)))
	pos += 4
	if mlen_u64 > raw_len - pos || raw_len - pos - mlen_u64 < 4 {
		return error('truncated .q4state model_fp')
	}
	model_fp := raw[int(pos)..int(pos + mlen_u64)].bytestr()
	pos += mlen_u64
	if model_fp != expected_model_fp {
		return error('.q4state model fingerprint mismatch: got ${model_fp}, expected ${expected_model_fp}')
	}
	tlen_u64 := u64(read_u32_le(raw, int(pos)))
	pos += 4
	if tlen_u64 > raw_len - pos || raw_len - pos - tlen_u64 < 4 {
		return error('truncated .q4state tool_fp')
	}
	tool_fp := raw[int(pos)..int(pos + tlen_u64)].bytestr()
	pos += tlen_u64
	if tool_fp != expected_tool_fp {
		return error('.q4state tool schema fingerprint mismatch: got ${tool_fp}, expected ${expected_tool_fp}')
	}
	rlen_u64 := u64(read_u32_le(raw, int(pos)))
	pos += 4
	if rlen_u64 > raw_len - pos || raw_len - pos - rlen_u64 < 4 {
		return error('truncated .q4state release_tag')
	}
	rel := raw[int(pos)..int(pos + rlen_u64)].bytestr()
	pos += rlen_u64
	if rel != expected_release {
		return error('.q4state release tag mismatch: got ${rel}, expected ${expected_release}')
	}
	ntoks_u64 := u64(read_u32_le(raw, int(pos)))
	pos += 4
	if raw_len - pos < 44 || ntoks_u64 > (raw_len - pos - 44) / 4 {
		return error('truncated .q4state token array')
	}
	ntoks := int(ntoks_u64)
	mut toks := []u32{len: ntoks}
	for i := 0; i < ntoks; i++ {
		toks[i] = read_u32_le(raw, int(pos))
		pos += 4
	}
	plen_u64 := read_u64_le(raw, int(pos))
	pos += 8
	exp_crc := read_u32_le(raw, int(pos))
	pos += 4
	mut exp_sha := [32]u8{}
	for i := 0; i < 32; i++ {
		exp_sha[i] = raw[int(pos) + i]
	}
	pos += 32
	if plen_u64 != raw_len - pos || plen_u64 > u64(0x7fffffff) {
		return error('.q4state payload length mismatch: header=${plen_u64}, actual=${raw_len - pos}')
	}
	payload := raw[int(pos)..int(pos + plen_u64)].clone()
	if crc32c(payload) != exp_crc {
		return error('.q4state payload CRC32C mismatch')
	}
	if !sha256_equal(sha256_bytes32(payload), exp_sha) {
		return error('.q4state payload SHA-256 mismatch')
	}
	return toks, payload
}

// Checked 4 KiB-aligned O_DIRECT snapshot writer/reader (16 MiB chunked streaming with CRC32C + SHA-256).
pub fn write_o_direct_snapshot_checked(path string, payload []u8) !u32 {
	if path.len == 0 {
		return error('write_o_direct_snapshot_checked requires non-empty path')
	}
	crc := crc32c(payload)
	digest := sha256_bytes32(payload)
	// Header (52 B): magic(8) + payload_len(8) + crc32c(4) + sha256(32)
	total_raw := u64(52) + u64(payload.len)
	aligned_total := align4k(total_raw)
	mut buf := unsafe { nil }
	if C.posix_memalign(&buf, u64(4096), aligned_total) != 0 || buf == unsafe { nil } {
		return error('posix_memalign failed for O_DIRECT snapshot (${aligned_total} B)')
	}
	defer {
		C.free(buf)
	}
	unsafe {
		C.memset(buf, 0, aligned_total)
	}
	mut hdr := []u8{cap: 52}
	hdr << o_direct_snap_magic.bytes()
	append_u64_le(mut hdr, u64(payload.len))
	append_u32_le(mut hdr, crc)
	for b in digest {
		hdr << b
	}
	unsafe {
		C.memcpy(buf, hdr.data, u64(52))
		if payload.len > 0 {
			C.memcpy(voidptr(u64(buf) + u64(52)), payload.data, u64(payload.len))
		}
	}
	tmp_path := '${path}.${os.getpid()}.tmp'
	os.rm(tmp_path) or {}
	mut fd := C.open(&char(tmp_path.str), C.O_RDWR | C.O_CREAT | C.O_EXCL | disk_o_direct, u32(0o600))
	if fd < 0 {
		os.rm(tmp_path) or {}
		fd = C.open(&char(tmp_path.str), C.O_RDWR | C.O_CREAT | C.O_EXCL, u32(0o600))
	}
	if fd < 0 {
		return error('failed to open snapshot tmp file for exclusive write: ${tmp_path}')
	}
	mut written := u64(0)
	for written < aligned_total {
		rem := aligned_total - written
		chunk := if rem > o_direct_snapshot_chunk_bytes { o_direct_snapshot_chunk_bytes } else { rem }
		nw := C.pwrite(fd, voidptr(u64(buf) + written), chunk, i64(written))
		if nw <= 0 {
			_ = C.close(fd)
			os.rm(tmp_path) or {}
			return error('pwrite failed on snapshot ${tmp_path} at offset ${written}')
		}
		written += u64(nw)
	}
	fs_rc := C.fsync(fd)
	cl_rc := C.close(fd)
	if fs_rc != 0 {
		os.rm(tmp_path) or {}
		return error('fsync failed on snapshot ${tmp_path} (errno=${C.errno})')
	}
	if cl_rc != 0 {
		os.rm(tmp_path) or {}
		return error('close failed on snapshot ${tmp_path} (errno=${C.errno})')
	}
	os.mv(tmp_path, path)!
	fsync_parent_dir(os.dir(path))!
	return crc
}

pub fn read_o_direct_snapshot_checked(path string) ![]u8 {
	fsize := os.file_size(path)
	if fsize < 52 {
		return error('O_DIRECT snapshot too small (${fsize} B): ${path}')
	}
	aligned_sz := align4k(fsize)
	mut buf := unsafe { nil }
	if C.posix_memalign(&buf, u64(4096), aligned_sz) != 0 || buf == unsafe { nil } {
		return error('posix_memalign failed for O_DIRECT snapshot read (${aligned_sz} B)')
	}
	defer {
		C.free(buf)
	}
	mut fd := C.open(path.str, 0 | disk_o_direct, u32(0))
	if fd < 0 {
		fd = C.open(path.str, 0, u32(0))
	}
	if fd < 0 {
		return error('failed to open snapshot file for read: ${path}')
	}
	defer {
		C.close(fd)
	}
	mut total_read := u64(0)
	for total_read < aligned_sz {
		rem := aligned_sz - total_read
		chunk := if rem > o_direct_snapshot_chunk_bytes { o_direct_snapshot_chunk_bytes } else { rem }
		nr := C.pread(fd, unsafe { voidptr(u64(buf) + total_read) }, chunk, i64(total_read))
		if nr < 0 {
			if C.errno == C.EINTR {
				continue
			}
			break
		}
		if nr == 0 {
			break
		}
		total_read += u64(nr)
	}
	if total_read < 52 {
		return error('short pread on snapshot ${path}: ${total_read} B')
	}
	mut hdr := []u8{len: 52}
	unsafe {
		C.memcpy(hdr.data, buf, u64(52))
	}
	if hdr[0..8].bytestr() != o_direct_snap_magic {
		return error('invalid O_DIRECT snapshot magic')
	}
	plen := read_u64_le(hdr, 8)
	exp_crc := read_u32_le(hdr, 16)
	mut exp_sha := [32]u8{}
	for i := 0; i < 32; i++ {
		exp_sha[i] = hdr[20 + i]
	}
	if plen > u64(0x7fffffff) || plen > total_read - 52 {
		return error('O_DIRECT snapshot truncated or oversize: plen=${plen}, read=${total_read}')
	}
	mut payload := []u8{len: int(plen)}
	if plen > 0 {
		unsafe {
			C.memcpy(payload.data, voidptr(u64(buf) + u64(52)), plen)
		}
	}
	if crc32c(payload) != exp_crc {
		return error('O_DIRECT snapshot CRC32C mismatch')
	}
	if !sha256_equal(sha256_bytes32(payload), exp_sha) {
		return error('O_DIRECT snapshot SHA-256 mismatch')
	}
	return payload
}

// Harness prefix boot replay: warms any persisted disk pages whose hashes match known boot prefixes.
pub fn (mut dt DiskTier) replay_harness_prefixes_on_boot(prefix_hashes []u64) int {
	if prefix_hashes.len == 0 {
		return 0
	}
	return dt.prefetch_sparse_pages(prefix_hashes)
}

