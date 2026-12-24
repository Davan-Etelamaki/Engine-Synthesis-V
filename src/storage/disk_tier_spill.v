module storage

import crypto.sha256
import os

#include <fcntl.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

// ---- D7-11: Live Session NVMe Spill, .q4state Strict-Fingerprint Vault, O_DIRECT 16 MiB Snapshots & Boot Replay ----

pub const q4state_magic = 'Q4STATE1'
const q4state_v2_magic = 'Q4STATE2'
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
	block_store     map[u64][]u8 // deduped compressed blocks keyed by 64-bit block checksum
	block_sha       map[u64][32]u8 // full SHA-256 digest to guard against 64-bit hash collisions
	block_lens      map[u64]int
	sessions        map[string]SessionSpillRecord
	ephemeral_spill &UnlinkedKvSpillStore = unsafe { nil }
	packed_index    PackedSortedIndex101
	dedup_saved     u64
	spilled         u64
	restored        u64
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

fn is_safe_spill_id(id string) bool {
	if id.len == 0 || id.contains('..') || id.contains('/') || id.contains('\\') {
		return false
	}
	for ch in id.bytes() {
		ok := (ch >= `a` && ch <= `z`) || (ch >= `A` && ch <= `Z`) || (ch >= `0` && ch <= `9`)
			|| ch == `_` || ch == `-`
		if !ok {
			return false
		}
	}
	return true
}

fn encode_u64_list_le(vals []u64) []u8 {
	mut out := []u8{cap: vals.len * 8}
	for v in vals {
		append_u64_le(mut out, v)
	}
	return out
}

fn decode_u64_list_le(raw []u8) []u64 {
	n := raw.len / 8
	mut out := []u64{cap: n}
	for i := 0; i < n; i++ {
		out << read_u64_le(raw, i * 8)
	}
	return out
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
		pk := PackedKey101{
			offset: h & packed_key101_max_50bit
			bank:   u64(blk.len) & packed_key101_max_50bit
			side:   u8(h & u64(1))
		}
		rank := v.packed_index.rank_before(pk)
		mut already_indexed := false
		if rank < v.packed_index.len {
			if existing := v.packed_index.get(rank) {
				already_indexed = existing == pk
			}
		}
		if !already_indexed && v.packed_index.len < packed_index101_max_keys {
			_ = v.packed_index.apply_symdiff_atomic([pk]) or { v.packed_index.len }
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
	if v.dir.len > 0 && os.is_dir(v.dir) && is_safe_spill_id(inp.session_id)
		&& inp.model_fingerprint.len > 0 && inp.blocks.len > 0 {
		if inp.session_id.ends_with('_bf16kv') && inp.blocks[0].len > 0
			&& inp.blocks[0].len % 4 == 0 {
			n_f32 := inp.blocks[0].len / 4
			mut f32_vals := []f32{len: n_f32}
			unsafe {
				C.memcpy(f32_vals.data, inp.blocks[0].data, u64(inp.blocks[0].len))
			}
			bf16_path := os.join_path(v.dir, '${inp.session_id}.bf16kv')
			write_bf16_kv_spill_atomic(bf16_path, inp.model_fingerprint, inp.session_id,
				1, n_f32, f32_vals) or {
				eprintln('[session_spill] persist .bf16kv failed for ${inp.session_id}: ${err}')
			}
		} else if inp.session_id.ends_with('_ckpt') && inp.blocks[0].len > 0
			&& inp.blocks[0].len % 4 == 0 {
			n_f32 := inp.blocks[0].len / 4
			mut f32_vals := []f32{len: n_f32}
			unsafe {
				C.memcpy(f32_vals.data, inp.blocks[0].data, u64(inp.blocks[0].len))
			}
			toks := if inp.token_ids.len > 0 && n_f32 % inp.token_ids.len == 0 {
				inp.token_ids
			} else {
				[u32(0)]
			}
			ckpt_spec := ColdSessionCkptSpec{
				model_fp:     inp.model_fingerprint
				session_id:   inp.session_id
				num_layers:   1
				num_kv_heads: 1
				head_dim:     u32(n_f32 / toks.len)
				seq_len:      u32(toks.len)
				rope_layout:  .neox
				flags:        cold_ckpt_flag_bf16_gist
			}
			ckpt_path := os.join_path(v.dir, '${inp.session_id}.ckpt')
			write_cold_session_ckpt_atomic(ckpt_path, ckpt_spec, toks, f32_vals) or {
				eprintln('[session_spill] persist .ckpt failed for ${inp.session_id}: ${err}')
			}
		} else if inp.session_id.ends_with('_odirect') {
			if v.ephemeral_spill == unsafe { nil } {
				v.ephemeral_spill = open_unlinked_kv_spill_store(UnlinkedKvSpillConfig{
					dir: v.dir
				}) or {
					eprintln('[session_spill] open unlinked spill failed for ${inp.session_id}: ${err}')
					unsafe { nil }
				}
			}
			if v.ephemeral_spill != unsafe { nil } {
				mut page_offs := []u64{len: inp.blocks.len}
				for bi := 0; bi < inp.blocks.len; bi++ {
					page_offs[bi] = u64(bi) * kv_spill_page_align_bytes
				}
				_ = coalesce_aligned_page_runs(page_offs, kv_spill_page_align_bytes) or { []KvPageRun{} }
				prefix_id := spill_block_hash64(inp.session_id.bytes())
				v.ephemeral_spill.spill_prefix_layers(prefix_id, inp.blocks) or {
					eprintln('[session_spill] ephemeral O_DIRECT spill failed for ${inp.session_id}: ${err}')
				}
			}
		} else {
			q4_path := os.join_path(v.dir, '${inp.session_id}.q4state')
			write_q4state_vault_blocks(q4_path, inp.model_fingerprint, '', 'v1', inp.token_ids, inp.blocks) or {
				eprintln('[session_spill] persist .q4state failed for ${inp.session_id}: ${err}')
			}
		}
	}
	return rec
}

// SIGTERM drain: spills all active live sessions atomically before shutdown.
pub fn (mut v SessionSpillVault) drain_on_sigterm(active_sessions []SessionSpillInput) !int {
	mut count := 0
	for s in active_sessions {
		v.spill_session(s)!
		count++
	}
	if v.ephemeral_spill != unsafe { nil } {
		v.ephemeral_spill.close()
		v.ephemeral_spill = unsafe { nil }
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
		mut restored_from_ephemeral := false
		if rec.session_id.ends_with('_odirect') && v.ephemeral_spill != unsafe { nil } {
			prefix_id := spill_block_hash64(rec.session_id.bytes())
			if layers := v.ephemeral_spill.restore_prefix_layers(prefix_id) {
				blocks = layers.clone()
				restored_from_ephemeral = true
			}
		}
		if !restored_from_ephemeral {
			for h in rec.block_hashes {
				comp := v.block_store[h] or { return error('missing dedup block 0x${h:016x} for session ${rec.session_id}') }
				orig_len := v.block_lens[h] or { -1 }
				raw := spill_decompress_rle(comp, orig_len)!
				if spill_block_hash64(raw) != h {
					return error('corrupt dedup block 0x${h:016x} detected during boot restore')
				}
				blocks << raw
			}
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
	if v.dir.len > 0 && os.is_dir(v.dir) && expected_model_fp.len > 0 {
		entries := os.ls(v.dir) or { []string{} }
		for fname in entries {
			if !fname.ends_with('.q4state') {
				continue
			}
			sid := fname.trim_string_right('.q4state')
			if !is_safe_spill_id(sid) || sid in v.sessions {
				continue
			}
			q4_path := os.join_path(v.dir, fname)
			toks, blocks := read_q4state_vault_blocks_checked(q4_path, expected_model_fp, '', 'v1') or {
				continue
			}
			mut block_hashes := []u64{cap: blocks.len}
			mut reconstructed := [][]u8{cap: blocks.len}
			mut hash_collision := false
			for blk in blocks {
				full_sha := sha256_bytes32(blk)
				h := read_u64_le(full_sha[..], 0)
				if h in v.block_store {
					existing_sha := v.block_sha[h] or { [32]u8{} }
					existing_len := v.block_lens[h] or { -1 }
					if existing_len != blk.len || !sha256_equal(existing_sha, full_sha) {
						eprintln('[session_spill] 64-bit dedup hash collision detected on boot restore for ${sid} block 0x${h:016x}')
						hash_collision = true
						break
					}
				} else {
					v.block_store[h] = spill_compress_rle(blk)
					v.block_sha[h] = full_sha
					v.block_lens[h] = blk.len
				}
				block_hashes << h
				reconstructed << blk
			}
			if hash_collision {
				continue
			}
			restored_rec := SessionSpillRecord{
				session_id:        sid
				model_fingerprint: expected_model_fp
				token_ids:         toks
				block_hashes:      block_hashes
				reconstructed:     reconstructed
				dedup_hits:        0
			}
			v.sessions[sid] = SessionSpillRecord{
				session_id:        sid
				model_fingerprint: expected_model_fp
				token_ids:         toks.clone()
				block_hashes:      block_hashes.clone()
				dedup_hits:        0
			}
			out << restored_rec
			v.restored++
		}
		for fname in entries {
			if !fname.ends_with('.ckpt') {
				continue
			}
			sid := fname.trim_string_right('.ckpt')
			if !is_safe_spill_id(sid) || sid in v.sessions {
				continue
			}
			ckpt_path := os.join_path(v.dir, fname)
			ckpt := read_cold_session_ckpt_verified(ckpt_path, ColdSessionCkptSpec{
				model_fp:     expected_model_fp
				session_id:   sid
				num_layers:   1
				num_kv_heads: 1
				head_dim:     1
				seq_len:      0
				rope_layout:  .neox
			}) or {
				continue
			}
			mut raw_bytes := []u8{len: ckpt.kv_values.len * 4}
			if raw_bytes.len > 0 {
				unsafe {
					C.memcpy(raw_bytes.data, ckpt.kv_values.data, u64(raw_bytes.len))
				}
			}
			full_sha := sha256_bytes32(raw_bytes)
			h := read_u64_le(full_sha[..], 0)
			v.block_store[h] = spill_compress_rle(raw_bytes)
			v.block_sha[h] = full_sha
			v.block_lens[h] = raw_bytes.len
			restored_rec := SessionSpillRecord{
				session_id:        sid
				model_fingerprint: expected_model_fp
				token_ids:         ckpt.token_ids
				block_hashes:      [h]
				reconstructed:     [raw_bytes]
				dedup_hits:        0
			}
			v.sessions[sid] = SessionSpillRecord{
				session_id:        sid
				model_fingerprint: expected_model_fp
				token_ids:         ckpt.token_ids.clone()
				block_hashes:      [h]
				dedup_hits:        0
			}
			out << restored_rec
			v.restored++
		}
	}
	return out
}

// Strict-fingerprint .q4state vault write & checked read (rejects model/tool/release drift or bit-flips).
fn encode_q4state_blocks(blocks [][]u8) ![]u8 {
	mut total := u64(4)
	for blk in blocks {
		if u64(blk.len) > u64(0x7fffffff) - 8 || total > u64(0x7fffffff) - u64(8) - u64(blk.len) {
			return error('write_q4state_vault_blocks payload exceeds supported size')
		}
		total += u64(8) + u64(blk.len)
	}
	mut out := []u8{cap: int(total)}
	append_u32_le(mut out, u32(blocks.len))
	for blk in blocks {
		append_u64_le(mut out, u64(blk.len))
		out << blk
	}
	return out
}

fn decode_q4state_blocks(framed []u8) ![][]u8 {
	framed_len := u64(framed.len)
	if framed_len < 4 {
		return error('.q4state v2 block manifest truncated: ${framed.len} B')
	}
	nblocks_u64 := u64(read_u32_le(framed, 0))
	if nblocks_u64 == 0 {
		return error('.q4state v2 block manifest has zero blocks')
	}
	mut pos := u64(4)
	if nblocks_u64 > (framed_len - pos) / 8 {
		return error('.q4state v2 block count ${nblocks_u64} exceeds payload size')
	}
	nblocks := int(nblocks_u64)
	mut blocks := [][]u8{cap: nblocks}
	for i := 0; i < nblocks; i++ {
		if framed_len - pos < 8 {
			return error('.q4state v2 truncated block length at index ${i}')
		}
		blen_u64 := read_u64_le(framed, int(pos))
		pos += 8
		if blen_u64 > framed_len - pos || blen_u64 > u64(0x7fffffff) {
			return error('.q4state v2 truncated block payload at index ${i}: len=${blen_u64}, rem=${framed_len - pos}')
		}
		blocks << framed[int(pos)..int(pos + blen_u64)].clone()
		pos += blen_u64
	}
	if pos != framed_len {
		return error('.q4state v2 trailing bytes after block manifest: ${framed_len - pos} B')
	}
	return blocks
}

fn write_q4state_raw(path string, magic string, model_fp string, tool_fp string, release_tag string, tokens []u32, payload []u8) ! {
	if path.len == 0 || model_fp.len == 0 || release_tag.len == 0 {
		return error('write_q4state_vault requires non-empty path, model_fp, and release_tag')
	}
	mut buf := []u8{}
	buf << magic.bytes()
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

pub fn write_q4state_vault(path string, model_fp string, tool_fp string, release_tag string, tokens []u32, payload []u8) ! {
	write_q4state_raw(path, q4state_magic, model_fp, tool_fp, release_tag, tokens, payload)!
}

fn write_q4state_vault_blocks(path string, model_fp string, tool_fp string, release_tag string, tokens []u32, blocks [][]u8) ! {
	if blocks.len == 0 {
		return error('write_q4state_vault_blocks requires at least one block')
	}
	if blocks.len == 1 {
		write_q4state_vault(path, model_fp, tool_fp, release_tag, tokens, blocks[0])!
		return
	}
	framed := encode_q4state_blocks(blocks)!
	write_q4state_raw(path, q4state_v2_magic, model_fp, tool_fp, release_tag, tokens, framed)!
}

fn read_q4state_raw_checked(path string, expected_model_fp string, expected_tool_fp string, expected_release string) !(string, []u32, []u8) {
	raw := os.read_bytes(path)!
	raw_len := u64(raw.len)
	if raw_len < 8 + 16 + 8 + 4 + 32 {
		return error('.q4state vault truncated: ${raw.len} B')
	}
	magic := raw[0..8].bytestr()
	if magic != q4state_magic && magic != q4state_v2_magic {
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
	return magic, toks, payload
}

pub fn read_q4state_vault_checked(path string, expected_model_fp string, expected_tool_fp string, expected_release string) !([]u32, []u8) {
	magic, toks, payload := read_q4state_raw_checked(path, expected_model_fp, expected_tool_fp, expected_release)!
	if magic == q4state_magic {
		return toks, payload
	}
	blocks := decode_q4state_blocks(payload)!
	if blocks.len != 1 {
		return error('.q4state v2 vault contains ${blocks.len} blocks; expected single payload')
	}
	return toks, blocks[0]
}

fn read_q4state_vault_blocks_checked(path string, expected_model_fp string, expected_tool_fp string, expected_release string) !([]u32, [][]u8) {
	magic, toks, payload := read_q4state_raw_checked(path, expected_model_fp, expected_tool_fp, expected_release)!
	if magic == q4state_magic {
		return toks, [payload]
	}
	blocks := decode_q4state_blocks(payload)!
	return toks, blocks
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
	mut hashes := prefix_hashes.clone()
	dt.mu.rlock()
	dir := dt.dir
	ns_hash := dt.namespace_hash
	dt.mu.runlock()
	if hashes.len == 0 && dir.len > 0 {
		snap_path := os.join_path(dir, 'boot_prefixes.odir')
		if os.is_file(snap_path) {
			if raw := read_o_direct_snapshot_checked(snap_path) {
				hashes = decode_u64_list_le(raw)
			} else {
				eprintln('[disk_tier] boot replay snapshot read failed (${snap_path}): ${err}')
			}
		}
	}
	if hashes.len == 0 {
		return 0
	}
	mut hit_counts := []u32{cap: hashes.len}
	model_fp := '${ns_hash:016x}'
	for ph in hashes {
		hit_counts << dt.record_prefix_access(ph)
		if dir.len > 0 && !dt.has_page(ph) {
			mut q4_path := os.join_path(dir, '${ph:016x}.q4state')
			if !os.is_file(q4_path) {
				anchor_q4 := os.join_path(dir, 'session_spill', 'anchor_${ph:016x}.q4state')
				if os.is_file(anchor_q4) {
					q4_path = anchor_q4
				}
			}
			if os.is_file(q4_path) {
				if toks, payload := read_q4state_vault_checked(q4_path, model_fp, '', 'v1') {
					dt.put_page_admitted_with_tokens(ph, payload, toks, true) or {
						eprintln('[disk_tier] boot replay .q4state admit failed for 0x${ph:016x}: ${err}')
					}
				} else {
					eprintln('[disk_tier] boot replay .q4state read failed (${q4_path}): ${err}')
				}
			} else {
				bf16_path := os.join_path(dir, '${ph:016x}.bf16kv')
				if os.is_file(bf16_path) {
					if bf_data := read_bf16_kv_spill_verified(bf16_path, model_fp, '${ph:016x}') {
						mut raw_bytes := []u8{len: bf_data.fp32_values.len * 4}
						if raw_bytes.len > 0 {
							unsafe {
								C.memcpy(raw_bytes.data, bf_data.fp32_values.data, u64(raw_bytes.len))
							}
						}
						dt.put_page_admitted_with_tokens(ph, raw_bytes, []u32{}, true) or {
							eprintln('[disk_tier] boot replay .bf16kv admit failed for 0x${ph:016x}: ${err}')
						}
					} else {
						eprintln('[disk_tier] boot replay .bf16kv read failed (${bf16_path}): ${err}')
					}
				}
			}
		}
	}
	anchor_idxs := detect_branch_point_anchors(hit_counts, 0.25)
	for idx in anchor_idxs {
		if idx >= 0 && idx < hashes.len {
			dt.should_admit_page(hashes[idx], true)
		}
	}
	return dt.prefetch_sparse_pages(hashes)
}

