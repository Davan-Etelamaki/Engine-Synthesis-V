module storage

import contracts
import crypto.sha256
import os
import sync
import sys

// ---- D7-11: Live Session NVMe Spill, .q4state Strict-Fingerprint Vault, O_DIRECT 16 MiB Snapshots & Boot Replay ----

pub const q4state_magic = 'Q4STATE1'
const q4state_v2_magic = 'Q4STATE2'
pub const q4state_v3_magic = 'Q4STATE3'
const q4state_v3_kind_single = u8(0)
const q4state_v3_kind_blocks = u8(1)
const q4state_v3_trailer_bytes = 36 // crc32c(4) + sha256(32) over full body [0..len-36)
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

pub type SpillFormat = contracts.SpillFormat

pub struct SessionSpillInput {
pub:
	session_id        string
	model_fingerprint string
	token_ids         []u32
	blocks            [][]u8
	format            SpillFormat = .q4state
	has_format        bool
}

pub type SessionSpillRecord = contracts.SessionSpillRecord

pub const spill_vault_default_max_sessions = 1024
pub const spill_vault_default_max_blocks = 8192
pub const spill_vault_default_max_block_bytes = u64(256 * 1024 * 1024)

pub struct SessionSpillVault {
pub:
	dir            string
	default_format SpillFormat = .q4state
pub mut:
	mu                sync.Mutex
	block_store       map[u64][]u8 // deduped compressed blocks keyed by 64-bit block checksum
	block_sha         map[u64][32]u8 // full SHA-256 digest to guard against 64-bit hash collisions
	block_lens        map[u64]int
	pinned_blocks     map[u64]int // active spill pin counts to prevent mid-spill self-eviction
	sessions          map[string]SessionSpillRecord
	max_sessions      int = spill_vault_default_max_sessions
	max_blocks        int = spill_vault_default_max_blocks
	max_block_bytes   u64 = spill_vault_default_max_block_bytes
	block_store_bytes u64
	session_order     []string
	block_order       []u64
	ephemeral_spill   &UnlinkedKvSpillStore = unsafe { nil }
	packed_index      PackedSortedIndex101
	residency         ParkableResidencyMachine = new_parkable_residency_machine(ResidencyPolicy{
		hysteresis_ticks: 0
		restore_cooldown: 0
	})
	residency_tick    u64
	packed_index_hits u64
	coalesced_io_runs u64
	dedup_saved       u64
	spilled           u64
	restored          u64
}

pub fn new_session_spill_vault(dir string) SessionSpillVault {
	return SessionSpillVault{
		dir: dir
	}
}

fn (mut v SessionSpillVault) evict_block_locked(h u64) {
	if (v.pinned_blocks[h] or { 0 }) > 0 {
		return
	}
	if old_comp := v.block_store[h] {
		if old_len := v.block_lens[h] {
			pk := make_spill_packed_key(h, old_len)
			if v.has_packed_block_key(pk) {
				_ = v.packed_index.apply_symdiff_atomic([pk]) or { v.packed_index.len }
			}
		}
		sz := u64(old_comp.len)
		v.block_store_bytes = if v.block_store_bytes >= sz {
			v.block_store_bytes - sz
		} else {
			0
		}
		v.block_store.delete(h)
		v.block_sha.delete(h)
		v.block_lens.delete(h)
		_ = v.residency.unregister(h)
	}
}

fn (mut v SessionSpillVault) enforce_block_caps(incoming_bytes u64) ! {
	eff_max_blocks := if v.max_blocks > 0 { v.max_blocks } else { spill_vault_default_max_blocks }
	eff_max_bytes := if v.max_block_bytes > 0 {
		v.max_block_bytes
	} else {
		spill_vault_default_max_block_bytes
	}
	if incoming_bytes > eff_max_bytes {
		return error('SessionSpillVault block compressed size ${incoming_bytes} exceeds max_block_bytes ${eff_max_bytes}')
	}
	mut drop_n := 0
	for (v.block_store.len >= eff_max_blocks
		|| (v.block_store_bytes + incoming_bytes > eff_max_bytes && v.block_store.len > 0))
		&& drop_n < v.block_order.len {
		old_h := v.block_order[drop_n]
		drop_n++
		if (v.pinned_blocks[old_h] or { 0 }) > 0 {
			continue
		}
		v.evict_block_locked(old_h)
	}
	if drop_n >= v.block_order.len {
		v.block_order.clear()
	} else if drop_n > 0 {
		v.block_order = v.block_order[drop_n..].clone()
	}
	for v.block_store.len >= eff_max_blocks
		|| (v.block_store_bytes + incoming_bytes > eff_max_bytes && v.block_store.len > 0) {
		mut victim := u64(0)
		mut found := false
		for k, _ in v.block_store {
			if (v.pinned_blocks[k] or { 0 }) > 0 {
				continue
			}
			victim = k
			found = true
			break
		}
		if !found {
			break
		}
		v.evict_block_locked(victim)
	}
	if v.block_store.len >= eff_max_blocks {
		return error('SessionSpillVault max_blocks cap ${eff_max_blocks} exceeded (all blocks pinned)')
	}
	if v.block_store_bytes + incoming_bytes > eff_max_bytes {
		return error('SessionSpillVault max_block_bytes cap ${eff_max_bytes} exceeded (used=${v.block_store_bytes}, incoming=${incoming_bytes})')
	}
}

fn unlink_evicted_session_files(dir string, sid string) {
	if dir.len == 0 || !is_safe_spill_id(sid) {
		return
	}
	for ext in ['.bf16kv', '.ckpt', '.cdc', '.q4state'] {
		p := os.join_path(dir, '${sid}${ext}')
		if os.is_file(p) {
			remove_tmp_checked(p, 'session_spill_evict')
		}
	}
}

fn (mut v SessionSpillVault) record_session_bounded(sid string, rec SessionSpillRecord) {
	eff_max_sessions := if v.max_sessions > 0 {
		v.max_sessions
	} else {
		spill_vault_default_max_sessions
	}
	if sid !in v.sessions {
		mut drop_n := 0
		for v.sessions.len >= eff_max_sessions && drop_n < v.session_order.len {
			old_sid := v.session_order[drop_n]
			drop_n++
			v.sessions.delete(old_sid)
			unlink_evicted_session_files(v.dir, old_sid)
		}
		if drop_n >= v.session_order.len {
			v.session_order.clear()
		} else if drop_n > 0 {
			v.session_order = v.session_order[drop_n..].clone()
		}
		for v.sessions.len >= eff_max_sessions {
			mut victim := ''
			for k, _ in v.sessions {
				victim = k
				break
			}
			if victim.len == 0 {
				break
			}
			v.sessions.delete(victim)
			unlink_evicted_session_files(v.dir, victim)
		}
		v.session_order << sid
	}
	v.sessions[sid] = rec
}

@[inline]
fn make_spill_packed_key(h u64, blk_len int) PackedKey101 {
	return PackedKey101{
		offset: h & packed_key101_max_50bit
		bank:   u64(blk_len) & packed_key101_max_50bit
		side:   u8(h & u64(1))
	}
}

fn (v &SessionSpillVault) has_packed_block_key(pk PackedKey101) bool {
	rank := v.packed_index.rank_before(pk)
	if rank >= v.packed_index.len {
		return false
	}
	existing := v.packed_index.get(rank) or {
		eprintln('[session_spill] WARN: packed_index.get(${rank}) failed: ${err}')
		return false
	}
	return existing == pk
}

fn (mut v SessionSpillVault) index_packed_block_key(pk PackedKey101) {
	if v.has_packed_block_key(pk) || v.packed_index.len >= packed_index101_max_keys {
		return
	}
	_ = v.packed_index.apply_symdiff_atomic([pk]) or { v.packed_index.len }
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
	v.mu.@lock()
	defer {
		v.mu.unlock()
	}
	fmt := if inp.has_format || inp.format != .q4state { inp.format } else { v.default_format }
	mut hashes := []u64{cap: inp.blocks.len}
	mut pinned_now := []u64{cap: inp.blocks.len}
	defer {
		for ph in pinned_now {
			cur := v.pinned_blocks[ph] or { 0 }
			if cur <= 1 {
				v.pinned_blocks.delete(ph)
			} else {
				v.pinned_blocks[ph] = cur - 1
			}
		}
	}
	mut dedup_hits := 0
	if v.residency.stats().resident_bytes > v.residency.policy.high_water_bytes {
		v.residency_tick++
		sweep := v.residency.sweep_pressure(v.residency_tick, 500)
		if sweep.evicted > 0 {
			for ev_id, _ in v.residency.evicted_ids.clone() {
				if (v.pinned_blocks[ev_id] or { 0 }) > 0 {
					continue
				}
				if v.residency.unregister(ev_id) {
					v.evict_block_locked(ev_id)
				}
			}
		}
	}
	// Phase 1 (transactional pre-validation): hash, collision-check, and compress
	// all blocks before evicting or inserting anything into v.block_store.
	eff_max_blocks := if v.max_blocks > 0 { v.max_blocks } else { spill_vault_default_max_blocks }
	eff_max_bytes := if v.max_block_bytes > 0 {
		v.max_block_bytes
	} else {
		spill_vault_default_max_block_bytes
	}
	mut staged_hashes := []u64{cap: inp.blocks.len}
	mut staged_shas := [][32]u8{cap: inp.blocks.len}
	mut staged_comps := [][]u8{cap: inp.blocks.len}
	mut staged_orig_lens := []int{cap: inp.blocks.len}
	mut staged_is_new := []bool{cap: inp.blocks.len}
	mut seen_new := map[u64][32]u8{}
	mut new_count := 0
	mut new_bytes := u64(0)
	for blk in inp.blocks {
		full_sha := sha256_bytes32(blk)
		h := u64(full_sha[0]) | (u64(full_sha[1]) << 8) | (u64(full_sha[2]) << 16) | (u64(full_sha[3]) << 24) | (u64(full_sha[4]) << 32) | (u64(full_sha[5]) << 40) | (u64(full_sha[6]) << 48) | (u64(full_sha[7]) << 56)
		pk := make_spill_packed_key(h, blk.len)
		in_packed := v.has_packed_block_key(pk)
		if in_packed || h in v.block_store {
			existing_sha := v.block_sha[h] or { [32]u8{} }
			existing_len := v.block_lens[h] or { -1 }
			if h !in v.block_store || existing_len != blk.len || !sha256_equal(existing_sha, full_sha) {
				return error('SessionSpillVault 64-bit dedup hash collision detected for block 0x${h:016x}')
			}
			staged_is_new << false
			staged_comps << []u8{}
		} else if prev_sha := seen_new[h] {
			if !sha256_equal(prev_sha, full_sha) {
				return error('SessionSpillVault 64-bit dedup hash collision detected within batch for block 0x${h:016x}')
			}
			staged_is_new << false
			staged_comps << []u8{}
		} else {
			comp := spill_compress_rle(blk)
			if u64(comp.len) > eff_max_bytes {
				return error('SessionSpillVault block compressed size ${comp.len} exceeds max_block_bytes ${eff_max_bytes}')
			}
			if u64(comp.len) > eff_max_bytes - new_bytes {
				return error('SessionSpillVault session batch compressed size exceeds max_block_bytes ${eff_max_bytes}')
			}
			new_bytes += u64(comp.len)
			new_count++
			if new_count > eff_max_blocks {
				return error('SessionSpillVault session batch block count ${new_count} exceeds max_blocks ${eff_max_blocks}')
			}
			seen_new[h] = full_sha
			staged_is_new << true
			staged_comps << comp
		}
		staged_hashes << h
		staged_shas << full_sha
		staged_orig_lens << blk.len
	}
	// Phase 2 (commit): only now evict/insert once the entire batch is proven admissible.
	for bi := 0; bi < inp.blocks.len; bi++ {
		h := staged_hashes[bi]
		full_sha := staged_shas[bi]
		orig_len := staged_orig_lens[bi]
		pk := make_spill_packed_key(h, orig_len)
		if !staged_is_new[bi] {
			dedup_hits++
			v.dedup_saved += u64(orig_len)
			v.residency_tick++
			v.residency.touch(h, v.residency_tick) or {
				eprintln('[disk_tier_spill] WARN: residency.touch(0x${h:016x}) failed: ${err}')
			}
			if v.has_packed_block_key(pk) {
				v.packed_index_hits++
			} else {
				v.index_packed_block_key(pk)
			}
		} else {
			comp := staged_comps[bi]
			v.enforce_block_caps(u64(comp.len))!
			v.block_store[h] = comp
			v.block_sha[h] = full_sha
			v.block_lens[h] = orig_len
			v.block_store_bytes += u64(comp.len)
			v.block_order << h
			v.index_packed_block_key(pk)
			if orig_len > 0 {
				v.residency_tick++
				t := v.residency_tick
				comp_sz := if comp.len > 0 { u64(comp.len) } else { u64(1) }
				if st := v.residency.state_of(h) {
					if st == .evicted {
						v.residency.unregister(h)
					}
				}
				v.residency.register_resident(h, u64(orig_len), t) or {
					eprintln('[disk_tier_spill] WARN: residency.register_resident(0x${h:016x}) failed: ${err}')
				}
				v.residency.mark_parkable(h, t) or {
					eprintln('[disk_tier_spill] WARN: residency.mark_parkable(0x${h:016x}) failed: ${err}')
				}
				v.residency.park_compressed(h, comp_sz, t) or {
					eprintln('[disk_tier_spill] WARN: residency.park_compressed(0x${h:016x}) failed: ${err}')
				}
			}
		}
		v.pinned_blocks[h] = (v.pinned_blocks[h] or { 0 }) + 1
		pinned_now << h
		hashes << h
	}
	v.residency.verify_invariants()!
	rec := SessionSpillRecord{
		session_id:        inp.session_id
		model_fingerprint: inp.model_fingerprint
		token_ids:         inp.token_ids.clone()
		block_hashes:      hashes
		dedup_hits:        dedup_hits
		format:            fmt
	}
	v.record_session_bounded(inp.session_id, rec)
	v.spilled++
	if v.dir.len > 0 && os.is_dir(v.dir) && is_safe_spill_id(inp.session_id)
		&& inp.model_fingerprint.len > 0 && inp.blocks.len > 0 {
		match fmt {
			.bf16_kv {
				if inp.blocks[0].len > 0 && inp.blocks[0].len % 4 == 0 {
					n_f32 := inp.blocks[0].len / 4
					mut f32_vals := []f32{len: n_f32}
					unsafe {
						sys.c_memcpy(f32_vals.data, inp.blocks[0].data, u64(inp.blocks[0].len))
					}
					bf16_path := os.join_path(v.dir, '${inp.session_id}.bf16kv')
					write_bf16_kv_spill_atomic(bf16_path, inp.model_fingerprint, inp.session_id,
						1, n_f32, f32_vals) or {
						eprintln('[session_spill] persist .bf16kv failed for ${inp.session_id}: ${err}')
					}
				}
			}
			.cold_ckpt {
				if inp.blocks[0].len > 0 && inp.blocks[0].len % 4 == 0 {
					n_f32 := inp.blocks[0].len / 4
					mut f32_vals := []f32{len: n_f32}
					unsafe {
						sys.c_memcpy(f32_vals.data, inp.blocks[0].data, u64(inp.blocks[0].len))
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
				}
			}
			.odirect_ephemeral {
				if v.ephemeral_spill == unsafe { nil } {
					v.ephemeral_spill = open_unlinked_kv_spill_store(UnlinkedKvSpillConfig{
						dir: v.dir
					}) or {
						eprintln('[session_spill] open unlinked spill failed for ${inp.session_id}: ${err}')
						unsafe { nil }
					}
				}
				if v.ephemeral_spill != unsafe { nil } {
					base_off := align4k(v.ephemeral_spill.next_offset)
					mut page_offs := []u64{len: inp.blocks.len}
					for bi := 0; bi < inp.blocks.len; bi++ {
						page_offs[bi] = base_off + u64(bi) * kv_spill_page_align_bytes
					}
					runs := coalesce_aligned_page_runs(page_offs, kv_spill_page_align_bytes) or {
						eprintln('[session_spill] coalesce_aligned_page_runs failed for ${inp.session_id}: ${err}')
						[]KvPageRun{}
					}
					if runs.len > 0 {
						mut ordered_blocks := [][]u8{cap: inp.blocks.len}
						for run in runs {
							if run.byte_len == u64(run.page_indices.len) * kv_spill_page_align_bytes {
								for idx in run.page_indices {
									if idx >= 0 && idx < inp.blocks.len {
										ordered_blocks << inp.blocks[idx]
									}
								}
							}
						}
						if ordered_blocks.len == inp.blocks.len {
							v.coalesced_io_runs += u64(runs.len)
							prefix_id := spill_block_hash64(inp.session_id.bytes())
							handle := v.ephemeral_spill.spill_prefix_layers(prefix_id, ordered_blocks) or {
								eprintln('[session_spill] ephemeral O_DIRECT spill failed for ${inp.session_id}: ${err}')
								KvSpillPrefixHandle{}
							}
							if handle.coalesced_runs == 0 {
								eprintln('[session_spill] ephemeral O_DIRECT spill produced zero runs for ${inp.session_id}')
							}
						}
					}
				}
			}
			.cdc_archive {
				cdc_cfg := CdcChunkConfig{
					min_bytes:              64 * 1024
					avg_bytes:              256 * 1024
					max_bytes:              1024 * 1024
					max_decompressed_bytes: 64 * 1024 * 1024
				}
				mut tok_bytes := []u8{cap: inp.token_ids.len * 4}
				for tid in inp.token_ids {
					append_u32_le(mut tok_bytes, tid)
				}
				mut cdc_entries := []CdcArchiveEntry{cap: inp.blocks.len + 2}
				cdc_entries << CdcArchiveEntry{ name: '${inp.session_id}/model_fp', group: inp.session_id, data: inp.model_fingerprint.bytes() }
				cdc_entries << CdcArchiveEntry{ name: '${inp.session_id}/token_ids', group: inp.session_id, data: tok_bytes }
				for bi, blk in inp.blocks {
					cdc_entries << CdcArchiveEntry{
						name:  '${inp.session_id}/blk_${bi:04d}'
						group: inp.session_id
						data:  blk
					}
				}
	mut meter := new_archive_meter(cdc_cfg) or { return error('session_spill cdc meter init failed for ${inp.session_id}: ${err}') }
	for e in cdc_entries {
		meter.add(e) or { return error('session_spill cdc meter add failed for ${inp.session_id}: ${err}') }
	}
	est := meter.estimate() or { return error('session_spill cdc meter estimate failed for ${inp.session_id}: ${err}') }
	cdc_path := os.join_path(v.dir, '${inp.session_id}.cdc')
	cdc_stats := write_cdc_archive_atomic(cdc_path, cdc_entries, cdc_cfg) or { return error('session_spill persist .cdc failed for ${inp.session_id}: ${err}') }
				if cdc_stats.dedup_saved == est.dedup_saved_bytes && cdc_stats.dedup_saved > 0 {
					v.dedup_saved += cdc_stats.dedup_saved
				}
			}
			.q4state {
				q4_path := os.join_path(v.dir, '${inp.session_id}.q4state')
				write_q4state_vault_blocks(q4_path, inp.model_fingerprint, '', 'v1', inp.token_ids, inp.blocks) or {
					eprintln('[session_spill] persist .q4state failed for ${inp.session_id}: ${err}')
				}
			}
		}
	}
	return rec
}

fn (mut v SessionSpillVault) close_ephemeral_spill() {
	v.mu.@lock()
	if v.ephemeral_spill != unsafe { nil } {
		v.ephemeral_spill.close()
		v.ephemeral_spill = unsafe { nil }
	}
	v.mu.unlock()
}

// close explicitly closes any active ephemeral spill backing store under lock.
pub fn (mut v SessionSpillVault) close() {
	v.close_ephemeral_spill()
}

// SIGTERM drain: spills all active live sessions atomically before shutdown.
pub fn (mut v SessionSpillVault) drain_on_sigterm(active_sessions []SessionSpillInput) !int {
	mut count := 0
	for s in active_sessions {
		v.spill_session(s)!
		count++
	}
	v.close_ephemeral_spill()
	return count
}

// Boot auto-restore: restores only sessions matching `expected_model_fp` with exact block decompression.
pub fn (mut v SessionSpillVault) auto_restore_on_boot(expected_model_fp string) ![]SessionSpillRecord {
	v.mu.@lock()
	defer {
		v.mu.unlock()
	}
	mut out := []SessionSpillRecord{}
	for _, rec in v.sessions {
		if rec.model_fingerprint != expected_model_fp {
			continue
		}
		mut blocks := [][]u8{cap: rec.block_hashes.len}
		mut restored_from_ephemeral := false
		if rec.format == .odirect_ephemeral && v.ephemeral_spill != unsafe { nil } {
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
				v.residency_tick++
				v.residency.restore(h, v.residency_tick) or {
					eprintln('[disk_tier_spill] WARN: residency.restore(0x${h:016x}) failed: ${err}')
				}
				pinned_cnt := v.residency.pin(h) or { u32(0) }
				blocks << raw
				if pinned_cnt > 0 {
					_ = v.residency.unpin(h) or { u32(0) }
				}
			}
		}
		out << SessionSpillRecord{
			session_id:        rec.session_id
			model_fingerprint: rec.model_fingerprint
			token_ids:         rec.token_ids.clone()
			block_hashes:      rec.block_hashes.clone()
			reconstructed:     blocks
			dedup_hits:        rec.dedup_hits
			format:            rec.format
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
				eprintln('[session_spill] WARN: restore q4state failed for ${sid}: ${err}')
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
					v.index_packed_block_key(make_spill_packed_key(h, blk.len))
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
				format:            .q4state
			}
			v.sessions[sid] = SessionSpillRecord{
				session_id:        sid
				model_fingerprint: expected_model_fp
				token_ids:         toks.clone()
				block_hashes:      block_hashes.clone()
				dedup_hits:        0
				format:            .q4state
			}
			out << restored_rec
			v.restored++
		}
		for fname in entries {
			if !fname.ends_with('.bf16kv') {
				continue
			}
			sid := fname.trim_string_right('.bf16kv')
			if !is_safe_spill_id(sid) || sid in v.sessions {
				continue
			}
			bf16_path := os.join_path(v.dir, fname)
			bf_data := read_bf16_kv_spill_verified(bf16_path, expected_model_fp, sid) or {
				eprintln('[session_spill] WARN: restore bf16kv failed for ${sid}: ${err}')
				continue
			}
			mut raw_bytes := []u8{len: bf_data.fp32_values.len * 4}
			if raw_bytes.len > 0 {
				unsafe {
					sys.c_memcpy(raw_bytes.data, bf_data.fp32_values.data, u64(raw_bytes.len))
				}
			}
			full_sha := sha256_bytes32(raw_bytes)
			h := read_u64_le(full_sha[..], 0)
			if h !in v.block_store {
				v.block_store[h] = spill_compress_rle(raw_bytes)
				v.block_sha[h] = full_sha
				v.block_lens[h] = raw_bytes.len
				v.index_packed_block_key(make_spill_packed_key(h, raw_bytes.len))
			}
			restored_rec := SessionSpillRecord{
				session_id:        sid
				model_fingerprint: expected_model_fp
				token_ids:         []u32{}
				block_hashes:      [h]
				reconstructed:     [raw_bytes]
				dedup_hits:        0
				format:            .bf16_kv
			}
			v.sessions[sid] = SessionSpillRecord{
				session_id:        sid
				model_fingerprint: expected_model_fp
				token_ids:         []u32{}
				block_hashes:      [h]
				dedup_hits:        0
				format:            .bf16_kv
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
			hdr_spec := read_cold_session_ckpt_header_spec(ckpt_path) or {
				eprintln('[session_spill] WARN: restore ckpt header failed for ${sid}: ${err}')
				continue
			}
			ckpt := read_cold_session_ckpt_verified(ckpt_path, ColdSessionCkptSpec{
				model_fp:     expected_model_fp
				session_id:   sid
				num_layers:   hdr_spec.num_layers
				num_kv_heads: hdr_spec.num_kv_heads
				head_dim:     hdr_spec.head_dim
				seq_len:      hdr_spec.seq_len
				rope_layout:  hdr_spec.rope_layout
			}) or {
				eprintln('[session_spill] WARN: restore ckpt failed for ${sid}: ${err}')
				continue
			}
			mut raw_bytes := []u8{len: ckpt.kv_values.len * 4}
			if raw_bytes.len > 0 {
				unsafe {
					sys.c_memcpy(raw_bytes.data, ckpt.kv_values.data, u64(raw_bytes.len))
				}
			}
			full_sha := sha256_bytes32(raw_bytes)
			h := read_u64_le(full_sha[..], 0)
			v.block_store[h] = spill_compress_rle(raw_bytes)
			v.block_sha[h] = full_sha
			v.block_lens[h] = raw_bytes.len
			v.index_packed_block_key(make_spill_packed_key(h, raw_bytes.len))
			restored_rec := SessionSpillRecord{
				session_id:        sid
				model_fingerprint: expected_model_fp
				token_ids:         ckpt.token_ids
				block_hashes:      [h]
				reconstructed:     [raw_bytes]
				dedup_hits:        0
				format:            .cold_ckpt
			}
			v.sessions[sid] = SessionSpillRecord{
				session_id:        sid
				model_fingerprint: expected_model_fp
				token_ids:         ckpt.token_ids.clone()
				block_hashes:      [h]
				dedup_hits:        0
				format:            .cold_ckpt
			}
			out << restored_rec
			v.restored++
		}
		cdc_cfg := CdcChunkConfig{
			min_bytes:              64 * 1024
			avg_bytes:              256 * 1024
			max_bytes:              1024 * 1024
			max_decompressed_bytes: 64 * 1024 * 1024
		}
		for fname in entries {
			if !fname.ends_with('.cdc') {
				continue
			}
			sid := fname.trim_string_right('.cdc')
			if !is_safe_spill_id(sid) || sid in v.sessions {
				continue
			}
			cdc_path := os.join_path(v.dir, fname)
			arch := read_cdc_archive_verified(cdc_path, cdc_cfg) or {
				eprintln('[session_spill] WARN: restore cdc archive failed for ${sid}: ${err}')
				continue
			}
			fp_bytes := arch.extract_entry('${sid}/model_fp') or {
				eprintln('[session_spill] WARN: restore cdc missing model_fp for ${sid}: ${err}')
				continue
			}
			if fp_bytes.bytestr() != expected_model_fp {
				continue
			}
			mut cdc_toks := []u32{}
			if tok_raw := arch.extract_entry('${sid}/token_ids') {
				if tok_raw.len % 4 != 0 {
					eprintln('[session_spill] WARN: restore cdc corrupt token_ids len ${tok_raw.len} for ${sid}')
					continue
				}
				for ti := 0; ti + 4 <= tok_raw.len; ti += 4 {
					cdc_toks << read_u32_le(tok_raw, ti)
				}
			}
			mut blk_names := []string{}
			for em in arch.entries {
				if em.name.starts_with('${sid}/blk_') {
					blk_names << em.name
				}
			}
			blk_names.sort()
			mut block_hashes := []u64{cap: blk_names.len}
			mut reconstructed := [][]u8{cap: blk_names.len}
			mut extract_ok := true
			for bname in blk_names {
				blk := arch.extract_entry(bname) or {
					eprintln('[session_spill] WARN: restore cdc block ${bname} failed: ${err}')
					extract_ok = false
					break
				}
				full_sha := sha256_bytes32(blk)
				h := read_u64_le(full_sha[..], 0)
				if h in v.block_store {
					existing_sha := v.block_sha[h] or { [32]u8{} }
					existing_len := v.block_lens[h] or { -1 }
					if existing_len != blk.len || !sha256_equal(existing_sha, full_sha) {
						extract_ok = false
						break
					}
				} else {
					v.block_store[h] = spill_compress_rle(blk)
					v.block_sha[h] = full_sha
					v.block_lens[h] = blk.len
					v.index_packed_block_key(make_spill_packed_key(h, blk.len))
				}
				block_hashes << h
				reconstructed << blk
			}
			if !extract_ok || reconstructed.len == 0 {
				continue
			}
			out << SessionSpillRecord{
				session_id:        sid
				model_fingerprint: expected_model_fp
				token_ids:         cdc_toks.clone()
				block_hashes:      block_hashes.clone()
				reconstructed:     reconstructed
				dedup_hits:        0
				format:            .cdc_archive
			}
			v.sessions[sid] = SessionSpillRecord{
				session_id:        sid
				model_fingerprint: expected_model_fp
				token_ids:         cdc_toks
				block_hashes:      block_hashes
				dedup_hits:        0
				format:            .cdc_archive
			}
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

fn write_q4state_raw(path string, payload_kind u8, model_fp string, tool_fp string, release_tag string, tokens []u32, payload []u8) ! {
	if path.len == 0 || model_fp.len == 0 || release_tag.len == 0 {
		return error('write_q4state_vault requires non-empty path, model_fp, and release_tag')
	}
	if os.file_name(path).len > storage_name_max {
		return error('q4state filename exceeds NAME_MAX=${storage_name_max}')
	}
	if payload_kind != q4state_v3_kind_single && payload_kind != q4state_v3_kind_blocks {
		return error('write_q4state_vault: invalid payload_kind ${payload_kind}')
	}
	mut buf := []u8{}
	buf << q4state_v3_magic.bytes()
	buf << payload_kind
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
	buf << payload
	// Trailer covers the entire body (magic, kind, fingerprints, tokens, payload_len, payload).
	body_crc := crc32c(buf)
	digest := sha256_bytes32(buf)
	append_u32_le(mut buf, body_crc)
	for b in digest {
		buf << b
	}
	tmp_path := unique_temp_path(path)
	mut fd := sys.open_mode(tmp_path, sys.o_rdwr | sys.o_creat | sys.o_excl | disk_open_safe_flags,
		u32(0o600))
	if fd < 0 {
		return error('failed to open .q4state tmp file for exclusive write: ${tmp_path} (errno=${sys.last_errno()})')
	}
	wn := pwrite_all(fd, buf.data, buf.len, 0)
	if wn != buf.len {
		if sys.close(fd) != 0 {
			eprintln('[disk_tier_spill] WARN: close failed on ${tmp_path} (errno=${sys.last_errno()})')
		}
		remove_tmp_checked(tmp_path, 'q4state_tmp')
		return error('short write on .q4state tmp file ${tmp_path}: ${wn}/${buf.len}')
	}
	full_sha := sha256_bytes32(buf)
	verify_cold_readback_sha256(fd, u64(buf.len), full_sha, false, 'q4state_tmp') or {
		if sys.close(fd) != 0 {
			eprintln('[disk_tier_spill] WARN: close failed after readback error on ${tmp_path} (errno=${sys.last_errno()})')
		}
		remove_tmp_checked(tmp_path, 'q4state_tmp')
		return error('.q4state cold readback verification failed on ${tmp_path}: ${err}')
	}
	cl_rc := sys.close(fd)
	if cl_rc != 0 {
		cl_err := sys.last_errno()
		remove_tmp_checked(tmp_path, 'q4state_tmp')
		return error('close failed on .q4state tmp file ${tmp_path} (errno=${cl_err})')
	}
	atomic_install_or_exchange_file(tmp_path, path, 'q4state_tmp') or {
		if os.exists(tmp_path) {
			remove_tmp_checked(tmp_path, 'q4state_tmp')
		}
		return error('atomic install failed on .q4state ${tmp_path} -> ${path}: ${err}')
	}
}

pub fn write_q4state_vault(path string, model_fp string, tool_fp string, release_tag string, tokens []u32, payload []u8) ! {
	write_q4state_raw(path, q4state_v3_kind_single, model_fp, tool_fp, release_tag, tokens, payload)!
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
	write_q4state_raw(path, q4state_v3_kind_blocks, model_fp, tool_fp, release_tag, tokens, framed)!
}

fn read_q4state_v3_checked(raw []u8, expected_model_fp string, expected_tool_fp string, expected_release string) !(string, []u32, []u8) {
	if raw.len < 9 + 16 + 8 + q4state_v3_trailer_bytes {
		return error('.q4state v3 vault truncated: ${raw.len} B')
	}
	body_len := u64(raw.len - q4state_v3_trailer_bytes)
	body := unsafe { raw[..int(body_len)] }
	exp_crc := read_u32_le(raw, int(body_len))
	if crc32c(body) != exp_crc {
		return error('.q4state v3 full-record CRC32C mismatch')
	}
	mut exp_sha := [32]u8{}
	for i := 0; i < 32; i++ {
		exp_sha[i] = raw[int(body_len) + 4 + i]
	}
	if !sha256_equal(sha256_bytes32(body), exp_sha) {
		return error('.q4state v3 full-record SHA-256 mismatch')
	}
	kind := body[8]
	if kind != q4state_v3_kind_single && kind != q4state_v3_kind_blocks {
		return error('.q4state v3 invalid payload kind ${kind}')
	}
	mut pos := u64(9)
	mlen_u64 := u64(read_u32_le(body, int(pos)))
	pos += 4
	if mlen_u64 > body_len - pos || body_len - pos - mlen_u64 < 4 {
		return error('truncated .q4state v3 model_fp')
	}
	model_fp := body[int(pos)..int(pos + mlen_u64)].bytestr()
	pos += mlen_u64
	if model_fp != expected_model_fp {
		return error('.q4state model fingerprint mismatch: got ${model_fp}, expected ${expected_model_fp}')
	}
	tlen_u64 := u64(read_u32_le(body, int(pos)))
	pos += 4
	if tlen_u64 > body_len - pos || body_len - pos - tlen_u64 < 4 {
		return error('truncated .q4state v3 tool_fp')
	}
	tool_fp := body[int(pos)..int(pos + tlen_u64)].bytestr()
	pos += tlen_u64
	if tool_fp != expected_tool_fp {
		return error('.q4state tool schema fingerprint mismatch: got ${tool_fp}, expected ${expected_tool_fp}')
	}
	rlen_u64 := u64(read_u32_le(body, int(pos)))
	pos += 4
	if rlen_u64 > body_len - pos || body_len - pos - rlen_u64 < 4 {
		return error('truncated .q4state v3 release_tag')
	}
	rel := body[int(pos)..int(pos + rlen_u64)].bytestr()
	pos += rlen_u64
	if rel != expected_release {
		return error('.q4state release tag mismatch: got ${rel}, expected ${expected_release}')
	}
	ntoks_u64 := u64(read_u32_le(body, int(pos)))
	pos += 4
	if body_len - pos < 8 || ntoks_u64 > (body_len - pos - 8) / 4 {
		return error('truncated .q4state v3 token array')
	}
	ntoks := int(ntoks_u64)
	mut toks := []u32{len: ntoks}
	for i := 0; i < ntoks; i++ {
		toks[i] = read_u32_le(body, int(pos))
		pos += 4
	}
	plen_u64 := read_u64_le(body, int(pos))
	pos += 8
	if plen_u64 != body_len - pos || plen_u64 > u64(0x7fffffff) {
		return error('.q4state v3 payload length mismatch: header=${plen_u64}, actual=${body_len - pos}')
	}
	payload := body[int(pos)..int(pos + plen_u64)].clone()
	eff_magic := if kind == q4state_v3_kind_single { q4state_magic } else { q4state_v2_magic }
	return eff_magic, toks, payload
}

fn read_q4state_lp_field(raw []u8, pos u64, raw_len u64, label string, expected string) !u64 {
	len_u64 := u64(read_u32_le(raw, int(pos)))
	next := pos + 4
	if len_u64 > raw_len - next || raw_len - next - len_u64 < 4 {
		return error('truncated .q4state ${label}')
	}
	got := raw[int(next)..int(next + len_u64)].bytestr()
	if got != expected {
		return error('.q4state ${label} mismatch: got ${got}, expected ${expected}')
	}
	return next + len_u64
}

fn read_q4state_raw_checked(path string, expected_model_fp string, expected_tool_fp string, expected_release string) !(string, []u32, []u8) {
	raw := read_bytes_safe_nofollow(path)!
	raw_len := u64(raw.len)
	if raw_len < 8 {
		return error('.q4state vault truncated: ${raw.len} B')
	}
	magic := raw[0..8].bytestr()
	if magic == q4state_v3_magic {
		return read_q4state_v3_checked(raw, expected_model_fp, expected_tool_fp, expected_release)
	}
	if raw_len < 8 + 16 + 8 + 4 + 32 {
		return error('.q4state vault truncated: ${raw.len} B')
	}
	if magic != q4state_magic && magic != q4state_v2_magic {
		return error('invalid .q4state magic')
	}
	mut pos := read_q4state_lp_field(raw, 8, raw_len, 'model_fp', expected_model_fp)!
	pos = read_q4state_lp_field(raw, pos, raw_len, 'tool schema fingerprint', expected_tool_fp)!
	pos = read_q4state_lp_field(raw, pos, raw_len, 'release tag', expected_release)!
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
	pm_rc, buf := sys.posix_memalign(u64(4096), aligned_total)
	if pm_rc != 0 || buf == unsafe { nil } {
		return error('posix_memalign failed for O_DIRECT snapshot (${aligned_total} B)')
	}
	defer {
		sys.c_free(buf)
	}
	unsafe {
		sys.c_memset(buf, 0, aligned_total)
	}
	mut hdr := []u8{cap: 52}
	hdr << o_direct_snap_magic.bytes()
	append_u64_le(mut hdr, u64(payload.len))
	append_u32_le(mut hdr, crc)
	for b in digest {
		hdr << b
	}
	unsafe {
		sys.c_memcpy(buf, hdr.data, u64(52))
		if payload.len > 0 {
			sys.c_memcpy(voidptr(u64(buf) + u64(52)), payload.data, u64(payload.len))
		}
	}
	tmp_path := unique_temp_path(path)
	mut used_direct := true
	mut fd := sys.open_mode(tmp_path,
		sys.o_rdwr | sys.o_creat | sys.o_excl | disk_open_safe_flags | disk_o_direct, u32(0o600))
	mut open_err := if fd < 0 { sys.last_errno() } else { 0 }
	if fd < 0 && (open_err == sys.einval || open_err == sys.eopnotsupp) {
		used_direct = false
		fd = sys.open_mode(tmp_path, sys.o_rdwr | sys.o_creat | sys.o_excl | disk_open_safe_flags,
			u32(0o600))
		open_err = if fd < 0 { sys.last_errno() } else { 0 }
	}
	if fd < 0 {
		return error('failed to open snapshot tmp file for exclusive write: ${tmp_path} (errno=${open_err})')
	}
	mut written := u64(0)
	for written < aligned_total {
		rem := aligned_total - written
		chunk := if rem > o_direct_snapshot_chunk_bytes { o_direct_snapshot_chunk_bytes } else { rem }
		nw := sys.pwrite(fd, voidptr(u64(buf) + written), chunk, i64(written))
		if nw <= 0 {
			if sys.close(fd) != 0 {
				eprintln('[disk_tier_spill] WARN: close failed on ${tmp_path} (errno=${sys.last_errno()})')
			}
			remove_tmp_checked(tmp_path, 'odirect_snapshot_tmp')
			return error('pwrite failed on snapshot ${tmp_path} at offset ${written}')
		}
		written += u64(nw)
	}
	full_sha := sha256_raw_ptr(buf, aligned_total) or {
		if sys.close(fd) != 0 {
			eprintln('[disk_tier_spill] WARN: close failed after sha256 error on ${tmp_path} (errno=${sys.last_errno()})')
		}
		remove_tmp_checked(tmp_path, 'odirect_snapshot_tmp')
		return error('snapshot sha256 computation failed on ${tmp_path}: ${err}')
	}
	verify_cold_readback_sha256(fd, aligned_total, full_sha, used_direct, 'odirect_snapshot_tmp') or {
		if sys.close(fd) != 0 {
			eprintln('[disk_tier_spill] WARN: close failed after readback error on ${tmp_path} (errno=${sys.last_errno()})')
		}
		remove_tmp_checked(tmp_path, 'odirect_snapshot_tmp')
		return error('snapshot cold readback verification failed on ${tmp_path}: ${err}')
	}
	cl_rc := sys.close(fd)
	if cl_rc != 0 {
		cl_err := sys.last_errno()
		remove_tmp_checked(tmp_path, 'odirect_snapshot_tmp')
		return error('close failed on snapshot ${tmp_path} (errno=${cl_err})')
	}
	atomic_install_or_exchange_file(tmp_path, path, 'odirect_snapshot_tmp') or {
		if os.exists(tmp_path) {
			remove_tmp_checked(tmp_path, 'odirect_snapshot_tmp')
		}
		return error('atomic install failed on snapshot ${tmp_path} -> ${path}: ${err}')
	}
	return crc
}

const max_o_direct_snapshot_bytes = u64(256 * 1024 * 1024)

pub fn read_o_direct_snapshot_checked(path string) ![]u8 {
	mut fd := sys.open(path, sys.o_rdonly | disk_open_safe_flags | disk_o_direct)
	if fd < 0 && (sys.last_errno() == sys.einval || sys.last_errno() == sys.eopnotsupp) {
		fd = sys.open(path, sys.o_rdonly | disk_open_safe_flags)
	}
	if fd < 0 {
		return error('failed to open snapshot file for read: ${path}')
	}
	defer {
		sys.close(fd)
	}
	rc_st, st := sys.fstat(fd)
	if rc_st != 0 || !st.is_reg() {
		return error('O_DIRECT snapshot is not a regular file: ${path}')
	}
	if st.size < 52 || u64(st.size) > max_o_direct_snapshot_bytes {
		return error('O_DIRECT snapshot size out of bounds (${st.size} B): ${path}')
	}
	fsize := u64(st.size)
	aligned_sz := align4k(fsize)
	pm_rc, buf := sys.posix_memalign(u64(4096), aligned_sz)
	if pm_rc != 0 || buf == unsafe { nil } {
		return error('posix_memalign failed for O_DIRECT snapshot read (${aligned_sz} B)')
	}
	defer {
		sys.c_free(buf)
	}
	mut total_read := u64(0)
	for total_read < aligned_sz {
		rem := aligned_sz - total_read
		chunk := if rem > o_direct_snapshot_chunk_bytes { o_direct_snapshot_chunk_bytes } else { rem }
		nr := sys.pread(fd, unsafe { voidptr(u64(buf) + total_read) }, chunk, i64(total_read))
		if nr < 0 {
			if sys.last_errno() == sys.eintr {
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
		sys.c_memcpy(hdr.data, buf, u64(52))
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
			sys.c_memcpy(payload.data, voidptr(u64(buf) + u64(52)), plen)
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
								sys.c_memcpy(raw_bytes.data, bf_data.fp32_values.data, u64(raw_bytes.len))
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

