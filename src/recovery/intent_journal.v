module recovery

import crypto.rand
import encoding.hex
import os
import sys

fn wal_open_safe_flags() int {
	return sys.o_nofollow | sys.o_nonblock | sys.o_cloexec
}

fn wal_dir_safe_flags() int {
	return sys.o_rdonly | sys.o_directory | sys.o_nofollow | sys.o_cloexec
}

// Append-only intent-logged crash recovery WAL journal.
// Framing:
//   File header (12 bytes): magic 'ESWALJ01' (8 B) + version u32 LE (4 B).
//   Version 1 (legacy, read-only during recovery; upgraded atomically on open):
//     record_kind  u8  (1=begin, 2=commit, 3=abort)
//     op_kind      u8
//     payload_len  u32 LE (bytes following this header up to crc32c)
//     tx_id        u64 LE
//     payload      [payload_len]u8
//     crc32c       u32 LE (Castagnoli CRC32C over record_kind..payload)
//   Version 2 (current write/read format):
//     record_kind    u8  (offset 0; 1=begin, 2=commit, 3=abort)
//     op_kind        u8  (offset 1)
//     payload_len    u32 LE (offset 2..5)
//     tx_id          u64 LE (offset 6..13)
//     prev_crc       u32 LE (offset 14..17; 0 at genesis, prior record crc32c thereafter)
//     header_crc32c  u32 LE (offset 18..21; Castagnoli CRC32C over offsets 0..17)
//     payload        [payload_len]u8 (offset 22..22+payload_len-1)
//     crc32c         u32 LE (Castagnoli CRC32C over full header+payload, offsets 0..22+payload_len-1)
//
// Durability guarantees:
//   - begin_intent / commit_intent / abort_intent append and fsync before return.
//   - recover_intent_journal tolerates a torn/truncated tail record ONLY at EOF
//     while failing closed on invalid header, header_crc32c mismatch (including
//     tampered payload_len), prev_crc chain breaks (delete/splice/reorder), or
//     mid-stream corruption, and emits deterministic reverse-order (LIFO) rollback
//     actions for uncommitted intents.
//   - compact() writes only live committed intents and active in-flight intents as
//     a freshly chained v2 WAL via atomic .tmp + fsync + readback + rename + dir fsync.

pub const intent_wal_magic = 'ESWALJ01'
pub const max_committed_history = 256
const intent_wal_v1_version = u32(1)
const intent_wal_version = u32(2)
const intent_wal_header_len = 12
const intent_rec_hdr_len = 14 // v1: kind(1) + op(1) + payload_len(4) + tx_id(8)
const intent_rec_v2_meta_len = 18 // v2 protected meta: v1_hdr(14) + prev_crc(4)
const intent_rec_v2_hdr_len = 22 // v2: meta(18) + header_crc32c(4)
const intent_rec_crc_len = 4
const intent_max_payload_bytes = u32(16 * 1024 * 1024)

const wal_rec_begin = u8(1)
const wal_rec_commit = u8(2)
const wal_rec_abort = u8(3)
const intent_max_abort_reason_bytes = u32(4096)
const intent_max_broken_backups = 4
const intent_max_broken_backup_bytes = 32 * 1024 * 1024

fn parse_intent_op_kind(op_raw u8) !IntentOpKind {
	return match op_raw {
		u8(IntentOpKind.quarantine_file) { IntentOpKind.quarantine_file }
		u8(IntentOpKind.fault_job) { IntentOpKind.fault_job }
		u8(IntentOpKind.clear_fault) { IntentOpKind.clear_fault }
		u8(IntentOpKind.graph_fallback) { IntentOpKind.graph_fallback }
		u8(IntentOpKind.state_mutation) { IntentOpKind.state_mutation }
		else { error('intent journal: invalid op_kind ${op_raw}') }
	}
}

fn wal_truncate_utf8_safe(s string, max_bytes int) string {
	if s.len <= max_bytes {
		return s
	}
	mut end := max_bytes
	for end > 0 && (s[end] & 0xc0) == 0x80 {
		end--
	}
	return s[..end]
}

fn wal_save_broken_backup(path string, parent string, raw []u8) !string {
	base := '${path}.broken'
	cap_len := if raw.len > intent_max_broken_backup_bytes {
		intent_max_broken_backup_bytes
	} else {
		raw.len
	}
	capped := raw[..cap_len]
	// Write and verify the new temp backup BEFORE shifting any existing .broken slots,
	// so a write/fsync failure never drops prior backups.
	tmp_path := wal_write_temp_verified(base, capped, 'broken_backup')!
	for i := 0; i < intent_max_broken_backups; i++ {
		slot := if i == 0 { base } else { '${base}.${i}' }
		if os.is_link(slot) {
			wal_remove_tmp_checked(tmp_path, 'broken_backup')
			return error('intent journal: refusing symlink backup slot ${slot}')
		}
	}
	for i := intent_max_broken_backups - 1; i >= 1; i-- {
		src := if i == 1 { base } else { '${base}.${i - 1}' }
		dst := '${base}.${i}'
		if os.exists(src) {
			os.mv(src, dst) or {
				wal_remove_tmp_checked(tmp_path, 'broken_backup')
				return error('intent journal: rotate broken backup ${src} -> ${dst} failed: ${err}')
			}
		}
	}
	os.mv(tmp_path, base) or {
		wal_remove_tmp_checked(tmp_path, 'broken_backup')
		return error('intent journal: rename broken backup ${tmp_path} -> ${base} failed: ${err}')
	}
	wal_fsync_dir(parent)!
	return base
}

pub enum IntentOpKind {
	quarantine_file = 1
	fault_job       = 2
	clear_fault     = 3
	graph_fallback  = 4
	state_mutation  = 5
}

pub struct IntentRecord {
pub:
	tx_id        u64
	op_kind      IntentOpKind
	target_key   string
	before_state []u8
	after_state  []u8
}

pub struct RollbackAction {
pub:
	tx_id         u64
	op_kind       IntentOpKind
	target_key    string
	restore_state []u8
}

pub struct JournalRecoveryReport {
pub:
	committed_txs   []IntentRecord
	aborted_tx_ids  []u64
	rollback_plan   []RollbackAction // deterministic LIFO undo order for uncommitted intents
	valid_bytes     u64
	torn_tail_bytes u64
	highest_tx_id   u64
	wal_version     u32
	last_crc        u32
}

pub struct CompactionStats {
pub:
	before_bytes     u64
	after_bytes      u64
	kept_committed   int
	dropped_records  int
	compaction_count u64
}

pub struct IntentJournal {
pub:
	path string
pub mut:
	next_tx_id       u64 = 1
	active_intents   map[u64]IntentRecord
	committed_txs    []IntentRecord
	aborted_count    u64
	rolled_back      u64
	compaction_count u64
	durable_writes   u64
mut:
	last_crc u32
}

fn wal_unique_temp_path(target_path string) !string {
	b := rand.bytes(6)!
	return '${target_path}.${os.getpid()}.${hex.encode(b)}.tmp'
}

fn wal_remove_tmp_checked(path string, label string) {
	os.rm(path) or {
		eprintln('[recovery] WARN: cleanup remove failed for ${label} (${path}): ${err}')
	}
}

fn wal_read_bounded_safe(path string, max_bytes i64) !([]u8, bool) {
	fd := sys.open(path, sys.o_rdonly | wal_open_safe_flags())
	if fd < 0 {
		return error('intent journal: safe open failed for ${path} (errno=${sys.last_errno()})')
	}
	mut out := []u8{}
	mut buf := []u8{len: 8192}
	mut truncated := false
	for {
		rem := max_bytes - i64(out.len)
		want := if rem + 1 < i64(buf.len) { u64(rem + 1) } else { u64(buf.len) }
		n := sys.read(fd, buf.data, want)
		if n < 0 {
			err_no := sys.last_errno()
			if err_no == sys.eintr {
				continue
			}
			mut close_detail := ''
			if sys.close(fd) != 0 {
				close_detail = '; close_errno=${sys.last_errno()}'
			}
			return error('intent journal: read failed for ${path} (errno=${err_no}${close_detail})')
		}
		if n == 0 {
			break
		}
		if i64(out.len) + i64(n) > max_bytes {
			take := int(max_bytes - i64(out.len))
			if take > 0 {
				out << buf[..take]
			}
			truncated = true
			break
		}
		out << buf[..int(n)]
	}
	if sys.close(fd) != 0 {
		return error('intent journal: close failed after read on ${path} (errno=${sys.last_errno()})')
	}
	return out, truncated
}

fn wal_read_all_safe(path string) ![]u8 {
	data, truncated := wal_read_bounded_safe(path, i64(intent_max_broken_backup_bytes))!
	if truncated {
		return error('intent journal: file exceeds ${intent_max_broken_backup_bytes} byte cap: ${path}')
	}
	return data
}

fn wal_write_temp_verified(target_path string, data []u8, label string) !string {
	tmp_path := wal_unique_temp_path(target_path)!
	fd := sys.open_mode(tmp_path, sys.o_wronly | sys.o_creat | sys.o_excl | wal_open_safe_flags(),
		u32(0o600))
	if fd < 0 {
		return error('intent journal ${label}: failed to create ${tmp_path} (errno=${sys.last_errno()})')
	}
	wal_write_all(fd, data) or {
		if sys.close(fd) != 0 {
			eprintln('[recovery] WARN: close failed on ${tmp_path} (errno=${sys.last_errno()})')
		}
		wal_remove_tmp_checked(tmp_path, label)
		return err
	}
	fs_rc := sys.fsync(fd)
	fs_err := if fs_rc != 0 { sys.last_errno() } else { 0 }
	cl_rc := sys.close(fd)
	cl_err := if cl_rc != 0 { sys.last_errno() } else { 0 }
	if fs_rc != 0 {
		wal_remove_tmp_checked(tmp_path, label)
		return error('intent journal ${label}: fsync failed on ${tmp_path} (errno=${fs_err})')
	}
	if cl_rc != 0 {
		wal_remove_tmp_checked(tmp_path, label)
		return error('intent journal ${label}: close failed on ${tmp_path} (errno=${cl_err})')
	}
	// Readback verification before atomic rename.
	verify_bytes := wal_read_all_safe(tmp_path) or {
		wal_remove_tmp_checked(tmp_path, label)
		return error('intent journal ${label}: readback failed on ${tmp_path}: ${err}')
	}
	if verify_bytes.len != data.len || sys.crc32c(verify_bytes) != sys.crc32c(data) {
		wal_remove_tmp_checked(tmp_path, label)
		return error('intent journal ${label}: readback CRC32C/length mismatch on ${tmp_path}')
	}
	return tmp_path
}

fn wal_write_temp_atomic(target_path string, parent string, data []u8, label string) ! {
	tmp_path := wal_write_temp_verified(target_path, data, label)!
	os.mv(tmp_path, target_path) or {
		wal_remove_tmp_checked(tmp_path, label)
		return error('intent journal ${label}: rename failed ${tmp_path} -> ${target_path}: ${err}')
	}
	wal_fsync_dir(parent)!
}

@[inline]
fn wal_append_u32_le(mut buf []u8, v u32) {
	buf << u8(v & u32(0xff))
	buf << u8((v >> 8) & u32(0xff))
	buf << u8((v >> 16) & u32(0xff))
	buf << u8((v >> 24) & u32(0xff))
}

@[inline]
fn wal_append_u64_le(mut buf []u8, v u64) {
	for i := 0; i < 8; i++ {
		buf << u8((v >> u64(i * 8)) & u64(0xff))
	}
}

@[inline]
fn wal_read_u32_le(buf []u8, off int) u32 {
	return u32(buf[off]) | (u32(buf[off + 1]) << 8) | (u32(buf[off + 2]) << 16) | (u32(buf[off + 3]) << 24)
}

@[inline]
fn wal_read_u64_le(buf []u8, off int) u64 {
	mut v := u64(0)
	for i := 0; i < 8; i++ {
		v |= u64(buf[off + i]) << u64(i * 8)
	}
	return v
}

fn wal_write_all(fd int, data []u8) ! {
	mut written := 0
	for written < data.len {
		ptr := unsafe { &u8(data.data) + written }
		rem := data.len - written
		n := sys.write(fd, voidptr(ptr), u64(rem))
		if n < 0 {
			err_no := sys.last_errno()
			if err_no == sys.eintr {
				continue
			}
			return error('intent journal: write failed at ${written}/${data.len} (errno=${err_no})')
		}
		if n == 0 {
			return error('intent journal: short write at ${written}/${data.len} (errno=${sys.last_errno()})')
		}
		written += int(n)
	}
}

fn wal_fsync_dir(dir string) ! {
	if dir.len == 0 {
		return
	}
	dfd := sys.open(dir, wal_dir_safe_flags())
	if dfd < 0 {
		return error('intent journal: open parent dir failed for ${dir} (errno=${sys.last_errno()})')
	}
	rc := sys.fsync(dfd)
	rc_err := if rc != 0 { sys.last_errno() } else { 0 }
	crc := sys.close(dfd)
	crc_err := if crc != 0 { sys.last_errno() } else { 0 }
	if rc != 0 {
		return error('intent journal: fsync parent dir failed for ${dir} (errno=${rc_err})')
	}
	if crc != 0 {
		return error('intent journal: close parent dir failed for ${dir} (errno=${crc_err})')
	}
}

fn encode_wal_header() []u8 {
	mut hdr := []u8{cap: intent_wal_header_len}
	hdr << intent_wal_magic.bytes()
	wal_append_u32_le(mut hdr, intent_wal_version)
	return hdr
}

fn encode_begin_payload(target_key string, before_state []u8, after_state []u8) []u8 {
	mut p := []u8{cap: 12 + target_key.len + before_state.len + after_state.len}
	wal_append_u32_le(mut p, u32(target_key.len))
	p << target_key.bytes()
	wal_append_u32_le(mut p, u32(before_state.len))
	p << before_state
	wal_append_u32_le(mut p, u32(after_state.len))
	p << after_state
	return p
}

fn decode_begin_payload(p []u8) !(string, []u8, []u8) {
	if p.len < 12 {
		return error('truncated begin payload')
	}
	mut pos := 0
	if p.len - pos < 4 {
		return error('truncated target_key length')
	}
	klen_u := wal_read_u32_le(p, pos)
	pos += 4
	if u64(klen_u) > u64(p.len - pos) {
		return error('invalid target_key length')
	}
	klen := int(klen_u)
	key := p[pos..pos + klen].bytestr()
	pos += klen
	if p.len - pos < 4 {
		return error('truncated before_state length')
	}
	blen_u := wal_read_u32_le(p, pos)
	pos += 4
	if u64(blen_u) > u64(p.len - pos) {
		return error('invalid before_state length')
	}
	blen := int(blen_u)
	before := p[pos..pos + blen].clone()
	pos += blen
	if p.len - pos < 4 {
		return error('truncated after_state length')
	}
	alen_u := wal_read_u32_le(p, pos)
	pos += 4
	if u64(alen_u) != u64(p.len - pos) {
		return error('invalid after_state length')
	}
	alen := int(alen_u)
	after := p[pos..pos + alen].clone()
	return key, before, after
}

fn encode_wal_record_v2(rec_kind u8, op_kind u8, tx_id u64, prev_crc u32, payload []u8) ([]u8, u32) {
	mut rec := []u8{cap: intent_rec_v2_hdr_len + payload.len + intent_rec_crc_len}
	rec << rec_kind
	rec << op_kind
	wal_append_u32_le(mut rec, u32(payload.len))
	wal_append_u64_le(mut rec, tx_id)
	wal_append_u32_le(mut rec, prev_crc)
	hdr_crc := sys.crc32c(rec)
	wal_append_u32_le(mut rec, hdr_crc)
	rec << payload
	full_crc := sys.crc32c(rec)
	wal_append_u32_le(mut rec, full_crc)
	return rec, full_crc
}

fn upgrade_v1_records_to_v2(raw []u8, valid_bytes int) !([]u8, u32) {
	if valid_bytes < intent_wal_header_len || valid_bytes > raw.len {
		return error('intent journal: invalid v1 upgrade bounds (${valid_bytes}/${raw.len})')
	}
	mut out := encode_wal_header()
	mut chain_crc := u32(0)
	mut pos := intent_wal_header_len
	for pos < valid_bytes {
		rem := valid_bytes - pos
		if rem < intent_rec_hdr_len + intent_rec_crc_len {
			return error('intent journal: truncated v1 record during upgrade at offset ${pos}')
		}
		rec_kind := raw[pos]
		op_raw := raw[pos + 1]
		plen := wal_read_u32_le(raw, pos + 2)
		tx_id := wal_read_u64_le(raw, pos + 6)
		if plen > intent_max_payload_bytes {
			return error('intent journal: v1 payload overflow during upgrade at offset ${pos}')
		}
		total_u64 := u64(intent_rec_hdr_len) + u64(plen) + u64(intent_rec_crc_len)
		if total_u64 > u64(rem) {
			return error('intent journal: v1 record exceeds valid prefix at offset ${pos}')
		}
		payload := raw[pos + intent_rec_hdr_len..pos + intent_rec_hdr_len + int(plen)]
		rec, rec_crc := encode_wal_record_v2(rec_kind, op_raw, tx_id, chain_crc, payload)
		out << rec
		chain_crc = rec_crc
		pos += int(total_u64)
	}
	return out, chain_crc
}

pub fn new_intent_journal(path string) !IntentJournal {
	mut j := IntentJournal{
		path:           path
		next_tx_id:     1
		active_intents: map[u64]IntentRecord{}
		committed_txs:  []IntentRecord{}
		last_crc:       0
	}
	if path.len == 0 {
		return j
	}
	parent := os.dir(path)
	if !os.is_dir(parent) {
		os.mkdir_all(parent)!
	}
	if os.exists(path) {
		// Reuse the single validated `raw` buffer across .broken backup, v1->v2
		// upgrade, and torn-tail repair to avoid a TOCTOU second read.
		rep, raw, err_msg := recover_intent_journal_internal(path)
		if err_msg.len > 0 {
			if raw.len > 0 {
				wal_save_broken_backup(path, parent, raw) or {
					eprintln('[recovery] WARN: failed to save corrupt WAL backup for ${path}: ${err}')
				}
			} else {
				eprintln('[recovery] WARN: corrupt WAL backup skipped (empty/unreadable) for ${path}')
			}
			return error(err_msg)
		}
		if rep.torn_tail_bytes > 0 || rep.wal_version == intent_wal_v1_version {
			if rep.torn_tail_bytes > 0 {
				wal_save_broken_backup(path, parent, raw)!
			}
			if rep.wal_version == intent_wal_v1_version {
				upgraded, upgraded_crc := upgrade_v1_records_to_v2(raw, int(rep.valid_bytes))!
				wal_write_temp_atomic(path, parent, upgraded, 'wal_upgrade_v2')!
				j.last_crc = upgraded_crc
			} else {
				valid_prefix := raw[..int(rep.valid_bytes)]
				wal_write_temp_atomic(path, parent, valid_prefix, 'torn_tail_repair')!
				j.last_crc = rep.last_crc
			}
			// Verify the newly atomically-renamed v2 WAL on disk is clean and chained.
			post := recover_intent_journal(path)!
			if post.wal_version != intent_wal_version || post.torn_tail_bytes != 0
				|| post.last_crc != j.last_crc {
				return error('intent journal: post-repair v2 verification failed for ${path}')
			}
		} else {
			j.last_crc = rep.last_crc
		}
		j.committed_txs = rep.committed_txs.clone()
		j.prune_committed_history()
		j.aborted_count = u64(rep.aborted_tx_ids.len)
		j.next_tx_id = rep.highest_tx_id + 1
	} else {
		hdr := encode_wal_header()
		wal_write_temp_atomic(path, parent, hdr, 'wal_create')!
	}
	return j
}

fn (mut j IntentJournal) append_durable(rec []u8) ! {
	if j.path.len == 0 {
		j.durable_writes++
		return
	}
	fd := sys.open_mode(j.path, sys.o_wronly | sys.o_append | wal_open_safe_flags(), u32(0o600))
	if fd < 0 {
		return error('intent journal: failed to open ${j.path} for append (errno=${sys.last_errno()})')
	}
	wal_write_all(fd, rec) or {
		mut close_detail := ''
		if sys.close(fd) != 0 {
			close_detail = '; close_errno=${sys.last_errno()}'
		}
		return error('${err.msg()}${close_detail}')
	}
	rc := sys.fsync(fd)
	rc_err := if rc != 0 { sys.last_errno() } else { 0 }
	clc := sys.close(fd)
	clc_err := if clc != 0 { sys.last_errno() } else { 0 }
	if rc != 0 {
		return error('intent journal: fsync append failed for ${j.path} (errno=${rc_err})')
	}
	if clc != 0 {
		return error('intent journal: close append failed for ${j.path} (errno=${clc_err})')
	}
	j.durable_writes++
}

// Appends a durable intent_begin WAL record BEFORE mutating state.
pub fn (mut j IntentJournal) begin_intent(op_kind IntentOpKind, target_key string, before_state []u8, after_state []u8) !u64 {
	if target_key.len == 0 {
		return error('intent journal: target_key must be non-empty')
	}
	tx_id := j.next_tx_id
	j.next_tx_id++
	payload := encode_begin_payload(target_key, before_state, after_state)
	if u64(payload.len) > u64(intent_max_payload_bytes) {
		return error('intent journal: payload exceeds max size')
	}
	rec, rec_crc := encode_wal_record_v2(wal_rec_begin, u8(op_kind), tx_id, j.last_crc, payload)
	j.append_durable(rec)!
	j.last_crc = rec_crc
	j.active_intents[tx_id] = IntentRecord{
		tx_id:        tx_id
		op_kind:      op_kind
		target_key:   target_key
		before_state: before_state.clone()
		after_state:  after_state.clone()
	}
	return tx_id
}

fn (mut j IntentJournal) prune_committed_history() int {
	if j.committed_txs.len <= max_committed_history {
		return 0
	}
	drop := j.committed_txs.len - max_committed_history
	j.committed_txs = j.committed_txs[drop..].clone()
	return drop
}

// Appends a durable intent_commit marker after all state mutation steps succeed.
pub fn (mut j IntentJournal) commit_intent(tx_id u64) ! {
	intent := j.active_intents[tx_id] or {
		return error('intent journal: commit unknown or already finalized tx_id=${tx_id}')
	}
	rec, rec_crc := encode_wal_record_v2(wal_rec_commit, u8(intent.op_kind), tx_id, j.last_crc,
		[]u8{})
	j.append_durable(rec)!
	j.last_crc = rec_crc
	j.active_intents.delete(tx_id)
	j.committed_txs << intent
	j.prune_committed_history()
}

// Appends a durable intent_abort marker when a multi-step mutation fails.
pub fn (mut j IntentJournal) abort_intent(tx_id u64, reason string) ! {
	intent := j.active_intents[tx_id] or {
		return error('intent journal: abort unknown or already finalized tx_id=${tx_id}')
	}
	bounded_reason := wal_truncate_utf8_safe(reason, int(intent_max_abort_reason_bytes))
	rec, rec_crc := encode_wal_record_v2(wal_rec_abort, u8(intent.op_kind), tx_id, j.last_crc,
		bounded_reason.bytes())
	j.append_durable(rec)!
	j.last_crc = rec_crc
	j.active_intents.delete(tx_id)
	j.aborted_count++
}

// validate_begin_prefix_matches_plen rejects a truncated begin record whose
// already-present length fields contradict declared_plen (proving mid-stream
// length corruption rather than a genuine crash-torn tail write).
fn validate_begin_prefix_matches_plen(tail []u8, plen u32) ! {
	if plen < u32(12) {
		return error('intent journal: corrupt begin payload length ${plen} (< 12)')
	}
	max_p := u64(plen)
	mut pos := 0
	if tail.len - pos < 4 {
		return
	}
	klen := u64(wal_read_u32_le(tail, pos))
	pos += 4
	if klen > max_p - u64(12) {
		return error('intent journal: corrupt begin target_key length ${klen} exceeds payload_len ${plen}')
	}
	if u64(tail.len - pos) < klen + u64(4) {
		return
	}
	pos += int(klen)
	blen := u64(wal_read_u32_le(tail, pos))
	pos += 4
	if blen > max_p - u64(12) - klen {
		return error('intent journal: corrupt begin before_state length ${blen} exceeds payload_len ${plen}')
	}
	if u64(tail.len - pos) < blen + u64(4) {
		return
	}
	pos += int(blen)
	alen := u64(wal_read_u32_le(tail, pos))
	if u64(12) + klen + blen + alen != max_p {
		return error('intent journal: corrupt begin payload length mismatch (${u64(12) + klen + blen + alen} != ${max_p})')
	}
}

// Deterministically replays an intent WAL file, tolerating a torn tail record
// at EOF while rejecting invalid headers or mid-stream corruption, and builds
// a LIFO rollback plan for all uncommitted intents.
pub fn recover_intent_journal(path string) !JournalRecoveryReport {
	rep, _, err_msg := recover_intent_journal_internal(path)
	if err_msg.len > 0 {
		return error(err_msg)
	}
	return rep
}

fn recover_intent_journal_internal(path string) (JournalRecoveryReport, []u8, string) {
	raw, truncated := wal_read_bounded_safe(path, i64(intent_max_broken_backup_bytes)) or {
		return JournalRecoveryReport{}, []u8{}, err.msg()
	}
	if truncated {
		return JournalRecoveryReport{}, raw, 'intent journal: file exceeds ${intent_max_broken_backup_bytes} byte cap'
	}
	if raw.len < intent_wal_header_len {
		return JournalRecoveryReport{}, raw, 'intent journal: truncated header (${raw.len} bytes)'
	}
	if raw[0..8].bytestr() != intent_wal_magic {
		return JournalRecoveryReport{}, raw, 'intent journal: invalid magic'
	}
	ver := wal_read_u32_le(raw, 8)
	if ver != intent_wal_v1_version && ver != intent_wal_version {
		return JournalRecoveryReport{}, raw, 'intent journal: unsupported version ${ver}'
	}
	is_v2 := ver == intent_wal_version
	hdr_len := if is_v2 { intent_rec_v2_hdr_len } else { intent_rec_hdr_len }

	mut pos := intent_wal_header_len
	mut active_order := []u64{}
	mut active_map := map[u64]IntentRecord{}
	mut committed := []IntentRecord{}
	mut aborted := []u64{}
	mut highest_tx := u64(0)
	mut torn_tail := u64(0)
	mut last_crc := u32(0)

	for pos < raw.len {
		rem := raw.len - pos
		if rem < hdr_len + intent_rec_crc_len {
			torn_tail = u64(rem)
			break
		}
		if is_v2 {
			// Verify header_crc32c before trusting payload_len or any header field
			// so tampered plen/kind/op/tx_id/prev_crc fail closed even near EOF.
			stored_hdr_crc := wal_read_u32_le(raw, pos + intent_rec_v2_meta_len)
			got_hdr_crc := sys.crc32c(raw[pos..pos + intent_rec_v2_meta_len])
			if got_hdr_crc != stored_hdr_crc {
				return JournalRecoveryReport{}, raw, 'intent journal: header CRC32C mismatch at offset ${pos}'
			}
			rec_prev_crc := wal_read_u32_le(raw, pos + intent_rec_hdr_len)
			if rec_prev_crc != last_crc {
				return JournalRecoveryReport{}, raw, 'intent journal: prev_crc chain mismatch at offset ${pos}'
			}
		}
		rec_kind := raw[pos]
		op_raw := raw[pos + 1]
		plen := wal_read_u32_le(raw, pos + 2)
		tx_id := wal_read_u64_le(raw, pos + 6)
		if rec_kind != wal_rec_begin && rec_kind != wal_rec_commit && rec_kind != wal_rec_abort {
			return JournalRecoveryReport{}, raw, 'intent journal: unknown record kind ${rec_kind} at offset ${pos}'
		}
		if plen > intent_max_payload_bytes {
			return JournalRecoveryReport{}, raw, 'intent journal: corrupt payload length ${plen} > max ${intent_max_payload_bytes} at offset ${pos}'
		}
		if rec_kind == wal_rec_commit && plen != 0 {
			return JournalRecoveryReport{}, raw, 'intent journal: corrupt commit payload length ${plen} at offset ${pos}'
		}
		if rec_kind == wal_rec_abort && plen > intent_max_abort_reason_bytes {
			return JournalRecoveryReport{}, raw, 'intent journal: corrupt abort reason length ${plen} > max ${intent_max_abort_reason_bytes} at offset ${pos}'
		}
		total_rec_u64 := u64(hdr_len) + u64(plen) + u64(intent_rec_crc_len)
		if total_rec_u64 > u64(0x7fffffff) {
			return JournalRecoveryReport{}, raw, 'intent journal: record length overflow at offset ${pos}'
		}
		total_rec := int(total_rec_u64)
		if rem < total_rec {
			if rec_kind == wal_rec_begin {
				validate_begin_prefix_matches_plen(raw[pos + hdr_len..], plen) or {
					return JournalRecoveryReport{}, raw, err.msg()
				}
			}
			torn_tail = u64(rem)
			break
		}
		body := raw[pos..pos + hdr_len + int(plen)]
		stored_crc := wal_read_u32_le(raw, pos + hdr_len + int(plen))
		got_crc := sys.crc32c(body)
		if got_crc != stored_crc {
			// If this is the final trailing record (torn crash payload write with valid
			// header/chain), stop cleanly; otherwise this is mid-stream corruption.
			if pos + total_rec == raw.len {
				torn_tail = u64(rem)
				break
			}
			return JournalRecoveryReport{}, raw, 'intent journal: mid-stream CRC32C mismatch at offset ${pos}'
		}
		payload := raw[pos + hdr_len..pos + hdr_len + int(plen)]
		if tx_id > highest_tx {
			highest_tx = tx_id
		}
		op_k := parse_intent_op_kind(op_raw) or {
			return JournalRecoveryReport{}, raw, '${err.msg()} at offset ${pos}'
		}
		match rec_kind {
			wal_rec_begin {
				key, before, after := decode_begin_payload(payload) or {
					return JournalRecoveryReport{}, raw, 'intent journal: corrupt begin payload at offset ${pos}: ${err}'
				}
				active_map[tx_id] = IntentRecord{
					tx_id:        tx_id
					op_kind:      op_k
					target_key:   key
					before_state: before
					after_state:  after
				}
				active_order << tx_id
			}
			wal_rec_commit {
				if intent := active_map[tx_id] {
					committed << intent
					active_map.delete(tx_id)
				}
			}
			wal_rec_abort {
				if tx_id in active_map {
					aborted << tx_id
					active_map.delete(tx_id)
				}
			}
			else {
				return JournalRecoveryReport{}, raw, 'intent journal: unknown record kind ${rec_kind} at offset ${pos}'
			}
		}
		last_crc = got_crc
		pos += total_rec
	}

	// Deterministic LIFO rollback order for uncommitted intents.
	mut rollback := []RollbackAction{cap: active_map.len}
	for i := active_order.len - 1; i >= 0; i-- {
		tid := active_order[i]
		if intent := active_map[tid] {
			rollback << RollbackAction{
				tx_id:         intent.tx_id
				op_kind:       intent.op_kind
				target_key:    intent.target_key
				restore_state: intent.before_state.clone()
			}
		}
	}

	return JournalRecoveryReport{
		committed_txs:   committed
		aborted_tx_ids:  aborted
		rollback_plan:   rollback
		valid_bytes:     u64(pos)
		torn_tail_bytes: torn_tail
		highest_tx_id:   highest_tx
		wal_version:     ver
		last_crc:        last_crc
	}, raw, ''
}

// Atomic .tmp + fsync + rename compaction preserving only committed intents
// and any currently in-flight active intents, dropping aborted and torn noise.
pub fn (mut j IntentJournal) compact() !CompactionStats {
	pruned := j.prune_committed_history()
	if j.path.len == 0 {
		j.compaction_count++
		return CompactionStats{
			kept_committed:   j.committed_txs.len
			dropped_records:  pruned
			compaction_count: j.compaction_count
		}
	}
	before_bytes := if os.exists(j.path) { u64(os.file_size(j.path)) } else { u64(0) }
	mut out := encode_wal_header()
	mut chain_crc := u32(0)
	for c in j.committed_txs {
		payload := encode_begin_payload(c.target_key, c.before_state, c.after_state)
		b_rec, b_crc := encode_wal_record_v2(wal_rec_begin, u8(c.op_kind), c.tx_id, chain_crc,
			payload)
		out << b_rec
		chain_crc = b_crc
		c_rec, c_crc := encode_wal_record_v2(wal_rec_commit, u8(c.op_kind), c.tx_id, chain_crc,
			[]u8{})
		out << c_rec
		chain_crc = c_crc
	}
	// Preserve any currently open in-flight intents in tx_id order.
	mut active_ids := j.active_intents.keys()
	active_ids.sort()
	for tid in active_ids {
		act := j.active_intents[tid]
		payload := encode_begin_payload(act.target_key, act.before_state, act.after_state)
		a_rec, a_crc := encode_wal_record_v2(wal_rec_begin, u8(act.op_kind), act.tx_id, chain_crc,
			payload)
		out << a_rec
		chain_crc = a_crc
	}

	parent := os.dir(j.path)
	if parent.len > 0 && !os.is_dir(parent) {
		os.mkdir_all(parent)!
	}
	wal_write_temp_atomic(j.path, parent, out, 'wal_compact')!
	j.last_crc = chain_crc
	j.compaction_count++
	dropped := int(j.aborted_count) + pruned
	j.aborted_count = 0
	return CompactionStats{
		before_bytes:     before_bytes
		after_bytes:      u64(out.len)
		kept_committed:   j.committed_txs.len
		dropped_records:  dropped
		compaction_count: j.compaction_count
	}
}
