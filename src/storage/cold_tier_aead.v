module storage

import crypto.aes
import crypto.hmac
import crypto.sha256
import os
import sync.stdatomic
import sys

pub const cold_aead_key_len = 32
pub const cold_aead_nonce_len = 12
pub const cold_aead_max_encrypt_ops = u64(3_865_470_566) // floor(0.9 * 2^32)
pub const idx_page_bytes = 16384
pub const idx_page_magic = 'ESIDXP01'
const idx_page_version_v1 = u32(1)
const idx_page_version = u32(2)
const idx_page_header_bytes_v1 = 44
const idx_page_header_bytes = 52
const idx_page_flag_encrypted = u32(1 << 0)
const idx_page_max_payload = idx_page_bytes - idx_page_header_bytes
const cold_obj_magic = 'ESVOB002'
const cold_obj_header_bytes = 16
const cold_obj_tag_bytes = 16
const cold_obj_envelope_overhead = cold_obj_header_bytes + cold_obj_tag_bytes
const cold_aead_purpose_raw = 'raw_buf'
const cold_aead_purpose_idx_v2 = 'idx_page_v2'

// shred_bytes overwrites every byte of buf with zero using a volatile store
// loop to defeat dead-store elimination when wiping keys or plaintext scratch.
pub fn shred_bytes(mut buf []u8) {
	if buf.len == 0 {
		return
	}
	sys.volatile_zero(buf.data, u64(buf.len))
}

// hkdf_sha256 implements RFC 5869 HKDF with HMAC-SHA256.
pub fn hkdf_sha256(ikm []u8, salt []u8, info []u8, out_len int) ![]u8 {
	if out_len <= 0 || out_len > 255 * sha256.size {
		return error('hkdf_sha256: invalid out_len ${out_len} (must be 1..${255 * sha256.size})')
	}
	eff_salt := if salt.len > 0 { salt } else { []u8{len: sha256.size} }
	mut prk := hmac.new(eff_salt, ikm, sha256.sum, sha256.block_size)
	defer {
		shred_bytes(mut prk)
	}
	n_blocks := (out_len + sha256.size - 1) / sha256.size
	mut okm := []u8{cap: n_blocks * sha256.size}
	mut t_prev := []u8{}
	defer {
		shred_bytes(mut t_prev)
	}
	for i := 1; i <= n_blocks; i++ {
		mut msg := []u8{cap: t_prev.len + info.len + 1}
		msg << t_prev
		msg << info
		msg << u8(i)
		t_cur := hmac.new(prk, msg, sha256.sum, sha256.block_size)
		shred_bytes(mut msg)
		shred_bytes(mut t_prev)
		t_prev = t_cur.clone()
		okm << t_cur
	}
	return okm[..out_len].clone()
}

@[heap]
pub struct ColdTierAeadMetrics {
pub mut:
	legacy_v1_fallbacks u64
	legacy_v1_rejects   u64
	encrypt_ops         u64
	encrypt_failures    u64
	decrypt_failures    u64
}

pub struct ColdTierAeadContext {
pub mut:
	enabled           bool
	aead_load_blocked bool
	allow_legacy_v1   bool
	namespace_hash    u64
	generation        u64
	read_generation   u64
	write_epoch       u64
	min_valid_epoch   u64
	nonce_seq         u64
	last_term         u64
	metrics           &ColdTierAeadMetrics = &ColdTierAeadMetrics{}
mut:
	master_key []u8
pub:
	purpose string
}

fn (ctx &ColdTierAeadContext) effective_purpose() string {
	return if ctx.purpose.len > 0 { ctx.purpose } else { cold_aead_purpose_raw }
}

fn (ctx &ColdTierAeadContext) with_purpose(purpose string) ColdTierAeadContext {
	return ColdTierAeadContext{
		enabled:           ctx.enabled
		aead_load_blocked: ctx.aead_load_blocked
		allow_legacy_v1:   ctx.allow_legacy_v1
		namespace_hash:    ctx.namespace_hash
		generation:        ctx.generation
		read_generation:   ctx.read_generation
		write_epoch:       ctx.write_epoch
		min_valid_epoch:   ctx.min_valid_epoch
		nonce_seq:         ctx.nonce_seq
		last_term:         ctx.last_term
		metrics:           ctx.metrics
		master_key:        ctx.master_key
		purpose:           purpose
	}
}

pub fn new_cold_tier_aead_context(master_key []u8, namespace_hash u64, generation u64) !ColdTierAeadContext {
	if master_key.len != cold_aead_key_len {
		return error('ColdTierAeadContext requires ${cold_aead_key_len}-byte master key, got ${master_key.len}')
	}
	if generation == 0 || generation == ~u64(0) {
		return error('ColdTierAeadContext invalid key generation ${generation}')
	}
	return ColdTierAeadContext{
		enabled:         true
		allow_legacy_v1: false
		namespace_hash:  namespace_hash
		generation:      generation
		read_generation: generation
		write_epoch:     0
		min_valid_epoch: 0
		nonce_seq:       0
		last_term:       generation
		metrics:         &ColdTierAeadMetrics{}
		master_key:      master_key.clone()
		purpose:         cold_aead_purpose_raw
	}
}

pub fn (mut ctx ColdTierAeadContext) close() {
	if ctx.master_key.len > 0 {
		shred_bytes(mut ctx.master_key)
		ctx.master_key.clear()
	}
	ctx.enabled = false
}

fn (ctx &ColdTierAeadContext) derive_subkey_with_info(gen u64, info string) ![]u8 {
	if !ctx.enabled || ctx.master_key.len != cold_aead_key_len {
		return error('ColdTierAeadContext is disabled or lacks a valid master key')
	}
	mut salt := []u8{cap: 16}
	append_u64_le(mut salt, ctx.namespace_hash)
	append_u64_le(mut salt, gen)
	return hkdf_sha256(ctx.master_key, salt, info.bytes(), cold_aead_key_len)
}

fn (ctx &ColdTierAeadContext) derive_subkey_for_purpose(tenant string, page_id u64, gen u64, purpose string) ![]u8 {
	info := 'esv-cold-aead-v2|p=${purpose.len}:${purpose}|t=${tenant.len}:${tenant}|ns=${ctx.namespace_hash:016x}|gen=${gen}|page=${page_id}'
	return ctx.derive_subkey_with_info(gen, info)
}

// Legacy v1 KDF retained strictly for allow_legacy_v1=true migration reads; v2 paths reject v1 by default.
fn (ctx &ColdTierAeadContext) derive_legacy_v1_subkey(tenant string, page_id u64, gen u64) ![]u8 {
	info := 'esv-cold-aead-v1|tenant=${tenant}|ns=${ctx.namespace_hash:016x}|gen=${gen}|page=${page_id}'
	return ctx.derive_subkey_with_info(gen, info)
}

fn (ctx &ColdTierAeadContext) derive_subkey_for_gen(tenant string, page_id u64, gen u64) ![]u8 {
	return ctx.derive_subkey_for_purpose(tenant, page_id, gen, ctx.effective_purpose())
}

pub fn (ctx &ColdTierAeadContext) derive_subkey(tenant string, page_id u64) ![]u8 {
	return ctx.derive_subkey_for_gen(tenant, page_id, ctx.generation)
}

fn validate_key_term(cur_term u64, new_term u64, strict bool) ! {
	if new_term == 0 || new_term == ~u64(0) {
		return error('ColdTierAeadContext key-term out of range: ${new_term}')
	}
	if strict && new_term <= cur_term {
		return error('ColdTierAeadContext key-term wraparound rejected: ${new_term} <= ${cur_term}')
	}
	if !strict && new_term < cur_term {
		return error('ColdTierAeadContext key-term rollback rejected: ${new_term} < ${cur_term}')
	}
}

enum ColdAeadMetricKind {
	legacy_v1_reject
	legacy_v1_fallback
	encrypt_op
	encrypt_failure
	decrypt_failure
}

fn (ctx &ColdTierAeadContext) check_seal_ready() ! {
	if ctx.aead_load_blocked {
		return error('ColdTierAeadContext is blocked; refusing unverified epoch/generation state')
	}
	// Key rotation requires constructing a fresh ColdTierAeadContext; bumping generation
	// in-place does not reset or bypass the per-context nonce_seq/encrypt_ops ceiling.
	if ctx.enabled {
		validate_key_term(ctx.read_generation, ctx.generation, false)!
		validate_key_term(ctx.last_term, ctx.generation, ctx.nonce_seq >= cold_aead_max_encrypt_ops)!
	}
	if ctx.write_epoch == ~u64(0) || ctx.write_epoch < ctx.min_valid_epoch {
		return error('ColdTierAeadContext write_epoch overflow or rollback rejected')
	}
	if ctx.nonce_seq >= cold_aead_max_encrypt_ops || ctx.nonce_seq == ~u64(0) {
		return error('ColdTierAeadContext encrypt ceiling reached (${ctx.nonce_seq}); construct a fresh context to rotate')
	}
	if ctx.metrics != unsafe { nil }
		&& stdatomic.load_u64(&ctx.metrics.encrypt_ops) >= cold_aead_max_encrypt_ops {
		return error('ColdTierAeadContext encrypt_ops ceiling reached; construct a fresh context to rotate')
	}
}

fn (mut ctx ColdTierAeadContext) next_nonce_and_epoch() !(u64, []u8) {
	ctx.check_seal_ready()!
	ctx.write_epoch++
	ctx.nonce_seq++
	epoch := ctx.write_epoch
	mut nonce := []u8{cap: cold_aead_nonce_len}
	append_u32_le(mut nonce, u32(epoch & u64(0xffffffff)))
	append_u64_le(mut nonce, ctx.nonce_seq)
	return epoch, nonce
}

fn cold_obj_aad_with_purpose(obj_gen u64, purpose string, aad []u8) []u8 {
	mut out := []u8{cap: cold_obj_header_bytes + 4 + purpose.len + aad.len}
	out << cold_obj_magic.bytes()
	append_u64_le(mut out, obj_gen)
	append_u32_le(mut out, u32(purpose.len))
	out << purpose.bytes()
	out << aad
	return out
}

pub fn (mut ctx ColdTierAeadContext) seal_buffer(tenant string, page_id u64, aad []u8, plaintext []u8) !(u64, []u8, []u8) {
	ctx.check_seal_ready()!
	obj_gen := ctx.generation
	purpose := ctx.effective_purpose()
	mut subkey := ctx.derive_subkey(tenant, page_id)!
	defer {
		shred_bytes(mut subkey)
	}
	gcm := aes.new_aes_gcm(subkey)!
	prev_epoch := ctx.write_epoch
	epoch, nonce := ctx.next_nonce_and_epoch()!
	ctx.last_term = obj_gen
	ctx.bump_metric(.encrypt_op)
	bound_aad := cold_obj_aad_with_purpose(obj_gen, purpose, aad)
	ct := gcm.encrypt(plaintext, nonce, bound_aad) or {
		// Roll back write_epoch to avoid gaps while keeping nonce_seq burned (+1).
		ctx.write_epoch = prev_epoch
		ctx.bump_metric(.encrypt_failure)
		return err
	}
	mut env := []u8{cap: cold_obj_header_bytes + ct.len}
	env << cold_obj_magic.bytes()
	append_u64_le(mut env, obj_gen)
	env << ct
	return epoch, nonce, env
}

fn (ctx &ColdTierAeadContext) bump_metric(kind ColdAeadMetricKind) {
	if ctx.metrics == unsafe { nil } {
		return
	}
	mut m := ctx.metrics
	match kind {
		.legacy_v1_reject { stdatomic.add_u64(&m.legacy_v1_rejects, 1) }
		.legacy_v1_fallback { stdatomic.add_u64(&m.legacy_v1_fallbacks, 1) }
		.encrypt_op { stdatomic.add_u64(&m.encrypt_ops, 1) }
		.encrypt_failure { stdatomic.add_u64(&m.encrypt_failures, 1) }
		.decrypt_failure { stdatomic.add_u64(&m.decrypt_failures, 1) }
	}
}

pub fn (ctx &ColdTierAeadContext) legacy_v1_rejects() u64 {
	if ctx.metrics == unsafe { nil } {
		return 0
	}
	return stdatomic.load_u64(&ctx.metrics.legacy_v1_rejects)
}

pub fn (ctx &ColdTierAeadContext) legacy_v1_fallbacks() u64 {
	if ctx.metrics == unsafe { nil } {
		return 0
	}
	return stdatomic.load_u64(&ctx.metrics.legacy_v1_fallbacks)
}

pub fn (ctx &ColdTierAeadContext) open_buffer(tenant string, page_id u64, aad []u8, nonce []u8, ct_with_tag []u8) ![]u8 {
	if nonce.len != cold_aead_nonce_len {
		ctx.bump_metric(.decrypt_failure)
		return error('ColdTierAeadContext invalid nonce length ${nonce.len} (want ${cold_aead_nonce_len})')
	}
	is_v2 := ct_with_tag.len >= cold_obj_envelope_overhead
		&& ct_with_tag[0..8].bytestr() == cold_obj_magic
	if !is_v2 {
		// Legacy v1 unframed ciphertext is disabled by default; requires explicit opt-in.
		if !ctx.allow_legacy_v1 {
			ctx.bump_metric(.legacy_v1_reject)
			eprintln('[cold_tier_aead] wiring_alarm=legacy_v1_rejected version=1 rejects=${ctx.legacy_v1_rejects()}')
			return error('ColdTierAeadContext legacy v1 unframed ciphertext rejected (allow_legacy_v1=false)')
		}
		ctx.bump_metric(.legacy_v1_fallback)
		eprintln('[cold_tier_aead] wiring_alarm=legacy_v1_fallback version=1 fallbacks=${ctx.legacy_v1_fallbacks()}')
	}
	gen := if is_v2 {
		read_u64_le(ct_with_tag, 8)
	} else if ctx.read_generation > 0 {
		ctx.read_generation
	} else {
		ctx.generation
	}
	purpose := ctx.effective_purpose()
	ct := if is_v2 { ct_with_tag[cold_obj_header_bytes..] } else { ct_with_tag }
	eff_aad := if is_v2 { cold_obj_aad_with_purpose(gen, purpose, aad) } else { aad }
	mut subkey := if is_v2 {
		ctx.derive_subkey_for_purpose(tenant, page_id, gen, purpose)!
	} else {
		ctx.derive_legacy_v1_subkey(tenant, page_id, gen)!
	}
	defer {
		shred_bytes(mut subkey)
	}
	gcm := aes.new_aes_gcm(subkey)!
	return gcm.decrypt(ct, nonce, eff_aad) or {
		ctx.bump_metric(.decrypt_failure)
		return err
	}
}

fn idx_page_aad_ver(ver u32, epoch u64, flags u32, tenant string, page_id u64, obj_gen u64) []u8 {
	mut aad := []u8{cap: 52 + cold_aead_purpose_idx_v2.len + tenant.len}
	aad << idx_page_magic.bytes()
	append_u32_le(mut aad, ver)
	append_u32_le(mut aad, flags)
	append_u64_le(mut aad, epoch)
	append_u64_le(mut aad, page_id)
	if ver == idx_page_version {
		append_u64_le(mut aad, obj_gen)
		append_u32_le(mut aad, u32(cold_aead_purpose_idx_v2.len))
		aad << cold_aead_purpose_idx_v2.bytes()
		append_u32_le(mut aad, u32(tenant.len))
	}
	aad << tenant.bytes()
	return aad
}

fn idx_page_aad_v1(epoch u64, flags u32, tenant string, page_id u64) []u8 {
	return idx_page_aad_ver(idx_page_version_v1, epoch, flags, tenant, page_id, 0)
}

fn idx_page_aad(epoch u64, flags u32, tenant string, page_id u64, obj_gen u64) []u8 {
	return idx_page_aad_ver(idx_page_version, epoch, flags, tenant, page_id, obj_gen)
}

// encode_idx_page frames payload into a fixed 16 KiB idx_page v2 with magic,
// version, object generation, monotonic write_epoch, unique nonce, Castagnoli
// CRC32C, and optional AES-256-GCM.
pub fn encode_idx_page(mut ctx ColdTierAeadContext, tenant string, page_id u64, payload []u8) ![]u8 {
	ctx.check_seal_ready()!
	overhead := if ctx.enabled { cold_obj_envelope_overhead } else { 0 }
	if payload.len < 0 || payload.len > idx_page_max_payload - overhead {
		return error('idx_page payload ${payload.len} exceeds max ${idx_page_max_payload - overhead} bytes')
	}
	prev_epoch := ctx.write_epoch
	mut flags := u32(0)
	mut epoch := ctx.write_epoch + 1
	obj_gen := ctx.generation
	mut nonce := []u8{len: cold_aead_nonce_len}
	mut body := payload.clone()
	if ctx.enabled {
		flags |= idx_page_flag_encrypted
		aad := idx_page_aad(epoch, flags, tenant, page_id, obj_gen)
		mut idx_ctx := ctx.with_purpose(cold_aead_purpose_idx_v2)
		se, sn, ct := idx_ctx.seal_buffer(tenant, page_id, aad, payload) or {
			ctx.write_epoch = idx_ctx.write_epoch
			ctx.nonce_seq = idx_ctx.nonce_seq
			ctx.last_term = idx_ctx.last_term
			return err
		}
		ctx.write_epoch = idx_ctx.write_epoch
		ctx.nonce_seq = idx_ctx.nonce_seq
		ctx.last_term = idx_ctx.last_term
		epoch = se
		nonce = sn.clone()
		body = ct.clone()
	} else {
		ctx.write_epoch++
		epoch = ctx.write_epoch
	}
	if body.len > idx_page_max_payload {
		ctx.write_epoch = prev_epoch
		return error('idx_page body ${body.len} exceeds max ${idx_page_max_payload} bytes')
	}
	mut hdr := []u8{cap: idx_page_header_bytes}
	hdr << idx_page_magic.bytes()
	append_u32_le(mut hdr, idx_page_version)
	append_u32_le(mut hdr, flags)
	append_u64_le(mut hdr, epoch)
	hdr << nonce
	append_u32_le(mut hdr, u32(body.len))
	append_u32_le(mut hdr, crc32c(body))
	append_u64_le(mut hdr, obj_gen)
	mut page := []u8{len: idx_page_bytes}
	copy(mut page[..hdr.len], hdr)
	copy(mut page[idx_page_header_bytes..], body)
	return page
}

// decode_idx_page validates a 16 KiB idx_page (v2 with persisted generation,
// plus backwards-compatible v1 decode), rejects write_epoch rollback/replay,
// verifies CRC32C, and decrypts/authenticates AES-256-GCM when encrypted.
pub fn decode_idx_page(ctx &ColdTierAeadContext, tenant string, page_id u64, page []u8) !(u64, []u8) {
	if page.len != idx_page_bytes {
		return error('idx_page invalid size ${page.len} (want ${idx_page_bytes})')
	}
	if page[0..8].bytestr() != idx_page_magic {
		return error('idx_page invalid magic')
	}
	ver := read_u32_le(page, 8)
	if ver != idx_page_version && ver != idx_page_version_v1 {
		return error('idx_page unsupported version ${ver}')
	}
	if ver == idx_page_version_v1 && !ctx.allow_legacy_v1 {
		ctx.bump_metric(.legacy_v1_reject)
		eprintln('[cold_tier_aead] wiring_alarm=idx_page_legacy_v1_rejected version=1 rejects=${ctx.legacy_v1_rejects()}')
		return error('idx_page legacy v1 frame rejected (allow_legacy_v1=false)')
	}
	hdr_len := if ver == idx_page_version {
		idx_page_header_bytes
	} else {
		idx_page_header_bytes_v1
	}
	max_payload := idx_page_bytes - hdr_len
	flags := read_u32_le(page, 12)
	// Fixed-frame invariant: only idx_page_flag_encrypted is allowed (no compression or mixed modes).
	if (flags & ~idx_page_flag_encrypted) != 0 {
		return error('idx_page unknown or disallowed compression flags 0x${flags:08x}')
	}
	epoch := read_u64_le(page, 16)
	if epoch < ctx.min_valid_epoch {
		return error('idx_page write_epoch rollback rejected: got ${epoch} < min ${ctx.min_valid_epoch}')
	}
	nonce := page[24..36].clone()
	plen := int(read_u32_le(page, 36))
	if plen < 0 || plen > max_payload {
		return error('idx_page invalid payload_len ${plen}')
	}
	// Fixed-frame invariant: trailing padding past hdr_len + plen must stay zeroed.
	for i := hdr_len + plen; i < idx_page_bytes; i++ {
		if page[i] != 0 {
			return error('idx_page non-zero trailing frame padding at offset ${i}')
		}
	}
	want_crc := read_u32_le(page, 40)
	obj_gen := if ver == idx_page_version { read_u64_le(page, 44) } else { u64(0) }
	body := page[hdr_len..hdr_len + plen].clone()
	if crc32c(body) != want_crc {
		return error('idx_page CRC32C mismatch')
	}
	if ctx.enabled && (flags & idx_page_flag_encrypted) == 0 {
		return error('idx_page unencrypted downgrade rejected while ColdTierAeadContext is enabled')
	}
	if (flags & idx_page_flag_encrypted) != 0 {
		if !ctx.enabled {
			return error('idx_page is encrypted but ColdTierAeadContext is disabled')
		}
		if ver == idx_page_version {
			if body.len < cold_obj_envelope_overhead || body[0..8].bytestr() != cold_obj_magic {
				return error('idx_page v2 missing sealed object generation envelope')
			}
			env_gen := read_u64_le(body, 8)
			if env_gen != obj_gen {
				return error('idx_page v2 generation mismatch: header=${obj_gen} envelope=${env_gen}')
			}
			aad := idx_page_aad(epoch, flags, tenant, page_id, obj_gen)
			idx_ctx := ctx.with_purpose(cold_aead_purpose_idx_v2)
			pt := idx_ctx.open_buffer(tenant, page_id, aad, nonce, body)!
			return epoch, pt
		}
		if body.len >= cold_obj_envelope_overhead && body[0..8].bytestr() == cold_obj_magic {
			return error('idx_page v1 cannot carry v2 sealed object envelope')
		}
		aad := idx_page_aad_v1(epoch, flags, tenant, page_id)
		pt := ctx.open_buffer(tenant, page_id, aad, nonce, body)!
		return epoch, pt
	}
	if ver == idx_page_version_v1 {
		ctx.bump_metric(.legacy_v1_fallback)
		eprintln('[cold_tier_aead] wiring_alarm=idx_page_legacy_v1_fallback version=1 fallbacks=${ctx.legacy_v1_fallbacks()}')
	}
	return epoch, body
}

const disk_tier_epoch_file = 'index.epoch'
const disk_tier_gen_file = 'index.gen'

fn read_bytes_safe_nofollow(path string) ![]u8 {
	fd := sys.open(path, sys.o_rdonly | disk_open_safe_flags)
	if fd < 0 {
		return error('safe open failed for ${path} (errno=${sys.last_errno()})')
	}
	defer {
		close_fd_warn(fd, path)
	}
	st_rc, st := sys.fstat(fd)
	if st_rc != 0 {
		return error('fstat failed for ${path} (errno=${sys.last_errno()})')
	}
	if !st.is_reg() || st.size < 0 {
		return error('not a valid regular file: ${path}')
	}
	if u64(st.size) > u64(0x7fffffff) {
		return error('file too large: ${path} (${st.size} B)')
	}
	sz := int(st.size)
	mut out := []u8{len: sz}
	if sz > 0 {
		nr := pread_all(fd, out.data, sz, 0)
		if nr != sz {
			return error('short pread for ${path}: ${nr}/${sz}')
		}
	}
	return out
}

struct DiskTierGenSidecar {
	boot_gen      u64
	committed_gen u64
}

fn write_file_atomic(target string, data []u8, tmp_tag string, ensure_dir bool, advise bool) ! {
	dir := os.dir(target)
	if os.file_name(target).len > storage_name_max {
		return error('target filename exceeds NAME_MAX=${storage_name_max}')
	}
	tmp_path := unique_temp_path(target)
	mut fd := sys.open_mode(tmp_path, sys.o_wronly | sys.o_creat | sys.o_excl | disk_open_safe_flags,
		u32(0o600))
	if fd < 0 && ensure_dir {
		os.mkdir_all(dir)!
		fd = sys.open_mode(tmp_path, sys.o_wronly | sys.o_creat | sys.o_excl | disk_open_safe_flags,
			u32(0o600))
	}
	if fd < 0 {
		return error('failed to open tmp ${tmp_path} (errno=${sys.last_errno()})')
	}
	wn := pwrite_all(fd, data.data, data.len, 0)
	if wn != data.len {
		close_fd_warn(fd, tmp_path)
		remove_tmp_checked(tmp_path, tmp_tag)
		return error('short write on tmp ${tmp_path}: ${wn}/${data.len}')
	}
	if advise {
		advise_dontneed(fd, 0, i64(data.len), tmp_tag)
	}
	fs_rc := sys.fsync(fd)
	fs_err := sys.last_errno()
	cl_rc := sys.close(fd)
	if fs_rc != 0 || cl_rc != 0 {
		err_no := if fs_rc != 0 { fs_err } else { sys.last_errno() }
		remove_tmp_checked(tmp_path, tmp_tag)
		return error('fsync/close failed on tmp ${tmp_path} (errno=${err_no})')
	}
	os.mv(tmp_path, target) or {
		remove_tmp_checked(tmp_path, tmp_tag)
		return error('rename failed ${tmp_path} -> ${target}: ${err}')
	}
	fsync_parent_dir(dir)!
}

fn write_sidecar_u64s_crc32c(dir string, filename string, vals []u64, tmp_tag string) ! {
	if dir.len == 0 {
		return
	}
	n := vals.len * 8
	mut buf := []u8{cap: n + 4}
	for v in vals {
		append_u64_le(mut buf, v)
	}
	append_u32_le(mut buf, crc32c(buf[..n]))
	write_file_atomic(os.join_path(dir, filename), buf, tmp_tag, false, false)!
}

fn write_index_epoch_sidecar(dir string, epoch u64) ! {
	write_sidecar_u64s_crc32c(dir, disk_tier_epoch_file, [epoch], 'disk_tier_epoch_tmp')!
}

fn read_sidecar_crc32c(dir string, filename string, want_len int) ![]u8 {
	if dir.len == 0 {
		return []u8{}
	}
	path := os.join_path(dir, filename)
	if !os.exists(path) {
		return []u8{}
	}
	raw := read_bytes_safe_nofollow(path)!
	if raw.len != want_len {
		return error('invalid ${filename} sidecar size ${raw.len} (want ${want_len})')
	}
	data_len := want_len - 4
	if crc32c(raw[..data_len]) != read_u32_le(raw, data_len) {
		return error('${filename} sidecar CRC32C mismatch')
	}
	return raw
}

fn read_index_epoch_sidecar(dir string) !u64 {
	raw := read_sidecar_crc32c(dir, disk_tier_epoch_file, 12)!
	return if raw.len == 0 { u64(0) } else { read_u64_le(raw, 0) }
}

fn write_index_gen_sidecar(dir string, boot_gen u64, committed_gen u64) ! {
	write_sidecar_u64s_crc32c(dir, disk_tier_gen_file, [boot_gen, committed_gen], 'disk_tier_gen_tmp')!
}

fn read_index_gen_sidecar(dir string) !DiskTierGenSidecar {
	raw := read_sidecar_crc32c(dir, disk_tier_gen_file, 20)!
	return if raw.len == 0 {
		DiskTierGenSidecar{}
	} else {
		DiskTierGenSidecar{ boot_gen: read_u64_le(raw, 0), committed_gen: read_u64_le(raw, 8) }
	}
}
