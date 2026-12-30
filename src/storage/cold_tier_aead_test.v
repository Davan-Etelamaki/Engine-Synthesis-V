// Scope: L1.3b AES-256-GCM AEAD, RFC 5869 HKDF-SHA256, 16 KiB idx_page framing,
// monotonic write_epoch rollback rejection, and volatile-wipe shred_bytes proofs.
module storage

import crypto.aes
import encoding.hex
import os

fn aes_encrypt_v1_helper(key []u8, nonce []u8, aad []u8, pt []u8) []u8 {
	gcm := aes.new_aes_gcm(key) or { panic(err) }
	return gcm.encrypt(pt, nonce, aad) or { panic(err) }
}

fn test_hkdf_sha256_rfc5869_vector_1() {
	// RFC 5869 Appendix A.1 Test Case 1 (SHA-256).
	ikm := []u8{len: 22, init: 0x0b}
	salt := hex.decode('000102030405060708090a0b0c') or { panic(err) }
	info := hex.decode('f0f1f2f3f4f5f6f7f8f9') or { panic(err) }
	okm := hkdf_sha256(ikm, salt, info, 42) or { panic(err) }
	want := '3cb25f25faacd57a90434f64d0362f2a2d2d0a90cf1a5a4c5db02d56ecc4c5bf34007208d5b887185865'
	assert okm.hex() == want
}

fn test_shred_bytes_zeroizes_buffer() {
	mut buf := [u8(0xde), 0xad, 0xbe, 0xef, 0x42, 0x99]
	orig := buf.clone()
	assert buf.len == 6 && buf[0] == u8(0xde) && buf[5] == u8(0x99)
	shred_bytes(mut buf)
	assert buf != orig
	assert buf == [u8(0), 0, 0, 0, 0, 0]
}

fn test_cold_tier_aead_round_trip_context_separation_and_tamper_reject() {
	key1 := []u8{len: 32, init: 0x11}
	key2 := []u8{len: 32, init: 0x22}

	// Wrong key length must fail closed.
	mut short_err := false
	_ := new_cold_tier_aead_context([u8(1), 2, 3], 1, 1) or {
		short_err = true
		ColdTierAeadContext{}
	}
	assert short_err

	mut ctx1 := new_cold_tier_aead_context(key1, 0xabc, 1) or { panic(err) }
	defer {
		ctx1.close()
	}
	ctx2 := new_cold_tier_aead_context(key2, 0xabc, 1) or { panic(err) }

	// HKDF subkeys separate tenant, page_id, and namespace/gen.
	sk_a := ctx1.derive_subkey('tenant_a', 1) or { panic(err) }
	sk_b := ctx1.derive_subkey('tenant_b', 1) or { panic(err) }
	sk_p := ctx1.derive_subkey('tenant_a', 2) or { panic(err) }
	assert sk_a != sk_b
	assert sk_a != sk_p

	// AES-256-GCM round-trip + tamper + wrong-key rejection.
	pt := 'secret-kv-page-payload-data'.bytes()
	aad := 'aad-ctx'.bytes()
	ep1, n1, ct1 := ctx1.seal_buffer('tenant_a', 7, aad, pt) or { panic(err) }
	ep2, n2, _ := ctx1.seal_buffer('tenant_a', 7, aad, pt) or { panic(err) }
	assert ep2 > ep1
	assert n1 != n2

	got := ctx1.open_buffer('tenant_a', 7, aad, n1, ct1) or { panic(err) }
	assert got == pt

	// Wrong key rejected.
	mut wk_err := false
	_ := ctx2.open_buffer('tenant_a', 7, aad, n1, ct1) or {
		wk_err = true
		[]u8{}
	}
	assert wk_err

	// Tampered ciphertext/tag rejected.
	mut bad_ct := ct1.clone()
	bad_ct[bad_ct.len - 1] ^= 0xff
	mut tamper_err := false
	_ := ctx1.open_buffer('tenant_a', 7, aad, n1, bad_ct) or {
		tamper_err = true
		[]u8{}
	}
	assert tamper_err
}

fn test_idx_page_16k_framing_and_epoch_rollback_reject() {
	key := []u8{len: 32, init: 0x5a}
	mut ctx := new_cold_tier_aead_context(key, 0x777, 2) or { panic(err) }
	defer {
		ctx.close()
	}
	payload := 'disk-tier-index-snapshot-bytes'.bytes()
	page1 := encode_idx_page(mut ctx, 'disk_tier', 0, payload) or { panic(err) }
	assert page1.len == idx_page_bytes

	ep1, dec1 := decode_idx_page(&ctx, 'disk_tier', 0, page1) or { panic(err) }
	assert ep1 == 1
	assert dec1 == payload

	page2 := encode_idx_page(mut ctx, 'disk_tier', 0, payload) or { panic(err) }
	ep2, dec2 := decode_idx_page(&ctx, 'disk_tier', 0, page2) or { panic(err) }
	assert ep2 == 2
	assert dec2 == payload

	// Advancing min_valid_epoch rejects rollback/replay of page1.
	ctx.min_valid_epoch = ep2
	mut rb_err := false
	_, _ = decode_idx_page(&ctx, 'disk_tier', 0, page1) or {
		rb_err = true
		u64(0), []u8{}
	}
	assert rb_err, 'expected write_epoch rollback to fail closed'

	// Corrupted body byte fails CRC32C check.
	mut corrupt := page2.clone()
	corrupt[idx_page_header_bytes] ^= 0x01
	mut crc_err := false
	_, _ = decode_idx_page(&ctx, 'disk_tier', 0, corrupt) or {
		crc_err = true
		u64(0), []u8{}
	}
	assert crc_err, 'expected corrupted idx_page CRC32C to fail closed'
}

fn test_l13b_aead_downgrade_oversized_and_cross_restart_rollback_rejected() {
	// (a) decode_idx_page rejects unencrypted idx_page (flags==0) when ctx.enabled==true.
	key := []u8{len: 32, init: 0x3c}
	mut plain_ctx := ColdTierAeadContext{
		enabled: false
	}
	plain_page := encode_idx_page(mut plain_ctx, 'disk_tier', 0, 'plain-index'.bytes()) or {
		panic(err)
	}
	enc_ctx := new_cold_tier_aead_context(key, 0, 1) or { panic(err) }
	mut downgrade_err := false
	_, _ = decode_idx_page(&enc_ctx, 'disk_tier', 0, plain_page) or {
		downgrade_err = true
		u64(0), []u8{}
	}
	assert downgrade_err, 'expected unencrypted idx_page downgrade to fail closed'

	// (b) DiskTier with AEAD enabled refuses oversized plaintext fallback and plaintext index on load.
	dir := os.join_path(os.temp_dir(), 'es_l13b_failclosed_${os.getpid()}')
	os.rmdir_all(dir) or {}
	os.mkdir_all(dir) or { panic(err) }
	defer {
		os.rmdir_all(dir) or {}
	}
	mut dt := new_disk_tier(dir, 16)
	dt.aead = new_cold_tier_aead_context(key, 0, 1) or { panic(err) }
	// Inject enough page_index entries to exceed single 16 KiB idx_page payload limit.
	for i in 0 .. 260 {
		dt.page_index[u64(i + 1)] = PageLoc{
			seg_id: 0
			offset: u64(i * 4096)
			length: 4096
		}
	}
	mut oversize_err := false
	dt.persist_index_locked() or { oversize_err = true }
	assert oversize_err, 'expected AEAD persist_index_locked to refuse plaintext fallback'
	assert !os.exists(os.join_path(dir, disk_tier_index_file)), 'plaintext index.bin must not be written'

	// Plaintext index.bin on disk must be refused when AEAD is enabled.
	dt.page_index = map[u64]PageLoc{}
	os.write_file(os.join_path(dir, disk_tier_index_file), 'ESDTIDX6plaintext-stub') or {
		panic(err)
	}
	dt.load_index_locked()
	assert dt.page_index.len == 0

	// (c) Cross-restart rollback of encrypted index.bin to older epoch fails closed via index.epoch.
	os.rm(os.join_path(dir, disk_tier_index_file)) or {}
	dt.page_index[u64(99)] = PageLoc{
		seg_id: 0
		offset: 0
		length: 64
	}
	dt.persist_index_locked() or { panic(err) }
	ep1_bytes := os.read_bytes(os.join_path(dir, disk_tier_index_file)) or { panic(err) }
	dt.page_index[u64(100)] = PageLoc{
		seg_id: 0
		offset: 4096
		length: 64
	}
	dt.persist_index_locked() or { panic(err) }
	assert (read_index_epoch_sidecar(dir) or { panic(err) }) == 2

	// Replay older epoch-1 index.bin while index.epoch records epoch 2.
	os.write_file_array(os.join_path(dir, disk_tier_index_file), ep1_bytes) or { panic(err) }
	mut dt_restart := new_disk_tier(dir, 16)
	dt_restart.aead = new_cold_tier_aead_context(key, 0, 1) or { panic(err) }
	persisted_ep := read_index_epoch_sidecar(dir) or { panic(err) }
	dt_restart.aead.min_valid_epoch = persisted_ep
	dt_restart.load_index_locked()
	assert dt_restart.page_index.len == 0, 'replayed epoch-1 index.bin must be rejected'

	// Corrupted index.epoch sidecar must block AEAD index load (fail-closed, never default to 0).
	os.write_file(os.join_path(dir, disk_tier_epoch_file), 'corrupt!') or { panic(err) }
	key_hex := key.hex()
	set_cold_tier_key_hex(key_hex)
	defer {
		set_cold_tier_key_hex('')
	}
	dt_bad_ep := new_disk_tier(dir, 16)
	assert dt_bad_ep.aead_load_blocked, 'corrupted index.epoch must set aead_load_blocked'
	assert dt_bad_ep.aead.aead_load_blocked, 'corrupted index.epoch must propagate aead_load_blocked into ctx'
	assert dt_bad_ep.page_index.len == 0, 'corrupted index.epoch must refuse index load'
	mut dt_bad_cfg := new_disk_tier_with_config(DiskTierConfig{
		dir:     dir
		max_mb:  16
		key_hex: key_hex
	})
	assert dt_bad_cfg.aead_load_blocked && dt_bad_cfg.aead.aead_load_blocked
	dt_bad_cfg.aead.close()
	mut dt_bad_mut := dt_bad_ep
	mut blocked_seal_err := false
	_, _, _ = dt_bad_mut.aead.seal_buffer('disk_tier', 0, 'aad'.bytes(), 'pt'.bytes()) or {
		blocked_seal_err = true
		u64(0), []u8{}, []u8{}
	}
	assert blocked_seal_err, 'seal_buffer must fail closed when aead_load_blocked is true'
	mut blocked_persist_err := false
	dt_bad_mut.persist_index_locked() or { blocked_persist_err = true }
	assert blocked_persist_err, 'persist_index_locked must fail closed when aead_load_blocked is true'
	dt.aead.close()
	dt_restart.aead.close()
	dt_bad_mut.aead.close()
}

fn test_disk_tier_restart_advances_generation_and_prevents_nonce_reuse() {
	dir := os.join_path(os.temp_dir(), 'es_l13b_gen_restart_${os.getpid()}')
	os.rmdir_all(dir) or {}
	os.mkdir_all(dir) or { panic(err) }
	defer {
		os.rmdir_all(dir) or {}
	}
	key := []u8{len: 32, init: 0x71}
	set_cold_tier_key_hex(key.hex())
	defer {
		set_cold_tier_key_hex('')
	}

	mut dt1 := new_disk_tier(dir, 16)
	assert dt1.aead.generation == 1
	assert !dt1.aead_load_blocked
	os.write_file_array(dt1.segment_path(0), []u8{len: 8192}) or { panic(err) }
	dt1.segments << DiskSegment{
		seg_id:     0
		path:       dt1.segment_path(0)
		size_bytes: 8192
	}
	dt1.page_index[u64(1)] = PageLoc{
		seg_id: 0
		offset: 0
		length: 64
	}
	dt1.persist_index_locked() or { panic(err) }
	sk1 := dt1.aead.derive_subkey('disk_tier', 0) or { panic(err) }
	gs1 := read_index_gen_sidecar(dir) or { panic(err) }
	assert gs1.boot_gen == 1 && gs1.committed_gen == 1
	dt1.aead.close()

	// Restart 2: generation advances to 2 before first write; still loads committed gen 1 index.
	mut dt2 := new_disk_tier(dir, 16)
	assert dt2.aead.generation == 2
	assert dt2.aead.read_generation == 1
	assert u64(1) in dt2.page_index, 'restart must decrypt index committed under previous generation'
	sk2 := dt2.aead.derive_subkey('disk_tier', 0) or { panic(err) }
	assert sk2 != sk1, 'restart must derive a strictly new subkey generation'
	// Even with a fresh ctx starting at nonce_seq=0, subkey separation guarantees distinct ciphertexts.
	_, _, ct2 := dt2.aead.seal_buffer('disk_tier', 0, 'aad'.bytes(), 'same-pt'.bytes()) or { panic(err) }
	mut fresh_g1 := new_cold_tier_aead_context(key, 0, 1) or { panic(err) }
	_, _, ct1 := fresh_g1.seal_buffer('disk_tier', 0, 'aad'.bytes(), 'same-pt'.bytes()) or { panic(err) }
	assert ct2 != ct1
	fresh_g1.close()
	dt2.page_index[u64(2)] = PageLoc{
		seg_id: 0
		offset: 4096
		length: 64
	}
	dt2.persist_index_locked() or { panic(err) }
	gs2 := read_index_gen_sidecar(dir) or { panic(err) }
	assert gs2.boot_gen == 2 && gs2.committed_gen == 2
	dt2.aead.close()

	// Corrupt index.gen sidecar must fail closed on both load and seal_buffer.
	os.write_file(os.join_path(dir, disk_tier_gen_file), 'bad-gen-sidecar!') or { panic(err) }
	mut dt_bad := new_disk_tier(dir, 16)
	assert dt_bad.aead_load_blocked && dt_bad.aead.aead_load_blocked
	mut seal_err := false
	_, _, _ = dt_bad.aead.seal_buffer('disk_tier', 0, 'aad'.bytes(), 'pt'.bytes()) or {
		seal_err = true
		u64(0), []u8{}, []u8{}
	}
	assert seal_err
	dt_bad.aead.close()
}

fn test_b2_cross_gen_seal_open_crash_consistency_and_v1_compat() {
	dir := os.join_path(os.temp_dir(), 'es_b2_gen_crash_${os.getpid()}')
	os.rmdir_all(dir) or {}
	os.mkdir_all(dir) or { panic(err) }
	defer {
		os.rmdir_all(dir) or {}
	}
	key := []u8{len: 32, init: 0x91}
	set_cold_tier_key_hex(key.hex())
	defer {
		set_cold_tier_key_hex('')
	}

	// 1. Cross-generation seal/open while generation=2 and read_generation=1.
	mut ctx := new_cold_tier_aead_context(key, 0x555, 2) or { panic(err) }
	ctx.read_generation = 1
	aad := 'obj-aad'.bytes()
	pt := 'cross-gen-payload-bytes'.bytes()
	_, n2, env2 := ctx.seal_buffer('tenant_x', 9, aad, pt) or { panic(err) }
	got := ctx.open_buffer('tenant_x', 9, aad, n2, env2) or { panic(err) }
	assert got == pt

	// Tampering with embedded obj_gen header in envelope must fail GCM auth.
	mut bad_env := env2.clone()
	bad_env[8] ^= u8(0x01)
	mut gen_tamper_err := false
	_ := ctx.open_buffer('tenant_x', 9, aad, n2, bad_env) or {
		gen_tamper_err = true
		[]u8{}
	}
	assert gen_tamper_err, 'tampered envelope obj_gen must fail authentication'

	// Backwards-compat v1 unframed ciphertext and v1 idx_page rejected by default (allow_legacy_v1 == false).
	assert !ctx.allow_legacy_v1
	mut v1_ctx := new_cold_tier_aead_context(key, 0x555, 1) or { panic(err) }
	v1_aad := idx_page_aad_v1(1, idx_page_flag_encrypted, 'disk_tier', 0)
	v1_subkey := v1_ctx.derive_legacy_v1_subkey('disk_tier', 0, 1) or { panic(err) }
	v1_epoch, v1_nonce := v1_ctx.next_nonce_and_epoch() or { panic(err) }
	import_gcm := aes_encrypt_v1_helper(v1_subkey, v1_nonce, v1_aad, 'legacy-v1-index'.bytes())
	mut unframed_reject_err := false
	_ := ctx.open_buffer('disk_tier', 0, v1_aad, v1_nonce, import_gcm) or {
		unframed_reject_err = true
		[]u8{}
	}
	assert unframed_reject_err, 'unframed legacy v1 ciphertext must be rejected when allow_legacy_v1=false'
	assert ctx.legacy_v1_rejects() == 1 && ctx.legacy_v1_fallbacks() == 0
	mut v1_page := []u8{len: idx_page_bytes}
	for i := 0; i < 8; i++ {
		v1_page[i] = idx_page_magic[i]
	}
	mut v1_tail := []u8{cap: idx_page_header_bytes_v1 - 8}
	append_u32_le(mut v1_tail, idx_page_version_v1)
	append_u32_le(mut v1_tail, idx_page_flag_encrypted)
	append_u64_le(mut v1_tail, v1_epoch)
	v1_tail << v1_nonce
	append_u32_le(mut v1_tail, u32(import_gcm.len))
	append_u32_le(mut v1_tail, crc32c(import_gcm))
	for i := 0; i < v1_tail.len; i++ {
		v1_page[8 + i] = v1_tail[i]
	}
	for i := 0; i < import_gcm.len; i++ {
		v1_page[idx_page_header_bytes_v1 + i] = import_gcm[i]
	}
	mut v1_page_reject_err := false
	_, _ = decode_idx_page(&ctx, 'disk_tier', 0, v1_page) or {
		v1_page_reject_err = true
		u64(0), []u8{}
	}
	assert v1_page_reject_err, 'v1 idx_page must be rejected when allow_legacy_v1=false'
	assert ctx.legacy_v1_rejects() == 2 && ctx.legacy_v1_fallbacks() == 0
	// Explicit opt-in enables legacy v1 decode and increments fallback alarm counter exactly once.
	ctx.allow_legacy_v1 = true
	dec_v1_ep, dec_v1 := decode_idx_page(&ctx, 'disk_tier', 0, v1_page) or { panic(err) }
	assert dec_v1_ep == 1 && dec_v1 == 'legacy-v1-index'.bytes()
	assert ctx.legacy_v1_fallbacks() == 1
	// Unencrypted legacy v1 idx_page also increments legacy_v1_fallbacks when allow_legacy_v1=true.
	plain_v1_body := 'plain-v1-index'.bytes()
	mut plain_v1_page := []u8{len: idx_page_bytes}
	for i := 0; i < 8; i++ {
		plain_v1_page[i] = idx_page_magic[i]
	}
	mut plain_v1_tail := []u8{cap: idx_page_header_bytes_v1 - 8}
	append_u32_le(mut plain_v1_tail, idx_page_version_v1)
	append_u32_le(mut plain_v1_tail, u32(0))
	append_u64_le(mut plain_v1_tail, u64(1))
	plain_v1_tail << []u8{len: cold_aead_nonce_len}
	append_u32_le(mut plain_v1_tail, u32(plain_v1_body.len))
	append_u32_le(mut plain_v1_tail, crc32c(plain_v1_body))
	for i := 0; i < plain_v1_tail.len; i++ {
		plain_v1_page[8 + i] = plain_v1_tail[i]
	}
	for i := 0; i < plain_v1_body.len; i++ {
		plain_v1_page[idx_page_header_bytes_v1 + i] = plain_v1_body[i]
	}
	mut plain_v1_ctx := ColdTierAeadContext{
		enabled:         false
		allow_legacy_v1: true
	}
	_, dec_plain_v1 := decode_idx_page(&plain_v1_ctx, 'disk_tier', 0, plain_v1_page) or {
		panic(err)
	}
	assert dec_plain_v1 == plain_v1_body
	assert plain_v1_ctx.legacy_v1_fallbacks() == 1
	ctx.allow_legacy_v1 = false
	v1_ctx.close()

	// v2 header/envelope obj_gen mismatch (even with valid CRC32C) must fail closed.
	mut v2_page := encode_idx_page(mut ctx, 'disk_tier', 0, 'v2-index'.bytes()) or { panic(err) }
	mut bad_v2 := v2_page.clone()
	bad_v2[44] ^= u8(0x01)
	mut hdr_mismatch_err := false
	_, _ = decode_idx_page(&ctx, 'disk_tier', 0, bad_v2) or {
		hdr_mismatch_err = true
		u64(0), []u8{}
	}
	assert hdr_mismatch_err, 'v2 header/envelope generation mismatch must fail closed'

	// Fixed-frame no-mixed-compression invariant: disallow extra flag bits and non-zero trailing bytes.
	mut comp_flag_page := v2_page.clone()
	comp_flag_page[12] |= u8(0x02)
	mut comp_flag_err := false
	_, _ = decode_idx_page(&ctx, 'disk_tier', 0, comp_flag_page) or {
		comp_flag_err = true
		u64(0), []u8{}
	}
	assert comp_flag_err, 'compression flag bit must be rejected in fixed-frame idx_page'
	mut dirty_pad_page := v2_page.clone()
	dirty_pad_page[idx_page_bytes - 1] = u8(0x42)
	mut dirty_pad_err := false
	_, _ = decode_idx_page(&ctx, 'disk_tier', 0, dirty_pad_page) or {
		dirty_pad_err = true
		u64(0), []u8{}
	}
	assert dirty_pad_err, 'non-zero trailing frame padding must be rejected'
	ctx.close()

	// 2. Crash consistency: index.bin sealed under gen=2 while index.gen still shows committed_gen=1.
	mut dt1 := new_disk_tier(dir, 16)
	os.write_file_array(dt1.segment_path(0), []u8{len: 8192}) or { panic(err) }
	dt1.segments << DiskSegment{
		seg_id:     0
		path:       dt1.segment_path(0)
		size_bytes: 8192
	}
	dt1.page_index[u64(77)] = PageLoc{
		seg_id: 0
		offset: 0
		length: 64
	}
	dt1.persist_index_locked() or { panic(err) }
	dt1.aead.close()

	mut dt2 := new_disk_tier(dir, 16)
	assert dt2.aead.generation == 2 && dt2.aead.read_generation == 1
	// Simulate crash AFTER write_index_bytes_unlocked(gen=2) and BEFORE write_index_gen_sidecar(2,2).
	dt2.page_index[u64(88)] = PageLoc{
		seg_id: 0
		offset: 4096
		length: 64
	}
	buf2 := dt2.snapshot_index_bytes_locked()
	page2 := encode_idx_page(mut dt2.aead, 'disk_tier', 0, buf2) or { panic(err) }
	write_index_bytes_unlocked(dir, page2) or { panic(err) }
	write_index_epoch_sidecar(dir, dt2.aead.write_epoch) or { panic(err) }
	// Leave index.gen stale at (boot=2, committed=1)!
	dt2.aead.close()

	mut dt3 := new_disk_tier(dir, 16)
	assert dt3.aead.generation == 3 && dt3.aead.read_generation == 1
	assert u64(77) in dt3.page_index && u64(88) in dt3.page_index, 'crash between index.bin and index.gen must recover cleanly via embedded obj_gen'
	dt3.aead.close()
}

fn test_h98_op_ceiling_nonce_overflow_term_wrap_and_failure_counters() {
	key := []u8{len: 32, init: 0xa5}

	// Reject zero and max-u64 key generations at context creation.
	for bad_gen in [u64(0), ~u64(0)] {
		mut gen_err := false
		_ := new_cold_tier_aead_context(key, 0x99, bad_gen) or {
			gen_err = true
			ColdTierAeadContext{}
		}
		assert gen_err, 'expected bad generation ${bad_gen} to fail closed'
	}

	// validate_key_term refuses zero, max-u64, equality, rollback, and u64 wraparound to 0.
	max_u64 := ~u64(0)
	wrapped := max_u64 + u64(1)
	assert wrapped == 0
	for bad_new in [wrapped, u64(4), u64(5), max_u64] {
		mut term_err := false
		validate_key_term(5, bad_new, true) or { term_err = true }
		assert term_err, 'strict key-term advance must reject ${bad_new} from 5'
	}
	validate_key_term(5, 6, true) or { panic('expected valid term advance 5 -> 6') }
	mut rb_term_err := false
	validate_key_term(5, 4, false) or { rb_term_err = true }
	assert rb_term_err

	// Hard encryption-op ceiling (floor(0.9 * 2^32)) and nonce_seq / write_epoch overflow refusals.
	assert cold_aead_max_encrypt_ops == u64(3_865_470_566)
	mut ctx := new_cold_tier_aead_context(key, 0x99, 5) or { panic(err) }
	defer {
		ctx.close()
	}
	aad := 'h98-aad'.bytes()
	pt := 'h98-payload'.bytes()
	_, n1, ct1 := ctx.seal_buffer('t1', 1, aad, pt) or { panic(err) }
	assert ctx.write_epoch == 1 && ctx.nonce_seq == 1
	assert ctx.metrics.encrypt_ops == 1 && ctx.metrics.encrypt_failures == 0
	assert ctx.metrics.decrypt_failures == 0

	// Oversized idx_page fails before touching nonce_seq, write_epoch, or encrypt_ops.
	too_big := []u8{len: idx_page_max_payload - cold_obj_envelope_overhead + 1, init: 0x42}
	mut big_err := false
	_ := encode_idx_page(mut ctx, 't1', 1, too_big) or {
		big_err = true
		[]u8{}
	}
	assert big_err && ctx.write_epoch == 1 && ctx.nonce_seq == 1 && ctx.metrics.encrypt_ops == 1

	// Ceiling via nonce_seq refuses before encrypting and does not advance counters.
	ctx.nonce_seq = cold_aead_max_encrypt_ops
	mut ceil_err := false
	_, _, _ = ctx.seal_buffer('t1', 1, aad, pt) or {
		ceil_err = true
		u64(0), []u8{}, []u8{}
	}
	assert ceil_err && ctx.write_epoch == 1 && ctx.nonce_seq == cold_aead_max_encrypt_ops
	assert ctx.metrics.encrypt_ops == 1

	// Overflow via nonce_seq == ~u64(0) refuses before encrypting.
	ctx.nonce_seq = ~u64(0)
	mut nov_err := false
	_, _, _ = ctx.seal_buffer('t1', 1, aad, pt) or {
		nov_err = true
		u64(0), []u8{}, []u8{}
	}
	assert nov_err && ctx.write_epoch == 1 && ctx.nonce_seq == ~u64(0)

	// Ceiling via metrics.encrypt_ops refuses even if nonce_seq is reset below ceiling.
	ctx.nonce_seq = 1
	ctx.metrics.encrypt_ops = cold_aead_max_encrypt_ops
	mut mceil_err := false
	_, _, _ = ctx.seal_buffer('t1', 1, aad, pt) or {
		mceil_err = true
		u64(0), []u8{}, []u8{}
	}
	assert mceil_err && ctx.write_epoch == 1 && ctx.nonce_seq == 1

	// write_epoch == ~u64(0) refuses both seal_buffer and encode_idx_page without wrapping.
	ctx.metrics.encrypt_ops = 1
	ctx.write_epoch = ~u64(0)
	mut eov_err := false
	_ := encode_idx_page(mut ctx, 't1', 1, pt) or {
		eov_err = true
		[]u8{}
	}
	assert eov_err && ctx.write_epoch == ~u64(0) && ctx.nonce_seq == 1

	// In-place key-term advance updates last_term; reverting below last_term fails closed
	// even when equal to read_generation.
	ctx.write_epoch = 1
	ctx.generation = 6
	_, _, _ = ctx.seal_buffer('t1', 1, aad, pt) or { panic(err) }
	assert ctx.last_term == 6 && ctx.write_epoch == 2 && ctx.nonce_seq == 2
	assert ctx.metrics.encrypt_ops == 2
	ctx.generation = 5 // == read_generation, but < last_term (6)
	mut wrap_err := false
	_, _, _ = ctx.seal_buffer('t1', 1, aad, pt) or {
		wrap_err = true
		u64(0), []u8{}, []u8{}
	}
	assert wrap_err && ctx.write_epoch == 2 && ctx.nonce_seq == 2 && ctx.metrics.encrypt_ops == 2
	ctx.generation = 6

	// Failed decrypts (bad nonce len, tampered tag, wrong key) meter decrypt_failures without mutating seal counters.
	mut bad_nonce_err := false
	_ := ctx.open_buffer('t1', 1, aad, [u8(1), 2], ct1) or {
		bad_nonce_err = true
		[]u8{}
	}
	assert bad_nonce_err && ctx.metrics.decrypt_failures == 1
	mut bad_ct := ct1.clone()
	bad_ct[bad_ct.len - 1] ^= 0x55
	mut tamper_err := false
	_ := ctx.open_buffer('t1', 1, aad, n1, bad_ct) or {
		tamper_err = true
		[]u8{}
	}
	assert tamper_err && ctx.metrics.decrypt_failures == 2
	mut wrong_ctx := new_cold_tier_aead_context([]u8{len: 32, init: 0x0f}, 0x99, 5) or { panic(err) }
	defer {
		wrong_ctx.close()
	}
	mut wk_err := false
	_ := wrong_ctx.open_buffer('t1', 1, aad, n1, ct1) or {
		wk_err = true
		[]u8{}
	}
	assert wk_err && wrong_ctx.metrics.decrypt_failures == 1
	assert ctx.write_epoch == 2 && ctx.nonce_seq == 2 && ctx.metrics.encrypt_ops == 2

	// DiskTier refuses boot_gen == ~u64(0) - 1 BEFORE persisting ~u64(0) into index.gen.
	dir := os.join_path(os.temp_dir(), 'es_h98_boot_gen_exhaust_${os.getpid()}')
	os.rmdir_all(dir) or {}
	os.mkdir_all(dir) or { panic(err) }
	defer {
		os.rmdir_all(dir) or {}
	}
	near_max := ~u64(0) - u64(1)
	write_index_gen_sidecar(dir, near_max, 1) or { panic(err) }
	mut dt_ex := new_disk_tier_with_config(DiskTierConfig{
		dir:     dir
		max_mb:  16
		key_hex: key.hex()
	})
	defer {
		dt_ex.aead.close()
	}
	assert dt_ex.aead_load_blocked && dt_ex.aead.aead_load_blocked
	gs_after := read_index_gen_sidecar(dir) or { panic(err) }
	assert gs_after.boot_gen == near_max && gs_after.committed_gen == 1
	mut ex_seal_err := false
	_, _, _ = dt_ex.aead.seal_buffer('disk_tier', 0, aad, pt) or {
		ex_seal_err = true
		u64(0), []u8{}, []u8{}
	}
	assert ex_seal_err
}

fn test_w7c3_16_aead_length_prefixed_tenant_and_purpose_domain_separation() {
	key := []u8{len: 32, init: 0x4e}
	mut ctx_b := new_cold_tier_aead_context(key, 0x0b, 1) or { panic(err) }
	defer {
		ctx_b.close()
	}
	mut ctx_0 := new_cold_tier_aead_context(key, 0, 1) or { panic(err) }
	defer {
		ctx_0.close()
	}

	// (a) Delimiter-collision tenants must derive distinct keys and fail cross-decryption.
	sk_coll := ctx_0.derive_subkey('a|ns=000000000000000b', 1) or { panic(err) }
	sk_real := ctx_b.derive_subkey('a', 1) or { panic(err) }
	assert sk_coll != sk_real, 'length-prefixed tenant must prevent ns delimiter collision'
	sk_gen_coll := ctx_0.derive_subkey('a|ns=0000000000000000|gen=1|page=2', 1) or { panic(err) }
	sk_gen_real := ctx_0.derive_subkey('a', 1) or { panic(err) }
	assert sk_gen_coll != sk_gen_real
	sk_raw := ctx_b.derive_subkey_for_purpose('disk_tier', 0, 1, cold_aead_purpose_raw) or {
		panic(err)
	}
	sk_idx := ctx_b.derive_subkey_for_purpose('disk_tier', 0, 1, cold_aead_purpose_idx_v2) or {
		panic(err)
	}
	assert sk_raw != sk_idx, 'raw_buf and idx_page_v2 must derive distinct subkeys'

	pt := 'domain-separated-secret'.bytes()
	aad := 'extra-aad'.bytes()
	_, n_coll, ct_coll := ctx_0.seal_buffer('a|ns=000000000000000b', 1, aad, pt) or { panic(err) }
	mut cross_tenant_err := false
	_ := ctx_b.open_buffer('a', 1, aad, n_coll, ct_coll) or {
		cross_tenant_err = true
		[]u8{}
	}
	assert cross_tenant_err, 'delimiter-collision tenant ciphertext must fail decryption'
	pg_coll := encode_idx_page(mut ctx_0, 'a|ns=000000000000000b', 1, pt) or { panic(err) }
	mut cross_pg_err := false
	_, _ = decode_idx_page(&ctx_b, 'a', 1, pg_coll) or {
		cross_pg_err = true
		u64(0), []u8{}
	}
	assert cross_pg_err, 'delimiter-collision idx_page must fail decode'

	// (b) Cross-purpose sabotage: raw_buf ciphertext wrapped in idx_page_v2 frame must fail closed.
	raw_ep := ctx_b.write_epoch + 1
	raw_aad := idx_page_aad(raw_ep, idx_page_flag_encrypted, 'disk_tier', 0, ctx_b.generation)
	se, sn, raw_ct := ctx_b.seal_buffer('disk_tier', 0, raw_aad, pt) or { panic(err) }
	mut forged_hdr := []u8{cap: idx_page_header_bytes}
	forged_hdr << idx_page_magic.bytes()
	append_u32_le(mut forged_hdr, idx_page_version)
	append_u32_le(mut forged_hdr, idx_page_flag_encrypted)
	append_u64_le(mut forged_hdr, se)
	forged_hdr << sn
	append_u32_le(mut forged_hdr, u32(raw_ct.len))
	append_u32_le(mut forged_hdr, crc32c(raw_ct))
	append_u64_le(mut forged_hdr, ctx_b.generation)
	mut forged_page := []u8{len: idx_page_bytes}
	copy(mut forged_page[..forged_hdr.len], forged_hdr)
	copy(mut forged_page[idx_page_header_bytes..], raw_ct)
	mut raw_to_idx_err := false
	_, _ = decode_idx_page(&ctx_b, 'disk_tier', 0, forged_page) or {
		raw_to_idx_err = true
		u64(0), []u8{}
	}
	assert raw_to_idx_err, 'raw_buf ciphertext must fail closed in decode_idx_page'

	// Reverse cross-purpose: idx_page_v2 body passed to open_buffer must fail closed,
	// and caller ctx.purpose remains strictly immutable (raw_buf).
	assert ctx_b.purpose == cold_aead_purpose_raw
	enc_pg := encode_idx_page(mut ctx_b, 'disk_tier', 0, pt) or { panic(err) }
	assert ctx_b.purpose == cold_aead_purpose_raw
	pg_ep := read_u64_le(enc_pg, 16)
	pg_nonce := enc_pg[24..36].clone()
	pg_len := int(read_u32_le(enc_pg, 36))
	pg_gen := read_u64_le(enc_pg, 44)
	pg_body := enc_pg[idx_page_header_bytes..idx_page_header_bytes + pg_len].clone()
	pg_aad := idx_page_aad(pg_ep, idx_page_flag_encrypted, 'disk_tier', 0, pg_gen)
	mut idx_to_raw_err := false
	_ := ctx_b.open_buffer('disk_tier', 0, pg_aad, pg_nonce, pg_body) or {
		idx_to_raw_err = true
		[]u8{}
	}
	assert idx_to_raw_err, 'idx_page_v2 body must fail closed in open_buffer'

	// Legacy v1 idx_page smuggling a v2 sealed envelope must fail closed even when allow_legacy_v1=true.
	mut leg_ctx := new_cold_tier_aead_context(key, 0x0b, 1) or { panic(err) }
	defer {
		leg_ctx.close()
	}
	leg_ctx.allow_legacy_v1 = true
	mut smuggled := []u8{len: idx_page_bytes}
	mut s_hdr := []u8{cap: idx_page_header_bytes_v1}
	s_hdr << idx_page_magic.bytes()
	append_u32_le(mut s_hdr, idx_page_version_v1)
	append_u32_le(mut s_hdr, idx_page_flag_encrypted)
	append_u64_le(mut s_hdr, u64(1))
	s_hdr << pg_nonce
	append_u32_le(mut s_hdr, u32(pg_body.len))
	append_u32_le(mut s_hdr, crc32c(pg_body))
	copy(mut smuggled[..s_hdr.len], s_hdr)
	copy(mut smuggled[idx_page_header_bytes_v1..], pg_body)
	mut smuggle_err := false
	_, _ = decode_idx_page(&leg_ctx, 'disk_tier', 0, smuggled) or {
		smuggle_err = true
		u64(0), []u8{}
	}
	assert smuggle_err, 'v1 idx_page carrying v2 envelope must fail closed'
}
