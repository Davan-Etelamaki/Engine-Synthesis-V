module kv

import crypto.aes
import crypto.rand
import crypto.sha256
import sync
import time

#include <sys/mman.h>

fn C.mlock(addr voidptr, len u64) int
fn C.munlock(addr voidptr, len u64) int

const ephemeral_madv_dontdump = 16

// ---- D1-13: Tenant Prefix Isolation (cache_salt) ----

pub fn compute_salted_namespace(base_ns u64, cache_salt string) u64 {
	salt := cache_salt.trim_space()
	if salt.len == 0 {
		return base_ns
	}
	mut input := []u8{cap: 16 + salt.len}
	for i := 0; i < 8; i++ {
		input << u8((base_ns >> u64(i * 8)) & 0xff)
	}
	input << u8(`|`)
	input << 'cache_salt:'.bytes()
	input << salt.bytes()
	digest := sha256.sum256(input)
	mut out := u64(0)
	for i := 0; i < 8; i++ {
		out |= u64(digest[i]) << u64(i * 8)
	}
	return if out == 0 { u64(1) } else { out }
}

// ---- D7-07: Two-Factor Blind Encrypted RAM Cache (AES-256-GCM + TTL/ZDR + RunDeletionFence) ----

pub fn crypto_zeroize(mut buf []u8) {
	for i := 0; i < buf.len; i++ {
		buf[i] = 0
	}
}

pub struct EphemeralEntry {
pub mut:
	run_id        string
	tenant_salt   string
	nonce         []u8
	ciphertext    []u8
	aad           []u8
	created_at_ns i64
	expires_at_ns i64 // 0 = no TTL
	plaintext_len int
	mlocked       bool
}

pub const run_deletion_fence_max_entries = 4096

pub struct RunDeletionFence {
pub mut:
	fenced_runs map[string]i64
	fence_count u64
mut:
	fence_order []string
}

pub fn new_run_deletion_fence() RunDeletionFence {
	return RunDeletionFence{
		fenced_runs: map[string]i64{}
		fence_order: []string{}
	}
}

pub fn (mut f RunDeletionFence) fence_run(run_id string, now_ns i64) {
	if run_id.len == 0 {
		return
	}
	ts := if now_ns > 0 { now_ns } else { i64(time.sys_mono_now()) }
	if run_id !in f.fenced_runs {
		if f.fenced_runs.len >= run_deletion_fence_max_entries {
			mut drop_n := 0
			for f.fenced_runs.len >= run_deletion_fence_max_entries && drop_n < f.fence_order.len {
				old_id := f.fence_order[drop_n]
				drop_n++
				f.fenced_runs.delete(old_id)
			}
			if drop_n >= f.fence_order.len {
				f.fence_order.clear()
			} else if drop_n > 0 {
				f.fence_order = f.fence_order[drop_n..].clone()
			}
			for f.fenced_runs.len >= run_deletion_fence_max_entries {
				mut oldest_id := ''
				mut oldest_ts := i64(0x7fffffffffffffff)
				for k, v in f.fenced_runs {
					if oldest_id.len == 0 || v < oldest_ts {
						oldest_ts = v
						oldest_id = k
					}
				}
				if oldest_id.len == 0 {
					break
				}
				f.fenced_runs.delete(oldest_id)
			}
		}
		f.fence_count++
		f.fence_order << run_id
	}
	f.fenced_runs[run_id] = ts
}

pub fn (f &RunDeletionFence) is_fenced(run_id string) bool {
	return run_id in f.fenced_runs
}

pub struct EphemeralCacheStats {
pub:
	entries         int
	used_bytes      u64
	max_bytes       u64
	hits            u64
	misses          u64
	expired_erased  u64
	fenced_rejects  u64
	zdr_skips       u64
	crypto_erasures u64
	fenced_runs     int
}

@[heap]
pub struct EphemeralRunCache {
pub:
	max_bytes      u64
	default_ttl_ns i64
pub mut:
	mu              sync.Mutex
	server_master   []u8
	entries         map[string]EphemeralEntry
	fence           RunDeletionFence
	used_bytes      u64
	hits            u64
	misses          u64
	expired_erased  u64
	fenced_rejects  u64
	zdr_skips       u64
	crypto_erasures u64
	nonce_counter   u64
}

pub fn new_ephemeral_run_cache(max_bytes u64, default_ttl_sec int) EphemeralRunCache {
	master := rand.bytes(32) or {
		panic('fatal: CSPRNG key generation failed for ephemeral run cache: ${err}')
	}
	if master.len > 0 {
		C.madvise(master.data, u64(master.len), ephemeral_madv_dontdump)
		_ = C.mlock(master.data, u64(master.len))
	}
	ttl_ns := if default_ttl_sec > 0 { i64(default_ttl_sec) * 1_000_000_000 } else { i64(0) }
	return EphemeralRunCache{
		max_bytes:      max_bytes
		default_ttl_ns: ttl_ns
		server_master:  master
		entries:        map[string]EphemeralEntry{}
		fence:          new_run_deletion_fence()
	}
}

fn ephemeral_frame_id_tenant(run_id string, tenant_salt string) []u8 {
	return '${run_id.len}:${run_id}|${tenant_salt.len}:${tenant_salt}'.bytes()
}

fn (c &EphemeralRunCache) derive_two_factor_key(run_id string, client_secret []u8, tenant_salt string) []u8 {
	framed := ephemeral_frame_id_tenant(run_id, tenant_salt)
	mut material := []u8{cap: c.server_master.len + client_secret.len + framed.len + 16}
	material << 'esv-2fa-v1|'.bytes()
	material << c.server_master
	material << u8(`|`)
	material << client_secret
	material << u8(`|`)
	material << framed
	return sha256.sum256(material)
}

fn (mut c EphemeralRunCache) erase_entry_locked(run_id string) bool {
	mut entry := c.entries[run_id] or { return false }
	ct_len := u64(entry.ciphertext.len)
	if entry.mlocked && entry.ciphertext.len > 0 {
		_ = C.munlock(entry.ciphertext.data, u64(entry.ciphertext.len))
	}
	crypto_zeroize(mut entry.ciphertext)
	crypto_zeroize(mut entry.nonce)
	crypto_zeroize(mut entry.aad)
	c.entries.delete(run_id)
	if c.used_bytes >= ct_len {
		c.used_bytes -= ct_len
	} else {
		c.used_bytes = 0
	}
	c.crypto_erasures++
	return true
}

pub fn (mut c EphemeralRunCache) put_at(run_id string, client_secret []u8, tenant_salt string, plaintext []u8, ttl_sec int, zdr_no_store bool, now_ns i64) !bool {
	if run_id.len == 0 {
		return error('run_id cannot be empty')
	}
	// Reclaim TTL-expired runs at the admission timestamp before taking the
	// write lock (sweep_expired_at owns the lock and updates expired_erased).
	c.sweep_expired_at(now_ns)
	c.mu.@lock()
	defer {
		c.mu.unlock()
	}
	if zdr_no_store || c.max_bytes == 0 {
		c.zdr_skips++
		return false
	}
	if c.fence.is_fenced(run_id) {
		c.fenced_rejects++
		return error('run_id ${run_id} is fenced by RunDeletionFence')
	}
	if plaintext.len == 0 {
		return error('cannot store empty payload in EphemeralRunCache')
	}
	mut key := c.derive_two_factor_key(run_id, client_secret, tenant_salt)
	defer {
		crypto_zeroize(mut key)
	}
	gcm := aes.new_aes_gcm(key)!
	c.nonce_counter++
	mut nonce := rand.bytes(aes.gcm_nonce_size) or {
		mut fb := []u8{len: aes.gcm_nonce_size}
		v := c.nonce_counter ^ u64(now_ns)
		for i := 0; i < 8; i++ {
			fb[i] = u8((v >> u64(i * 8)) & 0xff)
		}
		fb
	}
	// Mix monotonic counter into trailing bytes so nonces are strictly unique even under mock RNG.
	for i := 0; i < 4; i++ {
		nonce[8 + i] ^= u8((c.nonce_counter >> u64(i * 8)) & 0xff)
	}
	aad := ephemeral_frame_id_tenant(run_id, tenant_salt)
	ct := gcm.encrypt(plaintext, nonce, aad)!
	ct_sz := u64(ct.len)
	if c.max_bytes > 0 && ct_sz > c.max_bytes {
		return error('ephemeral payload ${ct_sz} exceeds max_bytes ${c.max_bytes}')
	}

	// Replace existing entry for same run_id cleanly.
	if run_id in c.entries {
		_ = c.erase_entry_locked(run_id)
	}
	// Evict expired first, then oldest if over budget.
	c.sweep_expired_locked(now_ns)
	if c.max_bytes > 0 {
		for c.used_bytes + ct_sz > c.max_bytes && c.entries.len > 0 {
			mut oldest_id := ''
			mut oldest_ts := i64(0x7fffffffffffffff)
			for rid, e in c.entries {
				if e.created_at_ns < oldest_ts {
					oldest_ts = e.created_at_ns
					oldest_id = rid
				}
			}
			if oldest_id.len == 0 {
				break
			}
			_ = c.erase_entry_locked(oldest_id)
		}
	}

	mut locked := false
	if ct.len > 0 {
		C.madvise(ct.data, u64(ct.len), ephemeral_madv_dontdump)
		locked = C.mlock(ct.data, u64(ct.len)) == 0
	}
	eff_ttl_ns := if ttl_sec > 0 {
		i64(ttl_sec) * 1_000_000_000
	} else if ttl_sec == 0 {
		c.default_ttl_ns
	} else {
		i64(0)
	}
	exp := if eff_ttl_ns > 0 { now_ns + eff_ttl_ns } else { i64(0) }
	c.entries[run_id] = EphemeralEntry{
		run_id:        run_id
		tenant_salt:   tenant_salt
		nonce:         nonce
		ciphertext:    ct
		aad:           aad
		created_at_ns: now_ns
		expires_at_ns: exp
		plaintext_len: plaintext.len
		mlocked:       locked
	}
	c.used_bytes += ct_sz
	return true
}

pub fn (mut c EphemeralRunCache) get(run_id string, client_secret []u8, tenant_salt string) ![]u8 {
	return c.get_at(run_id, client_secret, tenant_salt, i64(time.sys_mono_now()))
}

pub fn (mut c EphemeralRunCache) get_at(run_id string, client_secret []u8, tenant_salt string, now_ns i64) ![]u8 {
	c.mu.@lock()
	defer {
		c.mu.unlock()
	}
	if c.fence.is_fenced(run_id) {
		c.fenced_rejects++
		return error('run_id ${run_id} was deleted and fenced')
	}
	entry := c.entries[run_id] or {
		c.misses++
		return error('ephemeral run ${run_id} not found')
	}
	if entry.expires_at_ns > 0 && now_ns >= entry.expires_at_ns {
		_ = c.erase_entry_locked(run_id)
		c.expired_erased++
		c.misses++
		return error('ephemeral run ${run_id} expired')
	}
	if entry.tenant_salt != tenant_salt {
		c.misses++
		return error('tenant salt mismatch for run ${run_id}')
	}
	mut key := c.derive_two_factor_key(run_id, client_secret, tenant_salt)
	defer {
		crypto_zeroize(mut key)
	}
	gcm := aes.new_aes_gcm(key)!
	pt := gcm.decrypt(entry.ciphertext, entry.nonce, entry.aad) or {
		c.misses++
		return error('AES-256-GCM authentication failed for run ${run_id}')
	}
	c.hits++
	return pt
}

fn (mut c EphemeralRunCache) sweep_expired_locked(now_ns i64) int {
	mut to_del := []string{}
	for rid, e in c.entries {
		if e.expires_at_ns > 0 && now_ns >= e.expires_at_ns {
			to_del << rid
		}
	}
	for rid in to_del {
		if c.erase_entry_locked(rid) {
			c.expired_erased++
		}
	}
	return to_del.len
}

pub fn (mut c EphemeralRunCache) sweep_expired_at(now_ns i64) int {
	c.mu.@lock()
	defer {
		c.mu.unlock()
	}
	return c.sweep_expired_locked(now_ns)
}

pub fn (mut c EphemeralRunCache) fence_delete_run(run_id string) bool {
	return c.fence_delete_run_at(run_id, i64(time.sys_mono_now()))
}

pub fn (mut c EphemeralRunCache) fence_delete_run_at(run_id string, now_ns i64) bool {
	c.mu.@lock()
	defer {
		c.mu.unlock()
	}
	c.fence.fence_run(run_id, now_ns)
	return c.erase_entry_locked(run_id)
}

pub fn (mut c EphemeralRunCache) is_run_fenced(run_id string) bool {
	c.mu.@lock()
	defer {
		c.mu.unlock()
	}
	return c.fence.is_fenced(run_id)
}

pub fn (mut c EphemeralRunCache) clear_all() int {
	c.mu.@lock()
	defer {
		c.mu.unlock()
	}
	keys := c.entries.keys()
	mut erased := 0
	for k in keys {
		if c.erase_entry_locked(k) {
			erased++
		}
	}
	return erased
}

pub fn (mut c EphemeralRunCache) stats() EphemeralCacheStats {
	c.mu.@lock()
	defer {
		c.mu.unlock()
	}
	return EphemeralCacheStats{
		entries:         c.entries.len
		used_bytes:      c.used_bytes
		max_bytes:       c.max_bytes
		hits:            c.hits
		misses:          c.misses
		expired_erased:  c.expired_erased
		fenced_rejects:  c.fenced_rejects
		zdr_skips:       c.zdr_skips
		crypto_erasures: c.crypto_erasures
		fenced_runs:     c.fence.fenced_runs.len
	}
}
