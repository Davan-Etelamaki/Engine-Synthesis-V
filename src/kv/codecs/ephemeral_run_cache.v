module codecs

import contracts
import crypto.aes
import crypto.rand
import crypto.sha256
import sync
import sys
import time

pub const ephemeral_max_i64 = i64(0x7fffffffffffffff)
const ephemeral_ns_per_sec = i64(1_000_000_000)

struct EphemeralMmapAlloc {
	ptr        voidptr
	aligned    u64
	locked     bool
	madvise_ok bool
}

// Allocate dedicated non-GC page-aligned anonymous mmap storage for secrets so
// MADV_DONTDUMP and mlock never touch Boehm GC heap pages (which would set
// VM_LOCKED and make GC_unmap's MADV_DONTNEED fail with EINVAL / SIGABRT).
fn ephemeral_alloc_locked_mmap(src []u8) EphemeralMmapAlloc {
	if src.len == 0 {
		return EphemeralMmapAlloc{}
	}
	raw_page_sz := sys.page_size()
	page_sz := if raw_page_sz > 0 { u64(raw_page_sz) } else { u64(4096) }
	src_len := u64(src.len)
	if src_len > (~u64(0)) - (page_sz - 1) {
		return EphemeralMmapAlloc{}
	}
	aligned := ((src_len + page_sz - 1) / page_sz) * page_sz
	ptr := sys.mmap(unsafe { nil }, aligned, sys.prot_read | sys.prot_write, sys.map_private | sys.map_anonymous,
		-1, 0)
	if ptr == unsafe { nil } || ptr == sys.map_failed {
		return EphemeralMmapAlloc{}
	}
	unsafe {
		mut dst := &u8(ptr)
		for i := 0; i < src.len; i++ {
			dst[i] = src[i]
		}
	}
	mut madv_rc := -1
	if sys.madv_dontdump != 0 {
		madv_rc = sys.madvise(ptr, aligned, sys.madv_dontdump)
		if madv_rc != 0 {
			eprintln('[ephemeral_run_cache] ERROR: madvise(MADV_DONTDUMP) failed (rc=${madv_rc}, errno=${sys.last_errno()})')
		}
	} else {
		eprintln('[ephemeral_run_cache] ERROR: madvise(MADV_DONTDUMP) unsupported on this platform')
	}
	mlock_rc := sys.mlock(ptr, aligned)
	if mlock_rc != 0 {
		eprintln('[ephemeral_run_cache] ERROR: mlock failed (rc=${mlock_rc}, errno=${sys.last_errno()})')
	}
	return EphemeralMmapAlloc{
		ptr:        ptr
		aligned:    aligned
		locked:     mlock_rc == 0
		madvise_ok: madv_rc == 0
	}
}

fn ephemeral_free_locked_mmap(ptr voidptr, aligned u64, locked bool) (bool, bool) {
	if ptr == unsafe { nil } || aligned == 0 {
		return true, true
	}
	sys.volatile_zero(ptr, aligned)
	mut munlock_ok := true
	if locked {
		rc := sys.munlock(ptr, aligned)
		if rc != 0 {
			munlock_ok = false
			eprintln('[ephemeral_run_cache] ERROR: munlock failed (rc=${rc}, errno=${sys.last_errno()})')
		}
	}
	mut munmap_ok := true
	rc := sys.munmap(ptr, aligned)
	if rc != 0 {
		munmap_ok = false
		eprintln('[ephemeral_run_cache] ERROR: munmap failed (rc=${rc}, errno=${sys.last_errno()})')
	}
	return munlock_ok, munmap_ok
}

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
	if buf.len == 0 {
		return
	}
	sys.volatile_zero(buf.data, u64(buf.len))
}

pub struct EphemeralEntry {
pub mut:
	run_id        string
	tenant_salt   string
	nonce         []u8
	ciphertext    []u8
	aad           []u8
	ct_mmap       voidptr
	ct_mmap_len   u64
	ct_len        int
	created_at_ns i64
	expires_at_ns i64 // 0 = no TTL
	plaintext_len int
	mlocked       bool
}

pub const run_deletion_fence_max_entries = 4096

pub struct RunDeletionFence {
pub mut:
	fenced_runs     map[string]i64
	fence_count     u64
	overflow_epochs u64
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
	_ = f.fence_run_overflow(run_id, now_ns)
}

fn (mut f RunDeletionFence) fence_run_overflow(run_id string, now_ns i64) bool {
	if run_id.len == 0 {
		return false
	}
	ts := if now_ns > 0 { now_ns } else { i64(time.sys_mono_now()) }
	if run_id in f.fenced_runs {
		for i, id in f.fence_order {
			if id == run_id {
				f.fence_order.delete(i)
				break
			}
		}
		f.fence_order << run_id
		f.fenced_runs[run_id] = ts
		return false
	}
	mut overflowed := false
	if f.fenced_runs.len >= run_deletion_fence_max_entries {
		overflowed = true
		f.overflow_epochs++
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
	f.fenced_runs[run_id] = ts
	return overflowed
}

pub fn (f &RunDeletionFence) is_fenced(run_id string) bool {
	return run_id in f.fenced_runs
}

pub type EphemeralCacheStats = contracts.EphemeralCacheStats

@[heap]
pub struct EphemeralRunCache {
pub:
	max_bytes      u64
	default_ttl_ns i64
pub mut:
	mu              sync.Mutex
	server_master   []u8
	master_mmap     voidptr
	master_mmap_len u64
	master_len      int
	master_mlocked  bool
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
	epoch           u64
	mmap_errors     u64
	madvise_errors  u64
	mlock_errors    u64
	munlock_errors  u64
	munmap_errors   u64
	rng_errors      u64
}

fn ephemeral_ttl_ns_from_sec(ttl_sec int) !i64 {
	if ttl_sec <= 0 {
		return i64(0)
	}
	max_sec := ephemeral_max_i64 / ephemeral_ns_per_sec
	if i64(ttl_sec) > max_sec {
		return error('ttl_sec ${ttl_sec} overflows i64 nanoseconds')
	}
	return i64(ttl_sec) * ephemeral_ns_per_sec
}

pub fn new_ephemeral_run_cache(max_bytes u64, default_ttl_sec int) &EphemeralRunCache {
	ttl_ns := ephemeral_ttl_ns_from_sec(default_ttl_sec) or {
		panic('fatal: invalid default_ttl_sec for EphemeralRunCache: ${err}')
	}
	// Skip master key mmap allocation when cache is disabled (max_bytes == 0).
	if max_bytes == 0 {
		return &EphemeralRunCache{
			max_bytes:      0
			default_ttl_ns: ttl_ns
			entries:        map[string]EphemeralEntry{}
			fence:          new_run_deletion_fence()
		}
	}
	mut master := rand.bytes(32) or {
		panic('fatal: CSPRNG key generation failed for ephemeral run cache: ${err}')
	}
	alloc := ephemeral_alloc_locked_mmap(master)
	master_len := master.len
	crypto_zeroize(mut master)
	mut mmap_errs := u64(0)
	mut madv_errs := u64(0)
	mut mlock_errs := u64(0)
	if alloc.ptr == unsafe { nil } {
		mmap_errs++
		eprintln('[ephemeral_run_cache] ALARM: master key mmap allocation failed; refusing GC heap storage')
	} else {
		if !alloc.madvise_ok {
			madv_errs++
		}
		if !alloc.locked {
			mlock_errs++
		}
	}
	return &EphemeralRunCache{
		max_bytes:       max_bytes
		default_ttl_ns:  ttl_ns
		server_master:   []u8{}
		master_mmap:     alloc.ptr
		master_mmap_len: alloc.aligned
		master_len:      if alloc.ptr != unsafe { nil } { master_len } else { 0 }
		master_mlocked:  alloc.locked
		entries:         map[string]EphemeralEntry{}
		fence:           new_run_deletion_fence()
		mmap_errors:     mmap_errs
		madvise_errors:  madv_errs
		mlock_errors:    mlock_errs
	}
}

fn ephemeral_frame_id_tenant(run_id string, tenant_salt string) []u8 {
	return '${run_id.len}:${run_id}|${tenant_salt.len}:${tenant_salt}'.bytes()
}

fn (c &EphemeralRunCache) derive_two_factor_key(run_id string, client_secret []u8, tenant_salt string) []u8 {
	framed := ephemeral_frame_id_tenant(run_id, tenant_salt)
	has_mmap := c.master_mmap != unsafe { nil } && c.master_len > 0
	m_len := if has_mmap { c.master_len } else { c.server_master.len }
	mut material := []u8{cap: m_len + client_secret.len + framed.len + 16}
	defer {
		crypto_zeroize(mut material)
	}
	material << 'esv-2fa-v1|'.bytes()
	if has_mmap {
		unsafe {
			p := &u8(c.master_mmap)
			for i := 0; i < c.master_len; i++ {
				material << p[i]
			}
		}
	} else {
		material << c.server_master
	}
	material << u8(`|`)
	material << client_secret
	material << u8(`|`)
	material << framed
	return sha256.sum256(material)
}

fn (mut c EphemeralRunCache) erase_entry_locked(run_id string) bool {
	mut entry := c.entries[run_id] or { return false }
	ct_len := u64(if entry.ct_len > 0 { entry.ct_len } else { entry.ciphertext.len })
	munlock_ok, munmap_ok := ephemeral_free_locked_mmap(entry.ct_mmap, entry.ct_mmap_len,
		entry.mlocked)
	if !munlock_ok {
		c.munlock_errors++
	}
	if !munmap_ok {
		c.munmap_errors++
	}
	entry.ct_mmap = unsafe { nil }
	entry.ct_mmap_len = 0
	entry.ct_len = 0
	entry.mlocked = false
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
	if zdr_no_store {
		c.zdr_skips++
		return false
	}
	if c.max_bytes == 0 {
		return error('EphemeralRunCache max_bytes must be > 0')
	}
	if c.master_mmap == unsafe { nil } && c.server_master.len == 0 {
		return error('EphemeralRunCache is closed')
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
		c.rng_errors++
		eprintln('[ephemeral_run_cache] ALARM: CSPRNG nonce generation failed for run ${run_id}: ${err}')
		return error('CSPRNG nonce generation failed: ${err}')
	}
	// Mix monotonic counter into trailing bytes for defense-in-depth nonce uniqueness.
	for i := 0; i < 4; i++ {
		nonce[8 + i] ^= u8((c.nonce_counter >> u64(i * 8)) & 0xff)
	}
	aad := ephemeral_frame_id_tenant(run_id, tenant_salt)
	mut ct := gcm.encrypt(plaintext, nonce, aad)!
	ct_sz := u64(ct.len)
	if ct_sz > c.max_bytes {
		crypto_zeroize(mut ct)
		return error('ephemeral payload ${ct_sz} exceeds max_bytes ${c.max_bytes}')
	}
	eff_ttl_ns := if ttl_sec > 0 {
		ephemeral_ttl_ns_from_sec(ttl_sec) or {
			crypto_zeroize(mut ct)
			return err
		}
	} else if ttl_sec == 0 {
		c.default_ttl_ns
	} else {
		i64(0)
	}
	exp := if eff_ttl_ns > 0 {
		if now_ns > 0 && eff_ttl_ns > ephemeral_max_i64 - now_ns {
			ephemeral_max_i64
		} else {
			now_ns + eff_ttl_ns
		}
	} else {
		i64(0)
	}

	// Transactional replacement: allocate & validate locked mmap BEFORE erasing
	// any existing entry or evicting siblings so mmap failure leaves live entries intact.
	alloc := ephemeral_alloc_locked_mmap(ct)
	ct_len := ct.len
	crypto_zeroize(mut ct)
	if alloc.ptr == unsafe { nil } {
		c.mmap_errors++
		eprintln('[ephemeral_run_cache] ALARM: entry mmap allocation failed for run ${run_id}; refusing GC heap storage')
		return error('ephemeral entry mmap allocation failed; refusing unlocked GC heap storage')
	}
	// Replace existing entry for same run_id cleanly.
	if run_id in c.entries {
		_ = c.erase_entry_locked(run_id)
	}
	// Evict expired first, then oldest if over budget (overflow-safe subtraction).
	c.sweep_expired_locked(now_ns)
	for ct_sz > c.max_bytes - c.used_bytes && c.entries.len > 0 {
		mut oldest_id := ''
		mut oldest_ts := ephemeral_max_i64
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
	if ct_sz > c.max_bytes - c.used_bytes {
		munlock_ok, munmap_ok := ephemeral_free_locked_mmap(alloc.ptr, alloc.aligned, alloc.locked)
		if !munlock_ok {
			c.munlock_errors++
		}
		if !munmap_ok {
			c.munmap_errors++
		}
		return error('ephemeral payload ${ct_sz} exceeds remaining budget ${c.max_bytes - c.used_bytes}')
	}
	if !alloc.madvise_ok {
		c.madvise_errors++
	}
	if !alloc.locked {
		c.mlock_errors++
	}
	c.entries[run_id] = EphemeralEntry{
		run_id:        run_id
		tenant_salt:   tenant_salt
		nonce:         nonce
		ciphertext:    []u8{}
		aad:           aad
		ct_mmap:       alloc.ptr
		ct_mmap_len:   alloc.aligned
		ct_len:        ct_len
		created_at_ns: now_ns
		expires_at_ns: exp
		plaintext_len: plaintext.len
		mlocked:       alloc.locked
	}
	c.used_bytes += ct_sz
	return true
}

pub fn (mut c EphemeralRunCache) get_at(run_id string, client_secret []u8, tenant_salt string, now_ns i64) ![]u8 {
	c.mu.@lock()
	defer {
		c.mu.unlock()
	}
	if c.master_mmap == unsafe { nil } && c.server_master.len == 0 {
		return error('EphemeralRunCache is closed')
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
	mut ct_tmp := []u8{}
	defer {
		crypto_zeroize(mut ct_tmp)
	}
	ct_view := if entry.ct_mmap != unsafe { nil } && entry.ct_len > 0 {
		ct_tmp = []u8{len: entry.ct_len}
		unsafe {
			p := &u8(entry.ct_mmap)
			for i := 0; i < entry.ct_len; i++ {
				ct_tmp[i] = p[i]
			}
		}
		ct_tmp
	} else {
		entry.ciphertext
	}
	pt := gcm.decrypt(ct_view, entry.nonce, entry.aad) or {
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

fn (mut c EphemeralRunCache) rotate_epoch_locked(trigger_run_id string, now_ns i64) {
	keys := c.entries.keys()
	for k in keys {
		_ = c.erase_entry_locked(k)
	}
	c.used_bytes = 0
	prev_overflow := c.fence.overflow_epochs
	c.fence = new_run_deletion_fence()
	c.fence.overflow_epochs = prev_overflow
	c.epoch++
	c.fence.fence_run(trigger_run_id, now_ns)
	mut new_master := rand.bytes(c.master_len) or {
		c.rng_errors++
		eprintln('[ephemeral_run_cache] ALARM: CSPRNG epoch rotation failed (epoch=${c.epoch}): ${err}')
		munlock_ok, munmap_ok := ephemeral_free_locked_mmap(c.master_mmap, c.master_mmap_len,
			c.master_mlocked)
		if !munlock_ok {
			c.munlock_errors++
		}
		if !munmap_ok {
			c.munmap_errors++
		}
		c.master_mmap = unsafe { nil }
		c.master_mmap_len = 0
		c.master_len = 0
		c.master_mlocked = false
		return
	}
	defer {
		crypto_zeroize(mut new_master)
	}
	unsafe {
		mut p := &u8(c.master_mmap)
		for i := 0; i < new_master.len; i++ {
			p[i] = new_master[i]
		}
	}
}

pub fn (mut c EphemeralRunCache) fence_delete_run_at(run_id string, now_ns i64) bool {
	c.mu.@lock()
	defer {
		c.mu.unlock()
	}
	if c.master_mmap == unsafe { nil } || c.master_len <= 0 {
		return false
	}
	erased := c.erase_entry_locked(run_id)
	if c.fence.fence_run_overflow(run_id, now_ns) {
		c.rotate_epoch_locked(run_id, now_ns)
	}
	return erased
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

pub fn (mut c EphemeralRunCache) close() {
	c.mu.@lock()
	defer {
		c.mu.unlock()
	}
	keys := c.entries.keys()
	for k in keys {
		_ = c.erase_entry_locked(k)
	}
	munlock_ok, munmap_ok := ephemeral_free_locked_mmap(c.master_mmap, c.master_mmap_len,
		c.master_mlocked)
	if !munlock_ok {
		c.munlock_errors++
	}
	if !munmap_ok {
		c.munmap_errors++
	}
	c.master_mmap = unsafe { nil }
	c.master_mmap_len = 0
	c.master_len = 0
	c.master_mlocked = false
	crypto_zeroize(mut c.server_master)
	c.server_master = []u8{}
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
