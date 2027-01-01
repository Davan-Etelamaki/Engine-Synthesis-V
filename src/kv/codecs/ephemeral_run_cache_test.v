// Scope: Unit and adversarial tests for RunDeletionFence and EphemeralRunCache epoch rotation.
// Targets: RunDeletionFence.{fence_run,fence_run_overflow,is_fenced}, EphemeralRunCache.{fence_delete_run_at,rotate_epoch_locked}.
// Invariants: re-fencing preserves FIFO tail recency, >4096 deletions rotate master_mmap in-place and purge pre-epoch entries, and nil/zero-length master state fails closed.
module codecs

fn test_run_deletion_fence_refence_tail_order_and_overflow_epoch() {
	mut fence := new_run_deletion_fence()
	fence.fence_run('', 100)
	assert fence.fence_count == 0
	assert fence.overflow_epochs == 0
	assert fence.fenced_runs.len == 0

	// Positive control + timestamp update on re-fence without double-counting.
	fence.fence_run('run-a', 1000)
	assert fence.fence_count == 1
	assert fence.is_fenced('run-a')
	assert fence.fenced_runs['run-a'] == 1000
	fence.fence_run('run-a', 2000)
	assert fence.fence_count == 1
	assert fence.fenced_runs['run-a'] == 2000

	// Non-positive timestamp falls back to monotonic clock (> 0).
	fence.fence_run('run-mono', 0)
	assert fence.fenced_runs['run-mono'] > 0

	// Re-fencing r_0 at capacity moves it to the tail so overflow evicts r_1 instead.
	mut rf := new_run_deletion_fence()
	for i in 0 .. run_deletion_fence_max_entries {
		rf.fence_run('r_${i}', i64(i + 1))
	}
	assert rf.overflow_epochs == 0
	assert rf.fenced_runs.len == run_deletion_fence_max_entries
	rf.fence_run('r_0', 999999)
	assert rf.overflow_epochs == 0
	assert rf.fence_count == u64(run_deletion_fence_max_entries)
	assert rf.fenced_runs['r_0'] == 999999
	assert rf.fence_order[rf.fence_order.len - 1] == 'r_0'
	assert rf.fence_order[0] == 'r_1'

	rf.fence_run('r_overflow', 1000000)
	assert rf.overflow_epochs == 1
	assert rf.fenced_runs.len == run_deletion_fence_max_entries
	assert rf.is_fenced('r_0')
	assert rf.is_fenced('r_overflow')
	assert !rf.is_fenced('r_1')

	// Desynced/empty fence_order still evicts the oldest timestamp at exact capacity.
	mut df := new_run_deletion_fence()
	for i in 0 .. run_deletion_fence_max_entries {
		df.fenced_runs['d_${i}'] = i64(i + 1)
	}
	df.fence_run('d_overflow', 1000000)
	assert df.overflow_epochs == 1
	assert df.fenced_runs.len == run_deletion_fence_max_entries
	assert !df.is_fenced('d_0')
	assert df.is_fenced('d_overflow')
}

fn test_ephemeral_run_cache_epoch_rotation_and_fail_closed_guards() {
	mut cache := new_ephemeral_run_cache(1024 * 1024, 60)
	defer {
		cache.close()
	}
	secret := 'epoch-rotation-secret-32-bytes!!'.bytes()
	t0 := i64(1_000_000_000_000)
	assert cache.put_at('live-before', secret, 'tenant-r', 'live-payload'.bytes(), 60, false, t0) or {
		panic(err)
	}
	assert cache.put_at('run_4096', secret, 'tenant-r', 'trigger-payload'.bytes(), 60, false, t0) or {
		panic(err)
	}
	orig_master_ptr := cache.master_mmap
	assert orig_master_ptr != unsafe { nil }
	assert cache.master_len > 0
	mut orig_master_bytes := []u8{len: cache.master_len}
	unsafe {
		p := &u8(orig_master_ptr)
		for i in 0 .. cache.master_len {
			orig_master_bytes[i] = p[i]
		}
	}

	// First 4096 deletions fill the fence without rotating the epoch.
	for i in 0 .. run_deletion_fence_max_entries {
		_ = cache.fence_delete_run_at('run_${i}', t0 + i64(i + 1))
	}
	assert cache.epoch == 0
	assert cache.fence.overflow_epochs == 0
	assert cache.stats().fenced_runs == run_deletion_fence_max_entries
	got_live := cache.get_at('live-before', secret, 'tenant-r', t0 + 5000) or {
		panic('expected live-before to survive before overflow: ${err}')
	}
	assert got_live == 'live-payload'.bytes()

	// 4097th deletion rotates master_mmap in-place, clears pre-epoch entries, and prevents resurrection.
	assert cache.fence_delete_run_at('run_4096', t0 + 10_000)
	assert cache.epoch == 1
	assert cache.fence.overflow_epochs == 1
	assert cache.master_mmap == orig_master_ptr
	mut new_master_bytes := []u8{len: cache.master_len}
	unsafe {
		p := &u8(cache.master_mmap)
		for i in 0 .. cache.master_len {
			new_master_bytes[i] = p[i]
		}
	}
	assert new_master_bytes != orig_master_bytes
	assert cache.stats().entries == 0
	assert cache.stats().used_bytes == 0
	assert cache.stats().fenced_runs == 1
	assert cache.is_run_fenced('run_4096')
	if _ := cache.get_at('live-before', secret, 'tenant-r', t0 + 10_001) {
		assert false, 'pre-epoch live entry must be invalidated on epoch rotation'
	}
	if _ := cache.get_at('run_0', secret, 'tenant-r', t0 + 10_001) {
		assert false, 'pre-overflow deleted run must never resurrect'
	}

	// Asymmetric arm (false || true): non-nil master_mmap with master_len == 0 fails closed.
	saved_len := cache.master_len
	cache.master_len = 0
	assert !cache.fence_delete_run_at('zero-len', t0 + 15_000)
	assert !cache.is_run_fenced('zero-len')
	assert cache.epoch == 1
	cache.master_len = saved_len

	// Asymmetric arm (true || false): nil master_mmap with master_len > 0 fails closed.
	cache.close()
	cache.master_len = saved_len
	assert !cache.fence_delete_run_at('after-close', t0 + 20_000)
	assert !cache.is_run_fenced('after-close')
	assert cache.epoch == 1
	cache.master_len = 0
}
