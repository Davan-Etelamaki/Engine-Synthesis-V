// Scope: Package-local host unit tests for VmmAtomicTxPool Phase-2 rollback damage retention.
// Targets: VmmAtomicTxPool.allocate_page_atomic, VmmLayerMapEntry.damaged, retained_cleanup_count, close.
// Invariants: clean rollback retains 0 damaged handles and refunds full budget; unmap/zero rollback failures retain only damaged handles until close().
module alloc

fn test_vmm_atomic_tx_clean_rollback_retains_zero_damaged_handles() {
	page_sz := default_vmm_page_bytes
	num_layers := 6
	tx_bytes := checked_transaction_bytes(num_layers, page_sz) or { panic(err) }
	mut pool := new_vmm_atomic_tx_pool(num_layers, 8, page_sz, u64(8) * tx_bytes, 0, 0) or {
		panic(err)
	}
	defer {
		_ = pool.close()
	}
	pool.set_fault_injection(VmmFaultInjection{
		fail_map_at_layer: 4
	})
	r_clean := pool.allocate_page_atomic(0)
	assert !r_clean.committed
	assert !r_clean.quarantined
	assert !r_clean.transaction_failed
	assert !pool.transaction_failed
	assert !pool.is_page_quarantined(0)
	assert r_clean.rolled_back_layers == 4
	assert pool.retained_cleanup_count() == 0
	assert pool.budget_used_bytes == 0

	pool.set_fault_injection(VmmFaultInjection{})
	r_ok := pool.allocate_page_atomic(0)
	assert r_ok.committed
	assert r_ok.mapped_layers == num_layers
	assert pool.budget_used_bytes == tx_bytes
	assert pool.retained_cleanup_count() == 0
}

fn test_vmm_atomic_tx_damaged_rollback_retains_only_damaged_handle() {
	page_sz := default_vmm_page_bytes
	num_layers := 8
	tx_bytes := checked_transaction_bytes(num_layers, page_sz) or { panic(err) }
	mut pool := new_vmm_atomic_tx_pool(num_layers, 8, page_sz, u64(8) * tx_bytes, 0, 0) or {
		panic(err)
	}
	r_ok := pool.allocate_page_atomic(0)
	assert r_ok.committed
	assert r_ok.mapped_layers == num_layers
	assert pool.budget_used_bytes == tx_bytes

	// Kills `!entry.damaged -> entry.damaged` (would retain 7 clean entries instead of 1 damaged entry).
	pool.set_fault_injection(VmmFaultInjection{
		fail_map_at_layer:            4
		fail_rollback_unmap_at_layer: 3
	})
	r_dmg := pool.allocate_page_atomic(1)
	assert !r_dmg.committed
	assert r_dmg.quarantined
	assert r_dmg.transaction_failed
	assert pool.transaction_failed
	assert pool.is_page_quarantined(1)
	assert r_dmg.rolled_back_layers == 3
	assert pool.retained_cleanup_count() == 1
	assert pool.budget_used_bytes == tx_bytes + page_sz

	released := pool.close()
	assert released == num_layers + 1
	assert pool.retained_cleanup_count() == 0
	assert pool.budget_used_bytes == 0

	// Asymmetric zero-page rollback failure kills `unmap_fail || zero_fail -> &&`.
	mut pool_zero := new_vmm_atomic_tx_pool(4, 4, page_sz, u64(4) * checked_transaction_bytes(4,
		page_sz) or { panic(err) }, 0, 0) or { panic(err) }
	pool_zero.set_fault_injection(VmmFaultInjection{
		fail_map_at_layer:           3
		fail_rollback_zero_at_layer: 1
	})
	r_zero := pool_zero.allocate_page_atomic(0)
	assert !r_zero.committed
	assert r_zero.quarantined
	assert r_zero.rolled_back_layers == 2
	assert pool_zero.retained_cleanup_count() == 1
	assert pool_zero.close() == 1
	assert pool_zero.retained_cleanup_count() == 0
}
