module alloc

pub const default_vmm_page_bytes = u64(2 * 1024 * 1024)
pub const default_vmm_min_reserved_pages = 5
pub const default_vmm_max_reserved_pages = 10

// VmmFaultInjection configures deterministic failure points for two-phase
// multi-layer VMM transaction verification.
pub struct VmmFaultInjection {
pub mut:
	fail_create_at_layer         int = -1
	fail_map_at_layer            int = -1
	fail_rollback_unmap_at_layer int = -1
	fail_rollback_zero_at_layer  int = -1
}

// VmmLayerMapEntry tracks per-layer mapping and damage state during Phase 2.
pub struct VmmLayerMapEntry {
pub mut:
	layer_idx   int
	page_id     int
	phys_handle u64
	attached    bool
	damaged     bool
}

// VmmTxResult reports the outcome of a multi-layer atomic VMM page transaction.
pub struct VmmTxResult {
pub:
	committed          bool
	page_id            int
	required_bytes     u64
	mapped_layers      int
	rolled_back_layers int
	quarantined        bool
	transaction_failed bool
	err_msg            string
}

// VmmAtomicTxPool manages multi-layer VMM page allocations with two-phase
// atomic commit/rollback, quarantine-on-rollback-failure, and two-threshold
// background preallocation hysteresis.
pub struct VmmAtomicTxPool {
pub mut:
	num_layers           int
	page_bytes           u64
	max_pages            int
	budget_limit_bytes   u64
	budget_used_bytes    u64
	zero_page_handle     u64
	next_phys_handle     u64
	free_page_ids        []int
	reserved_page_ids    []int
	reserved_set         map[int]bool
	live_page_handles    map[int][]u64
	quarantined_page_ids map[int]bool
	failed_map_cleanup   []u64
	transaction_failed   bool
	total_creates        u64
	total_unmaps         u64
	total_releases       u64
	min_reserved         int
	max_reserved         int
	prealloc_signals     u64
	faults               VmmFaultInjection
	// backing_pool binds physical capacity to the live ElasticVmmPool. When
	// require_vmm_backing is set, every committed page owns real reserved slabs
	// and allocation fails closed if those reservations cannot be acquired.
	backing_pool         &ElasticVmmPool = unsafe { nil }
	require_vmm_backing  bool
	page_slab_ids        map[int][]int
	damaged_slab_ids     []int
}

// checked_transaction_bytes computes the total physical byte requirement for
// a single multi-layer VMM page transaction with u64 overflow protection.
pub fn checked_transaction_bytes(num_layers int, page_bytes u64) !u64 {
	if num_layers <= 0 {
		return error('num_layers must be > 0')
	}
	if page_bytes == 0 {
		return error('page_bytes must be > 0')
	}
	layers_u64 := u64(num_layers)
	if layers_u64 > (max_u64 / page_bytes) {
		return error('vmm transaction byte size overflow')
	}
	return layers_u64 * page_bytes
}

// new_vmm_atomic_tx_pool constructs a multi-layer VMM transaction pool with
// configurable hysteresis bounds [min_reserved, max_reserved].
pub fn new_vmm_atomic_tx_pool(num_layers int, max_pages int, page_bytes u64, budget_limit_bytes u64, min_reserved int, max_reserved int) !VmmAtomicTxPool {
	req_check := checked_transaction_bytes(num_layers, page_bytes)!
	if req_check == 0 {
		return error('page transaction size must be > 0')
	}
	if max_pages <= 0 {
		return error('max_pages must be > 0')
	}
	if min_reserved < 0 || max_reserved < min_reserved {
		return error('invalid hysteresis bounds: require 0 <= min_reserved <= max_reserved')
	}
	mut free_ids := []int{cap: max_pages}
	for i := max_pages - 1; i >= 0; i-- {
		free_ids << i
	}
	return VmmAtomicTxPool{
		num_layers:           num_layers
		page_bytes:           page_bytes
		max_pages:            max_pages
		budget_limit_bytes:   budget_limit_bytes
		budget_used_bytes:    0
		zero_page_handle:     1
		next_phys_handle:     2
		free_page_ids:        free_ids
		reserved_page_ids:    []int{cap: max_reserved}
		reserved_set:         map[int]bool{}
		live_page_handles:    map[int][]u64{}
		quarantined_page_ids: map[int]bool{}
		failed_map_cleanup:   []u64{}
		page_slab_ids:        map[int][]int{}
		damaged_slab_ids:     []int{}
		transaction_failed:   false
		min_reserved:         min_reserved
		max_reserved:         max_reserved
	}
}

// set_fault_injection configures deterministic fault-injection hooks for testing.
pub fn (mut p VmmAtomicTxPool) set_fault_injection(faults VmmFaultInjection) {
	p.faults = faults
}

fn remove_int_value(mut arr []int, target int) bool {
	for i, v in arr {
		if v == target {
			arr.delete(i)
			return true
		}
	}
	return false
}

// allocate_page_atomic executes a two-phase atomic multi-layer VMM transaction:
// Phase 1 validates overflow, acquires a single atomic budget grant, and stages
// all physical handles before touching any virtual mapping.
// Phase 2 unmaps the shared zero page and maps each layer handle; on failure it
// rolls back attached layers, quarantining the page and retaining damaged handles
// until teardown if rollback itself fails.
pub fn (mut p VmmAtomicTxPool) allocate_page_atomic(page_id int) VmmTxResult {
	if p.transaction_failed {
		return VmmTxResult{
			committed:          false
			page_id:            page_id
			transaction_failed: true
			err_msg:            'pool latched in transaction_failed state'
		}
	}
	if page_id < 0 || page_id >= p.max_pages {
		return VmmTxResult{
			committed: false
			page_id:   page_id
			err_msg:   'page_id out of range'
		}
	}
	if p.is_page_quarantined(page_id) {
		return VmmTxResult{
			committed:   false
			page_id:     page_id
			quarantined: true
			err_msg:     'page_id is quarantined'
		}
	}
	if page_id in p.live_page_handles {
		return VmmTxResult{
			committed: false
			page_id:   page_id
			err_msg:   'page_id already mapped'
		}
	}

	req_bytes := checked_transaction_bytes(p.num_layers, p.page_bytes) or {
		return VmmTxResult{
			committed: false
			page_id:   page_id
			err_msg:   err.msg()
		}
	}
	if p.budget_used_bytes > max_u64 - req_bytes || p.budget_used_bytes + req_bytes > p.budget_limit_bytes {
		return VmmTxResult{
			committed:      false
			page_id:        page_id
			required_bytes: req_bytes
			err_msg:        'budget exceeded'
		}
	}

	// Bind the transaction to real ElasticVmmPool slab reservations when a
	// backing pool is required. A failure here leaves no counters or budget
	// modified and fails closed.
	mut reserved_slabs := []int{}
	if p.require_vmm_backing && p.backing_pool == unsafe { nil } {
		return VmmTxResult{
			committed: false
			page_id:   page_id
			err_msg:   'vmm transaction pool has no real backing pool'
		}
	}
	if p.backing_pool != unsafe { nil } {
		mut bp := unsafe { p.backing_pool }
		if bp.slab_bytes == 0 {
			return VmmTxResult{
				committed: false
				page_id:   page_id
				err_msg:   'backing ElasticVmmPool has zero slab size'
			}
		}
		slabs_needed := int((req_bytes + bp.slab_bytes - 1) / bp.slab_bytes)
		if slabs_needed <= 0 {
			return VmmTxResult{
				committed: false
				page_id:   page_id
				err_msg:   'invalid slab requirement for transaction'
			}
		}
		reserved_slabs = bp.reserve_slabs_exact(slabs_needed) or {
			return VmmTxResult{
				committed: false
				page_id:   page_id
				err_msg:   'backing slab reservation failed: ${err}'
			}
		}
		if reserved_slabs.len != slabs_needed {
			// Defensive: reserve_slabs_exact normally never returns a wrong count.
			for sid in reserved_slabs {
				if !bp.release_slab(sid) {
					eprintln('[vmm_atomic_tx] WARN reservation count rollback release_slab failed sid=${sid}')
				}
			}
			return VmmTxResult{
				committed: false
				page_id:   page_id
				err_msg:   'backing slab reservation returned ${reserved_slabs.len} ids, required ${slabs_needed}'
			}
		}
		reserved_slabs.sort()
	}

	// Phase 1: Acquire atomic budget grant and stage all physical handles.
	p.budget_used_bytes += req_bytes
	mut staged := []u64{cap: p.num_layers}
	for layer in 0 .. p.num_layers {
		if p.faults.fail_create_at_layer == layer {
			// Zero VA mutation occurred; release all staged handles and refund budget.
			p.total_releases += u64(staged.len)
			p.budget_used_bytes -= req_bytes
			if p.backing_pool != unsafe { nil } && reserved_slabs.len > 0 {
				mut bp := unsafe { p.backing_pool }
				for sid in reserved_slabs {
					if !bp.release_slab(sid) {
						eprintln('[vmm_atomic_tx] WARN phase1 rollback release_slab failed sid=${sid}')
					}
				}
			}
			return VmmTxResult{
				committed:      false
				page_id:        page_id
				required_bytes: req_bytes
				err_msg:        'phase 1 physical create failed at layer ${layer}'
			}
		}
		h := p.next_phys_handle
		p.next_phys_handle++
		p.total_creates++
		staged << h
	}

	// Phase 2: Map staged physical handles across every layer.
	mut entries := []VmmLayerMapEntry{cap: p.num_layers}
	for layer in 0 .. p.num_layers {
		entries << VmmLayerMapEntry{
			layer_idx:   layer
			page_id:     page_id
			phys_handle: staged[layer]
			attached:    false
			damaged:     false
		}
	}

	mut mapped_count := 0
	for layer in 0 .. p.num_layers {
		if p.faults.fail_map_at_layer == layer {
			// Roll back attached layers [0 .. layer) and release unmapped staged handles [layer .. num_layers).
			mut rolled_back := 0
			mut rollback_failed := false
			mut retained_layers := 0

			for u := layer; u < p.num_layers; u++ {
				p.total_releases++
			}
			max_cleanup := p.max_pages * p.num_layers
			for k := layer - 1; k >= 0; k-- {
				unmap_fail := p.faults.fail_rollback_unmap_at_layer == k
				zero_fail := p.faults.fail_rollback_zero_at_layer == k
				if unmap_fail || zero_fail {
					entries[k].damaged = true
				} else {
					entries[k].attached = false
					p.total_unmaps++
					p.total_releases++
					rolled_back++
				}
			}
			for entry in entries {
				if !entry.damaged {
					continue
				}
				if p.failed_map_cleanup.len < max_cleanup {
					p.failed_map_cleanup << entry.phys_handle
				} else {
					eprintln('[vmm_atomic_tx] WARN: failed_map_cleanup reached cap=${max_cleanup}')
				}
				retained_layers++
				rollback_failed = true
			}

			if rollback_failed {
				if p.quarantined_page_ids.len < p.max_pages {
					p.quarantined_page_ids[page_id] = true
				}
				if !remove_int_value(mut p.free_page_ids, page_id) {
					// Page may already have been removed; quarantine is still authoritative.
				}
				if remove_int_value(mut p.reserved_page_ids, page_id) {
					p.reserved_set.delete(page_id)
				}
				// Retain the backing slab reservations for damaged mappings
				// until close(); they must never be reissued.
				for sid in reserved_slabs {
					if p.damaged_slab_ids.len < max_cleanup {
						p.damaged_slab_ids << sid
					} else {
						eprintln('[vmm_atomic_tx] WARN: damaged_slab_ids reached cap=${max_cleanup}')
					}
				}
				p.transaction_failed = true
				// Refund only cleanly released layers; damaged handles remain charged until close().
				clean_layers := p.num_layers - retained_layers
				p.budget_used_bytes -= u64(clean_layers) * p.page_bytes
				return VmmTxResult{
					committed:          false
					page_id:            page_id
					required_bytes:     req_bytes
					mapped_layers:      mapped_count
					rolled_back_layers: rolled_back
					quarantined:        true
					transaction_failed: true
					err_msg:            'phase 2 map failed at layer ${layer} and rollback failed'
				}
			}

			// Clean rollback: refund full transaction budget and release backing slabs.
			if p.backing_pool != unsafe { nil } && reserved_slabs.len > 0 {
				mut bp := unsafe { p.backing_pool }
				for sid in reserved_slabs {
					if !bp.release_slab(sid) {
						eprintln('[vmm_atomic_tx] WARN map-rollback release_slab failed sid=${sid}')
					}
				}
			}
			p.budget_used_bytes -= req_bytes
			return VmmTxResult{
				committed:          false
				page_id:            page_id
				required_bytes:     req_bytes
				mapped_layers:      mapped_count
				rolled_back_layers: rolled_back
				quarantined:        false
				transaction_failed: false
				err_msg:            'phase 2 map failed at layer ${layer}; rolled back cleanly'
			}
		}
		entries[layer].attached = true
		mapped_count++
	}

	if !remove_int_value(mut p.free_page_ids, page_id) {
		eprintln('[vmm_atomic_tx] WARN committed page ${page_id} absent from free_page_ids')
	}
	p.live_page_handles[page_id] = staged
	if reserved_slabs.len > 0 {
		p.page_slab_ids[page_id] = reserved_slabs
	}
	return VmmTxResult{
		committed:      true
		page_id:        page_id
		required_bytes: req_bytes
		mapped_layers:  mapped_count
	}
}

// is_page_quarantined reports whether page_id was permanently quarantined due to
// a rollback failure.
pub fn (p &VmmAtomicTxPool) is_page_quarantined(page_id int) bool {
	return p.quarantined_page_ids[page_id]
}

// retained_cleanup_count returns the number of damaged physical handles held
// until pool teardown.
pub fn (p &VmmAtomicTxPool) retained_cleanup_count() int {
	return p.failed_map_cleanup.len
}

// prealloc_background_step fills the reserved page pool up to max_reserved
// outside the critical allocation path.
pub fn (mut p VmmAtomicTxPool) prealloc_background_step() int {
	if p.transaction_failed {
		return 0
	}
	mut added := 0
	for p.reserved_page_ids.len < p.max_reserved && p.free_page_ids.len > 0 {
		pid := p.free_page_ids[p.free_page_ids.len - 1]
		if p.is_page_quarantined(pid) {
			dropped := p.free_page_ids.pop()
			if dropped < 0 {
				break
			}
			continue
		}
		res := p.allocate_page_atomic(pid)
		if !res.committed {
			break
		}
		p.reserved_page_ids << pid
		p.reserved_set[pid] = true
		added++
	}
	return added
}

// fast_alloc_page pops a physically backed page from the reserved hysteresis
// pool in O(1) without issuing VMM calls, signaling background preallocation
// when reserved depth drops below min_reserved.
pub fn (mut p VmmAtomicTxPool) fast_alloc_page() !int {
	if p.transaction_failed {
		return error('pool latched in transaction_failed state')
	}
	if p.reserved_page_ids.len > 0 {
		pid := p.reserved_page_ids.pop()
		p.reserved_set.delete(pid)
		if p.reserved_page_ids.len < p.min_reserved {
			p.prealloc_signals++
		}
		return pid
	}
	// Cold fallback when reserved pool is empty.
	p.prealloc_signals++
	for p.free_page_ids.len > 0 {
		pid := p.free_page_ids[p.free_page_ids.len - 1]
		if p.is_page_quarantined(pid) {
			dropped := p.free_page_ids.pop()
			if dropped < 0 {
				break
			}
			continue
		}
		res := p.allocate_page_atomic(pid)
		if !res.committed {
			return error(res.err_msg)
		}
		return pid
	}
	return error('no free pages available')
}

// fast_free_page returns a live page to the reserved hysteresis pool without
// unmapping when reserved.len < max_reserved. Returns true only when the page
// was physically unmapped and released back to free_page_ids.
pub fn (mut p VmmAtomicTxPool) fast_free_page(page_id int) !bool {
	if p.is_page_quarantined(page_id) {
		return error('cannot free quarantined page')
	}
	if page_id !in p.live_page_handles {
		return error('page_id is not live')
	}
	if p.reserved_set[page_id] {
		return error('page_id ${page_id} is already reserved')
	}
	if p.reserved_page_ids.len < p.max_reserved {
		p.reserved_page_ids << page_id
		p.reserved_set[page_id] = true
		return false
	}
	// Reserved pool at upper hysteresis watermark: unmap and release handles.
	handles := p.live_page_handles[page_id]
	p.live_page_handles.delete(page_id)
	p.total_unmaps += u64(handles.len)
	p.total_releases += u64(handles.len)
	req := u64(handles.len) * p.page_bytes
	if p.budget_used_bytes >= req {
		p.budget_used_bytes -= req
	} else {
		p.budget_used_bytes = 0
	}
	if slab_ids := p.page_slab_ids[page_id] {
		if p.backing_pool != unsafe { nil } {
			mut bp := unsafe { p.backing_pool }
			for sid in slab_ids {
				if !bp.release_slab(sid) {
					eprintln('[vmm_atomic_tx] WARN release_slab failed pid=${page_id} sid=${sid}')
				}
			}
		}
		p.page_slab_ids.delete(page_id)
	}
	p.free_page_ids << page_id
	return true
}

// close releases all live physical handles and any retained damaged handles
// held from failed rollbacks, returning the total number of handles released.
pub fn (mut p VmmAtomicTxPool) close() int {
	mut released := 0
	for _, handles in p.live_page_handles {
		p.total_unmaps += u64(handles.len)
		p.total_releases += u64(handles.len)
		released += handles.len
	}
	p.live_page_handles.clear()
	p.reserved_page_ids.clear()
	p.reserved_set.clear()
	p.quarantined_page_ids.clear()
	if p.backing_pool != unsafe { nil } {
		mut bp := unsafe { p.backing_pool }
		for _, slab_ids in p.page_slab_ids {
			for sid in slab_ids {
				if !bp.release_slab(sid) {
					eprintln('[vmm_atomic_tx] WARN close release_slab failed sid=${sid}')
				}
			}
		}
		for sid in p.damaged_slab_ids {
			if !bp.release_slab(sid) {
				eprintln('[vmm_atomic_tx] WARN close damaged release_slab failed sid=${sid}')
			}
		}
	}
	p.page_slab_ids.clear()
	p.damaged_slab_ids.clear()

	if p.retained_cleanup_count() > 0 {
		p.total_releases += u64(p.failed_map_cleanup.len)
		released += p.failed_map_cleanup.len
		p.failed_map_cleanup.clear()
	}
	p.budget_used_bytes = 0
	return released
}

// VmmPageBlockRange represents the half-open range [start_block, end_block) of
// logical KV blocks strictly contained within physical VMM page page_id.
pub struct VmmPageBlockRange {
pub:
	page_id     int
	start_block u64
	end_block   u64
}

// vmm_page_block_range computes the exact logical block ownership interval
// [ceil(p * S_page / S_block), floor((p + 1) * S_page / S_block)) so that no
// block straddling a VMM page boundary is claimed by multiple pages.
pub fn vmm_page_block_range(page_id int, page_bytes u64, block_mem_bytes u64) !VmmPageBlockRange {
	if page_id < 0 {
		return error('page_id must be >= 0')
	}
	if page_bytes == 0 || block_mem_bytes == 0 {
		return error('page_bytes and block_mem_bytes must be > 0')
	}
	if block_mem_bytes > page_bytes {
		return error('block_mem_bytes cannot exceed page_bytes')
	}
	p_u64 := u64(page_id)
	if p_u64 > max_u64 - 1 || (p_u64 + 1) > max_u64 / page_bytes {
		return error('vmm page byte range overflow')
	}
	page_start := p_u64 * page_bytes
	page_end := (p_u64 + 1) * page_bytes
	block_pad := block_mem_bytes - 1
	if page_start > max_u64 - block_pad {
		return error('vmm page start_block overflow')
	}
	start_block := (page_start + block_pad) / block_mem_bytes
	end_block := page_end / block_mem_bytes
	return VmmPageBlockRange{
		page_id:     page_id
		start_block: start_block
		end_block:   end_block
	}
}

// vmm_page_is_reclaimable returns true iff the page owns at least one complete
// logical block and every owned block in [start_block, end_block) is free.
pub fn vmm_page_is_reclaimable(range VmmPageBlockRange, free_blocks map[u64]bool) bool {
	if range.end_block <= range.start_block {
		return false
	}
	for b := range.start_block; b < range.end_block; b++ {
		if !free_blocks[b] {
			return false
		}
	}
	return true
}

// KvBatchCopyOp represents a single KV row copy src -> dst in a parallel
// speculative accept scatter dispatch.
pub struct KvBatchCopyOp {
pub:
	src int
	dst int
}

// KvBatchCopyPlan holds the deduplicated, race-free copy list produced for a
// speculative batch accept.
pub struct KvBatchCopyPlan {
pub:
	ops                    []KvBatchCopyOp
	dead_copies_eliminated int
	self_copies_eliminated int
	next_ctx_len           int
}

// verify_kv_copy_raw_aliasing verifies the single-dispatch RAW aliasing fold
// invariant: no copy reads a row written by an earlier copy in the same batch,
// i.e., for every k, ops[k].src >= max_{i < k}(ops[i].dst + 1).
pub fn verify_kv_copy_raw_aliasing(ops []KvBatchCopyOp) bool {
	mut has_prev := false
	mut max_written_plus_one := 0
	for op in ops {
		if has_prev && op.src < max_written_plus_one {
			return false
		}
		candidate := op.dst + 1
		if !has_prev || candidate > max_written_plus_one {
			max_written_plus_one = candidate
			has_prev = true
		}
	}
	return true
}

// verify_kv_copy_unique_destinations verifies that no two copy operations in a
// parallel scatter dispatch target the same destination slot.
pub fn verify_kv_copy_unique_destinations(ops []KvBatchCopyOp) bool {
	mut seen := map[int]bool{}
	for op in ops {
		if seen[op.dst] {
			return false
		}
		seen[op.dst] = true
	}
	return true
}

// plan_speculative_kv_accept builds a race-free parallel scatter plan for
// accepted speculative draft indices, eliminating overwritten circular-ring
// dead copies (index + ring_capacity < count) and no-op self copies, and
// asserting both unique destinations and the single-dispatch RAW invariant.
pub fn plan_speculative_kv_accept(accepted_indices []int, ctx_len int, suffix_base int, ring_capacity int) !KvBatchCopyPlan {
	if ctx_len < 0 || suffix_base < 0 || ring_capacity < 0 {
		return error('ctx_len, suffix_base, and ring_capacity must be >= 0')
	}
	for i, idx in accepted_indices {
		if idx < 0 {
			return error('accepted_indices must be non-negative')
		}
		if i > 0 && idx <= accepted_indices[i - 1] {
			return error('accepted_indices must be strictly increasing')
		}
	}
	count := accepted_indices.len
	mut ops := []KvBatchCopyOp{cap: count}
	mut dead_eliminated := 0
	mut self_eliminated := 0

	for j in 0 .. count {
		if ring_capacity > 0 && j + ring_capacity < count {
			dead_eliminated++
			continue
		}
		src := suffix_base + accepted_indices[j]
		dst := if ring_capacity > 0 {
			(ctx_len + j) % ring_capacity
		} else {
			ctx_len + j
		}
		if src == dst {
			self_eliminated++
			continue
		}
		ops << KvBatchCopyOp{
			src: src
			dst: dst
		}
	}

	if !verify_kv_copy_unique_destinations(ops) {
		return error('speculative kv accept plan has duplicate destination slots')
	}
	if !verify_kv_copy_raw_aliasing(ops) {
		return error('speculative kv accept plan violates single-dispatch RAW aliasing invariant')
	}
	return KvBatchCopyPlan{
		ops:                    ops
		dead_copies_eliminated: dead_eliminated
		self_copies_eliminated: self_eliminated
		next_ctx_len:           ctx_len + count
	}
}

pub struct VmmMultiPoolAllocEntry {
pub:
	pool_idx     int
	page_id      int
	from_reserve bool
}

pub struct VmmMultiPoolTxResult {
pub:
	committed               bool
	failed_pool_idx         int = -1
	allocated_pages         []VmmMultiPoolAllocEntry
	rolled_back_pages       int
	recovered_reserve_pages int
	leaked_pages            int
	err_msg                 string
}

// vmm_multipool_allocate_atomic coordinates an all-or-nothing page allocation
// across multiple VMM pools. If any pool fails partway through, all previously
// allocated pages across every pool are rolled back in reverse order, reserve
// capacity is recovered, and exact leak accounting is reported.
pub fn vmm_multipool_allocate_atomic(mut pools []VmmAtomicTxPool, pages_per_pool []int) VmmMultiPoolTxResult {
	if pools.len == 0 || pools.len != pages_per_pool.len {
		return VmmMultiPoolTxResult{
			committed: false
			err_msg:   'pools and pages_per_pool must be non-empty and equal length'
		}
	}
	mut initial_in_use := []int{len: pools.len}
	mut initial_reserved := []int{len: pools.len}
	for i in 0 .. pools.len {
		if pages_per_pool[i] < 0 {
			return VmmMultiPoolTxResult{
				committed:       false
				failed_pool_idx: i
				err_msg:         'pages_per_pool must be non-negative'
			}
		}
		initial_reserved[i] = pools[i].reserved_page_ids.len
		initial_in_use[i] = pools[i].live_page_handles.len - pools[i].reserved_page_ids.len
	}

	mut allocated := []VmmMultiPoolAllocEntry{}
	for pool_idx in 0 .. pools.len {
		need := pages_per_pool[pool_idx]
		for _ in 0 .. need {
			from_reserve := pools[pool_idx].reserved_page_ids.len > 0
			pid := pools[pool_idx].fast_alloc_page() or {
				alloc_err := err.msg()
				mut rolled_back := 0
				mut recovered_reserve := 0
				for k := allocated.len - 1; k >= 0; k-- {
					entry := allocated[k]
					unmapped := pools[entry.pool_idx].fast_free_page(entry.page_id) or {
						eprintln('[vmm_atomic_tx] rollback fast_free_page failed pool=${entry.pool_idx} page=${entry.page_id}: ${err.msg()}')
						continue
					}
					rolled_back++
					if !unmapped {
						recovered_reserve++
					}
				}
				// Recover reserve capacity on any pool that dipped below its pre-tx reserve depth.
				for i in 0 .. pools.len {
					if pools[i].reserved_page_ids.len < initial_reserved[i] {
						recovered_reserve += pools[i].prealloc_background_step()
					}
				}
				mut leaked := 0
				for i in 0 .. pools.len {
					final_in_use := pools[i].live_page_handles.len - pools[i].reserved_page_ids.len
					if final_in_use > initial_in_use[i] {
						leaked += final_in_use - initial_in_use[i]
					}
				}
				return VmmMultiPoolTxResult{
					committed:               false
					failed_pool_idx:         pool_idx
					allocated_pages:         []VmmMultiPoolAllocEntry{}
					rolled_back_pages:       rolled_back
					recovered_reserve_pages: recovered_reserve
					leaked_pages:            leaked
					err_msg:                 'pool ${pool_idx} allocation failed: ${alloc_err}'
				}
			}
			allocated << VmmMultiPoolAllocEntry{
				pool_idx:     pool_idx
				page_id:      pid
				from_reserve: from_reserve
			}
		}
	}

	return VmmMultiPoolTxResult{
		committed:       true
		failed_pool_idx: -1
		allocated_pages: allocated
	}
}
