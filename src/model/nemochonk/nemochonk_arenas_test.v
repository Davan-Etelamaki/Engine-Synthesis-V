// Scope: Unit tests for NemoChonk scratch arena slot resolution, resize rollback, and bounded DSA page caching.
// Targets: resolve_nemochonk_max_slots, ensure_nc_scratch, resize_nemochonk_slots, commit_resize_io_bufs, nc_stage_gdp_slots_with, nc_alloc_ptr_table_group_with, store_nc_dsa_page_cache_bounded.
// Invariants: Failed multi-slot or ptr-table growth rolls back all staged pointers with zero leaks or double-frees; DSA page cache strictly enforces byte cap, LRU order, tie-break, and drift reset.
module nemochonk

import config
import loader.manifest
import loader.runtime
import model.qwen4.infra

fn test_resolve_nemochonk_max_slots_boundaries() {
	assert resolve_nemochonk_max_slots(0, 0) == 16
	assert resolve_nemochonk_max_slots(-1, 0) == 16
	assert resolve_nemochonk_max_slots(0, -4) == 16
	assert resolve_nemochonk_max_slots(0, 1) == 1
	assert resolve_nemochonk_max_slots(0, 64) == 64
	assert resolve_nemochonk_max_slots(1, 64) == 1
	assert resolve_nemochonk_max_slots(8, 64) == 8
}

fn make_prepopulated_nc_model() NemoChonkEngine {
	return NemoChonkEngine{
		active_arch:  infra.ArchFamilyDescriptor{
			family: .nemochonk
		}
		manifest:     manifest.ModelManifest{
			cfg: manifest.ModelConfig{
				hidden_size: 256
				vocab_size:  1024
			}
		}
		cfg:          config.RuntimeConfig{
			max_batch_size: 2
			max_seq_len:    512
		}
		device_arena: &runtime.DeviceArena{
			dry_run: true
		}
		nc:           NemoChonkRuntimeState{
			gdp:     NcGdpState{
				max_slots: 2
			}
			slots:   NcSlotsState{
				verify_hidden_staging_f16: unsafe { voidptr(u64(0x1015)) }
			}
			scratch: NcScratchState{
				scratch_rows_cap: 4
				wide_res_state:   unsafe { voidptr(u64(0x1001)) }
				moe_scalar_w_buf: unsafe { &f32(voidptr(u64(0x1002))) }
				logits_f16_buf:   unsafe { voidptr(u64(0x1003)) }
				logits_f32_buf:   unsafe { &f32(voidptr(u64(0x1004))) }
				mtp_e_buf:        unsafe { voidptr(u64(0x1010)) }
				mtp_h_buf:        unsafe { voidptr(u64(0x1011)) }
				mtp_cat_buf:      unsafe { voidptr(u64(0x1012)) }
				mtp_proj_buf:     unsafe { voidptr(u64(0x1013)) }
				last_hidden_f16:  unsafe { voidptr(u64(0x1014)) }
			}
			io:      NcIoState{
				d_pos:             unsafe { &i32(voidptr(u64(0x1005))) }
				d_slot_ids:        unsafe { &i32(voidptr(u64(0x1006))) }
				d_positions:       unsafe { &i32(voidptr(u64(0x1007))) }
				h_pinned_meta:     unsafe { &i32(voidptr(u64(0x1008))) }
				h_pinned_out:      unsafe { &i32(voidptr(u64(0x1009))) }
				h_pinned_mtp_toks: unsafe { &i32(voidptr(u64(0x100a))) }
				d_mtp_out_ids:     unsafe { &i32(voidptr(u64(0x100b))) }
				h_pinned_mtp_meta: unsafe { &i32(voidptr(u64(0x100c))) }
				h_pinned_mtp_out:  unsafe { &i32(voidptr(u64(0x100d))) }
			}
			feat:    NcFeatureState{
				d_mtp_sl_vals: unsafe { &f32(voidptr(u64(0x100e))) }
				d_mtp_sl_ids:  unsafe { &i32(voidptr(u64(0x100f))) }
			}
		}
	}
}

fn test_ensure_nc_scratch_d_positions_nil_guard() {
	// 1. All persistent buffers populated and scratch_rows_cap >= rows: fast-path returns ok.
	mut m_ok := make_prepopulated_nc_model()
	m_ok.ensure_nc_scratch(1) or { panic('expected pre-populated ensure_nc_scratch to succeed: ${err}') }
	assert m_ok.nc.dsa.dsa_kv_lens.len == 2
	assert voidptr(m_ok.nc.io.d_positions) == unsafe { voidptr(u64(0x1007)) }

	// 2. When d_positions is nil on host without CUDA, ensure_nc_scratch must attempt allocation and fail.
	mut m_nil := make_prepopulated_nc_model()
	m_nil.nc.io.d_positions = unsafe { nil }
	mut failed := false
	m_nil.ensure_nc_scratch(1) or { failed = true }
	assert failed, 'expected ensure_nc_scratch to attempt device allocation when d_positions is nil'
}

fn test_resize_nemochonk_slots_bidirectional_grow_and_shrink_respects_live_slots() {
	mut m := make_prepopulated_nc_model()
	m.resize_nemochonk_slots(12) or { panic('grow 2 -> 12 failed: ${err}') }
	assert m.nc.gdp.max_slots == 12
	assert m.nc.dsa.dsa_kv_lens.len == 12
	assert m.nc.dsa.dsa_k_cache.len == 12

	// Mark slot 5 as live (holding KV tokens); shrinking to 3 must stop at 6.
	m.nc.dsa.dsa_kv_lens[5] = 42
	m.resize_nemochonk_slots(3) or { panic('shrink 12 -> 3 with live slot 5 failed: ${err}') }
	assert m.nc.gdp.max_slots == 6
	assert m.nc.dsa.dsa_kv_lens.len == 6
	assert m.nc.dsa.dsa_kv_lens[5] == 42

	// Once slot 5 is cleared, shrinking to 4 succeeds cleanly via both resize_nemochonk_slots and shrink_nemochonk_slots.
	m.nc.dsa.dsa_kv_lens[5] = 0
	m.resize_nemochonk_slots(4) or { panic('shrink 6 -> 4 failed: ${err}') }
	assert m.nc.gdp.max_slots == 4
	assert m.nc.dsa.dsa_kv_lens.len == 4
	assert m.nc.dsa.dsa_k_cache.len == 4
	assert m.cfg.max_batch_size == 4

	// Direct shrink_nemochonk_slots and clamp_nemochonk_boot_slots coverage.
	shrunk := m.shrink_nemochonk_slots(2) or { panic('shrink_nemochonk_slots 4 -> 2 failed: ${err}') }
	assert shrunk == 2
	assert m.nc.gdp.max_slots == 2
	m.resize_nemochonk_slots(10) or { panic('grow 2 -> 10 failed: ${err}') }
	m.cfg.max_batch_size = 10
	clamped := m.clamp_nemochonk_boot_slots(6) or { panic('clamp_nemochonk_boot_slots 10 -> 6 failed: ${err}') }
	assert clamped == 6
	assert m.nc.gdp.max_slots == 6
	assert m.cfg.max_batch_size == 6
}

@[heap]
struct TestGdpAllocTracker {
mut:
	next_addr       u64 = 0x20000
	alloc_calls     int
	fail_alloc_call int = -1
	memset_calls    int
	fail_memset_at  int = -1
	alloc_sizes     map[u64]u64
	freed_addrs     []u64
	freed_set       map[u64]bool
	double_frees    int
	live_bytes      u64
}

fn (mut tr TestGdpAllocTracker) record_free(p voidptr) {
	addr := u64(p)
	if tr.freed_set[addr] {
		tr.double_frees++
	}
	tr.freed_set[addr] = true
	if sz := tr.alloc_sizes[addr] {
		tr.live_bytes -= sz
		tr.alloc_sizes.delete(addr)
	}
	tr.freed_addrs << addr
}

fn test_store_nc_dsa_page_cache_bounded_caps() {
	mut m := make_prepopulated_nc_model()
	m.nc.dsa.dsa_cache_max_bytes = 100

	// 1. Oversized single entry (> limit) is rejected without inserting or bumping dsa_cache_bytes.
	m.store_nc_dsa_page_cache_bounded(1, []u8{len: 120, init: u8(1)}, []int{})
	assert m.nc.dsa.dsa_page_cache.len == 0
	assert m.nc.dsa.dsa_cache_bytes == 0

	// 2. Normal insert fits within limit.
	m.store_nc_dsa_page_cache_bounded(10, []u8{len: 60, init: u8(2)}, []int{})
	assert m.nc.dsa.dsa_page_cache.len == 1
	assert m.nc.dsa.dsa_cache_bytes == 60

	// 3. Oversized entry does not evict existing valid entry or exceed limit.
	m.store_nc_dsa_page_cache_bounded(11, []u8{len: 101, init: u8(3)}, []int{})
	assert 10 in m.nc.dsa.dsa_page_cache
	assert 11 !in m.nc.dsa.dsa_page_cache
	assert m.nc.dsa.dsa_cache_bytes == 60

	// 4. When all existing entries are protected (victim < 0), reject without exceeding limit.
	m.store_nc_dsa_page_cache_bounded(12, []u8{len: 50, init: u8(4)}, [10])
	assert 10 in m.nc.dsa.dsa_page_cache
	assert 12 !in m.nc.dsa.dsa_page_cache
	assert m.nc.dsa.dsa_cache_bytes == 60

	// 5. Replacing an existing entry with an oversized payload removes stale entry without exceeding limit.
	m.store_nc_dsa_page_cache_bounded(10, []u8{len: 150, init: u8(5)}, []int{})
	assert 10 !in m.nc.dsa.dsa_page_cache
	assert m.nc.dsa.dsa_cache_bytes == 0

	// 6. Unprotected victims (>= 2): evicts strictly oldest seq first.
	m.store_nc_dsa_page_cache_bounded(20, []u8{len: 40, init: u8(6)}, []int{})
	m.store_nc_dsa_page_cache_bounded(21, []u8{len: 40, init: u8(7)}, []int{})
	m.store_nc_dsa_page_cache_bounded(22, []u8{len: 40, init: u8(8)}, []int{})
	assert 20 !in m.nc.dsa.dsa_page_cache
	assert 21 in m.nc.dsa.dsa_page_cache
	assert 22 in m.nc.dsa.dsa_page_cache
	assert m.nc.dsa.dsa_cache_bytes == 80

	// 7. Equal seq tie-break: smaller pid (21) is evicted before larger pid (22).
	m.nc.dsa.dsa_cache_lru[21] = 999
	m.nc.dsa.dsa_cache_lru[22] = 999
	m.store_nc_dsa_page_cache_bounded(23, []u8{len: 40, init: u8(9)}, []int{})
	assert 21 !in m.nc.dsa.dsa_page_cache
	assert 22 in m.nc.dsa.dsa_page_cache
	assert 23 in m.nc.dsa.dsa_page_cache
	assert m.nc.dsa.dsa_cache_bytes == 80

	// 8. Drifted dsa_cache_bytes on empty map is reset cleanly before accepting a valid entry.
	m.nc.dsa.dsa_page_cache = map[int][]u8{}
	m.nc.dsa.dsa_cache_lru = map[int]u64{}
	m.nc.dsa.dsa_cache_bytes = 9999
	m.store_nc_dsa_page_cache_bounded(30, []u8{len: 30, init: u8(10)}, []int{})
	assert 30 in m.nc.dsa.dsa_page_cache
	assert m.nc.dsa.dsa_cache_bytes == 30
}

fn test_resize_nemochonk_slots_staged_rollback_zero_leaks() {
	// Per slot with n_gdp=2: 1 ssm_slab + 2*(cq+ck+cv) = 7 malloc calls, 7 memset calls.
	// Failing on alloc call 10 hits slot k = old_len + 1 (conv_v of layer 0 in second staged slot).
	mut m := make_prepopulated_nc_model()
	seed_ptr := unsafe { voidptr(u64(0x1111)) }
	seed_f32 := unsafe { &f32(voidptr(u64(0x1222))) }
	m.nc.weights.owned_dev_ptrs = [seed_ptr]
	m.nc.gdp.gdp_conv_q = [[seed_ptr, seed_ptr], [seed_ptr, seed_ptr]]
	m.nc.gdp.gdp_conv_k = [[seed_ptr, seed_ptr], [seed_ptr, seed_ptr]]
	m.nc.gdp.gdp_conv_v = [[seed_ptr, seed_ptr], [seed_ptr, seed_ptr]]
	m.nc.gdp.gdp_ssm_state = [[seed_f32, seed_f32], [seed_f32, seed_f32]]

	mut tr := &TestGdpAllocTracker{
		fail_alloc_call: 10
		alloc_sizes:     map[u64]u64{}
		freed_set:       map[u64]bool{}
	}
	mut failed_alloc := false
	_ = m.nc_stage_gdp_slots_with(3, 2, 128, 16, 24, 32, fn [mut tr] (bytes u64) !voidptr {
		call_idx := tr.alloc_calls
		tr.alloc_calls++
		if call_idx == tr.fail_alloc_call {
			return error('injected OOM at alloc call ${call_idx}')
		}
		addr := tr.next_addr
		tr.next_addr += 0x1000
		tr.alloc_sizes[addr] = bytes
		tr.live_bytes += bytes
		return unsafe { voidptr(addr) }
	}, fn [mut tr] (_ voidptr, _ int, _ u64) int {
		tr.memset_calls++
		return 0
	}, fn [mut tr] (p voidptr) {
		tr.record_free(p)
	}) or {
		failed_alloc = true
		[]NcStagedGdpSlot{}
	}
	assert failed_alloc, 'expected injected OOM failure on slot k > old_len'
	assert tr.freed_addrs.len == 10
	assert tr.double_frees == 0
	assert tr.live_bytes == 0
	assert tr.alloc_sizes.len == 0
	assert m.nc.weights.owned_dev_ptrs.len == 1
	assert m.nc.gdp.gdp_ssm_state.len == 2
	assert m.nc.gdp.gdp_conv_q.len == 2
	assert m.nc.gdp.gdp_conv_k.len == 2
	assert m.nc.gdp.gdp_conv_v.len == 2

	// Memset failure on slot k = old_len + 1 (idx 9 = slot 1 layer 0 conv_k -> 11 allocs live) rolls back with zero leaks or double-frees.
	mut tr_ms := &TestGdpAllocTracker{
		fail_memset_at: 9
		alloc_sizes:    map[u64]u64{}
		freed_set:      map[u64]bool{}
	}
	mut failed_ms := false
	_ = m.nc_stage_gdp_slots_with(3, 2, 128, 16, 24, 32, fn [mut tr_ms] (bytes u64) !voidptr {
		addr := tr_ms.next_addr
		tr_ms.next_addr += 0x1000
		tr_ms.alloc_sizes[addr] = bytes
		tr_ms.live_bytes += bytes
		return unsafe { voidptr(addr) }
	}, fn [mut tr_ms] (_ voidptr, _ int, _ u64) int {
		idx := tr_ms.memset_calls
		tr_ms.memset_calls++
		return if idx == tr_ms.fail_memset_at { 1 } else { 0 }
	}, fn [mut tr_ms] (p voidptr) {
		tr_ms.record_free(p)
	}) or {
		failed_ms = true
		[]NcStagedGdpSlot{}
	}
	assert failed_ms, 'expected injected memset failure on slot k > old_len'
	assert tr_ms.freed_addrs.len == 11
	assert tr_ms.double_frees == 0
	assert tr_ms.live_bytes == 0
	assert tr_ms.alloc_sizes.len == 0
	assert m.nc.weights.owned_dev_ptrs.len == 1
	assert m.nc.gdp.gdp_ssm_state.len == 2

	// Mid-group ptr-table allocation failure frees all prior tables once and preserves the original error.
	mut tr_tbl := &TestGdpAllocTracker{
		fail_alloc_call: 2
		alloc_sizes:     map[u64]u64{}
		freed_set:       map[u64]bool{}
	}
	mut tbl_err_msg := ''
	dummy := [
		[]voidptr{len: 1, init: unsafe { nil }},
		[]voidptr{len: 1, init: unsafe { nil }},
		[]voidptr{len: 1, init: unsafe { nil }},
		[]voidptr{len: 1, init: unsafe { nil }},
	]
	_ = nc_alloc_ptr_table_group_with(dummy, fn [mut tr_tbl] (_ []voidptr) !&voidptr {
		idx := tr_tbl.alloc_calls
		tr_tbl.alloc_calls++
		if idx == tr_tbl.fail_alloc_call {
			return error('injected ptr table OOM at ${idx}')
		}
		addr := tr_tbl.next_addr
		tr_tbl.next_addr += 0x1000
		tr_tbl.alloc_sizes[addr] = 8
		tr_tbl.live_bytes += 8
		return unsafe { &voidptr(voidptr(addr)) }
	}, fn [mut tr_tbl] (p voidptr) {
		tr_tbl.record_free(p)
	}) or {
		tbl_err_msg = err.msg()
		[]&voidptr{}
	}
	assert tbl_err_msg.contains('injected ptr table OOM at 2')
	assert tr_tbl.freed_addrs.len == 2
	assert tr_tbl.double_frees == 0
	assert tr_tbl.live_bytes == 0
	assert tr_tbl.alloc_sizes.len == 0
}

fn test_commit_resize_io_bufs_swaps_only_when_non_nil() {
	mut m := make_prepopulated_nc_model()
	old_sids := m.nc.io.d_slot_ids
	old_pos := m.nc.io.d_positions
	old_meta := m.nc.io.h_pinned_meta
	old_out := m.nc.io.h_pinned_out
	old_mt := m.nc.io.h_pinned_mtp_toks
	old_logits := m.nc.scratch.logits_f16_buf
	old_lh := m.nc.scratch.last_hidden_f16

	mut tr_dev := &TestGdpAllocTracker{
		alloc_sizes: map[u64]u64{}
		freed_set:   map[u64]bool{}
	}
	mut tr_host := &TestGdpAllocTracker{
		alloc_sizes: map[u64]u64{}
		freed_set:   map[u64]bool{}
	}
	free_dev := fn [mut tr_dev] (p voidptr) {
		tr_dev.record_free(p)
	}
	free_host := fn [mut tr_host] (p voidptr) {
		tr_host.record_free(p)
	}

	// Empty txn preserves every existing pointer and frees nothing.
	m.commit_resize_io_bufs(&NcResizeTxn{}, free_dev, free_host)
	assert voidptr(m.nc.io.d_slot_ids) == voidptr(old_sids)
	assert voidptr(m.nc.io.d_positions) == voidptr(old_pos)
	assert voidptr(m.nc.io.h_pinned_meta) == voidptr(old_meta)
	assert voidptr(m.nc.io.h_pinned_out) == voidptr(old_out)
	assert voidptr(m.nc.io.h_pinned_mtp_toks) == voidptr(old_mt)
	assert m.nc.scratch.logits_f16_buf == old_logits
	assert m.nc.scratch.last_hidden_f16 == old_lh
	assert tr_dev.freed_addrs.len == 0
	assert tr_host.freed_addrs.len == 0

	// Non-nil txn.out swaps h_pinned_out and frees only old_out.
	new_out := unsafe { voidptr(u64(0x9001)) }
	m.commit_resize_io_bufs(&NcResizeTxn{
		out: new_out
	}, free_dev, free_host)
	assert voidptr(m.nc.io.h_pinned_out) == new_out
	assert tr_host.freed_addrs == [u64(voidptr(old_out))]
	assert tr_dev.freed_addrs.len == 0
	assert voidptr(m.nc.io.d_slot_ids) == voidptr(old_sids)
	assert voidptr(m.nc.io.d_positions) == voidptr(old_pos)
	assert voidptr(m.nc.io.h_pinned_meta) == voidptr(old_meta)
	assert voidptr(m.nc.io.h_pinned_mtp_toks) == voidptr(old_mt)
	assert m.nc.scratch.logits_f16_buf == old_logits
	assert m.nc.scratch.last_hidden_f16 == old_lh

	// Populated remaining buffers swap and free each old pointer exactly once.
	new_sids := unsafe { voidptr(u64(0x9002)) }
	new_pos := unsafe { voidptr(u64(0x9003)) }
	new_meta := unsafe { voidptr(u64(0x9004)) }
	new_mt := unsafe { voidptr(u64(0x9005)) }
	new_logits := unsafe { voidptr(u64(0x9006)) }
	new_lh := unsafe { voidptr(u64(0x9007)) }
	m.commit_resize_io_bufs(&NcResizeTxn{
		sids:   new_sids
		pos:    new_pos
		meta:   new_meta
		mt:     new_mt
		logits: new_logits
		lh:     new_lh
	}, free_dev, free_host)
	assert voidptr(m.nc.io.d_slot_ids) == new_sids
	assert voidptr(m.nc.io.d_positions) == new_pos
	assert voidptr(m.nc.io.h_pinned_meta) == new_meta
	assert voidptr(m.nc.io.h_pinned_out) == new_out
	assert voidptr(m.nc.io.h_pinned_mtp_toks) == new_mt
	assert m.nc.scratch.logits_f16_buf == new_logits
	assert m.nc.scratch.last_hidden_f16 == new_lh
	assert tr_dev.freed_addrs == [u64(voidptr(old_sids)), u64(voidptr(old_pos)), u64(old_logits),
		u64(old_lh)]
	assert tr_host.freed_addrs == [u64(voidptr(old_out)), u64(voidptr(old_meta)), u64(voidptr(old_mt))]
	assert tr_dev.double_frees == 0
	assert tr_host.double_frees == 0
}
