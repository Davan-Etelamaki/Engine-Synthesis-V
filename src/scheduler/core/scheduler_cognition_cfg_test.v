// Behavioral unit tests for Scheduler cognition configuration and lifecycle helpers.
// Verifies configure_cognition_step, configure_cognition_guard, async transfer ring
// lifecycle, GPU budget grant lifecycle, broadcast roundtrip oracle, SHM disruptor
// broadcast/consume, backpressure supervision, and cluster RPC supervision step.
module core

import cognition.policy
import config
import draft.control
import draft.store
import kv.core as kv_core
import os
import scheduler.infra
import storage

fn new_cognition_cfg_test_scheduler() (Scheduler, kv_core.PageTable, store.MmapStore) {
	mut cs := config.new_config_store(config.RuntimeConfig{
		max_batch_size:   2
		page_size:        16
		chunk_size:       64
		draft_tokens:     0
		mtp_draft_tokens: 0
	})
	pt := kv_core.new_page_table(16, 16, false, false)
	st := store.new_mmap_store('', 1024)
	sched := new_scheduler(cs, &st, &pt)
	return sched, pt, st
}

fn test_configure_cognition_step_persists_fields() {
	mut sched, _, mut st := new_cognition_cfg_test_scheduler()
	defer { st.close() }
	cfg := policy.CognitionStepConfig{
		factorspec:  policy.CognitionFactorSpecConfig{
			enabled:    true
			field_name: 'status'
			field_type: 'string'
		}
		head_packed: policy.CognitionHeadPackedConfig{
			enabled:            true
			num_passes:         2
			num_q_heads:        4
			num_kv_heads:       2
			head_dim:           64
			max_seq_len:        256
			model_weight_bytes: u64(4096)
		}
	}
	sched.configure_cognition_step(cfg)
	assert sched.cognition_step_cfg.factorspec.enabled
	assert sched.cognition_step_cfg.factorspec.field_name == 'status'
	assert sched.cognition_step_cfg.factorspec.field_type == 'string'
	assert sched.cognition_step_cfg.head_packed.enabled
	assert sched.cognition_step_cfg.head_packed.num_passes == 2
	assert sched.cognition_step_cfg.head_packed.model_weight_bytes == u64(4096)
	assert !sched.cognition_guard_cfg.margin_enabled
}

fn test_configure_cognition_guard_persists_fields() {
	mut sched, _, mut st := new_cognition_cfg_test_scheduler()
	defer { st.close() }
	gcfg := policy.CognitionPolicyGuardConfig{
		margin_enabled:      true
		margin_score_a:      1.25
		margin_score_b:      0.25
		margin_approx_error: 0.05
		quant_audit_enabled: true
		quant_layer_idx:     7
		cert_enabled:        true
		cert_top_k:          3
	}
	sched.configure_cognition_guard(&gcfg)
	assert sched.cognition_guard_cfg.margin_enabled
	assert sched.cognition_guard_cfg.margin_score_a == 1.25
	assert sched.cognition_guard_cfg.margin_score_b == 0.25
	assert sched.cognition_guard_cfg.margin_approx_error == 0.05
	assert sched.cognition_guard_cfg.quant_audit_enabled
	assert sched.cognition_guard_cfg.quant_layer_idx == 7
	assert sched.cognition_guard_cfg.cert_enabled
	assert sched.cognition_guard_cfg.cert_top_k == 3
	assert !sched.cognition_step_cfg.factorspec.enabled
}

fn test_execute_transfer_lifecycle_and_errors() {
	mut ring := infra.new_async_transfer_ring(4, 2) or {
		assert false, 'new_async_transfer_ring failed: ${err}'
		return
	}
	// Happy path: disk_to_dev reserves and releases a bounce slot cleanly AND copies
	// the actual payload bytes from source to destination.
	mut src_buf := []u8{len: 256}
	for i in 0 .. src_buf.len {
		src_buf[i] = u8((i * 13 + 7) & 0xff)
	}
	mut dst_buf := []u8{len: 256, init: u8(0xEE)}
	seq, u, n, b := ring.execute_transfer_lifecycle(.normal, .disk_to_dev,
		u64(src_buf.data), u64(dst_buf.data), 256, false) or {
		assert false, 'execute_transfer_lifecycle failed: ${err}'
		return
	}
	assert seq == 1
	assert u == 0 && n == 0 && b == 0
	assert ring.completed_count == 1
	assert ring.fault_count == 0
	assert ring.bounce_slots_free == 2
	assert dst_buf == src_buf

	// Fault sentinel path: bit 63 blocks payload read and deletes completion entry.
	mut fault_err := ''
	_, _, _, _ = ring.execute_transfer_lifecycle(.normal, .host_to_dev, 0x3000, 0x4000,
		128, true) or {
		fault_err = err.msg()
		u64(0), 0, 0, 0
	}
	assert fault_err.contains('fault sentinel')
	assert ring.fault_count == 1
	assert ring.completions.len == 0

	// Invalid size fails closed.
	mut size_err := false
	_, _, _, _ = ring.execute_transfer_lifecycle(.urgent, .dev_to_host, 0x1000, 0x2000,
		0, false) or {
		size_err = true
		u64(0), 0, 0, 0
	}
	assert size_err

	// Ordering mismatch: pre-queued urgent command preempts a normal lifecycle call.
	_ = ring.enqueue(.urgent, .host_to_dev, 0x10, 0x20, 64) or {
		assert false, 'enqueue urgent failed: ${err}'
		return
	}
	mut order_err := ''
	_, _, _, _ = ring.execute_transfer_lifecycle(.normal, .host_to_dev, 0x30, 0x40, 64,
		false) or {
		order_err = err.msg()
		u64(0), 0, 0, 0
	}
	assert order_err.contains('dispatch ordering mismatch')
}

fn test_execute_grant_lifecycle_commit_abort_and_errors() {
	dir := os.join_path(os.temp_dir(), 'es_budget_grant_test_${os.getpid()}')
	mut ledger := infra.new_gpu_budget_ledger(dir, '0000:01:00.0', 4096, 4) or {
		assert false, 'new_gpu_budget_ledger failed: ${err}'
		return
	}
	defer {
		ledger.close()
		os.rmdir_all(dir) or {}
	}

	reclaimed_commit := ledger.execute_grant_lifecycle(0, infra.GrantKey{
		dev: 1
		ino: 100
	}, 1024, true) or {
		assert false, 'commit grant lifecycle failed: ${err}'
		return
	}
	assert reclaimed_commit == 0
	assert ledger.used_bytes() == 0
	assert ledger.available_bytes() == 4096
	assert ledger.pending_grants.len == 0
	assert ledger.pools[0].active

	reclaimed_abort := ledger.execute_grant_lifecycle(1, infra.GrantKey{
		dev: 1
		ino: 101
	}, 512, false) or {
		assert false, 'abort grant lifecycle failed: ${err}'
		return
	}
	assert reclaimed_abort == 0
	assert ledger.used_bytes() == 0
	assert ledger.pending_grants.len == 0
	assert ledger.pools[1].active

	// Error paths: out-of-range pool, zero bytes, and over-budget request.
	mut pool_err := false
	_ = ledger.execute_grant_lifecycle(99, infra.GrantKey{ dev: 1, ino: 1 }, 64, true) or {
		pool_err = true
		u64(0)
	}
	assert pool_err

	mut over_err := false
	_ = ledger.execute_grant_lifecycle(2, infra.GrantKey{ dev: 1, ino: 2 }, 999999, true) or {
		over_err = true
		u64(0)
	}
	assert over_err
}

fn test_verify_broadcast_roundtrip_and_errors() {
	v_large := infra.verify_broadcast_roundtrip(4, 7, 32, 42) or {
		assert false, 'verify_broadcast_roundtrip(32) failed: ${err}'
		return
	}
	assert v_large.len == 0

	v_small := infra.verify_broadcast_roundtrip(2, 3, 4, 9) or {
		assert false, 'verify_broadcast_roundtrip(4) failed: ${err}'
		return
	}
	assert v_small.len == 0

	mut err_seen := false
	_ = infra.verify_broadcast_roundtrip(0, 1, 16, 1) or {
		err_seen = true
		[]infra.BroadcastViolation{}
	}
	assert err_seen
}

fn test_broadcast_and_consume_and_errors() {
	mut topo := infra.new_shm_cluster_topology(3, 8, 8, 64) or {
		assert false, 'new_shm_cluster_topology failed: ${err}'
		return
	}
	payload := [u8(10), 20, 30, 40]
	slots := topo.broadcast_and_consume(payload) or {
		assert false, 'broadcast_and_consume failed: ${err}'
		return
	}
	assert slots.len == 3
	for i, s in slots {
		assert s.seq == 0
		assert s.len == 4
		assert s.payload == payload
		assert topo.rpc_ring.consumer_seqs[i].seq == 0
	}

	slots2 := topo.broadcast_and_consume([u8(7), 8]) or {
		assert false, 'second broadcast_and_consume failed: ${err}'
		return
	}
	assert slots2.len == 3
	assert slots2[0].seq == 1
	assert topo.rpc_ring.consumer_seqs[2].seq == 1

	mut oversize_err := false
	_ = topo.broadcast_and_consume([]u8{len: 128}) or {
		oversize_err = true
		[]infra.ShmRingSlot{}
	}
	assert oversize_err
}

fn test_check_backpressure_lifecycle_and_errors() {
	mut sup := infra.new_required_consumer_supervisor(2, 1000, infra.RequiredConsumerLivenessConfig{
		progress_check_interval_ms: 5
		progress_timeout_ms:        100
		shutdown_grace_period_ms:   200
	}) or {
		assert false, 'new_required_consumer_supervisor failed: ${err}'
		return
	}
	r_ok, shut_ok := sup.check_backpressure(5, [i64(5), 5], 1010) or {
		assert false, 'check_backpressure healthy failed: ${err}'
		return
	}
	assert r_ok.status == .healthy
	assert !shut_ok

	r_thr, shut_thr := sup.check_backpressure(6, [i64(5), 6], 1012) or {
		assert false, 'check_backpressure throttled failed: ${err}'
		return
	}
	assert r_thr.status == .throttled
	assert !shut_thr

	r_alert, shut_alert := sup.check_backpressure(6, [i64(5), 6], 1120) or {
		assert false, 'check_backpressure alert failed: ${err}'
		return
	}
	assert r_alert.status == .alert_emitted
	assert r_alert.alerted_consumers == [0]
	assert !shut_alert

	r_shut, shut_done := sup.check_backpressure(6, [i64(5), 6], 1330) or {
		assert false, 'check_backpressure shutdown failed: ${err}'
		return
	}
	assert r_shut.status == .graceful_shutdown
	assert shut_done
	assert r_shut.shutdown.triggered
	assert r_shut.shutdown.consumer_id == 0

	mut len_err := false
	_, _ = sup.check_backpressure(6, [i64(5)], 1400) or {
		len_err = true
		infra.LivenessEvalResult{}, false
	}
	assert len_err
}

fn test_supervise_cluster_rpc_step_and_errors() {
	r_small, shut_small := infra.supervise_cluster_rpc_step(4, [u8(1), 2, 3, 4], 1000) or {
		assert false, 'supervise_cluster_rpc_step small failed: ${err}'
		return
	}
	assert r_small.status == .healthy
	assert !shut_small
	assert r_small.alerted_consumers.len == 0

	r_large, shut_large := infra.supervise_cluster_rpc_step(2, []u8{len: 128, init: u8(0x5a)},
		2000) or {
		assert false, 'supervise_cluster_rpc_step large failed: ${err}'
		return
	}
	assert r_large.status == .healthy
	assert !shut_large

	mut worker_err := false
	_, _ = infra.supervise_cluster_rpc_step(1, [u8(1)], 1000) or {
		worker_err = true
		infra.LivenessEvalResult{}, false
	}
	assert worker_err
}

fn test_prometheus_dropped_stale_cached_adapt_k_and_dflash_consumer_restore() {
	mut sched, _, mut st := new_cognition_cfg_test_scheduler()
	defer {
		st.close()
	}
	_ = sched.transfer_ring.enqueue(.normal, .host_to_dev, 0x100, 0x200, 64) or { panic(err) }
	_ = sched.transfer_ring.enqueue(.background, .host_to_dev, 0x300, 0x400, 64) or { panic(err) }
	_ = sched.transfer_ring.advance_cancel_epoch()
	assert sched.transfer_ring.dropped_stale_count == 2
	assert sched.export_prometheus().contains('es_transfer_dropped_stale_total 2')

	mut j := Job{
		adapt_k_target: 3
	}
	assert j.cached_or_recommend_adapt_k(5) == 3
	j.adapt_k_target = 5
	assert j.cached_or_recommend_adapt_k(5) == 5
	j.adapt_k_target = 0
	got0 := j.cached_or_recommend_adapt_k(4)
	assert got0 >= 1 && got0 <= 4 && j.adapt_k_target == got0
	j.adapt_k_target = 6
	got6 := j.cached_or_recommend_adapt_k(4)
	assert got6 >= 1 && got6 <= 4 && j.adapt_k_target == got6

	cb := fn (entry control.DFlashPrimeEntry) ! {
		_ = entry
	}
	sched.set_dflash_prime_consumer(cb)
	sched.spec_ctrl = control.new_spec_controller(8, true, true)
	assert !sched.spec_ctrl.has_dflash_prime_consumer()
	sched.restore_dflash_prime_consumer(none)
	assert sched.spec_ctrl.has_dflash_prime_consumer()

	sched.on_dflash_prime = none
	sched.spec_ctrl = control.new_spec_controller(8, true, true)
	sched.restore_dflash_prime_consumer(cb)
	assert sched.spec_ctrl.has_dflash_prime_consumer()
}

fn test_flush_one_pending_disk_persist_branches() {
	tmp_dir := os.join_path(os.temp_dir(), 'esv_cog_flush_one_${os.getpid()}')
	os.rmdir_all(tmp_dir) or {}
	defer {
		os.rmdir_all(tmp_dir) or {}
	}
	mut dt := storage.new_disk_tier(tmp_dir, 1)
	defer {
		dt.close_all()
	}
	mut sched, mut pt, mut st := new_cognition_cfg_test_scheduler()
	defer {
		st.close()
	}
	pt.attach_disk_tier(&dt)
	pt.dual_stream_dma = true
	sched.pt = &pt
	sched.set_milestone_hooks(
		fn (slot int, gdn_dst voidptr, ple_dst voidptr) !([]i64, int) {
			return [i64(slot)], 0
		},
		fn (slot int, gdn_src voidptr, ple_src voidptr, hist []i64, photon_len int) ! {},
		2,
		16,
		8,
	)
	sched.gdn_milestones.attach_disk_tier(&dt)
	_ := sched.gdn_milestones.alloc_slot(201, 8, []i64{}, 0) or { panic('alloc_slot failed') }

	// :95 missing export hook: chashes.len > 0 fails permanently; chashes.len == 0 succeeds.
	sched.on_export_kv_page = none
	ok_no_hook, busy_no_hook := sched.flush_one_pending_disk_persist(PendingDiskPersist{
		nch:      0x101
		ckpt_id:  201
		page_ids: [1]
		chashes:  [u64(0xc1)]
	})
	assert !ok_no_hook && !busy_no_hook
	ok_ms_only, busy_ms_only := sched.flush_one_pending_disk_persist(PendingDiskPersist{
		nch:     0x102
		ckpt_id: 201
	})
	assert ok_ms_only && !busy_ms_only

	// :66 log_and mismatched lengths, :68 rel_ne ch==0, :70 rel_gt empty payload.
	mut calls := [0]
	sched.on_export_kv_page = fn [mut calls] (pid int) ![]u8 {
		calls[0]++
		if pid == 2 {
			return []u8{}
		}
		if pid == 3 {
			return []u8{len: 1024 * 1024 + 1}
		}
		return [u8(1), 2, 3, 4]
	}
	ok_mis, busy_mis := sched.flush_one_pending_disk_persist(PendingDiskPersist{
		nch:      0x102
		ckpt_id:  201
		page_ids: [1]
		chashes:  [u64(0xc2), u64(0xc3)]
	})
	assert ok_mis && !busy_mis && calls[0] == 1
	assert pt.has_disk_page(u64(0xc2)) && !pt.has_disk_page(u64(0xc3))

	calls[0] = 0
	ok_zero_disk, busy_zero_disk := sched.flush_one_pending_disk_persist(PendingDiskPersist{
		nch:      0x102
		ckpt_id:  201
		page_ids: [1, 1]
		chashes:  [u64(0), u64(0xc2)]
	})
	assert ok_zero_disk && !busy_zero_disk && calls[0] == 0

	ok_empty, busy_empty := sched.flush_one_pending_disk_persist(PendingDiskPersist{
		nch:      0x102
		ckpt_id:  201
		page_ids: [2]
		chashes:  [u64(0xc4)]
	})
	assert ok_empty && !busy_empty && !pt.has_disk_page(u64(0xc4))

	// Transient busy vs missing slot (perm_fail) vs hard I/O error.
	dt.demand_reads_active = 1
	ok_busy, busy_flag := sched.flush_one_pending_disk_persist(PendingDiskPersist{
		nch:      0x102
		ckpt_id:  201
		page_ids: [1]
		chashes:  [u64(0xc5)]
	})
	assert !ok_busy && busy_flag
	ok_perm, busy_perm := sched.flush_one_pending_disk_persist(PendingDiskPersist{
		nch:      0x103
		ckpt_id:  99999
		page_ids: [1]
		chashes:  [u64(0xc6)]
	})
	assert !ok_perm && !busy_perm
	dt.demand_reads_active = 0
	ok_hard, busy_hard := sched.flush_one_pending_disk_persist(PendingDiskPersist{
		nch:      0x102
		ckpt_id:  201
		page_ids: [3]
		chashes:  [u64(0xc7)]
	})
	assert !ok_hard && !busy_hard
}
