// Scope: Sustained multi-hundred-cycle zero-leak churn soak gate across host subsystems.
// Targets: StreamParser, HostKvStreamPool, SecretScrubber, detect_repetition_dos_loop_mode,
//          redact_sensitive_payload, sanitize_untrusted_boundary_payload, AdminPollCache,
//          TelemetrySnapshotBus, DynamicSlotController, DraftWindowRuntime, GdnStateManager.
// Invariants: Eviction+reclaim leaves zero slabs/pages/bytes BEFORE free_all, GDN slot
//             conservation across 6->64->6, DraftWindowRuntime.slot_capacity() >= 98,
//             final_rss_anon <= warmup_rss_anon + 8 MiB after >= 32 MiB KV churn.
module integration

import cognition.parser
import config
import draft.store
import kv.alloc
import kv.core as kv_core
import scheduler.core as sched_core
import scheduler.infra as sched_infra
import server.admin
import server.infra
import server.security
import sync
import sys

fn soak_gdn_conservation_ok(sched &sched_core.Scheduler) bool {
	if sched.gdn_mgr.max_slots != sched.gdn_mgr.slots.len {
		return false
	}
	mut active := 0
	for sl in sched.gdn_mgr.slots {
		if sl.allocated {
			active++
		}
	}
	return sched.gdn_mgr.free_ids.len + active == sched.gdn_mgr.max_slots
}

fn soak_run_stream_parser_chunk(start int, count int) {
	samples := [
		'Plain assistant prose chunk with numbers 12345 and punctuation.',
		'<tool_call>{"name":"read_file","arguments":{"path":"/tmp/demo.txt"}}</tool_call>',
		'```json\n{"status":"ok","items":[1,2,3],"note":"fenced"}\n```',
		'[TOOL_CALLS]lookup[ARGS]{"query":"bounded pool","limit":4}',
		'<tool_call>{"name":"broken","arguments":{"unterminated":"yes',
	]
	mut prose_exact := 0
	mut tool_read_file := 0
	for i in start .. start + count {
		mut p := parser.new_streaming_tool_parser()
		s := samples[i % samples.len]
		mid := s.len / 2
		d1 := p.feed(s[..mid])
		d2 := p.feed(s[mid..])
		d3 := p.flush()
		mut joined_content := ''
		mut saw_read_file := false
		for d in d1 {
			joined_content += d.content
			if tc := d.tool_call {
				if tc.name == 'read_file' {
					saw_read_file = true
				}
			}
		}
		for d in d2 {
			joined_content += d.content
			if tc := d.tool_call {
				if tc.name == 'read_file' {
					saw_read_file = true
				}
			}
		}
		for d in d3 {
			joined_content += d.content
			if tc := d.tool_call {
				if tc.name == 'read_file' {
					saw_read_file = true
				}
			}
		}
		if (i % samples.len) == 0 && joined_content == samples[0] {
			prose_exact++
		}
		if (i % samples.len) == 1 && saw_read_file {
			tool_read_file++
		}
	}
	expected_per_kind := count / samples.len
	assert prose_exact == expected_per_kind, 'StreamParser prose mismatch: got=${prose_exact} expected=${expected_per_kind}'
	assert tool_read_file == expected_per_kind, 'StreamParser tool_call read_file mismatch: got=${tool_read_file} expected=${expected_per_kind}'
}

fn soak_run_host_kv_pool_chunk(start int, count int) {
	// 4 pages x 16 KiB = 64 KiB/cycle -> 500 cycles = 32 MiB cumulative KV churn.
	payload := []u8{len: 16384, init: u8((index * 31 + 7) & 0xff)}
	for i in start .. start + count {
		mut pool := alloc.HostKvStreamPool{
			resident_budget_pages: 4
			max_host_bytes:        u64(8) * 1024 * 1024
			slab_bytes:            u64(64) * 1024
		}
		seq_a := u64(i * 2 + 1)
		seq_b := u64(i * 2 + 2)
		pool.put_page(seq_a, 0, payload) or { panic('put_page a0 failed at ${i}: ${err}') }
		pool.put_page(seq_a, 1, payload) or { panic('put_page a1 failed at ${i}: ${err}') }
		pool.put_page(seq_b, 0, payload) or { panic('put_page b0 failed at ${i}: ${err}') }
		pool.put_page(seq_b, 1, payload) or { panic('put_page b1 failed at ${i}: ${err}') }
		_ = pool.get_page_tracked(seq_a, 0) or { panic('get_page_tracked failed at ${i}: ${err}') }
		ev_seq, ev_pi := pool.evict_lowest_gdsf() or {
			panic('evict_lowest_gdsf returned none at cycle ${i}')
		}
		assert ev_seq == seq_a || ev_seq == seq_b
		assert ev_pi == 0 || ev_pi == 1
		ev_cnt, ev_bytes := pool.evict_for_pressure_with_hook(u64(64) * 1024, fn (_ u64, _ int) {})
		assert ev_cnt == 3, 'expected 3 remaining pages evicted at cycle ${i}, got ${ev_cnt}'
		assert ev_bytes >= u64(48 * 1024), 'expected >= 48 KiB reclaimed at cycle ${i}, got ${ev_bytes}'
		// Verify zero residual state BEFORE calling free_all().
		st_pre := pool.stats()
		assert st_pre.stored_pages == 0, 'HostKvStreamPool leaked pages pre-free at cycle ${i}: ${st_pre.stored_pages}'
		assert st_pre.used_host_bytes == 0, 'HostKvStreamPool leaked bytes pre-free at cycle ${i}: ${st_pre.used_host_bytes}'
		assert st_pre.resident_pages == 0, 'HostKvStreamPool leaked resident pages pre-free at cycle ${i}: ${st_pre.resident_pages}'
		assert pool.slabs.len == 0, 'HostKvStreamPool leaked slabs pre-free at cycle ${i}: ${pool.slabs.len}'
		freed_slabs, freed_bytes := pool.reclaim_empty_slabs()
		assert freed_slabs == 0 && freed_bytes == 0, 'unexpected residual slab reclaim at cycle ${i}: ${freed_slabs}/${freed_bytes}'
		pool.free_all()
	}
}

fn soak_run_url_and_rep_guards_chunk(start int, count int) {
	mut sc := security.new_secret_scrubber(16, 6)
	rep_para := 'This paragraph verifies deterministic repetition detection under churn.\n\n'
	for i in start .. start + count {
		tok := 'tok_secret_${i:05d}'
		sc.remember_secret(tok)
		raw_url := 'https://user:p%40ss%253A${i}@api.example.org/v1/hook?api_key=${tok}&next=https%3A%2F%2Fsub.example.org%2Fcb%3Ftoken%3Dval%253D${i}%26bad%zz'
		scrubbed := sc.scrub(raw_url)
		redacted := security.redact_sensitive_payload('{"url":"${scrubbed}","key":"${tok}"}',
			&sc)
		assert !redacted.contains(tok), 'secret leaked after redaction at iter ${i}'
		sanitized := security.sanitize_untrusted_boundary_payload(raw_url, 'nce${i:04d}',
			'soak', 512, &sc)
		assert sanitized.len > 0 && !sanitized.contains(tok), 'sanitized boundary empty or leaked secret at iter ${i}'
		if (i % 25) == 0 {
			rep_hit := security.detect_repetition_dos_loop_mode(rep_para.repeat(8), (i & 1) == 1)
			assert rep_hit.detected, 'expected repetition DoS detection on 8x paragraph at iter ${i}'
		} else {
			rep_ok := security.detect_repetition_dos_loop_mode('iter ${i}: bounded text check\n\n'.repeat(2),
				(i & 1) == 1)
			assert !rep_ok.detected, 'unexpected repetition DoS false positive at iter ${i}'
		}
	}
}

fn soak_run_poll_and_telemetry_chunk(start int, count int) {
	mut cache := admin.new_admin_poll_cache()
	mut bus := infra.new_telemetry_snapshot_bus()
	for i in start .. start + count {
		slot := i % 6
		key := u64(i + 1)
		now_ns := u64(i + 1) * 1_000_000
		body := '{"cycle":${i},"status":"ok","rss_anon_bytes":${1024 + i}}'
		cache.put(slot, key, now_ns, body)
		got := cache.get(slot, key, now_ns + 1000, admin.admin_poll_cache_ttl_ns) or {
			panic('AdminPollCache miss immediately after put at cycle ${i}')
		}
		assert got == body
		cache.bump_telemetry_epoch()
		snap := infra.TelemetrySnapshot{
			seq: u64(i + 1)
		}
		admin.publish_telemetry_snapshot(mut bus, &snap)
		read_back := bus.read() or { panic('TelemetrySnapshotBus empty after publish at cycle ${i}') }
		assert read_back.seq == u64(i - start + 1)
	}
}

fn soak_make_slot_harness(mut pt kv_core.PageTable, mut st store.MmapStore, mut cs config.ConfigStore) (sched_core.Scheduler, &sched_infra.DraftWindowRuntime) {
	mut sched := sched_core.new_scheduler(cs, unsafe { &st }, &pt)
	mut slots := []sched_infra.DraftWindowRingSlot{cap: 98}
	for _ in 0 .. 98 {
		slots << sched_infra.DraftWindowRingSlot{
			ring_rows:    4
			hidden_dim:   8
			draft_window: 2
			max_pos:      -1
		}
	}
	mut dw := &sched_infra.DraftWindowRuntime{
		mu:        sync.new_mutex()
		pool:      sched_infra.GdnDraftWindowPool{
			ring_rows:    4
			hidden_dim:   8
			draft_window: 2
			slots:        slots
			last_used:    []u64{len: 98}
			slot_gen:     []u64{len: 98}
		}
		layout:    sched_infra.CoLocatedKvLayout{}
		enabled:   true
		snapshots: map[int]sched_infra.DraftWindowSnapshot{}
		windows:   map[int][]f32{}
	}
	sched.configure_dynamic_slots(sched_core.DynamicSlotConfig{
		enabled:             true
		min_slots:           1
		warm_baseline_slots: 6
		idle_cooldown_steps: 1
		vram_reserve_bytes:  u64(1) * 1024 * 1024 * 1024
		ram_reserve_bytes:   u64(1) * 1024 * 1024 * 1024
		bytes_per_slot_vram: u64(128) * 1024 * 1024
		bytes_per_slot_ram:  u64(16) * 1024 * 1024
		pressure_high_water: 0.85
	})
	sched.set_aux_slot_resize_hook(fn [mut dw] (target int) !int {
		dw.ensure_slot_capacity(target)!
		return dw.slot_capacity()
	})
	return sched, dw
}

fn soak_run_dynamic_slots_chunk(mut sched sched_core.Scheduler, dw &sched_infra.DraftWindowRuntime, start int, count int) {
	grow_snap := sched_core.DynamicSlotSnapshot{
		active_jobs:      6
		waiting_jobs:     58
		free_vram_bytes:  u64(64) * 1024 * 1024 * 1024
		total_vram_bytes: u64(96) * 1024 * 1024 * 1024
		free_ram_bytes:   u64(64) * 1024 * 1024 * 1024
		total_ram_bytes:  u64(128) * 1024 * 1024 * 1024
		free_kv_pages:    256
		pages_per_slot:   1
	}
	idle_snap := sched_core.DynamicSlotSnapshot{
		active_jobs:      0
		waiting_jobs:     0
		free_vram_bytes:  u64(64) * 1024 * 1024 * 1024
		total_vram_bytes: u64(96) * 1024 * 1024 * 1024
		free_ram_bytes:   u64(64) * 1024 * 1024 * 1024
		total_ram_bytes:  u64(128) * 1024 * 1024 * 1024
		free_kv_pages:    256
		pages_per_slot:   1
	}
	for i in start .. start + count {
		dec_up := sched.apply_dynamic_slot_snapshot(grow_snap)
		assert dec_up.action == .scale_up, 'cycle ${i}: expected scale_up 6->64, got ${dec_up.action} (${dec_up.reason})'
		assert dec_up.new_capacity == 64, 'cycle ${i}: expected cap=64, got ${dec_up.new_capacity}'
		assert sched.active_slot_capacity() == 64
		assert soak_gdn_conservation_ok(sched), 'cycle ${i}: GDN conservation broken after scale_up'
		mut steps := 0
		for sched.active_slot_capacity() > 6 && steps < 16 {
			dec_down := sched.apply_dynamic_slot_snapshot(idle_snap)
			assert dec_down.action == .scale_down_idle, 'cycle ${i} step ${steps}: expected scale_down_idle, got ${dec_down.action} (${dec_down.reason})'
			assert soak_gdn_conservation_ok(sched), 'cycle ${i} step ${steps}: GDN conservation broken after scale_down'
			steps++
		}
		assert sched.active_slot_capacity() == 6, 'cycle ${i}: failed to shrink back to 6 (cap=${sched.active_slot_capacity()})'
		assert dw.slot_capacity() >= 98, 'cycle ${i}: DraftWindowRuntime shrank below 98: ${dw.slot_capacity()}'
	}
}

fn test_zero_leak_sustained_churn_soak_gate() {
	mut pt := kv_core.new_page_table(256, 16, false, false)
	mut st := store.new_mmap_store('', 1024)
	mut cs := config.new_config_store(config.RuntimeConfig{
		max_batch_size:              6
		max_seq_len:                 32768
		page_size:                   16
		chunk_size:                  4096
		swarm_dynamic_batch_enabled: true
	})
	mut sched, mut dw := soak_make_slot_harness(mut pt, mut st, mut cs)
	defer {
		dw.close()
		pt.close_pools()
		st.close()
	}
	// Warmup phase (10% of every workload) to stabilize allocator arenas and caches.
	soak_run_stream_parser_chunk(0, 200)
	soak_run_host_kv_pool_chunk(0, 50)
	soak_run_url_and_rep_guards_chunk(0, 100)
	soak_run_poll_and_telemetry_chunk(0, 50)
	soak_run_dynamic_slots_chunk(mut sched, dw, 0, 5)
	warmup_mem, _ := sys.trigger_host_gc_and_malloc_trim()
	assert warmup_mem.rss_anon_bytes > 0, 'expected readable /proc/self/status RssAnon after warmup'

	// Sustained churn phase (remaining 90% of every workload).
	soak_run_stream_parser_chunk(200, 1800)
	soak_run_host_kv_pool_chunk(50, 450)
	soak_run_url_and_rep_guards_chunk(100, 900)
	soak_run_poll_and_telemetry_chunk(50, 450)
	soak_run_dynamic_slots_chunk(mut sched, dw, 5, 45)
	final_mem, _ := sys.trigger_host_gc_and_malloc_trim()
	assert final_mem.rss_anon_bytes > 0, 'expected readable /proc/self/status RssAnon after soak'

	limit := warmup_mem.rss_anon_bytes + u64(8) * 1024 * 1024
	delta := if final_mem.rss_anon_bytes >= warmup_mem.rss_anon_bytes {
		final_mem.rss_anon_bytes - warmup_mem.rss_anon_bytes
	} else {
		u64(0)
	}
	eprintln('[zero_leak_soak] warmup_rss_anon=${warmup_mem.rss_anon_bytes} final_rss_anon=${final_mem.rss_anon_bytes} delta=${delta} limit=${limit} gc_heap=${warmup_mem.gc_heap_bytes}->${final_mem.gc_heap_bytes} gc_free=${warmup_mem.gc_free_bytes}->${final_mem.gc_free_bytes}')
	assert final_mem.rss_anon_bytes <= limit, 'RSS anon grew past +8 MiB budget: warmup=${warmup_mem.rss_anon_bytes} final=${final_mem.rss_anon_bytes} delta=${delta}'
}
