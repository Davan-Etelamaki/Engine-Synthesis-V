module http
import sys
import contracts

import config
import net
import os
import scheduler
import server.admin
import server.infra
import sync.stdatomic
import time
import tokenizer

// sched_metrics_to_infra projects scheduler.SchedulerMetrics onto the narrow
// infra.InfraSchedMetrics DTO used by infra.TelemetrySnapshot.
fn sched_metrics_to_infra(sm scheduler.SchedulerMetrics) infra.InfraSchedMetrics {
	return infra.InfraSchedMetrics{
		active_jobs:        sm.active_jobs
		prefill_jobs:       sm.prefill_jobs
		decode_jobs:        sm.decode_jobs
		completed_jobs:     sm.completed_jobs
		cancelled_jobs:     sm.cancelled_jobs
		faulted_jobs:        sm.faulted_jobs
		preemptions:         sm.preemptions
		total_decode_tokens: sm.total_decode_tokens
		acc_a:               sm.acc_a
		acc_w:              sm.acc_w
		draft_accept_rate:   sm.draft_accept_rate
		gs_hits:             sm.gs_hits
		gs_misses:           sm.gs_misses
		replay_hits:         sm.replay_hits
		rewinds:             sm.rewinds
		mtp_skipped_steps:   sm.mtp_skipped_steps
		last_graph_bucket:   sm.last_graph_bucket
		radix_prefix_hits:   sm.radix_prefix_hits
		radix_prefix_tokens: sm.radix_prefix_tokens
		radix_cached_pages:  sm.radix_cached_pages
		prefix_ram_pages:    sm.prefix_ram_pages
		prefix_disk_pages:   sm.prefix_disk_pages
		prefix_ram_hits:     sm.prefix_ram_hits
		prefix_disk_hits:    sm.prefix_disk_hits
	}
}

fn publish_telemetry_snapshot(mut bus infra.TelemetrySnapshotBus, snap &infra.TelemetrySnapshot) {
	if bus == unsafe { nil } {
		return
	}
	bus.publish(snap)
}

fn (mut h Handler) refresh_telemetry_snapshot_from_snap(snap &infra.TelemetrySnapshot) {
	publish_telemetry_snapshot(mut h.infra_st.tel_bus, snap)
}

fn collect_telemetry_snapshot_from_refs(sched &scheduler.Scheduler, cfg_store &config.ConfigStore) infra.TelemetrySnapshot {
	mut up := 0
	mut tp := 0
	mut rp := 0
	mut dp := 0
	mut db := u64(0)
	mut kv_vram_bytes := u64(0)
	mut radix_index_bytes := u64(0)
	mut evicted_pages := u64(0)
	mut dropped_tokens := u64(0)
	mut page_sz := 0
	mut disk_encrypted := false
	mut sm_count := 0
	mut cuda_vram_used := u64(0)
	mut cuda_vram_total := u64(0)
	mut sm := scheduler.SchedulerMetrics{}
	mut r_prom := ''
	mut eager_fb := false
	mut mtp_skips := u64(0)
	mut sb := contracts.StageBreakdownDto{}
	mut expert_mode := 'unavailable'
	mut slots := []infra.ActiveSlotTelemetry{}
	if sched != unsafe { nil } {
		sm = sched.metrics()
		r_prom = sched.export_prometheus()
		eager_fb = sched.recovery.is_eager_fallback()
		tier := sched.kv_tier_telemetry_snapshot()
		up = tier.used_pages
		tp = tier.total_pages
		rp = tier.ram_pages
		dp = tier.disk_pages
		db = tier.disk_bytes
		kv_vram_bytes = tier.kv_vram_bytes
		radix_index_bytes = tier.radix_index_bytes
		evicted_pages = tier.evicted_pages
		page_sz = tier.page_size
		dropped_tokens = if page_sz > 0 { evicted_pages * u64(page_sz) } else { u64(0) }
		disk_encrypted = tier.disk_encrypted
		sm_count = sched.gpu_sm_count()
		vram_free, vram_total := sched.gpu_mem_info_bytes()
		if vram_total > 0 && vram_total >= vram_free {
			cuda_vram_total = vram_total
			cuda_vram_used = vram_total - vram_free
		}
		mtp_skips = sched.mtp_desync_skips()
		sb = sched.model_stage_breakdown()
		expert_mode = sched.expert_heat_sampling_mode()
		slots = []infra.ActiveSlotTelemetry{cap: sched.jobs.len}
		for j in sched.jobs {
			phase := if j.prompt_left > 0 {
				'prefill'
			} else if j.is_generating {
				'decode'
			} else {
				'active'
			}
			slots << infra.ActiveSlotTelemetry{
				job_id:           j.id
				phase:            phase
				seq_len:          j.seq_len
				prompt_left:      j.prompt_left
				generated_tokens: j.generated_tokens
				gdn_slot:         j.gdn_slot
				pages:            j.page_ids.len
			}
		}
	} else if cfg_store != unsafe { nil } && cfg_store.snapshot().profile_stages {
		sb = contracts.StageBreakdownDto{
			enabled: true
		}
	}
	return infra.TelemetrySnapshot{
		sched_m:               sched_metrics_to_infra(sm)
		rider_prom:            r_prom
		used_pages:            up
		total_pages:           tp
		ram_pages:             rp
		disk_pages:            dp
		disk_bytes:            db
		eager_fallback:        eager_fb
		mtp_desync_skips:      mtp_skips
		stage_breakdown:       sb
		active_slots:          slots
		sm_count:              sm_count
		cuda_vram_used_bytes:  cuda_vram_used
		cuda_vram_total_bytes: cuda_vram_total
		kv_vram_bytes:         kv_vram_bytes
		radix_index_bytes:     radix_index_bytes
		evicted_pages:         evicted_pages
		dropped_tokens:        dropped_tokens
		xpool_evictions:       sm.xpool_evictions
		page_size:             page_sz
		disk_encrypted:        disk_encrypted
		expert_heat_mode:      expert_mode
	}
}

fn refresh_telemetry_bus_from_refs(mut bus infra.TelemetrySnapshotBus, sched &scheduler.Scheduler, cfg_store &config.ConfigStore) {
	if bus == unsafe { nil } {
		return
	}
	snap := collect_telemetry_snapshot_from_refs(sched, cfg_store)
	publish_telemetry_snapshot(mut bus, &snap)
}

fn (mut h Handler) snapshot_telemetry_unlocked() infra.TelemetrySnapshot {
	return collect_telemetry_snapshot_from_refs(h.sched, h.cfg_store)
}

pub fn (mut h Handler) refresh_telemetry_snapshot() {
	h.ensure_callbacks_bound()
	if h.infra_st == unsafe { nil } || h.infra_st.tel_bus == unsafe { nil } {
		return
	}
	h.mu.@lock()
	snap := h.snapshot_telemetry_unlocked()
	h.mu.unlock()
	h.refresh_telemetry_snapshot_from_snap(&snap)
}

pub fn (mut h Handler) get_telemetry_snapshot() infra.TelemetrySnapshot {
	if h.infra_st != unsafe { nil } && h.infra_st.tel_bus != unsafe { nil } {
		if snap := h.infra_st.tel_bus.read() {
			return snap
		}
	}
	h.mu.@lock()
	snap := h.snapshot_telemetry_unlocked()
	h.mu.unlock()
	if h.infra_st != unsafe { nil } && h.infra_st.tel_bus != unsafe { nil } {
		h.refresh_telemetry_snapshot_from_snap(&snap)
	}
	return snap
}

pub const host_rss_default_high_water_bytes = u64(8) * 1024 * 1024 * 1024
pub const host_rss_gc_growth_step_bytes = u64(512) * 1024 * 1024
pub const host_rss_gc_recheck_interval_ms = u64(300_000)
const host_rss_watchdog_min_interval_ms = u64(15_000)

pub fn host_rss_high_water_bytes_with_cgroup(host_ram_limit_mb int, cgroup_high u64, cgroup_max u64) u64 {
	if cgroup_high == 0 && cgroup_max == 0 {
		return host_rss_high_water_bytes(host_ram_limit_mb)
	}
	cfg_lim := if host_ram_limit_mb > 0 {
		u64(host_ram_limit_mb) * 1024 * 1024
	} else {
		u64(0)
	}
	lim := sys.min_nonzero_u64(sys.min_nonzero_u64(cfg_lim, cgroup_high), cgroup_max)
	if lim == 0 {
		return host_rss_default_high_water_bytes
	}
	return (lim / 4) * 3 + ((lim % 4) * 3) / 4
}

pub fn host_rss_high_water_bytes(host_ram_limit_mb int) u64 {
	if host_ram_limit_mb <= 0 {
		return host_rss_default_high_water_bytes
	}
	lim := u64(host_ram_limit_mb) * 1024 * 1024
	return (lim / 4) * 3 + ((lim % 4) * 3) / 4
}

fn (h &Handler) is_rss_watchdog_idle() bool {
	if h.metrics == unsafe { nil } {
		return true
	}
	mut metrics_ref := unsafe { h.metrics }
	metrics_ref.mu.@lock()
	active := metrics_ref.active_jobs
	metrics_ref.mu.unlock()
	return active == 0
}

fn (mut h Handler) with_rss_pool_lock(work fn ()) {
	if h.owner != unsafe { nil } {
		h.owner.run_barrier(work)
		return
	}
	h.mu.@lock()
	defer {
		h.mu.unlock()
	}
	work()
}

// check_host_rss_watchdog_at checks process VmRSS when idle (never blocking an active decode
// step), enforces post-GC growth/interval hysteresis, and runs staged eviction + Boehm GC
// unmap until RSS drops at or below the cgroup-aware high-water threshold.
pub fn (mut h Handler) check_host_rss_watchdog_at(now_ms u64, rss_override u64) bool {
	if stdatomic.load_u64(&h.rss_watchdog_stopping) != 0 || !h.is_rss_watchdog_idle() {
		return false
	}
	if !stdatomic.compare_and_swap_u64(&h.rss_watchdog_inflight, 0, 1) {
		return false
	}
	defer {
		stdatomic.store_u64(&h.rss_watchdog_inflight, 0)
	}
	prev_ms := stdatomic.load_u64(&h.last_rss_watchdog_ms)
	if prev_ms > 0 && now_ms >= prev_ms && now_ms - prev_ms < host_rss_watchdog_min_interval_ms {
		return false
	}
	if !stdatomic.compare_and_swap_u64(&h.last_rss_watchdog_ms, prev_ms, now_ms) {
		return false
	}
	rss := if rss_override > 0 { rss_override } else { sys.read_process_rss_bytes() }
	if rss == 0 {
		return false
	}
	cfg := h.cfg_store.snapshot()
	hw := sys.probe_hardware_resources_cached('/', 2000)
	threshold := host_rss_high_water_bytes_with_cgroup(cfg.host_ram_limit_mb, hw.cgroup_high_bytes,
		hw.cgroup_max_bytes)
	if rss <= threshold {
		return false
	}
	last_post_gc := stdatomic.load_u64(&h.last_rss_post_gc_bytes)
	last_gc_ms := stdatomic.load_u64(&h.last_rss_gc_ms)
	grew_enough := last_post_gc == 0
		|| (rss >= last_post_gc && rss - last_post_gc >= host_rss_gc_growth_step_bytes)
	interval_elapsed := now_ms >= last_gc_ms && now_ms - last_gc_ms >= host_rss_gc_recheck_interval_ms
	if !grew_enough && !interval_elapsed {
		return false
	}
	if stdatomic.load_u64(&h.rss_watchdog_stopping) != 0 || !h.is_rss_watchdog_idle() {
		_ = stdatomic.compare_and_swap_u64(&h.last_rss_watchdog_ms, now_ms, prev_ms)
		return false
	}
	// Stage 1: small HTTP/search/response/p3 caches, branch memo, and page-table response cache.
	// Do not roll back last_rss_watchdog_ms once Stage 1 begins mutating caches.
	mut http_cache := h.web_tools_st.http_fetch_cache
	http_evicted := http_cache.evict_for_pressure()
	resp_evicted := if h.infra_st.resp_store != unsafe { nil } {
		h.infra_st.resp_store.evict_expired()
	} else {
		0
	}
	mut search_evicted := 0
	h.tool_ctx_mu.@lock()
	if h.tool_ctx != unsafe { nil } && h.tool_ctx.search_cache != unsafe { nil } {
		search_evicted = h.tool_ctx.search_cache.evict_for_pressure()
	}
	h.tool_ctx_mu.unlock()
	mut p3_st := admin.p3_compat_state(mut h.admin_st)
	p3_evicted := p3_st.evict_caches_for_pressure()
	mut bm_evicted := 0
	if h.branch_memo != unsafe { nil } {
		bm_evicted = h.branch_memo.stats().size
		h.branch_memo.clear()
	}
	mut pt_rc_evicted := 0
	if h.pt != unsafe { nil } && stdatomic.load_u64(&h.rss_watchdog_stopping) == 0
		&& h.is_rss_watchdog_idle() {
		mut pt_ref := h.pt
		mut rc_box := &pt_rc_evicted
		h.with_rss_pool_lock(fn [mut pt_ref, mut rc_box] () {
			unsafe {
				*rc_box = pt_ref.response_cache.entries.len
			}
			pt_ref.response_cache.entries.clear()
			pt_ref.response_cache.order.clear()
			pt_ref.response_cache.tick = 0
		})
	}
	mut rss_after := u64(0)
	mut did_gc := false
	if stdatomic.load_u64(&h.rss_watchdog_stopping) == 0 && h.is_rss_watchdog_idle() {
		rss_after = sys.trigger_host_gc_unmap()
		did_gc = true
	}
	mut vision_evicted := 0
	mut pt_chats_evicted := 0
	mut sched_chats_evicted := 0
	mut dw_evicted := 0
	mut host_kv_evicted := 0
	mut gdn_evicted := 0
	mut ple_trimmed := 0
	// Stage 2: unpinned vision caches, host chat pools, and idle draft windows.
	if did_gc && rss_after > threshold && stdatomic.load_u64(&h.rss_watchdog_stopping) == 0
		&& h.is_rss_watchdog_idle() {
		if h.opts.model != unsafe { nil } && h.opts.model.vision_enc != unsafe { nil } {
			mut ve := h.opts.model.vision_enc
			vision_evicted = ve.evict_caches_for_pressure()
		}
		if (h.pt != unsafe { nil } || h.sched != unsafe { nil })
			&& stdatomic.load_u64(&h.rss_watchdog_stopping) == 0 && h.is_rss_watchdog_idle() {
			mut pt_ref := h.pt
			mut sched_ref := h.sched
			mut ptc_box := &pt_chats_evicted
			mut sc_box := &sched_chats_evicted
			h.with_rss_pool_lock(fn [mut pt_ref, mut sched_ref, mut ptc_box, mut sc_box] () {
				if pt_ref != unsafe { nil } {
					cleared_pt, _ := pt_ref.host_chats_pool.clear_for_pressure()
					unsafe {
						*ptc_box = cleared_pt
					}
				}
				if sched_ref != unsafe { nil } {
					cleared_sc, _ := sched_ref.host_chats.clear_for_pressure()
					unsafe {
						*sc_box = cleared_sc
					}
				}
			})
		}
		if h.draft_windows != unsafe { nil } && stdatomic.load_u64(&h.rss_watchdog_stopping) == 0
			&& h.is_rss_watchdog_idle() {
			dw_evicted = h.draft_windows.evict_idle_for_pressure()
		}
		if stdatomic.load_u64(&h.rss_watchdog_stopping) == 0 && h.is_rss_watchdog_idle() {
			rss_after = sys.trigger_host_gc_unmap()
		}
	}
	// Stage 3: host KV pool excess eviction, unpinned GDN slabs, and PLE mmap trim.
	if did_gc && rss_after > threshold && stdatomic.load_u64(&h.rss_watchdog_stopping) == 0
		&& h.is_rss_watchdog_idle() {
		excess := rss_after - threshold
		if h.pt != unsafe { nil } || h.sched != unsafe { nil } {
			mut pt_ref := h.pt
			mut sched_ref := h.sched
			mut hkv_box := &host_kv_evicted
			mut gdn_box := &gdn_evicted
			h.with_rss_pool_lock(fn [mut pt_ref, mut sched_ref, excess, mut hkv_box, mut gdn_box] () {
				if pt_ref != unsafe { nil } {
					ev_hkv, _ := pt_ref.evict_host_kv_for_pressure(excess)
					unsafe {
						*hkv_box = ev_hkv
					}
				}
				if sched_ref != unsafe { nil } {
					ev_gdn, _, evicted_ids := sched_ref.gdn_milestones.evict_unpinned_slabs_for_pressure()
					for cid in evicted_ids {
						if cid >= 0 {
							sched_ref.radix_tree.clear_gdn_checkpoint(cid)
							sched_ref.prefix_ring_records.delete(cid)
						}
					}
					unsafe {
						*gdn_box = ev_gdn
					}
				}
			})
		}
		if h.opts.model != unsafe { nil } && stdatomic.load_u64(&h.rss_watchdog_stopping) == 0
			&& h.is_rss_watchdog_idle() {
			if mut ple_tbl := h.opts.model.ple {
				ple_trimmed = ple_tbl.trim_mmap_rss()
			}
		}
		if stdatomic.load_u64(&h.rss_watchdog_stopping) == 0 && h.is_rss_watchdog_idle() {
			rss_after = sys.trigger_host_gc_unmap()
		}
	}
	if !did_gc {
		return false
	}
	stdatomic.store_u64(&h.last_rss_gc_ms, now_ms)
	stdatomic.store_u64(&h.last_rss_post_gc_bytes, if rss_after > 0 { rss_after } else { rss })
	gc := sys.read_host_gc_usage()
	eprintln('[engine-synthesis] WARN host_rss_watchdog: rss_before_bytes=${rss} rss_after_bytes=${rss_after} threshold_bytes=${threshold} gc_heap_bytes=${gc.heap_bytes} gc_free_bytes=${gc.free_bytes} gc_unmapped_bytes=${gc.unmapped_bytes} evicted_http=${http_evicted} evicted_search=${search_evicted} evicted_resp=${resp_evicted} evicted_p3=${p3_evicted} evicted_branch_memo=${bm_evicted} evicted_pt_rc=${pt_rc_evicted} evicted_vision=${vision_evicted} evicted_pt_chats=${pt_chats_evicted} evicted_sched_chats=${sched_chats_evicted} evicted_draft_win=${dw_evicted} evicted_host_kv=${host_kv_evicted} evicted_gdn=${gdn_evicted} ple_trimmed_slices=${ple_trimmed}')
	return true
}

pub fn (mut h Handler) start_host_rss_watchdog_loop(stop_ch chan bool, done_ch chan bool) {
	defer {
		select {
			done_ch <- true {
			}
			else {
			}
		}
	}
	for {
		select {
			_ := <-stop_ch {
				stdatomic.store_u64(&h.rss_watchdog_stopping, 1)
				return
			}
			_ := <-h.rss_wake_ch {
				if stdatomic.load_u64(&h.rss_watchdog_stopping) != 0 {
					return
				}
				_ = h.check_host_rss_watchdog()
			}
			time.Duration(host_rss_watchdog_min_interval_ms) * time.millisecond {
				if stdatomic.load_u64(&h.rss_watchdog_stopping) != 0 {
					return
				}
				_ = h.check_host_rss_watchdog()
			}
		}
	}
}

fn (mut h Handler) check_host_rss_watchdog() bool {
	return h.check_host_rss_watchdog_at(u64(time.sys_mono_now() / 1_000_000), 0)
}

fn (mut h Handler) notify_active_jobs_drained() {
	select {
		h.infra_st.drain_ch <- true {
		}
		else {
		}
	}
	select {
		h.rss_wake_ch <- true {
		}
		else {
		}
	}
}

// read_csprng_bytes reads cryptographically secure random bytes from /dev/urandom,
// failing fast if unavailable instead of falling back to predictable PRNG state.
pub fn read_csprng_bytes(n int) []u8 {
	if n <= 0 {
		return []u8{}
	}
	mut f := os.open('/dev/urandom') or {
		panic('fatal: cannot open /dev/urandom for cryptographic secret: ${err}')
	}
	defer {
		f.close()
	}
	mut buf := []u8{len: n}
	mut off := 0
	for off < n {
		got := f.read(mut buf[off..]) or {
			panic('fatal: /dev/urandom read failed for cryptographic secret: ${err}')
		}
		if got <= 0 {
			panic('fatal: unexpected EOF reading /dev/urandom for cryptographic secret')
		}
		off += got
	}
	return buf
}

pub fn (mut h Handler) close_resources() {
	if h.owner != unsafe { nil } {
		h.owner.stop()
		h.owner = unsafe { nil }
	}
	if h.infra_st != unsafe { nil } {
		h.infra_st.close_all()
	}
	if h.draft_windows != unsafe { nil } {
		h.draft_windows.close()
		h.draft_windows = unsafe { nil }
	}
	if h.fwd_state != unsafe { nil } {
		h.fwd_state.draft_windows = unsafe { nil }
	}
	if h.admin_st.nvml_probe != unsafe { nil } {
		h.admin_st.nvml_probe.close()
	}
	if h.security_st.rate_limiter != unsafe { nil } {
		rate_limit_reset_state(mut h.security_st.rate_limiter)
	}
}

pub fn start_server_with_opts(mut cfg_store config.ConfigStore, mut pt scheduler.PageTable, opts ServerOptions) ! {
	cfg := cfg_store.snapshot()
	mut handler := new_handler(mut cfg_store, mut pt, opts)
	mut handler_ptr := &handler
	handler_ptr.bind_handler_callbacks()
	bind_addr := '${opts.host}:${cfg.port}'
	mut listener := if opts.host == '0.0.0.0' || opts.host == '::' || opts.host == '' {
		net.listen_tcp(.ip6, '[::]:${cfg.port}', dualstack: true) or {
			net.listen_tcp(.ip, '0.0.0.0:${cfg.port}')!
		}
	} else if opts.host.contains(':') {
		net.listen_tcp(.ip6, '[${opts.host}]:${cfg.port}', dualstack: true)!
	} else {
		net.listen_tcp(.ip, bind_addr)!
	}
	rss_stop_ch := chan bool{cap: 1}
	rss_done_ch := chan bool{cap: 1}
	spawn handler_ptr.start_host_rss_watchdog_loop(rss_stop_ch, rss_done_ch)
	defer {
		stdatomic.store_u64(&handler_ptr.rss_watchdog_stopping, 1)
		select {
			rss_stop_ch <- true {
			}
			else {
			}
		}
		_ = <-rss_done_ch
		listener.close() or {
			eprintln('[engine-synthesis] warning: listener close failed: ${err}')
		}
		handler_ptr.close_resources()
	}
	listener.set_accept_timeout(1 * time.second)
	max_http_conns := 512
	conn_ch := chan &net.TcpConn{cap: max_http_conns}
	max_workers := 64
	for _ in 0 .. max_workers {
		spawn fn [mut handler_ptr, conn_ch] () {
			for {
				mut c := <-conn_ch or { break }
				c.set_read_timeout(15 * time.second)
				handler_ptr.serve_tcp_conn(mut c)
			}
		}()
	}
	mut accept_errs := 0
	println('[engine-synthesis] HTTP server listening on ${bind_addr} (served=${cfg.served_name}, cache_mode=${opts.cache_mode}, auth=${opts.api_key.len > 0}, chunked_sse=true)')
	for {
		mut conn := listener.accept() or {
			if err.code() == net.err_timed_out_code {
				accept_errs = 0
				continue
			}
			accept_errs++
			if accept_errs <= 5 || accept_errs % 100 == 0 {
				eprintln('[engine-synthesis] accept() failed (${accept_errs}): ${err}')
			}
			if accept_errs >= 1000 {
				break
			}
			continue
		}
		accept_errs = 0
		mut queued := false
		select {
			conn_ch <- conn {
				queued = true
			}
			else {
				queued = false
			}
		}
		if !queued {
			_ = conn.write_string('HTTP/1.1 503 Service Unavailable\r\nContent-Type: application/json\r\nContent-Length: 43\r\nConnection: close\r\n\r\n{"error":"server connection limit reached"}') or {
				eprintln('[server] warning: 503 connection-limit write failed: ${err}')
				0
			}
			conn.close() or {
				eprintln('[engine-synthesis] warning: connection close failed: ${err}')
			}
			continue
		}
	}
	conn_ch.close()
}

pub fn start_server(mut cfg_store config.ConfigStore, mut pt scheduler.PageTable) ! {
	start_server_with_opts(mut cfg_store, mut pt, ServerOptions{})!
}

// quantize_dflash_draft_limit maps raw_limit into {0, 1, 3, 5, 7, 11, 14} so verify
// rows = limit + 1 stays in {2, 4, 6, 8, 12, 15}. Values 8..9 snap down to 7
// (cur_rows=8) to avoid crossing the cur_rows > 8 fast-path cliff into cur_rows=12,
// while raw_limit >= 10 still quantizes up to 11/14.
pub fn quantize_dflash_draft_limit(raw_limit int) int {
	if raw_limit >= 14 {
		return 14
	} else if raw_limit <= 0 {
		return 0
	} else if raw_limit <= 1 {
		return 1
	} else if raw_limit <= 3 {
		return 3
	} else if raw_limit <= 5 {
		return 5
	} else if raw_limit <= 9 {
		return 7
	} else if raw_limit <= 11 {
		return 11
	}
	return 14
}

// sched_owner_mode_from_env — R-3 §7.2 toggle reader.
// unset | '' | 'continuous'      -> .continuous (default batched mixed-row forward, §I4)
// '0' | 'off' | 'false'          -> .off        (handler-driven path)
// '1' | 'on' | 'true' | 'serial' -> .serial     (owner thread, one forward per active row)
// Anything else returns .off so a typo can never silently change engine behaviour.
pub fn sched_owner_mode_from_opt(raw_mode string) scheduler.SchedMode {
	env := raw_mode.trim_space().to_lower()
	match env {
		'0', 'off', 'false' {
			return .off
		}
		'1', 'on', 'true', 'serial' {
			return .serial
		}
		'', 'continuous' {
			return .continuous
		}
		else {
			return .off
		}
	}
}

pub fn resolve_stop_tokens_from_tok_and_eos(tok_opt ?&tokenizer.BpeTokenizer, model_eos_id int) []u32 {
	mut stops := []u32{}
	if tok := tok_opt {
		for name in ['<|endoftext|>', '<|im_end|>', '</s>'] {
			if id := tok.added_tokens[name] {
				if id !in stops {
					stops << id
				}
			} else if id := tok.vocab[name] {
				if id !in stops {
					stops << id
				}
			}
		}
	}
	if model_eos_id > 0 && u32(model_eos_id) !in stops {
		stops << u32(model_eos_id)
	}
	if stops.len == 0 {
		stops = [u32(151643), u32(151645)]
	}
	return stops
}

pub fn resolve_stop_tokens_from_tok(tok_opt ?&tokenizer.BpeTokenizer) []u32 {
	return resolve_stop_tokens_from_tok_and_eos(tok_opt, -1)
}
