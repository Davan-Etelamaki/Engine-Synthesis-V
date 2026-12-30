module http
import sys
import contracts

import config
import net
import os
import scheduler
import server.admin
import server.infra
import sync
import sync.stdatomic
import time
import tokenizer

fn (mut h Handler) refresh_telemetry_snapshot_from_snap(snap &infra.TelemetrySnapshot) {
	admin.publish_telemetry_snapshot(mut h.infra_st.tel_bus, snap)
}

fn (mut h Handler) snapshot_telemetry_unlocked() infra.TelemetrySnapshot {
	return admin.collect_telemetry_snapshot_from_refs(h.sched, h.cfg_store)
}

fn (mut h Handler) prime_telemetry_snapshot() {
	if h.infra_st == unsafe { nil } || h.infra_st.tel_bus == unsafe { nil } {
		return
	}
	h.mu.@lock()
	snap := h.snapshot_telemetry_unlocked()
	h.mu.unlock()
	h.refresh_telemetry_snapshot_from_snap(&snap)
}

pub fn (mut h Handler) refresh_telemetry_snapshot() {
	h.ensure_callbacks_bound()
	h.prime_telemetry_snapshot()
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
		return false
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
	hw := sys.probe_hardware_resources_cached('/', 2000)
	// Base trigger on process-attributable RSS+swap (never unrelated cgroup neighbors);
	// allow PSI memory stalls to trigger only when this process holds >= 50% of threshold.
	rss := if rss_override > 0 {
		rss_override
	} else {
		admin.read_process_rss_plus_swap_bytes()
	}
	if rss == 0 {
		return false
	}
	cfg := h.cfg_store.snapshot()
	threshold := host_rss_high_water_bytes_with_cgroup(cfg.host_ram_limit_mb, hw.cgroup_high_bytes,
		hw.cgroup_max_bytes)
	psi_trigger := rss_override == 0 && hw.psi_memory.available
		&& (hw.psi_memory.some_avg10 >= 10.0 || hw.psi_memory.full_avg10 >= 1.0)
		&& rss >= threshold / 2
	if rss <= threshold && !psi_trigger {
		return false
	}
	last_post_gc := stdatomic.load_u64(&h.last_rss_post_gc_bytes)
	last_gc_ms := stdatomic.load_u64(&h.last_rss_gc_ms)
	grew_enough := last_post_gc == 0
		|| (rss >= last_post_gc && rss - last_post_gc >= host_rss_gc_growth_step_bytes)
	interval_elapsed := now_ms >= last_gc_ms && now_ms - last_gc_ms >= host_rss_gc_recheck_interval_ms
	if !grew_enough && !interval_elapsed && !psi_trigger {
		return false
	}
	if stdatomic.load_u64(&h.rss_watchdog_stopping) != 0 || !h.is_rss_watchdog_idle() {
		_ = stdatomic.compare_and_swap_u64(&h.last_rss_watchdog_ms, now_ms, prev_ms)
		return false
	}
	// Stage 1: small HTTP/search/response/p3 caches, branch memo, and page-table response cache,
	// serialized under with_rss_pool_lock with an active-job recheck inside the lock.
	mut stage1_ran := false
	mut http_evicted := 0
	mut resp_evicted := 0
	mut search_evicted := 0
	mut p3_evicted := 0
	mut bm_evicted := 0
	mut pt_rc_evicted := 0
	mut h_self := unsafe { &h }
	mut s1_ok_box := &stage1_ran
	mut http_box := &http_evicted
	mut resp_box := &resp_evicted
	mut search_box := &search_evicted
	mut p3_box := &p3_evicted
	mut bm_box := &bm_evicted
	mut rc_box := &pt_rc_evicted
	h.with_rss_pool_lock(fn [mut h_self, mut s1_ok_box, mut http_box, mut resp_box, mut search_box, mut p3_box, mut bm_box, mut rc_box] () {
		if stdatomic.load_u64(&h_self.rss_watchdog_stopping) != 0 || !h_self.is_rss_watchdog_idle() {
			return
		}
		unsafe {
			*s1_ok_box = true
		}
		if h_self.web_tools_st != unsafe { nil } && h_self.web_tools_st.http_fetch_cache != unsafe { nil } {
			mut http_cache := h_self.web_tools_st.http_fetch_cache
			unsafe {
				*http_box = http_cache.evict_for_pressure()
			}
		}
		if h_self.infra_st != unsafe { nil } && h_self.infra_st.resp_store != unsafe { nil } {
			unsafe {
				*resp_box = h_self.infra_st.resp_store.evict_expired()
			}
		}
		h_self.tool_ctx_mu.@lock()
		if h_self.tool_ctx != unsafe { nil } && h_self.tool_ctx.search_cache != unsafe { nil } {
			unsafe {
				*search_box = h_self.tool_ctx.search_cache.evict_for_pressure()
			}
		}
		h_self.tool_ctx_mu.unlock()
		if h_self.admin_st != unsafe { nil } {
			mut p3_st := admin.p3_compat_state(mut h_self.admin_st)
			unsafe {
				*p3_box = p3_st.evict_caches_for_pressure()
			}
		}
		if h_self.branch_memo != unsafe { nil } {
			unsafe {
				*bm_box = h_self.branch_memo.stats().size
			}
			h_self.branch_memo.clear()
		}
		if h_self.pt != unsafe { nil } {
			mut pt_ref := h_self.pt
			unsafe {
				*rc_box = pt_ref.response_cache.entries.len
			}
			pt_ref.response_cache.entries = map[u64]contracts.ResponseCacheEntry{}
			pt_ref.response_cache.order = []u64{}
			pt_ref.response_cache.total_bytes = 0
			pt_ref.response_cache.tick = 0
		}
	})
	if !stage1_ran {
		_ = stdatomic.compare_and_swap_u64(&h.last_rss_watchdog_ms, now_ms, prev_ms)
		return false
	}
	stage1_evicted := http_evicted + search_evicted + resp_evicted + p3_evicted + bm_evicted + pt_rc_evicted
	mut rss_after := rss
	mut did_gc := false
	// Avoid redundant STW GC pauses when Stage 1 freed nothing since the prior GC tick.
	if stage1_evicted > 0 && stdatomic.load_u64(&h.rss_watchdog_stopping) == 0
		&& h.is_rss_watchdog_idle() {
		rss_after = sys.trigger_host_gc_unmap()
		did_gc = true
	}
	mut vision_evicted := 0
	mut pt_chats_evicted := 0
	mut sched_chats_evicted := 0
	mut suffix_evicted := 0
	mut sess_pat_evicted := 0
	mut dw_evicted := 0
	mut host_kv_evicted := 0
	mut gdn_evicted := 0
	mut scratch_evicted := 0
	mut dsa_evicted := 0
	mut dsa_invalidated_nodes := 0
	mut ple_trimmed := 0
	// Stage 2: unpinned vision caches, host chat pools, suffix/session drafter stores, and idle draft windows.
	if (rss_after > threshold || psi_trigger) && stdatomic.load_u64(&h.rss_watchdog_stopping) == 0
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
			mut sfx_box := &suffix_evicted
			mut sp_box := &sess_pat_evicted
			h.with_rss_pool_lock(fn [mut pt_ref, mut sched_ref, mut ptc_box, mut sc_box, mut sfx_box, mut sp_box] () {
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
					if sched_ref.suffix_drafter.nodes.len > 1 {
						unsafe {
							*sfx_box = sched_ref.suffix_drafter.nodes.len
						}
						sched_ref.suffix_drafter.reset()
					}
					if sched_ref.spec_ctrl.session_patterns.sessions.len > 0 {
						unsafe {
							*sp_box = sched_ref.spec_ctrl.session_patterns.clear()
						}
					}
				}
			})
		}
		if h.draft_windows != unsafe { nil } && stdatomic.load_u64(&h.rss_watchdog_stopping) == 0
			&& h.is_rss_watchdog_idle() {
			dw_evicted = h.draft_windows.evict_idle_for_pressure()
		}
	}
	// Stage 3: host KV pool excess eviction, unpinned GDN slabs, NemoChonk DSA cache, and PLE mmap trim.
	if (rss_after > threshold || psi_trigger) && stdatomic.load_u64(&h.rss_watchdog_stopping) == 0
		&& h.is_rss_watchdog_idle() {
		excess := if rss_after > threshold { rss_after - threshold } else { rss_after / 4 }
		mut mdl_dsa := h.opts.model
		if h.pt != unsafe { nil } || h.sched != unsafe { nil }
			|| (mdl_dsa != unsafe { nil } && mdl_dsa.active_arch.family == .nemochonk
				&& mdl_dsa.nc_engine != unsafe { nil }) {
			mut pt_ref := h.pt
			mut sched_ref := h.sched
			mut hkv_box := &host_kv_evicted
			mut gdn_box := &gdn_evicted
			mut scratch_box := &scratch_evicted
			mut dsa_box := &dsa_evicted
			mut dsa_inv_box := &dsa_invalidated_nodes
			h.with_rss_pool_lock(fn [mut pt_ref, mut sched_ref, mut mdl_dsa, excess, mut hkv_box, mut gdn_box, mut scratch_box, mut dsa_box, mut dsa_inv_box] () {
				if pt_ref != unsafe { nil } {
					ev_hkv, _ := pt_ref.evict_host_kv_for_pressure(excess)
					unsafe {
						*hkv_box = ev_hkv
					}
				}
				if sched_ref != unsafe { nil } {
					// Stage 3 skips active in_use GDN milestones to prevent UAF on live slots;
					// evict only unpinned slabs and drain any evicted checkpoints recorded earlier.
					ev_gdn, _, evicted_ids := sched_ref.gdn_milestones.evict_unpinned_slabs_for_pressure()
					for cid in evicted_ids {
						if cid >= 0 {
							sched_ref.radix_tree.clear_gdn_checkpoint(cid)
							admin.release_prefix_ring_entry(mut pt_ref, mut sched_ref, cid)
						}
					}
					for cid in sched_ref.gdn_milestones.drain_evicted_ckpts() {
						if cid >= 0 && !sched_ref.gdn_milestones.contains(cid) {
							sched_ref.radix_tree.clear_gdn_checkpoint(cid)
							admin.release_prefix_ring_entry(mut pt_ref, mut sched_ref, cid)
						}
					}
					ev_scratch := sched_ref.scratch_pool.evict_for_pressure()
					unsafe {
						*gdn_box = ev_gdn
						*scratch_box = ev_scratch
					}
				}
				if mdl_dsa != unsafe { nil } && mdl_dsa.active_arch.family == .nemochonk
					&& mdl_dsa.nc_engine != unsafe { nil } {
					mut protected_set := map[int]bool{}
					if pt_ref != unsafe { nil } {
						for pid, cnt in pt_ref.pinned_sys_pages {
							if pid >= 0 && cnt > 0 {
								protected_set[pid] = true
							}
						}
						for _, entry in pt_ref.sys_stash {
							for pid in entry.page_ids {
								if pid >= 0 {
									protected_set[pid] = true
								}
							}
						}
					}
					mut protected_pids := []int{cap: protected_set.len}
					for pid, _ in protected_set {
						protected_pids << pid
					}
					ev_dsa, evicted_pids, _ := mdl_dsa.nc_engine.evict_dsa_page_cache_for_pressure_except(excess,
						protected_pids)
					inv_nodes := admin.invalidate_evicted_dsa_pages(mut pt_ref, mut sched_ref,
						evicted_pids)
					unsafe {
						*dsa_box = ev_dsa
						*dsa_inv_box = inv_nodes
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
	}
	stage23_evicted := vision_evicted + pt_chats_evicted + sched_chats_evicted + suffix_evicted + sess_pat_evicted + dw_evicted + host_kv_evicted + gdn_evicted + scratch_evicted + dsa_evicted + dsa_invalidated_nodes + ple_trimmed
	// At most one final STW GC pass if Stage 2+3 freed memory or no prior GC tick ran.
	if (stage23_evicted > 0 || (!did_gc && (last_post_gc == 0 || interval_elapsed)))
		&& stdatomic.load_u64(&h.rss_watchdog_stopping) == 0 && h.is_rss_watchdog_idle() {
		rss_after = sys.trigger_host_gc_unmap()
		did_gc = true
	}
	if !did_gc {
		return false
	}
	stdatomic.store_u64(&h.last_rss_gc_ms, now_ms)
	stdatomic.store_u64(&h.last_rss_post_gc_bytes, if rss_after > 0 { rss_after } else { rss })
	gc := sys.read_host_gc_usage()
	eprintln('[engine-synthesis] WARN host_rss_watchdog: rss_before_bytes=${rss} rss_after_bytes=${rss_after} threshold_bytes=${threshold} gc_heap_bytes=${gc.heap_bytes} gc_free_bytes=${gc.free_bytes} gc_unmapped_bytes=${gc.unmapped_bytes} evicted_http=${http_evicted} evicted_search=${search_evicted} evicted_resp=${resp_evicted} evicted_p3=${p3_evicted} evicted_branch_memo=${bm_evicted} evicted_pt_rc=${pt_rc_evicted} evicted_vision=${vision_evicted} evicted_pt_chats=${pt_chats_evicted} evicted_sched_chats=${sched_chats_evicted} evicted_suffix=${suffix_evicted} evicted_sess_pat=${sess_pat_evicted} evicted_draft_win=${dw_evicted} evicted_host_kv=${host_kv_evicted} evicted_gdn=${gdn_evicted} evicted_scratch=${scratch_evicted} evicted_dsa=${dsa_evicted} invalidated_dsa_nodes=${dsa_invalidated_nodes} ple_trimmed_slices=${ple_trimmed}')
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

fn serve_http_conn_bounded_wg(mut h Handler, mut conn net.TcpConn, sem chan bool, mut wg sync.WaitGroup) {
	defer {
		_ = <-sem
		wg.done()
	}
	conn.set_read_timeout(15 * time.second)
	h.serve_tcp_conn(mut conn)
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
	max_workers := 512
	conn_sem := chan bool{cap: max_workers}
	mut wg := sync.new_waitgroup()
	mut accept_errs := 0
	println('[engine-synthesis] HTTP server listening on ${bind_addr} (served=${cfg.served_name}, cache_mode=${opts.cache_mode}, auth=${opts.api_key.len > 0}, chunked_sse=true)')
	for !handler_ptr.infra_st.is_shutdown_requested() {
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
		if handler_ptr.infra_st.is_shutdown_requested() {
			conn.close() or {
				eprintln('[engine-synthesis] warning: connection close failed during shutdown: ${err}')
			}
			break
		}
		mut admitted := false
		select {
			conn_sem <- true {
				admitted = true
			}
			else {
				admitted = false
			}
		}
		if !admitted {
			_ = conn.write_string('HTTP/1.1 503 Service Unavailable\r\nContent-Type: application/json\r\nContent-Length: 43\r\nConnection: close\r\n\r\n{"error":"server connection limit reached"}') or {
				eprintln('[server] warning: 503 connection-limit write failed: ${err}')
				0
			}
			conn.close() or {
				eprintln('[engine-synthesis] warning: connection close failed: ${err}')
			}
			continue
		}
		wg.add(1)
		spawn serve_http_conn_bounded_wg(mut handler_ptr, mut conn, conn_sem, mut wg)
	}
	wg.wait()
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
