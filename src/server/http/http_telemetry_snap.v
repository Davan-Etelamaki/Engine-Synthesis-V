// Server lifecycle, telemetry snapshot bus forwarding, cached admin poll HTTP
// handlers, and host RSS watchdog dispatch delegating cohesive logic to server.admin.
module http

import config
import net
import net.http as nhttp
import os
import scheduler
import server.admin
import server.infra
import server.protocols.openai
import sync
import sync.stdatomic
import sys
import time
import tokenizer

pub const host_rss_default_high_water_bytes = u64(8) * 1024 * 1024 * 1024
pub const host_rss_gc_growth_step_bytes = u64(512) * 1024 * 1024
pub const host_rss_gc_recheck_interval_ms = u64(300_000)
const host_rss_watchdog_min_interval_ms = u64(15_000)

fn (mut h Handler) poll_cache_key(slot int, cfg_epoch u64, kopts admin.PollKeyOptions) u64 {
	tel := h.get_telemetry_snapshot()
	return admin.compute_poll_cache_key(slot, cfg_epoch, kopts, admin.PollKeyRefs{
		poll_cache: h.poll_cache
		infra_st:   h.infra_st
		metrics:    h.metrics
		admin_st:   h.admin_st
		sched:      h.sched
		image_st:   h.image_st
		owner:      h.owner
		owner_mode: h.owner_mode
		tel:        tel
	})
}

fn (mut h Handler) cached_health_full_resp() nhttp.Response {
	has_vision := h.opts.model != unsafe { nil } && h.opts.model.has_vision_encoder()
	has_llm := h.has_llm_backend()
	kopts := admin.PollKeyOptions{
		include_p3_hist: true
		include_image:   true
		include_owner:   true
	}
	mut h_self := unsafe { &h }
	key_fn := fn [mut h_self, kopts, has_vision, has_llm] () u64 {
		cfg := h_self.cfg_store.snapshot()
		mut key := h_self.poll_cache_key(admin.poll_slot_health_auth, cfg.epoch, kopts)
		key = admin.poll_mix_str(key, cfg.draft_mode)
		key = admin.poll_mix_bool(key, has_vision)
		return admin.poll_mix_bool(key, has_llm)
	}
	return admin.serve_cached_poll_resp(h.poll_cache, admin.poll_slot_health_auth, true, key_fn,
		fn [mut h_self, has_vision, has_llm] () nhttp.Response {
			cfg := h_self.cfg_store.snapshot()
			ms := h_self.metrics.read_snapshot()
			h_tel := h_self.get_telemetry_snapshot()
			h_alarm_sched_m := infra_to_sched_metrics(&h_tel.sched_m)
			h_alarms := h_self.collect_wiring_alarms(&cfg, &h_alarm_sched_m, ms.requests_total,
				ms.hook_accepted_draft + h_tel.sched_m.acc_a, ms.hook_proposed_draft + h_tel.sched_m.acc_w,
				ms.dflash_drafts_total, ms.dflash_ctx_kv_appends_total, h_tel.eager_fallback)
			body := admin.build_health_full_body_json(&cfg, ms.active_jobs, h_self.owner_mode,
				h_self.owner, &h_tel, h_alarms, h_self.image_st, has_llm, has_vision)
			return infra.json_resp(.ok, body)
		})
}

fn (mut h Handler) cached_metrics_resp(req nhttp.Request, query map[string]string) nhttp.Response {
	if req.method != .get && req.method != .head {
		return infra.err_resp(.method_not_allowed, 'GET or HEAD required on /metrics', 'method_not_allowed')
	}
	mut accept_hdr := ''
	if accept_val := req.header.get(.accept) {
		accept_hdr = accept_val
	}
	want_json := (query['format'] or { '' }).to_lower() == 'json'
		|| accept_hdr.contains('application/json')
	slot := if want_json { admin.poll_slot_metrics_json } else { admin.poll_slot_metrics_prom }
	kopts := admin.PollKeyOptions{
		include_p3_hist: true
		include_image:   true
		include_owner:   true
		include_lane:    true
	}
	mut h_self := unsafe { &h }
	return admin.serve_cached_poll_resp(h.poll_cache, slot, want_json,
		fn [mut h_self, slot, kopts] () u64 {
			return h_self.poll_cache_key(slot, h_self.cfg_store.snapshot().epoch, kopts)
		}, fn [mut h_self, req, query] () nhttp.Response {
			mut m_resp := h_self.handle_metrics_with_image(req, query)
			if m_resp.status_code == 200 && !infra.header_get_opt(m_resp.header, .content_type).contains('application/json') {
				m_resp.body += admin.owner_loop_metrics_prometheus(h_self.owner)
			}
			return m_resp
		})
}

fn (mut h Handler) cached_telemetry_resp(req nhttp.Request) nhttp.Response {
	if req.method != .get {
		return infra.err_resp(.method_not_allowed, 'GET required on /v1/telemetry', 'method_not_allowed')
	}
	kopts := admin.PollKeyOptions{
		include_expert_heat: true
	}
	mut h_self := unsafe { &h }
	return admin.serve_cached_poll_resp(h.poll_cache, admin.poll_slot_telemetry, true,
		fn [mut h_self, kopts] () u64 {
			return h_self.poll_cache_key(admin.poll_slot_telemetry, h_self.cfg_store.snapshot().epoch,
				kopts)
		}, fn [mut h_self, req] () nhttp.Response {
			return h_self.admin_st.handle_telemetry(req)
		})
}

fn (mut h Handler) cached_props_status_resp(req nhttp.Request) nhttp.Response {
	if req.method != .get {
		return infra.err_resp(.method_not_allowed, 'GET required', 'method_not_allowed')
	}
	kopts := admin.PollKeyOptions{
		include_owner: true
	}
	mut h_self := unsafe { &h }
	return admin.serve_cached_poll_resp(h.poll_cache, admin.poll_slot_props_status, true,
		fn [mut h_self, kopts] () u64 {
			cfg := h_self.cfg_store.snapshot()
			key := h_self.poll_cache_key(admin.poll_slot_props_status, cfg.epoch, kopts)
			return admin.poll_mix_str(key, cfg.draft_mode)
		}, fn [mut h_self, req] () nhttp.Response {
			return openai.handle_props_status(mut h_self.openai_st, req)
		})
}

fn (mut h Handler) cached_expert_heat_resp() nhttp.Response {
	mut h_self := unsafe { &h }
	return admin.serve_cached_poll_resp(h.poll_cache, admin.poll_slot_expert_heat, true,
		fn [h_self] () u64 {
			return admin.compute_expert_heat_cache_key(h_self.admin_st)
		}, fn [h_self] () nhttp.Response {
			return infra.json_resp(.ok, admin.build_expert_heat_json_body(h_self.admin_st))
		})
}

fn (mut h Handler) refresh_telemetry_snapshot_from_snap(snap &infra.TelemetrySnapshot) {
	admin.publish_telemetry_snapshot(mut h.infra_st.tel_bus, snap)
	if h.poll_cache != unsafe { nil } {
		h.poll_cache.bump_telemetry_epoch()
	}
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
	return active == 0 && admin.is_image_subsystem_idle(h.image_st)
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

fn (mut h Handler) read_rss_swap_cached_at(now_ms u64, ttl_ms u64) u64 {
	h.rss_swap_cache_mu.@lock()
	cached_ms := h.rss_swap_cached_ms
	cached_b := h.rss_swap_cached_bytes
	gen_before := h.rss_swap_cache_gen
	h.rss_swap_cache_mu.unlock()
	if cached_ms > 0 && now_ms >= cached_ms && (now_ms - cached_ms) < ttl_ms && cached_b > 0 {
		return cached_b
	}
	fresh := admin.read_process_rss_plus_swap_bytes()
	if fresh > 0 {
		h.rss_swap_cache_mu.@lock()
		if h.rss_swap_cache_gen == gen_before
			&& (h.rss_swap_cached_ms == 0 || now_ms >= h.rss_swap_cached_ms) {
			h.rss_swap_cached_bytes = fresh
			h.rss_swap_cached_ms = now_ms
		}
		h.rss_swap_cache_mu.unlock()
	}
	return fresh
}

fn (mut h Handler) invalidate_rss_swap_cache() {
	h.rss_swap_cache_mu.@lock()
	h.rss_swap_cache_gen++
	h.rss_swap_cached_ms = 0
	h.rss_swap_cached_bytes = 0
	h.rss_swap_cache_mu.unlock()
}

fn (h &Handler) read_hw_snapshot() sys.HardwareResourceSnapshot {
	if h.hw_snapshot_fn != unsafe { nil } {
		return h.hw_snapshot_fn()
	}
	return sys.probe_hardware_resources_cached('/', 2000)
}

fn (mut h Handler) check_memory_pressure_admission(path string) ?nhttp.Response {
	return h.check_memory_pressure_admission_at(path, u64(time.sys_mono_now() / 1_000_000), 0, 0)
}

// check_memory_pressure_admission_at sheds heavy LLM inference routes with HTTP 503
// when RSS+swap reaches >= 88% of cgroup memory.high even after a non-blocking reclaim pass.
pub fn (mut h Handler) check_memory_pressure_admission_at(path string, now_ms u64, rss_override u64, cgroup_high_override u64) ?nhttp.Response {
	if !admin.is_memory_shed_route(path) {
		return none
	}
	cg_high := if cgroup_high_override > 0 {
		cgroup_high_override
	} else {
		h.read_hw_snapshot().cgroup_high_bytes
	}
	if cg_high == 0 {
		return none
	}
	shed_limit := admin.percent_of_u64(cg_high, admin.host_rss_shed_cgroup_pct)
	rss_before := if rss_override > 0 {
		rss_override
	} else {
		h.read_rss_swap_cached_at(now_ms, admin.host_rss_cached_read_ttl_ms)
	}
	if rss_before < shed_limit {
		return none
	}
	reclaimed := h.run_host_rss_watchdog_core(now_ms, rss_override, cgroup_high_override)
	rss_after := if rss_override > 0 {
		rss_override
	} else if reclaimed {
		h.read_rss_swap_cached_at(now_ms, admin.host_rss_cached_read_ttl_ms)
	} else {
		rss_before
	}
	if admin.should_shed_after_reclaim(rss_before, rss_after, shed_limit) {
		return admin.build_memory_pressure_shed_resp()
	}
	return none
}

// check_host_rss_watchdog_at stays idle-only below 85% * cgroup memory.high (zero
// decode jitter during normal traffic) and unlocks non-blocking emergency cache eviction
// + bounded Boehm GC unmap at >= 85% * cgroup memory.high or memory PSI full_avg10 >= 5.0.
pub fn (mut h Handler) check_host_rss_watchdog_at(now_ms u64, rss_override u64) bool {
	return h.run_host_rss_watchdog_core(now_ms, rss_override, 0)
}

fn (mut h Handler) update_emergency_streak_after(post_bytes u64, cg_high u64, psi_hot bool) {
	if !psi_hot && cg_high > 0 && post_bytes > 0
		&& post_bytes < admin.percent_of_u64(cg_high, admin.host_rss_emergency_cgroup_pct) {
		stdatomic.store_u64(&h.rss_emergency_streak, 0)
		return
	}
	cur := stdatomic.load_u64(&h.rss_emergency_streak)
	if cur < 3 {
		stdatomic.store_u64(&h.rss_emergency_streak, cur + 1)
	}
}

fn (mut h Handler) run_host_rss_watchdog_core(now_ms u64, rss_override u64, cgroup_high_override u64) bool {
	if stdatomic.load_u64(&h.rss_watchdog_stopping) != 0 || h.metrics == unsafe { nil } {
		return false
	}
	hw := h.read_hw_snapshot()
	cg_high := if cgroup_high_override > 0 { cgroup_high_override } else { hw.cgroup_high_bytes }
	allow_psi := rss_override == 0
	psi_full_hot := allow_psi && hw.psi_memory.available && hw.psi_memory.full_avg10 >= 5.0
	idle := h.is_rss_watchdog_idle()
	mut pre_rss := u64(0)
	if !idle {
		if rss_override == 0 && cg_high == 0 && !psi_full_hot {
			stdatomic.store_u64(&h.rss_emergency_streak, 0)
			return false
		}
		pre_rss = if rss_override > 0 {
			rss_override
		} else {
			h.read_rss_swap_cached_at(now_ms, admin.host_rss_cached_read_ttl_ms)
		}
		if pre_rss == 0 || !admin.is_host_rss_emergency(pre_rss, cg_high, hw.psi_memory, allow_psi) {
			stdatomic.store_u64(&h.rss_emergency_streak, 0)
			return false
		}
	}
	if !stdatomic.compare_and_swap_u64(&h.rss_watchdog_inflight, 0, 1) {
		return false
	}
	defer {
		stdatomic.store_u64(&h.rss_watchdog_inflight, 0)
	}
	rss := if rss_override > 0 {
		rss_override
	} else if pre_rss > 0 {
		pre_rss
	} else {
		admin.read_process_rss_plus_swap_bytes()
	}
	if rss == 0 {
		return false
	}
	emergency := admin.is_host_rss_emergency(rss, cg_high, hw.psi_memory, allow_psi)
	if !emergency {
		stdatomic.store_u64(&h.rss_emergency_streak, 0)
	}
	streak := stdatomic.load_u64(&h.rss_emergency_streak)
	min_interval := if emergency {
		admin.emergency_cooldown_ms_for_streak(streak)
	} else {
		host_rss_watchdog_min_interval_ms
	}
	prev_ms := stdatomic.load_u64(&h.last_rss_watchdog_ms)
	if prev_ms > 0 && now_ms >= prev_ms && now_ms - prev_ms < min_interval {
		return false
	}
	if !stdatomic.compare_and_swap_u64(&h.last_rss_watchdog_ms, prev_ms, now_ms) {
		return false
	}
	cfg := h.cfg_store.snapshot()
	threshold := host_rss_high_water_bytes_with_cgroup(cfg.host_ram_limit_mb, cg_high,
		hw.cgroup_max_bytes)
	psi_trigger := allow_psi && hw.psi_memory.available
		&& (hw.psi_memory.some_avg10 >= 10.0 || hw.psi_memory.full_avg10 >= 1.0)
		&& rss >= threshold / 2
	last_gc_ms := stdatomic.load_u64(&h.last_rss_gc_ms)
	last_post_gc := stdatomic.load_u64(&h.last_rss_post_gc_bytes)
	em_grew := last_post_gc == 0
		|| (rss >= last_post_gc && rss - last_post_gc >= admin.host_rss_emergency_gc_growth_step_bytes)
	em_recheck := now_ms >= last_gc_ms && now_ms - last_gc_ms >= admin.host_rss_emergency_gc_recheck_ms
	mut h_self := unsafe { &h }
	is_stopping_cb := fn [mut h_self] () bool {
		return stdatomic.load_u64(&h_self.rss_watchdog_stopping) != 0
	}
	is_idle_cb := fn [h_self] () bool {
		return h_self.is_rss_watchdog_idle()
	}
	with_lock_cb := fn [mut h_self] (work fn ()) {
		h_self.with_rss_pool_lock(work)
	}
	deps := admin.HostRssWatchdogDeps{
		admin_st:            h.admin_st
		infra_st:            h.infra_st
		pt:                  h.pt
		sched:               h.sched
		model:               h.opts.model
		draft_windows:       h.draft_windows
		branch_memo:         h.branch_memo
		is_stopping_fn:      is_stopping_cb
		is_idle_fn:          is_idle_cb
		with_lock_fn:        with_lock_cb
		evict_web_caches_fn: fn [mut h_self] () (int, int) {
			mut http_ev := 0
			mut search_ev := 0
			if h_self.web_tools_st != unsafe { nil }
				&& h_self.web_tools_st.http_fetch_cache != unsafe { nil } {
				mut http_cache := h_self.web_tools_st.http_fetch_cache
				http_ev = http_cache.evict_for_pressure()
			}
			h_self.tool_ctx_mu.@lock()
			if h_self.tool_ctx != unsafe { nil } && h_self.tool_ctx.search_cache != unsafe { nil } {
				search_ev = h_self.tool_ctx.search_cache.evict_for_pressure()
			}
			h_self.tool_ctx_mu.unlock()
			return http_ev, search_ev
		}
	}
	if !h.is_rss_watchdog_idle() {
		if !emergency {
			_ = stdatomic.compare_and_swap_u64(&h.last_rss_watchdog_ms, now_ms, prev_ms)
			return false
		}
		run_gc := em_grew || em_recheck
		em_res := admin.run_host_rss_emergency_eviction(deps, rss, threshold, cg_high,
			hw.psi_memory.full_avg10, run_gc)
		if em_res.rollback_ms {
			_ = stdatomic.compare_and_swap_u64(&h.last_rss_watchdog_ms, now_ms, prev_ms)
			return false
		}
		h.update_emergency_streak_after(em_res.post_gc_bytes, cg_high, psi_full_hot)
		if !em_res.did_gc {
			return false
		}
		h.invalidate_rss_swap_cache()
		stdatomic.store_u64(&h.last_rss_gc_ms, now_ms)
		stdatomic.store_u64(&h.last_rss_post_gc_bytes, em_res.post_gc_bytes)
		return true
	}
	if rss <= threshold && !psi_trigger && !emergency {
		if rss_override > 0 {
			return false
		}
		before := sys.read_host_memory_breakdown()
		mut last_gc_heap := stdatomic.load_u64(&h.last_rss_soft_gc_heap)
		if last_gc_heap == 0 && before.gc_heap_bytes > 0 {
			if stdatomic.compare_and_swap_u64(&h.last_rss_soft_gc_heap, 0, before.gc_heap_bytes) {
				last_gc_heap = before.gc_heap_bytes
			} else {
				last_gc_heap = stdatomic.load_u64(&h.last_rss_soft_gc_heap)
			}
		}
		last_trim_ms := stdatomic.load_u64(&h.last_rss_soft_trim_ms)
		soft_res := admin.run_host_rss_soft_trim(deps, before, before.rss_anon_bytes, threshold,
			last_gc_heap, now_ms, last_trim_ms, admin.host_rss_soft_trim_cooldown_ms)
		if soft_res.rollback_ms {
			_ = stdatomic.compare_and_swap_u64(&h.last_rss_watchdog_ms, now_ms, prev_ms)
			return false
		}
		if soft_res.did_trim {
			h.invalidate_rss_swap_cache()
			stdatomic.store_u64(&h.last_rss_soft_trim_ms, now_ms)
			stdatomic.store_u64(&h.last_rss_soft_gc_heap, soft_res.after.gc_heap_bytes)
			return true
		}
		return false
	}
	grew_enough := last_post_gc == 0
		|| (rss >= last_post_gc && rss - last_post_gc >= host_rss_gc_growth_step_bytes)
	interval_elapsed := now_ms >= last_gc_ms && now_ms - last_gc_ms >= host_rss_gc_recheck_interval_ms
	if !grew_enough && !interval_elapsed && !psi_trigger && !(emergency && (em_grew || em_recheck)) {
		return false
	}
	res := admin.run_host_rss_watchdog_eviction(deps, rss, threshold, psi_trigger || emergency,
		last_post_gc, interval_elapsed)
	if res.rollback_ms {
		_ = stdatomic.compare_and_swap_u64(&h.last_rss_watchdog_ms, now_ms, prev_ms)
		return false
	}
	if emergency {
		h.update_emergency_streak_after(res.post_gc_bytes, cg_high, psi_full_hot)
	}
	if !res.did_gc {
		return false
	}
	h.invalidate_rss_swap_cache()
	stdatomic.store_u64(&h.last_rss_gc_ms, now_ms)
	stdatomic.store_u64(&h.last_rss_post_gc_bytes, res.post_gc_bytes)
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
	if h.security_st.ephemeral_cache != unsafe { nil } {
		mut eph := h.security_st.ephemeral_cache
		eph.close()
		h.security_st.ephemeral_cache = unsafe { nil }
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
