// Staged idle cache eviction and Boehm GC unmap execution for the HTTP server
// host RSS watchdog loop.
module admin

import contracts
import net.http as nhttp
import scheduler
import server.image_routes
import server.infra
import sys

pub struct HostRssWatchdogDeps {
pub mut:
	admin_st            &AdminHandler                 = unsafe { nil }
	infra_st            &infra.ServerInfraState       = unsafe { nil }
	pt                  &scheduler.PageTable          = unsafe { nil }
	sched               &scheduler.Scheduler          = unsafe { nil }
	model               &scheduler.Qwen4ExpModel      = unsafe { nil }
	draft_windows       &scheduler.DraftWindowRuntime = unsafe { nil }
	branch_memo         &infra.BranchReadoutMemo      = unsafe { nil }
	is_stopping_fn      fn () bool                    = unsafe { nil }
	is_idle_fn          fn () bool                    = unsafe { nil }
	with_lock_fn        fn (fn ())                    = unsafe { nil }
	evict_web_caches_fn fn () (int, int)              = unsafe { nil }
}

pub const host_rss_soft_trim_cooldown_ms = u64(60_000)
pub const host_rss_soft_trim_ratio_num = u64(3)
pub const host_rss_soft_trim_ratio_den = u64(8)
pub const host_rss_soft_trim_gc_delta_bytes = u64(128) * 1024 * 1024
pub const host_rss_emergency_cgroup_pct = u64(85)
pub const host_rss_shed_cgroup_pct = u64(88)
pub const host_rss_cached_read_ttl_ms = u64(250)
pub const host_rss_emergency_cooldown_ms = u64(5_000)
pub const host_rss_emergency_gc_growth_step_bytes = u64(256) * 1024 * 1024
pub const host_rss_emergency_gc_recheck_ms = u64(30_000)

// emergency_cooldown_ms_for_streak returns exponential emergency cooldown backoff
// (5s -> 15s -> 30s -> 60s cap) to avoid STW GC storms under sustained un-reclaimable RSS.
pub fn emergency_cooldown_ms_for_streak(streak u64) u64 {
	return match streak {
		0 { host_rss_emergency_cooldown_ms }
		1 { u64(15_000) }
		2 { u64(30_000) }
		else { u64(60_000) }
	}
}

// should_shed_after_reclaim fails closed on transient 0 post-reclaim reads while
// admitting requests when post-reclaim RSS drops strictly below shed_limit.
pub fn should_shed_after_reclaim(rss_before u64, rss_after u64, shed_limit u64) bool {
	if shed_limit == 0 || rss_before < shed_limit {
		return false
	}
	if rss_after == 0 {
		return true
	}
	return rss_after >= shed_limit
}

// percent_of_u64 computes floor(val * pct / 100) without intermediate u64 overflow.
@[inline]
pub fn percent_of_u64(val u64, pct u64) u64 {
	if val == 0 || pct == 0 {
		return 0
	}
	if pct >= 100 {
		return val
	}
	return (val / 100) * pct + ((val % 100) * pct) / 100
}

// is_host_rss_emergency returns true when RSS reaches >= 85% of cgroup memory.high
// or when live kernel memory PSI reports full_avg10 >= 5.0 (thrashing/livelock).
pub fn is_host_rss_emergency(rss u64, cgroup_high u64, psi_mem sys.PsiPressure, allow_psi bool) bool {
	cg_hit := cgroup_high > 0 && rss >= percent_of_u64(cgroup_high, host_rss_emergency_cgroup_pct)
	psi_hit := allow_psi && psi_mem.available && psi_mem.full_avg10 >= 5.0
	return cg_hit || psi_hit
}

// is_memory_shed_route matches only heavy LLM inference endpoints; health, metrics,
// status, models, and admin routes are never eligible for memory-pressure shedding.
pub fn is_memory_shed_route(path string) bool {
	norm := if path.len > 1 { path.trim_right('/') } else { path }
	return norm in ['/v1/chat/completions', '/v1/completions', '/v1/messages', '/v1/v1/messages',
		'/v1/responses', '/v1/decisions', '/v1/systemone', '/evaluate', '/v1/extraction', '/extraction']
}

// build_memory_pressure_shed_resp constructs the canonical pre-MemoryHigh 503 response.
pub fn build_memory_pressure_shed_resp() nhttp.Response {
	mut resp := infra.json_resp(.service_unavailable, '{"error":{"type":"server_overloaded","code":"memory_pressure_high","message":"Server under memory pressure; retry shortly"}}')
	resp.header.set(.retry_after, '5')
	return resp
}

pub struct HostRssWatchdogResult {
pub:
	did_gc        bool
	post_gc_bytes u64
	rollback_ms   bool
}

pub struct HostRssSoftTrimResult {
pub:
	did_trim        bool
	malloc_trimmed  bool
	rollback_ms     bool
	before          sys.HostMemoryBreakdown
	after           sys.HostMemoryBreakdown
	watermark_bytes u64
}

// host_rss_soft_trim_watermark_bytes returns the overflow-safe soft-trim watermark
// (3/8 of the hard high-water threshold, e.g., 3 GiB for the 8 GiB default cap).
pub fn host_rss_soft_trim_watermark_bytes(threshold u64) u64 {
	if threshold == 0 {
		return 0
	}
	q := threshold / host_rss_soft_trim_ratio_den
	r := threshold % host_rss_soft_trim_ratio_den
	return q * host_rss_soft_trim_ratio_num + (r * host_rss_soft_trim_ratio_num) / host_rss_soft_trim_ratio_den
}

// should_run_host_rss_soft_trim_with_gc enforces monotonic cooldown gating and
// triggers when anonymous RSS is in [watermark, threshold] OR when Boehm
// gc_heap_bytes grew >= 128 MiB since the last recorded baseline (while <= threshold).
pub fn should_run_host_rss_soft_trim_with_gc(rss_anon u64, threshold u64, gc_heap_bytes u64, last_gc_heap_bytes u64, now_ms u64, last_trim_ms u64, cooldown_ms u64) bool {
	if last_trim_ms > 0 && (now_ms < last_trim_ms || now_ms - last_trim_ms < cooldown_ms) {
		return false
	}
	wm := host_rss_soft_trim_watermark_bytes(threshold)
	wm_hit := threshold > 0 && wm > 0 && rss_anon >= wm && rss_anon <= threshold
	gc_delta_hit := last_gc_heap_bytes > 0 && gc_heap_bytes > last_gc_heap_bytes
		&& (gc_heap_bytes - last_gc_heap_bytes) >= host_rss_soft_trim_gc_delta_bytes
		&& (threshold == 0 || rss_anon <= threshold)
	return wm_hit || gc_delta_hit
}

// is_image_subsystem_idle performs non-blocking checks across active image
// progress and preprocessing/generation locks (preserving preproc_mu -> mu order).
pub fn is_image_subsystem_idle(img_st &image_routes.ImageRoutesHandler) bool {
	if img_st == unsafe { nil } {
		return true
	}
	mut img_ref := unsafe { img_st }
	if img_ref.image_ext != unsafe { nil }
		&& image_routes.get_image_gen_progress(mut img_ref).active {
		return false
	}
	if img_ref.image_state != unsafe { nil } {
		mut st := img_ref.image_state
		if !st.preproc_mu.try_lock() {
			return false
		}
		defer {
			st.preproc_mu.unlock()
		}
		if !st.mu.try_lock() {
			return false
		}
		st.mu.unlock()
	}
	return true
}

// run_host_rss_soft_trim runs Boehm GC collection plus Linux malloc_trim(0)
// inside deps.with_lock_fn when idle anonymous RSS reaches the soft-trim watermark
// outside its dedicated cooldown window.
pub fn run_host_rss_soft_trim(deps HostRssWatchdogDeps, before sys.HostMemoryBreakdown, rss_anon u64, threshold u64, last_gc_heap_bytes u64, now_ms u64, last_trim_ms u64, cooldown_ms u64) HostRssSoftTrimResult {
	if deps.is_stopping_fn == unsafe { nil } || deps.is_idle_fn == unsafe { nil }
		|| deps.with_lock_fn == unsafe { nil } {
		return HostRssSoftTrimResult{
			rollback_ms: true
			before:      before
		}
	}
	if deps.is_stopping_fn() || !deps.is_idle_fn() {
		return HostRssSoftTrimResult{
			rollback_ms: true
			before:      before
		}
	}
	wm := host_rss_soft_trim_watermark_bytes(threshold)
	if !should_run_host_rss_soft_trim_with_gc(rss_anon, threshold, before.gc_heap_bytes,
		last_gc_heap_bytes, now_ms, last_trim_ms, cooldown_ms) {
		return HostRssSoftTrimResult{
			before:          before
			watermark_bytes: wm
		}
	}
	mut did_trim := false
	mut malloc_trimmed := false
	mut after := sys.HostMemoryBreakdown{}
	mut did_box := &did_trim
	mut mtrim_box := &malloc_trimmed
	mut after_box := &after
	is_stopping_fn := deps.is_stopping_fn
	is_idle_fn := deps.is_idle_fn
	deps.with_lock_fn(fn [is_stopping_fn, is_idle_fn, mut did_box, mut mtrim_box, mut after_box] () {
		if is_stopping_fn() || !is_idle_fn() {
			return
		}
		a_mem, m_trim := sys.trigger_host_gc_and_malloc_trim()
		unsafe {
			*after_box = a_mem
			*mtrim_box = m_trim
			*did_box = true
		}
	})
	if !did_trim {
		return HostRssSoftTrimResult{
			rollback_ms:     true
			before:          before
			watermark_bytes: wm
		}
	}
	mib := 1024.0 * 1024.0
	eprintln('[engine-synthesis] INFO host_rss_watchdog soft_trim: rss_anon_mb=${f64(before.rss_anon_bytes) / mib:.1f} gc_heap_mb=${f64(before.gc_heap_bytes) / mib:.1f} non_gc_mb=${f64(before.rss_non_gc_anon_bytes) / mib:.1f} rss_anon_after_mb=${f64(after.rss_anon_bytes) / mib:.1f} gc_heap_after_mb=${f64(after.gc_heap_bytes) / mib:.1f} non_gc_after_mb=${f64(after.rss_non_gc_anon_bytes) / mib:.1f} watermark_mb=${f64(wm) / mib:.1f} threshold_mb=${f64(threshold) / mib:.1f} trimmed=${malloc_trimmed}')
	return HostRssSoftTrimResult{
		did_trim:        true
		malloc_trimmed:  malloc_trimmed
		before:          before
		after:           after
		watermark_bytes: wm
	}
}

// run_host_rss_watchdog_eviction performs staged idle eviction + Boehm GC unmap
// after the caller has verified threshold, growth/interval hysteresis, and idle guards.
pub fn run_host_rss_watchdog_eviction(deps HostRssWatchdogDeps, rss u64, threshold u64, psi_trigger bool, last_post_gc u64, interval_elapsed bool) HostRssWatchdogResult {
	if deps.is_stopping_fn == unsafe { nil } || deps.is_idle_fn == unsafe { nil }
		|| deps.with_lock_fn == unsafe { nil } {
		return HostRssWatchdogResult{
			rollback_ms: true
		}
	}
	if deps.is_stopping_fn() || !deps.is_idle_fn() {
		return HostRssWatchdogResult{
			rollback_ms: true
		}
	}
	// Stage 1: small HTTP/search/response/p3 caches, branch memo, and page-table response cache,
	// serialized under with_lock_fn with an active-job recheck inside the lock.
	mut stage1_ran := false
	mut http_evicted := 0
	mut resp_evicted := 0
	mut search_evicted := 0
	mut p3_evicted := 0
	mut bm_evicted := 0
	mut pt_rc_evicted := 0
	mut s1_ok_box := &stage1_ran
	mut http_box := &http_evicted
	mut resp_box := &resp_evicted
	mut search_box := &search_evicted
	mut p3_box := &p3_evicted
	mut bm_box := &bm_evicted
	mut rc_box := &pt_rc_evicted
	is_stopping_fn := deps.is_stopping_fn
	is_idle_fn := deps.is_idle_fn
	evict_web_caches_fn := deps.evict_web_caches_fn
	mut infra_ref := deps.infra_st
	mut admin_ref := deps.admin_st
	mut bm_ref := deps.branch_memo
	mut pt_ref := deps.pt
	deps.with_lock_fn(fn [is_stopping_fn, is_idle_fn, evict_web_caches_fn, mut infra_ref, mut admin_ref, mut bm_ref, mut pt_ref, mut s1_ok_box, mut http_box, mut resp_box, mut search_box, mut p3_box, mut bm_box, mut rc_box] () {
		if is_stopping_fn() || !is_idle_fn() {
			return
		}
		unsafe {
			*s1_ok_box = true
		}
		if evict_web_caches_fn != unsafe { nil } {
			ev_http, ev_search := evict_web_caches_fn()
			unsafe {
				*http_box = ev_http
				*search_box = ev_search
			}
		}
		if infra_ref != unsafe { nil } && infra_ref.resp_store != unsafe { nil } {
			unsafe {
				*resp_box = infra_ref.resp_store.evict_expired()
			}
		}
		if admin_ref != unsafe { nil } {
			mut p3_st := p3_compat_state(mut admin_ref)
			unsafe {
				*p3_box = p3_st.evict_caches_for_pressure()
			}
		}
		if bm_ref != unsafe { nil } {
			unsafe {
				*bm_box = bm_ref.stats().size
			}
			bm_ref.clear()
		}
		if pt_ref != unsafe { nil } {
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
		return HostRssWatchdogResult{
			rollback_ms: true
		}
	}
	stage1_evicted := http_evicted + search_evicted + resp_evicted + p3_evicted + bm_evicted + pt_rc_evicted
	mut rss_after := rss
	mut did_gc := false
	mut malloc_trimmed := false
	mut mem_after := sys.HostMemoryBreakdown{}
	// Avoid redundant STW GC pauses when Stage 1 freed nothing since the prior GC tick.
	if stage1_evicted > 0 && !is_stopping_fn() && is_idle_fn() {
		mem_after, malloc_trimmed = sys.trigger_host_gc_and_malloc_trim()
		rss_after = mem_after.rss_bytes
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
	if (rss_after > threshold || psi_trigger) && !is_stopping_fn() && is_idle_fn() {
		if deps.model != unsafe { nil } && deps.model.vision_enc != unsafe { nil } {
			mut ve := deps.model.vision_enc
			vision_evicted = ve.evict_caches_for_pressure()
		}
		if (deps.pt != unsafe { nil } || deps.sched != unsafe { nil })
			&& !is_stopping_fn() && is_idle_fn() {
			mut sched_ref := deps.sched
			mut ptc_box := &pt_chats_evicted
			mut sc_box := &sched_chats_evicted
			mut sfx_box := &suffix_evicted
			mut sp_box := &sess_pat_evicted
			deps.with_lock_fn(fn [mut pt_ref, mut sched_ref, mut ptc_box, mut sc_box, mut sfx_box, mut sp_box] () {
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
		if deps.draft_windows != unsafe { nil } && !is_stopping_fn() && is_idle_fn() {
			mut dw_ref := deps.draft_windows
			dw_evicted = dw_ref.evict_idle_for_pressure()
		}
	}
	// Stage 3: host KV pool excess eviction, unpinned GDN slabs, NemoChonk DSA cache, and PLE mmap trim.
	if (rss_after > threshold || psi_trigger) && !is_stopping_fn() && is_idle_fn() {
		excess := if rss_after > threshold { rss_after - threshold } else { rss_after / 4 }
		mut mdl_dsa := deps.model
		if deps.pt != unsafe { nil } || deps.sched != unsafe { nil }
			|| (mdl_dsa != unsafe { nil } && mdl_dsa.active_arch.family == .nemochonk
				&& mdl_dsa.nc_engine != unsafe { nil }) {
			mut sched_ref := deps.sched
			mut hkv_box := &host_kv_evicted
			mut gdn_box := &gdn_evicted
			mut scratch_box := &scratch_evicted
			mut dsa_box := &dsa_evicted
			mut dsa_inv_box := &dsa_invalidated_nodes
			deps.with_lock_fn(fn [mut pt_ref, mut sched_ref, mut mdl_dsa, excess, mut hkv_box, mut gdn_box, mut scratch_box, mut dsa_box, mut dsa_inv_box] () {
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
							release_prefix_ring_entry(mut pt_ref, mut sched_ref, cid)
						}
					}
					for cid in sched_ref.gdn_milestones.drain_evicted_ckpts() {
						if cid >= 0 && !sched_ref.gdn_milestones.contains(cid) {
							sched_ref.radix_tree.clear_gdn_checkpoint(cid)
							release_prefix_ring_entry(mut pt_ref, mut sched_ref, cid)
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
					inv_nodes := invalidate_evicted_dsa_pages(mut pt_ref, mut sched_ref,
						evicted_pids)
					unsafe {
						*dsa_box = ev_dsa
						*dsa_inv_box = inv_nodes
					}
				}
			})
		}
		if deps.model != unsafe { nil } && !is_stopping_fn() && is_idle_fn() {
			mut mdl_ple := deps.model
			if mut ple_tbl := mdl_ple.ple {
				ple_trimmed = ple_tbl.trim_mmap_rss()
			}
		}
	}
	stage23_evicted := vision_evicted + pt_chats_evicted + sched_chats_evicted + suffix_evicted + sess_pat_evicted + dw_evicted + host_kv_evicted + gdn_evicted + scratch_evicted + dsa_evicted + dsa_invalidated_nodes + ple_trimmed
	// At most one final STW GC pass if Stage 2+3 freed memory or no prior GC tick ran.
	if (stage23_evicted > 0 || (!did_gc && (last_post_gc == 0 || interval_elapsed)))
		&& !is_stopping_fn() && is_idle_fn() {
		mem_after, malloc_trimmed = sys.trigger_host_gc_and_malloc_trim()
		rss_after = mem_after.rss_bytes
		did_gc = true
	}
	if !did_gc {
		return HostRssWatchdogResult{}
	}
	eprintln('[engine-synthesis] WARN host_rss_watchdog: rss_before_bytes=${rss} rss_after_bytes=${rss_after} rss_anon_bytes=${mem_after.rss_anon_bytes} rss_non_gc_anon_bytes=${mem_after.rss_non_gc_anon_bytes} threshold_bytes=${threshold} gc_heap_bytes=${mem_after.gc_heap_bytes} gc_live_bytes=${mem_after.gc_live_bytes} gc_free_bytes=${mem_after.gc_free_bytes} gc_unmapped_bytes=${mem_after.gc_unmapped_bytes} trimmed=${malloc_trimmed} evicted_http=${http_evicted} evicted_search=${search_evicted} evicted_resp=${resp_evicted} evicted_p3=${p3_evicted} evicted_branch_memo=${bm_evicted} evicted_pt_rc=${pt_rc_evicted} evicted_vision=${vision_evicted} evicted_pt_chats=${pt_chats_evicted} evicted_sched_chats=${sched_chats_evicted} evicted_suffix=${suffix_evicted} evicted_sess_pat=${sess_pat_evicted} evicted_draft_win=${dw_evicted} evicted_host_kv=${host_kv_evicted} evicted_gdn=${gdn_evicted} evicted_scratch=${scratch_evicted} evicted_dsa=${dsa_evicted} invalidated_dsa_nodes=${dsa_invalidated_nodes} ple_trimmed_slices=${ple_trimmed}')
	return HostRssWatchdogResult{
		did_gc:        true
		post_gc_bytes: if rss_after > 0 { rss_after } else { rss }
	}
}

// run_host_rss_emergency_eviction reclaims only verified deadlock-free, active-job-safe
// caches (never draft_windows, never image_files/tool_media, never deps.with_lock_fn /
// owner.run_barrier, and never owner-thread PageTable or Scheduler structures).
// Runs bounded (<= 2 pass) Boehm GC unmap + malloc_trim(0) only when run_gc is true.
pub fn run_host_rss_emergency_eviction(deps HostRssWatchdogDeps, rss u64, threshold u64, cgroup_high u64, psi_full_avg10 f64, run_gc bool) HostRssWatchdogResult {
	if deps.is_stopping_fn != unsafe { nil } && deps.is_stopping_fn() {
		return HostRssWatchdogResult{
			rollback_ms: true
		}
	}
	mut http_evicted := 0
	mut search_evicted := 0
	if deps.evict_web_caches_fn != unsafe { nil } {
		http_evicted, search_evicted = deps.evict_web_caches_fn()
	}
	mut resp_evicted := 0
	if deps.infra_st != unsafe { nil } && deps.infra_st.resp_store != unsafe { nil } {
		resp_evicted = deps.infra_st.resp_store.evict_expired()
	}
	mut p3_evicted := 0
	if deps.admin_st != unsafe { nil } {
		mut adm_ref := deps.admin_st
		mut p3_st := p3_compat_state(mut adm_ref)
		p3_evicted = p3_st.evict_ephemeral_caches_only()
	}
	mut bm_evicted := 0
	if deps.branch_memo != unsafe { nil } {
		mut bm_ref := deps.branch_memo
		// Best-effort diagnostic count before clear() (void API outside owned package).
		bm_evicted = bm_ref.stats().size
		bm_ref.clear()
	}
	mut vision_evicted := 0
	if deps.model != unsafe { nil } && deps.model.vision_enc != unsafe { nil } {
		mut ve := deps.model.vision_enc
		vision_evicted = ve.evict_caches_for_pressure()
	}
	mut mem_after := sys.HostMemoryBreakdown{}
	mut malloc_trimmed := false
	mut rss_after := rss
	if run_gc {
		mem_after, malloc_trimmed = sys.trigger_host_gc_and_malloc_trim_bounded(2)
		rss_after = if mem_after.rss_bytes > 0 { mem_after.rss_bytes } else { rss }
	}
	eprintln('[engine-synthesis] WARN host_rss_watchdog emergency: rss_before_bytes=${rss} rss_after_bytes=${rss_after} rss_anon_bytes=${mem_after.rss_anon_bytes} threshold_bytes=${threshold} cgroup_high_bytes=${cgroup_high} psi_full_avg10=${psi_full_avg10:.2f} ran_gc=${run_gc} gc_heap_bytes=${mem_after.gc_heap_bytes} gc_live_bytes=${mem_after.gc_live_bytes} gc_free_bytes=${mem_after.gc_free_bytes} gc_unmapped_bytes=${mem_after.gc_unmapped_bytes} trimmed=${malloc_trimmed} evicted_http=${http_evicted} evicted_search=${search_evicted} evicted_resp=${resp_evicted} evicted_p3_ephemeral=${p3_evicted} evicted_branch_memo=${bm_evicted} evicted_vision=${vision_evicted}')
	return HostRssWatchdogResult{
		did_gc:        run_gc
		post_gc_bytes: rss_after
	}
}
