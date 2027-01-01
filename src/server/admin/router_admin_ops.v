module admin

import server.image_routes
import server.infra
import contracts
import config
import json2
import net.http
import os
import scheduler
import strings
import sync.stdatomic
import sys
import sys.telemetry
import time
import tokenizer

pub fn (mut a AdminHandler) handle_snapshots(req http.Request, query map[string]string) http.Response {
	if req.method == .post {
		mut page_ids := []int{}
		mut num_toks := 0
		mut gdn_slot := -1
		mut gdn_milestone_id := -1
		if req.data.trim_space().len > 0 {
			m := infra.decode_json_object(req.data) or {
				return infra.err_resp(.bad_request, 'Invalid JSON body', 'invalid_json')
			}
			if pids := m['page_ids'] {
				if pids !is []json2.Any {
					return infra.err_resp(.bad_request, 'page_ids must be an array', 'invalid_page_ids')
				}
				for p in pids.as_array() {
					page_ids << p.int()
				}
			}
			num_toks = (m['num_toks'] or { json2.Any(0) }).int()
			gdn_slot = (m['gdn_slot'] or { json2.Any(-1) }).int()
			gdn_milestone_id = (m['gdn_milestone_id'] or { json2.Any(-1) }).int()
		}
		if a.snapshot_create_fn == unsafe { nil } {
			return infra.err_resp(.service_unavailable, 'Snapshot handler unavailable', 'snapshot_unavailable')
		}
		return a.snapshot_create_fn(page_ids, num_toks, gdn_slot, gdn_milestone_id)
	}
	if req.method == .delete {
		mut sid := 0
		if sid_q := query['snapshot_id'] {
			sid = sid_q.int()
		} else if req.data.trim_space().len > 0 {
			m := infra.decode_json_object(req.data) or {
				return infra.err_resp(.bad_request, 'Invalid JSON body', 'invalid_json')
			}
			sid = (m['snapshot_id'] or { json2.Any(0) }).int()
		}
		if a.snapshot_release_fn == unsafe { nil } {
			return infra.err_resp(.service_unavailable, 'Snapshot handler unavailable', 'snapshot_unavailable')
		}
		return a.snapshot_release_fn(sid)
	}
	if req.method != .get {
		return infra.err_resp(.method_not_allowed, 'Method not allowed', 'method_not_allowed')
	}
	if a.snapshot_list_fn == unsafe { nil } {
		return infra.err_resp(.service_unavailable, 'Snapshot handler unavailable', 'snapshot_unavailable')
	}
	return a.snapshot_list_fn()
}

pub fn (mut a AdminHandler) handle_kv_export(req http.Request) http.Response {
	if req.method != .post {
		return infra.err_resp(.method_not_allowed, 'POST required on /v1/kv/export', 'method_not_allowed')
	}
	m := infra.decode_json_object(req.data) or {
		return infra.err_resp(.bad_request, 'Invalid JSON body', 'invalid_json')
	}
	snap_id := (m['snapshot_id'] or { json2.Any(0) }).int()
	job_id := (m['job_id'] or { json2.Any(0) }).int()
	if snap_id <= 0 && job_id <= 0 {
		return infra.err_resp(.bad_request, 'snapshot_id or job_id is required', 'missing_id')
	}
	if a.kv_export_fn == unsafe { nil } {
		return infra.err_resp(.service_unavailable, 'KV export handler unavailable', 'kv_export_unavailable')
	}
	return a.kv_export_fn(snap_id, job_id)
}

pub fn (mut a AdminHandler) handle_kv_import(req http.Request) http.Response {
	if req.method != .post {
		return infra.err_resp(.method_not_allowed, 'POST required on /v1/kv/import', 'method_not_allowed')
	}
	_ := infra.decode_json_object(req.data) or {
		return infra.err_resp(.bad_request, 'Invalid JSON body', 'invalid_json')
	}
	return err_resp_status(501, 'KV page import is not wired to live GPU page table', 'unsupported_operation')
}

pub fn (mut a AdminHandler) handle_kv_pivot(req http.Request) http.Response {
	if req.method != .post {
		return infra.err_resp(.method_not_allowed, 'POST required on /v1/kv/pivot', 'method_not_allowed')
	}
	_ := infra.decode_json_object(req.data) or {
		return infra.err_resp(.bad_request, 'Invalid JSON body', 'invalid_json')
	}
	return err_resp_status(501, 'KV split-layer pivot is not wired to live disaggregated scheduler', 'unsupported_operation')
}

pub const default_alarm_for_ns = i64(30) * 1_000_000_000
const max_alert_hysteresis_entries = 64
const max_alert_clock_jump_ns = i64(3600) * 1_000_000_000

pub struct WiringAlarm {
pub:
	subsystem       string
	code            string
	severity        string
	message         string
	state           string = 'firing'
	first_seen_ns   i64
	last_seen_ns    i64
	for_duration_ns i64
}

pub struct WiringAlarmInput {
pub:
	cfg                  config.RuntimeConfig
	has_model            bool
	dflash_ready         bool
	dflash_block_size    int
	dflash_drafts        u64
	dflash_ctx_appends   u64
	has_disk             bool
	requests_total       u64
	decode_tokens_total  u64
	active_jobs          int
	faulted_jobs_total   u64
	draft_proposed_total u64
	draft_accepted_total u64
	vllm_ttft_count      u64
	eager_fallback       bool
	is_nemochonk         bool
	mtp_desync_skips     u64
}

pub fn evaluate_wiring_alarms_from_input(inp &WiringAlarmInput) []WiringAlarm {
	mut alarms := []WiringAlarm{}
	want_dflash := inp.cfg.dflash_model_dir.len > 0 || inp.cfg.draft_model_dir.len > 0
		|| inp.cfg.draft_mode == 'dflash'
	if want_dflash && !inp.dflash_ready && inp.has_model {
		alarms << WiringAlarm{
			subsystem: 'dflash'
			code:      'dflash_configured_not_loaded'
			severity:  'CRITICAL'
			message:   'DFlash2 configured/requested but drafter is NOT GPU-ready'
		}
	}
	if inp.dflash_ready && inp.dflash_drafts >= 4 && inp.dflash_ctx_appends == 0 {
		alarms << WiringAlarm{
			subsystem: 'dflash'
			code:      'dflash_zero_context_kv'
			severity:  'CRITICAL'
			message:   'DFlash2 is drafting (${inp.dflash_drafts} calls) but context KV ring has 0 appends'
		}
	}
	if inp.dflash_ready && inp.dflash_drafts >= 16 && inp.draft_proposed_total >= 16
		&& inp.draft_accepted_total == 0 {
		alarms << WiringAlarm{
			subsystem: 'dflash'
			code:      'dflash_zero_acceptance'
			severity:  'CRITICAL'
			message:   'DFlash2 has 0% acceptance across ${inp.draft_proposed_total} proposed tokens'
		}
	}
	if inp.dflash_ready && inp.decode_tokens_total >= 32 && inp.dflash_drafts == 0 {
		alarms << WiringAlarm{
			subsystem: 'dflash'
			code:      'dflash_drafts_inert'
			severity:  'CRITICAL'
			message:   'DFlash2 is GPU-ready but 0 drafts fired after ${inp.decode_tokens_total} decode tokens'
		}
	}
	if inp.dflash_ready && inp.cfg.draft_mode == 'dflash' && inp.dflash_block_size > 2
		&& inp.cfg.draft_tokens > 0 && inp.cfg.draft_tokens < inp.dflash_block_size - 1 {
		alarms << WiringAlarm{
			subsystem: 'dflash'
			code:      'dflash_truncated_width'
			severity:  'CRITICAL'
			message:   'DFlash2 block_size=${inp.dflash_block_size} truncated by draft_tokens=${inp.cfg.draft_tokens}'
		}
	}
	if !inp.is_nemochonk && inp.cfg.draft_mode != 'off' && inp.decode_tokens_total >= 64 && inp.draft_proposed_total == 0
		&& inp.active_jobs <= 1 {
		alarms << WiringAlarm{
			subsystem: 'speculation'
			code:      'spec_dead_under_load'
			severity:  'CRITICAL'
			message:   'Speculation armed (draft_mode=${inp.cfg.draft_mode}) but 0 draft tokens proposed after ${inp.decode_tokens_total} decode tokens'
		}
	}
	if inp.cfg.disk_cache_mb > 0 && !inp.has_disk && inp.has_model {
		alarms << WiringAlarm{
			subsystem: 'storage'
			code:      'disk_tier_configured_not_mounted'
			severity:  'CRITICAL'
			message:   'disk_cache_mb=${inp.cfg.disk_cache_mb} configured but DiskTier is not mounted'
		}
	}
	if inp.requests_total >= 5 && inp.vllm_ttft_count == 0 {
		alarms << WiringAlarm{
			subsystem: 'telemetry'
			code:      'vllm_histograms_inert'
			severity:  'CRITICAL'
			message:   '${inp.requests_total} requests served but vLLM TTFT histogram count is 0'
		}
	}
	if inp.eager_fallback && inp.decode_tokens_total >= 32 {
		alarms << WiringAlarm{
			subsystem: 'recovery'
			code:      'eager_fallback_stuck'
			severity:  'CRITICAL'
			message:   'CUDA graph recovery stuck in eager fallback after ${inp.decode_tokens_total} decode tokens'
		}
	}
	if inp.faulted_jobs_total > 0 {
		alarms << WiringAlarm{
			subsystem: 'engine'
			code:      'faulted_jobs_nonzero'
			severity:  'CRITICAL'
			message:   '${inp.faulted_jobs_total} faulted jobs recorded'
		}
	}
	if inp.mtp_desync_skips > 0 {
		alarms << WiringAlarm{
			subsystem: 'speculation'
			code:      'mtp_desync_skips_nonzero'
			severity:  'CRITICAL'
			message:   'NemoChonk MTP skipped ${inp.mtp_desync_skips} steps due to KV length desync'
		}
	}
	return alarms
}

pub fn wiring_alarms_json(alarms []WiringAlarm) string {
	if alarms.len == 0 {
		return '[]'
	}
	mut items := []string{cap: alarms.len}
	for a in alarms {
		st := if a.state.len > 0 { a.state } else { 'firing' }
		items << '{"subsystem":${infra.jstr(a.subsystem)},"code":${infra.jstr(a.code)},"severity":${infra.jstr(a.severity)},"state":${infra.jstr(st)},"message":${infra.jstr(a.message)}}'
	}
	return '[${items.join(',')}]'
}

fn alarm_for_duration_ns(code string) i64 {
	// Cumulative KV-desync counter is a hard corruption invariant and fires immediately.
	if code == 'mtp_desync_skips_nonzero' {
		return 0
	}
	return default_alarm_for_ns
}

// advance_alarm_hysteresis applies stateful per-code for:-duration hysteresis on
// AdminHandler.wiring_alarms under a.mu (bounded to max_alert_hysteresis_entries,
// monotonic-clock safe against backward steps and huge forward NTP/suspend jumps).
// Returns only firing alarms plus the count of pending (suppressed) breaches.
pub fn (mut a AdminHandler) advance_alarm_hysteresis(raw []WiringAlarm, now_ns i64, override_for_ns i64) ([]WiringAlarm, int) {
	eff_now := if now_ns > 0 { now_ns } else { i64(0) }
	a.mu.@lock()
	defer {
		a.mu.unlock()
	}
	if raw.len == 0 {
		a.wiring_alarms.clear()
		return []WiringAlarm{}, 0
	}
	mut prev_by_code := map[string]WiringAlarm{}
	for entry in a.wiring_alarms {
		prev_by_code[entry.code] = entry
	}
	mut seen := map[string]bool{}
	mut next_state := []WiringAlarm{cap: if raw.len < max_alert_hysteresis_entries {
		raw.len
	} else {
		max_alert_hysteresis_entries
	}}
	mut firing := []WiringAlarm{}
	mut pending_count := 0
	for alarm in raw {
		if alarm.code in seen {
			continue
		}
		seen[alarm.code] = true
		eff_for := if override_for_ns >= 0 {
			override_for_ns
		} else {
			alarm_for_duration_ns(alarm.code)
		}
		mut first_ns := eff_now
		mut is_firing := eff_for == 0
		if prev := prev_by_code[alarm.code] {
			clock_back := eff_now < prev.first_seen_ns || eff_now < prev.last_seen_ns
			clock_jump := eff_now > prev.last_seen_ns
				&& (eff_now - prev.last_seen_ns) > max_alert_clock_jump_ns
			if prev.state == 'firing' {
				is_firing = true
				first_ns = if clock_back { eff_now } else { prev.first_seen_ns }
			} else if clock_back || clock_jump {
				first_ns = eff_now
				is_firing = eff_for == 0
			} else {
				first_ns = prev.first_seen_ns
				is_firing = (eff_now - first_ns) >= eff_for
			}
		}
		if next_state.len >= max_alert_hysteresis_entries {
			// Prefer evicting oldest pending breach before any active firing alarm.
			mut victim := -1
			for i := 0; i < next_state.len; i++ {
				if next_state[i].state == 'pending' {
					if victim < 0 || next_state[i].last_seen_ns < next_state[victim].last_seen_ns
						|| (next_state[i].last_seen_ns == next_state[victim].last_seen_ns
							&& next_state[i].first_seen_ns < next_state[victim].first_seen_ns) {
						victim = i
					}
				}
			}
			if victim < 0 && !is_firing {
				continue
			}
			if victim < 0 {
				victim = 0
				for i := 1; i < next_state.len; i++ {
					if next_state[i].last_seen_ns < next_state[victim].last_seen_ns
						|| (next_state[i].last_seen_ns == next_state[victim].last_seen_ns
							&& next_state[i].first_seen_ns < next_state[victim].first_seen_ns) {
						victim = i
					}
				}
			}
			next_state.delete(victim)
		}
		updated := WiringAlarm{
			subsystem:       alarm.subsystem
			code:            alarm.code
			severity:        alarm.severity
			message:         alarm.message
			state:           if is_firing { 'firing' } else { 'pending' }
			first_seen_ns:   first_ns
			last_seen_ns:    eff_now
			for_duration_ns: eff_for
		}
		next_state << updated
	}
	for entry in next_state {
		if entry.state == 'firing' {
			firing << entry
		} else {
			pending_count++
		}
	}
	a.wiring_alarms = next_state
	return firing, pending_count
}

fn (mut a AdminHandler) log_new_wiring_alarms(alarms []WiringAlarm) {
	if alarms.len == 0 {
		return
	}
	for alarm in alarms {
		if a.alarm_mark_logged_fn != unsafe { nil } && a.alarm_mark_logged_fn(alarm.code) {
			eprintln('[WIRING-ALARM][${alarm.severity}][${alarm.subsystem}] ${alarm.code}: ${alarm.message}')
		}
	}
}

fn (mut a AdminHandler) collect_wiring_alarms_with_pending(cfg &config.RuntimeConfig, sched_m &scheduler.SchedulerMetrics, req_tot u64, acc_tot u64, prop_tot u64, dflash_drafts u64, dflash_ctx_appends u64, eager_fb bool) ([]WiringAlarm, int) {
	has_mdl := a.has_model
	df_ready := has_mdl && a.model_dflash_ready
	df_bs := if df_ready { a.model_dflash_block_size } else { 0 }
	mut p3 := p3_compat_state(mut a)
	vllm_ttft_n := stdatomic.load_u64(&p3.ttft_hist_count)
	live_mtp_desync := if a.sched != unsafe { nil } { a.sched.mtp_desync_skips() } else { u64(0) }
	eff_mtp_desync := if live_mtp_desync > a.model_mtp_desync_skips {
		live_mtp_desync
	} else {
		a.model_mtp_desync_skips
	}
	raw_alarms := evaluate_wiring_alarms_from_input(&WiringAlarmInput{
		cfg:                  cfg
		has_model:            has_mdl
		dflash_ready:         df_ready
		dflash_block_size:    df_bs
		dflash_drafts:        dflash_drafts
		dflash_ctx_appends:   dflash_ctx_appends
		has_disk:             a.has_disk
		requests_total:       req_tot
		decode_tokens_total:  sched_m.total_decode_tokens
		active_jobs:          sched_m.active_jobs
		faulted_jobs_total:   sched_m.faulted_jobs
		draft_proposed_total: prop_tot
		draft_accepted_total: acc_tot
		vllm_ttft_count:      vllm_ttft_n
		eager_fallback:       eager_fb
		is_nemochonk:         has_mdl && a.model_is_nemochonk
		mtp_desync_skips:     if has_mdl && a.model_is_nemochonk {
			eff_mtp_desync
		} else {
			u64(0)
		}
	})
	firing, pending_count := a.advance_alarm_hysteresis(raw_alarms, time.sys_mono_now(), -1)
	a.log_new_wiring_alarms(firing)
	return firing, pending_count
}

pub fn (mut a AdminHandler) collect_wiring_alarms(cfg &config.RuntimeConfig, sched_m &scheduler.SchedulerMetrics, req_tot u64, acc_tot u64, prop_tot u64, dflash_drafts u64, dflash_ctx_appends u64, eager_fb bool) []WiringAlarm {
	firing, _ := a.collect_wiring_alarms_with_pending(cfg, sched_m, req_tot, acc_tot, prop_tot,
		dflash_drafts, dflash_ctx_appends, eager_fb)
	return firing
}

// HealthPhaseState captures decoupled startup/readiness/drain probe state.
pub struct HealthPhaseState {
pub:
	initialized   bool
	prefill_ready bool
	decode_ready  bool
	draining      bool
}

fn (a &AdminHandler) is_draining_phase() bool {
	if a.p3_state == unsafe { nil } {
		return false
	}
	mut p3 := unsafe { a.p3_state }
	p3.mu.@lock()
	draining := p3.supervisor.paused || p3.supervisor.restarting
	p3.mu.unlock()
	return draining
}

fn (a &AdminHandler) is_image_engine_ready() bool {
	if a.image_st == unsafe { nil } {
		return false
	}
	mut img_ref := unsafe { a.image_st }
	return image_routes.image_engine_is_active(mut img_ref)
}

// evaluate_health_phase_state_with_readiness aligns startup/ready flags with
// Handler's live readiness_fn (image-only, infer_fn, dry_run, embed-only, page count).
// Never call from handle_health_live.
pub fn (a &AdminHandler) evaluate_health_phase_state_with_readiness(prefill_ready bool, decode_ready bool) HealthPhaseState {
	draining := a.is_draining_phase()
	img_active := a.is_image_engine_ready()
	eff_prefill := prefill_ready || img_active
	eff_decode := decode_ready || img_active
	return HealthPhaseState{
		initialized:   eff_decode
		prefill_ready: eff_prefill && !draining
		decode_ready:  eff_decode && !draining
		draining:      draining
	}
}

// evaluate_health_phase_state derives startup and readiness probe flags without
// touching scheduler/model execution locks. Never call from handle_health_live.
pub fn (a &AdminHandler) evaluate_health_phase_state() HealthPhaseState {
	img_active := a.is_image_engine_ready()
	initialized := a.has_model || a.has_forward_fn || img_active
	draining := a.is_draining_phase()
	ready := initialized && !draining
	return HealthPhaseState{
		initialized:   initialized
		prefill_ready: ready
		decode_ready:  ready
		draining:      draining
	}
}

// handle_health_live is strictly lock-free: never acquires any mutex or inspects
// model/scheduler state so /health/live responds 200 whenever the HTTP loop is alive.
pub fn (a &AdminHandler) handle_health_live(req http.Request) http.Response {
	if req.method != .get && req.method != .head {
		return infra.err_resp(.method_not_allowed, 'GET or HEAD required on /health/live', 'method_not_allowed')
	}
	return infra.json_resp(.ok, '{"status":"ok","phase":"live"}')
}

pub fn (a &AdminHandler) handle_health_startup(req http.Request, state HealthPhaseState) http.Response {
	if req.method != .get && req.method != .head {
		return infra.err_resp(.method_not_allowed, 'GET or HEAD required on /health/startup', 'method_not_allowed')
	}
	if !state.initialized {
		return infra.json_resp(.service_unavailable, '{"status":"starting","phase":"startup","initialized":false}')
	}
	return infra.json_resp(.ok, '{"status":"ok","phase":"startup","initialized":true}')
}

pub fn (a &AdminHandler) handle_health_ready(req http.Request, state HealthPhaseState) http.Response {
	if req.method != .get && req.method != .head {
		return infra.err_resp(.method_not_allowed, 'GET or HEAD required on /health/ready', 'method_not_allowed')
	}
	if state.draining {
		return infra.json_resp(.service_unavailable, '{"status":"draining","phase":"ready","prefill_ready":${state.prefill_ready},"decode_ready":${state.decode_ready},"draining":true}')
	}
	if !state.prefill_ready || !state.decode_ready {
		return infra.json_resp(.service_unavailable, '{"status":"not_ready","phase":"ready","prefill_ready":${state.prefill_ready},"decode_ready":${state.decode_ready},"draining":false}')
	}
	return infra.json_resp(.ok, '{"status":"ok","phase":"ready","prefill_ready":true,"decode_ready":true,"draining":false}')
}

// try_handle_health_probe dispatches decoupled 3-phase health routes while leaving
// legacy /health and /ready untouched (returning none for those paths).
pub fn (a &AdminHandler) try_handle_health_probe(req http.Request, path string) ?http.Response {
	match path {
		'/health/live' { return a.handle_health_live(req) }
		'/health/startup' { return a.handle_health_startup(req, a.evaluate_health_phase_state()) }
		'/health/ready' { return a.handle_health_ready(req, a.evaluate_health_phase_state()) }
		else { return none }
	}
}

pub fn (mut a AdminHandler) handle_metrics(req http.Request, query map[string]string) http.Response {
	if req.method != .get && req.method != .head {
		return infra.err_resp(.method_not_allowed, 'GET or HEAD required on /metrics', 'method_not_allowed')
	}
	cfg := a.cfg_store.snapshot()
	tel := a.get_telemetry_snapshot()
	host_mem := sys.read_host_memory_breakdown()
	used_pages := tel.used_pages
	total_pages := tel.total_pages
	disk_bytes := tel.disk_bytes
	sched_m := tel.sched_m
	rider_txt := tel.rider_prom

	ms := a.read_metrics_snapshot()
	req_tot := ms.requests_total
	prompt_toks := ms.prompt_tokens_total
	comp_toks := ms.completion_tokens_total
	dec_ms := ms.decode_ms_sum
	ttft_sum := ms.ttft_ms_sum
	ttft_ms := if ms.ttft_samples > 0 {
		ms.ttft_ms_sum / f64(ms.ttft_samples)
	} else if ms.last_ttft_ms > 0.0 {
		ms.last_ttft_ms
	} else {
		0.0
	}
	ld_tps := ms.last_decode_tps
	lp_tps := ms.last_prefill_tps
	hook_acc := ms.hook_accepted_draft
	hook_prop := ms.hook_proposed_draft
	hook_gs_h := ms.hook_gs_hits
	hook_gs_l := ms.hook_gs_lookups
	hook_gdn := ms.hook_gdn_discards
	tpl_ff_chunks := ms.tpl_ff_chunks
	tpl_ff_toks := ms.tpl_ff_tokens
	dflash_drafts := ms.dflash_drafts_total
	dflash_trimmed := ms.dflash_trimmed_tokens_total
	dflash_ctx_appends := ms.dflash_ctx_kv_appends
	dflash_avg_us := ms.dflash_avg_draft_us
	dflash_lm32k, dflash_b2 := ms.dflash_lm32k_active, ms.dflash_block2_chains_total

	radix_hits := sched_m.radix_prefix_hits
	radix_toks := sched_m.radix_prefix_tokens
	radix_pages := sched_m.radix_cached_pages

	// Two DISJOINT populations are summed, never two views of one event: the
	// scheduler's engine-wide ledger (`sched_m`, snapshotted under a.mu above)
	// plus the injection-seam ledger (results produced by ServerOptions.infer_fn,
	// which the scheduler never observed). On any real path the seam ledger is
	// zero, so these legacy gauges now equal the appended rider series by
	// construction — es_draft_accepted_total / es_draft_proposed_total /
	// es_gs_lookup_hits_total / es_gs_misses_total / es_rewinds_total — instead
	// of sitting exactly one duplicate above them.
	acc_tot := hook_acc + sched_m.acc_a
	prop_tot := hook_prop + sched_m.acc_w
	acc_rate := if prop_tot > 0 {
		f64(acc_tot) / f64(prop_tot)
	} else {
		0.0
	}
	gs_h_tot := hook_gs_h + sched_m.gs_hits
	gs_l_tot := hook_gs_l + sched_m.gs_hits + sched_m.gs_misses
	gs_rate := if gs_l_tot > 0 {
		f64(gs_h_tot) / f64(gs_l_tot)
	} else {
		0.0
	}
	gdn_discards := hook_gdn + sched_m.rewinds
	// Active-jobs gauge = the scheduler's own live job set, which is the truth
	// under the owner loop (requests may be queued ahead of admission).
	// a.metrics.active_jobs stays exactly what /health has always reported:
	// in-flight HTTP requests.
	active_j := sched_m.active_jobs

	eager_fb := tel.eager_fallback
	watchdog_rollbacks := tel.watchdog_rollbacks
	mtp_desync_skips := tel.mtp_desync_skips
	alarm_sched_m := scheduler.SchedulerMetrics{
		active_jobs:         sched_m.active_jobs
		prefill_jobs:        sched_m.prefill_jobs
		decode_jobs:         sched_m.decode_jobs
		completed_jobs:      sched_m.completed_jobs
		cancelled_jobs:      sched_m.cancelled_jobs
		faulted_jobs:        sched_m.faulted_jobs
		preemptions:         sched_m.preemptions
		total_decode_tokens: sched_m.total_decode_tokens
		acc_a:               sched_m.acc_a
		acc_w:               sched_m.acc_w
		draft_accept_rate:   sched_m.draft_accept_rate
		gs_hits:             sched_m.gs_hits
		gs_misses:           sched_m.gs_misses
		replay_hits:         sched_m.replay_hits
		rewinds:             sched_m.rewinds
		mtp_skipped_steps:   sched_m.mtp_skipped_steps
		last_graph_bucket:   sched_m.last_graph_bucket
		radix_prefix_hits:   sched_m.radix_prefix_hits
		radix_prefix_tokens: sched_m.radix_prefix_tokens
		radix_cached_pages:  sched_m.radix_cached_pages
		prefix_ram_pages:    sched_m.prefix_ram_pages
		prefix_disk_pages:   sched_m.prefix_disk_pages
		prefix_ram_hits:     sched_m.prefix_ram_hits
		prefix_disk_hits:    sched_m.prefix_disk_hits
	}
	alarms, pending_alarms := a.collect_wiring_alarms_with_pending(&cfg, &alarm_sched_m, req_tot,
		acc_tot, prop_tot, dflash_drafts, dflash_ctx_appends, eager_fb)
	alarms_json := wiring_alarms_json(alarms)

	tok_per_sec := if dec_ms > 0.0 {
		f64(comp_toks) / (dec_ms / 1000.0)
	} else if ld_tps > 0.0 {
		ld_tps
	} else {
		0.0
	}
	prefill_tok_per_sec := if lp_tps > 0.0 {
		lp_tps
	} else if ttft_sum > 0.0 && prompt_toks > 0 {
		f64(prompt_toks) / (ttft_sum / 1000.0)
	} else {
		0.0
	}
	kv_util_ratio := if total_pages > 0 {
		f64(used_pages) / f64(total_pages)
	} else {
		0.0
	}
	mut accept_hdr := ''
	if accept_val := req.header.get(.accept) {
		accept_hdr = accept_val
	}
	mut p3_st := p3_compat_state(mut a)
	now_s := time.now().unix()
	// TelemetrySnapshot carries monotonic seq without a publisher wall-clock timestamp;
	// record_slo_heartbeat advances only when tel.seq increments (never on scrape alone).
	// On idle servers (active_j == 0), unchanged tel.seq is expected and does not imply stall.
	p3_st.record_slo_heartbeat(now_s, tel.seq)
	raw_slo_snap := p3_st.evaluate_slo_burn_rates(now_s)
	slo_snap := if active_j == 0 && raw_slo_snap.heartbeat_stale {
		SloBurnSnapshot{
			...raw_slo_snap
			heartbeat_stale: false
		}
	} else {
		raw_slo_snap
	}
	want_json := (query['format'] or { '' }).to_lower() == 'json' || accept_hdr.contains('application/json')
	if want_json {
		return infra.json_resp(.ok, '{"epoch":${cfg.epoch},"requests_total":${req_tot},"tok_per_sec":${tok_per_sec:.3f},"prefill_tok_per_sec":${prefill_tok_per_sec:.3f},"ttft_ms":${ttft_ms:.3f},"draft_acc_rate":${acc_rate:.4f},"gs_hit_rate":${gs_rate:.4f},"active_jobs":${active_j},"xpool_pages":${used_pages},"kv_pages_total":${total_pages},"kv_cache_utilization_ratio":${kv_util_ratio:.4f},"kv_vram_bytes":${tel.kv_vram_bytes},"radix_index_bytes":${tel.radix_index_bytes},"evicted_pages":${tel.evicted_pages},"dropped_tokens":${tel.dropped_tokens},"es_kv_evictions_total":${tel.evicted_pages},"es_xpool_evictions_total":${tel.xpool_evictions},"disk_encrypted":${tel.disk_encrypted},"page_size":${tel.page_size},"sm_count":${tel.sm_count},"disk_tier_bytes":${disk_bytes},"gdn_staged_discards":${gdn_discards},"radix_prefix_hits":${radix_hits},"radix_prefix_tokens":${radix_toks},"radix_cached_pages":${radix_pages},"prefix_ram_pages":${sched_m.prefix_ram_pages},"prefix_disk_pages":${sched_m.prefix_disk_pages},"prefix_ram_hits":${sched_m.prefix_ram_hits},"prefix_disk_hits":${sched_m.prefix_disk_hits},"sysmem_kv_mb":${cfg.sysmem_kv_mb},"sysmem_recurrent_mb":${cfg.sysmem_recurrent_mb},"disk_cache_mb":${cfg.disk_cache_mb},"gc_heap_bytes":${host_mem.gc_heap_bytes},"gc_free_bytes":${host_mem.gc_free_bytes},"gc_unmapped_bytes":${host_mem.gc_unmapped_bytes},"rss_anon_bytes":${host_mem.rss_anon_bytes},"rss_non_gc_anon_bytes":${host_mem.rss_non_gc_anon_bytes},"tpl_ff_chunks":${tpl_ff_chunks},"tpl_ff_tokens":${tpl_ff_toks},"dflash_drafts_total":${dflash_drafts},"dflash_trimmed_tokens_total":${dflash_trimmed},"dflash_ctx_kv_appends_total":${dflash_ctx_appends},"dflash_avg_draft_us":${dflash_avg_us:.2f},"dflash_lm32k_active":${dflash_lm32k},"dflash_block2_chains_total":${dflash_b2},"eager_fallback":${eager_fb},"mtp_desync_skips_total":${mtp_desync_skips},"watchdog_rollbacks":${watchdog_rollbacks},"slo":{"heartbeat_stale":${slo_snap.heartbeat_stale},"heartbeat_missing":${slo_snap.heartbeat_missing},"heartbeat_age_s":${slo_snap.heartbeat_age_s},"burn_1h_5m":${slo_snap.rules[0].long_burn:.4f},"alert_1h_5m":${slo_snap.rules[0].firing},"burn_6h_30m":${slo_snap.rules[1].long_burn:.4f},"alert_6h_30m":${slo_snap.rules[1].firing},"burn_3d_6h":${slo_snap.rules[2].long_burn:.4f},"alert_3d_6h":${slo_snap.rules[2].firing}},"wiring_alarms_total":${alarms.len},"wiring_alarms_pending_total":${pending_alarms},"wiring_alarms":${alarms_json}}')
	}
	mut sb := strings.new_builder(512)
	sb.write_string('# HELP es_tok_per_sec Decode throughput in tokens per second\n')
	sb.write_string('# TYPE es_tok_per_sec gauge\n')
	sb.write_string('es_tok_per_sec ${tok_per_sec:.3f}\n')
	sb.write_string('# HELP es_prefill_tok_per_sec Prefill throughput in tokens per second\n')
	sb.write_string('# TYPE es_prefill_tok_per_sec gauge\n')
	sb.write_string('es_prefill_tok_per_sec ${prefill_tok_per_sec:.3f}\n')
	sb.write_string('# HELP es_ttft_ms Mean time to first token in milliseconds\n')
	sb.write_string('# TYPE es_ttft_ms gauge\n')
	sb.write_string('es_ttft_ms ${ttft_ms:.3f}\n')
	sb.write_string('# HELP es_draft_acc_rate Speculative draft acceptance rate\n')
	sb.write_string('# TYPE es_draft_acc_rate gauge\n')
	sb.write_string('es_draft_acc_rate ${acc_rate:.4f}\n')
	sb.write_string('# HELP es_gs_hit_rate DEPRECATED legacy n-gram aggregate — superseded by es_gs_lookup_hit_rate / es_gs_lookup_hits_total / es_gs_chain_tokens_total (rider truth set); never for new claims.\n')
	sb.write_string('# TYPE es_gs_hit_rate gauge\n')
	sb.write_string('es_gs_hit_rate ${gs_rate:.4f}\n')
	sb.write_string('# HELP es_active_jobs Currently active scheduler jobs\n')
	sb.write_string('# TYPE es_active_jobs gauge\n')
	sb.write_string('es_active_jobs ${active_j}\n')
	sb.write_string('# HELP es_xpool_pages Allocated XPool KV pages\n')
	sb.write_string('# TYPE es_xpool_pages gauge\n')
	sb.write_string('es_xpool_pages ${used_pages}\n')
	sb.write_string('# HELP es_kv_cache_utilization_ratio Fraction of total XPool KV cache pages currently allocated\n')
	sb.write_string('# TYPE es_kv_cache_utilization_ratio gauge\n')
	sb.write_string('es_kv_cache_utilization_ratio ${kv_util_ratio:.4f}\n')
	sb.write_string('# HELP es_disk_tier_bytes Bytes written to NVMe DiskTier\n')
	sb.write_string('# TYPE es_disk_tier_bytes counter\n')
	sb.write_string('es_disk_tier_bytes ${disk_bytes}\n')
	sb.write_string('# HELP es_kv_vram_bytes Allocated VRAM KV cache bytes across live pages\n')
	sb.write_string('# TYPE es_kv_vram_bytes gauge\n')
	sb.write_string('es_kv_vram_bytes ${tel.kv_vram_bytes}\n')
	sb.write_string('# HELP es_radix_index_bytes Estimated host RAM bytes held by RadixTree prefix index\n')
	sb.write_string('# TYPE es_radix_index_bytes gauge\n')
	sb.write_string('es_radix_index_bytes ${tel.radix_index_bytes}\n')
	sb.write_string('# HELP es_kv_evictions_total Total KV pages evicted from VRAM tier (page_size units)\n')
	sb.write_string('# TYPE es_kv_evictions_total counter\n')
	sb.write_string('es_kv_evictions_total ${tel.evicted_pages}\n')
	sb.write_string('# HELP es_xpool_evictions_total Total scheduler XPool evictions\n')
	sb.write_string('# TYPE es_xpool_evictions_total counter\n')
	sb.write_string('es_xpool_evictions_total ${tel.xpool_evictions}\n')
	sb.write_string('# HELP es_kv_dropped_tokens_total Evicted KV token equivalents (evicted_pages * page_size)\n')
	sb.write_string('# TYPE es_kv_dropped_tokens_total counter\n')
	sb.write_string('es_kv_dropped_tokens_total ${tel.dropped_tokens}\n')
	disk_enc_val := if tel.disk_encrypted { 1 } else { 0 }
	sb.write_string('# HELP es_disk_tier_encrypted Whether NVMe DiskTier AEAD encryption is enabled (1 or 0)\n')
	sb.write_string('# TYPE es_disk_tier_encrypted gauge\n')
	sb.write_string('es_disk_tier_encrypted ${disk_enc_val}\n')
	sb.write_string('# HELP es_gpu_sm_count Queried CUDA device multiprocessor (SM) count (0 on non-CUDA)\n')
	sb.write_string('# TYPE es_gpu_sm_count gauge\n')
	sb.write_string('es_gpu_sm_count ${tel.sm_count}\n')
	sb.write_string('# HELP es_gdn_staged_discards Speculative GDN stage discards\n')
	sb.write_string('# TYPE es_gdn_staged_discards counter\n')
	sb.write_string('es_gdn_staged_discards ${gdn_discards}\n')
	sb.write_string('# HELP es_config_epoch Live RuntimeConfig epoch\n')
	sb.write_string('# TYPE es_config_epoch counter\n')
	sb.write_string('es_config_epoch ${cfg.epoch}\n')
	sb.write_string('# HELP es_radix_prefix_hits RadixTree prefix cache hits\n')
	sb.write_string('# TYPE es_radix_prefix_hits counter\n')
	sb.write_string('es_radix_prefix_hits ${radix_hits}\n')
	sb.write_string('# HELP es_radix_prefix_tokens RadixTree prefix cache matched tokens\n')
	sb.write_string('# TYPE es_radix_prefix_tokens counter\n')
	sb.write_string('es_radix_prefix_tokens ${radix_toks}\n')
	sb.write_string('# HELP es_radix_cached_pages RadixTree cached prefix pages\n')
	sb.write_string('# TYPE es_radix_cached_pages gauge\n')
	sb.write_string('es_radix_cached_pages ${radix_pages}\n')
	sb.write_string('# HELP es_tpl_ff_chunks DynamicTemplateController fast-forward chunks emitted\n')
	sb.write_string('# TYPE es_tpl_ff_chunks counter\n')
	sb.write_string('es_tpl_ff_chunks ${tpl_ff_chunks}\n')
	sb.write_string('# HELP es_tpl_ff_tokens DynamicTemplateController fast-forward tokens emitted\n')
	sb.write_string('# TYPE es_tpl_ff_tokens counter\n')
	sb.write_string('es_tpl_ff_tokens ${tpl_ff_toks}\n')
	sb.write_string('# HELP es_dflash_drafts_total DFlash2 speculative draft proposals emitted\n')
	sb.write_string('# TYPE es_dflash_drafts_total counter\n')
	sb.write_string('es_dflash_drafts_total ${dflash_drafts}\n')
	sb.write_string('# HELP es_dflash_trimmed_tokens_total DFlash2 draft tokens trimmed by confidence threshold\n')
	sb.write_string('# TYPE es_dflash_trimmed_tokens_total counter\n')
	sb.write_string('es_dflash_trimmed_tokens_total ${dflash_trimmed}\n')
	sb.write_string('# HELP es_dflash_ctx_kv_appends_total DFlash2 context KV ring token appends\n')
	sb.write_string('# TYPE es_dflash_ctx_kv_appends_total counter\n')
	sb.write_string('es_dflash_ctx_kv_appends_total ${dflash_ctx_appends}\n')
	sb.write_string('# HELP es_dflash_avg_draft_us Mean DFlash2 draft latency in microseconds\n')
	sb.write_string('# TYPE es_dflash_avg_draft_us gauge\n')
	sb.write_string('es_dflash_avg_draft_us ${dflash_avg_us:.2f}\n')
	sb.write_string('# HELP es_dflash_lm32k_active Whether DFlash2 32k LM head fast-path is active (1 or 0)\n')
	sb.write_string('# TYPE es_dflash_lm32k_active gauge\n')
	sb.write_string('es_dflash_lm32k_active ${dflash_lm32k}\n')
	sb.write_string('# HELP es_dflash_block2_chains_total Total DFlash2 block-2 speculative chains emitted\n')
	sb.write_string('# TYPE es_dflash_block2_chains_total counter\n')
	sb.write_string('es_dflash_block2_chains_total ${dflash_b2}\n')
	sb.write_string('# HELP es_wiring_alarms_total Active runtime wiring/liveness alarms across all subsystems\n')
	sb.write_string('# TYPE es_wiring_alarms_total gauge\n')
	sb.write_string('es_wiring_alarms_total ${alarms.len}\n')
	sb.write_string('# HELP es_wiring_alarms_pending_total Pending runtime wiring alarms suppressed by for: hysteresis\n')
	sb.write_string('# TYPE es_wiring_alarms_pending_total gauge\n')
	sb.write_string('es_wiring_alarms_pending_total ${pending_alarms}\n')
	for alarm in alarms {
		sb.write_string('es_wiring_alarm{subsystem="${prometheus_escape_label(alarm.subsystem)}",code="${prometheus_escape_label(alarm.code)}",severity="${prometheus_escape_label(alarm.severity)}"} 1\n')
	}
	sb.write_string('# HELP es_mtp_desync_skips_total NemoChonk MTP draft skips caused by KV length desync\n')
	sb.write_string('# TYPE es_mtp_desync_skips_total counter\n')
	sb.write_string('es_mtp_desync_skips_total ${mtp_desync_skips}\n')
	eager_fb_val := if eager_fb { 1 } else { 0 }
	sb.write_string('# HELP es_eager_fallback Whether scheduler recovery is currently in eager fallback mode (1 or 0)\n')
	sb.write_string('# TYPE es_eager_fallback gauge\n')
	sb.write_string('es_eager_fallback ${eager_fb_val}\n')
	sb.write_string('# HELP es_recovery_watchdog_rollbacks_total Total coherence watchdog rollbacks recorded by scheduler recovery\n')
	sb.write_string('# TYPE es_recovery_watchdog_rollbacks_total counter\n')
	sb.write_string('es_recovery_watchdog_rollbacks_total ${watchdog_rollbacks}\n')
	sb.write_string('# HELP es_sysmem_kv_mb Configured host system memory budget for KV cache in MiB\n')
	sb.write_string('# TYPE es_sysmem_kv_mb gauge\n')
	sb.write_string('es_sysmem_kv_mb ${cfg.sysmem_kv_mb}\n')
	sb.write_string('# HELP es_sysmem_recurrent_mb Configured host system memory budget for recurrent state cache in MiB\n')
	sb.write_string('# TYPE es_sysmem_recurrent_mb gauge\n')
	sb.write_string('es_sysmem_recurrent_mb ${cfg.sysmem_recurrent_mb}\n')
	sb.write_string('# HELP es_disk_cache_mb Configured NVMe disk cache budget in MiB\n')
	sb.write_string('# TYPE es_disk_cache_mb gauge\n')
	sb.write_string('es_disk_cache_mb ${cfg.disk_cache_mb}\n')
	sb.write_string(render_host_memory_prometheus(host_mem))
	if a.lane_admission != unsafe { nil } {
		if lane_st := a.lane_admission.lane_snapshot('inference') {
			sb.write_string('# HELP es_lane_admission_in_flight Current in-flight items on the inference admission lane\n')
			sb.write_string('# TYPE es_lane_admission_in_flight gauge\n')
			sb.write_string('es_lane_admission_in_flight ${lane_st.in_flight_items}\n')
			sb.write_string('# HELP es_lane_admission_admitted_total Total admitted requests on the inference lane\n')
			sb.write_string('# TYPE es_lane_admission_admitted_total counter\n')
			sb.write_string('es_lane_admission_admitted_total ${lane_st.admitted_count}\n')
			sb.write_string('# HELP es_lane_admission_shadow_shed_total Total shadow-shed requests on the inference lane\n')
			sb.write_string('# TYPE es_lane_admission_shadow_shed_total counter\n')
			sb.write_string('es_lane_admission_shadow_shed_total ${lane_st.shadow_shed_count}\n')
		}
	}
	sb.write_string('# BEGIN scheduler-global totals (export_prometheus)\n')
	sb.write_string(rider_txt)
	sb.write_string('# END scheduler-global totals\n')
	sb.write_string(p3_st.render_vllm_prometheus_histograms())
	sb.write_string(render_slo_prometheus(&slo_snap))
	return infra.text_resp(.ok, 'text/plain; version=0.0.4; charset=utf-8', sb.str())
}

pub fn (mut a AdminHandler) handle_telemetry(req http.Request) http.Response {
	if req.method != .get {
		return infra.err_resp(.method_not_allowed, 'GET required on /v1/telemetry', 'method_not_allowed')
	}
	cfg := a.cfg_store.snapshot()
	ms := a.read_metrics_snapshot()
	active := ms.active_jobs
	reqs := ms.requests_total
	prompt_tot := ms.prompt_tokens_total
	comp_tot := ms.completion_tokens_total
	last_dec_tps := ms.last_decode_tps
	last_pre_tps := ms.last_prefill_tps
	last_ttft := ms.last_ttft_ms
	recent := if a.recent_reqs_fn != unsafe { nil } {
		a.recent_reqs_fn()
	} else {
		[]AdminRecentReq{}
	}

	tel := a.get_telemetry_snapshot()
	host_mem := sys.read_host_memory_breakdown()
	sm := tel.sched_m
	disk_bytes := tel.disk_bytes
	used_pages := tel.used_pages
	total_pages := tel.total_pages
	ram_pages := tel.ram_pages
	disk_pages := tel.disk_pages
	mut active_slots_json := []string{cap: tel.active_slots.len}
	for s in tel.active_slots {
		active_slots_json << '{"job_id":${s.job_id},"id":${s.job_id},"phase":${infra.jstr(s.phase)},"state":${infra.jstr(s.phase)},"seq_len":${s.seq_len},"prompt_left":${s.prompt_left},"generated_tokens":${s.generated_tokens},"gdn_slot":${s.gdn_slot},"pages":${s.pages}}'
	}
	nvml_s := if a.nvml_probe != unsafe { nil } {
		a.nvml_probe.sample()
	} else {
		telemetry.NvmlSample{
			available:    false
			gated_reason: 'probe_uninitialized'
		}
	}
	nvml_json := if nvml_s.available {
		nvml_s.to_json()
	} else {
		reason := if nvml_s.gated_reason.len > 0 { nvml_s.gated_reason } else { 'nvml_unavailable' }
		'{"available":false,"gated_reason":${infra.jstr(reason)},"gpu_util_pct":0,"mem_util_pct":0,"temp_c":0,"power_w":0.0,"power_limit_w":0.0,"sm_clock_mhz":0,"vram_used_mib":${tel.cuda_vram_used_bytes / (1024 * 1024)},"vram_total_mib":${tel.cuda_vram_total_bytes / (1024 * 1024)},"throttle_mask":0,"cuda_vram_used_bytes":${tel.cuda_vram_used_bytes},"cuda_vram_total_bytes":${tel.cuda_vram_total_bytes}}'
	}
	a.mu.@lock()
	mut ecu_ptr := a.ecu
	a.mu.unlock()
	ecu_act := if ecu_ptr != unsafe { nil } {
		ecu_ptr.evaluate_with_mode(telemetry.parse_power_mode(cfg.power_mode), nvml_s.temp_c,
			cfg.max_batch_size, false)
	} else {
		telemetry.EcuAction{ reason: 'unavailable' }
	}
	mut recent_sb := strings.new_builder(256)
	recent_sb.write_u8(`[`)
	mut recent_lats := if recent.len > 0 { []f64{cap: recent.len} } else { []f64{} }
	mut recent_max_ms := 0.0
	for i, r in recent {
		if i > 0 {
			recent_sb.write_u8(`,`)
		}
		dec_ms := if r.completion_tokens > 0 && r.decode_tps > 0.0 {
			f64(r.completion_tokens) * 1000.0 / r.decode_tps
		} else {
			0.0
		}
		lat_ms := infra.sanitize_log_f64(r.ttft_ms + dec_ms)
		recent_lats << lat_ms
		if i == 0 || lat_ms > recent_max_ms {
			recent_max_ms = lat_ms
		}
		recent_sb.write_string('{"timestamp_ms":${r.timestamp_ms},"prompt_tokens":${r.prompt_tokens},"completion_tokens":${r.completion_tokens},"ttft_ms":${r.ttft_ms:.3f},"decode_tps":${r.decode_tps:.3f},"latency_ms":${lat_ms:.3f},"finish_reason":${infra.jstr(r.finish_reason)}}')
	}
	recent_sb.write_u8(`]`)
	mut asap_win := 1
	mut asap_json := '[]'
	if recent_lats.len > 0 {
		asap_vals, chosen_w := asap_smooth_sma(recent_lats, 16)
		asap_win = chosen_w
		mut asap_sb := strings.new_builder(recent_lats.len * 8 + 2)
		asap_sb.write_u8(`[`)
		for i, v in asap_vals {
			if i > 0 {
				asap_sb.write_u8(`,`)
			}
			asap_sb.write_string('${infra.sanitize_log_f64(v):.3f}')
		}
		asap_sb.write_u8(`]`)
		asap_json = asap_sb.str()
	}
	mut gm_cache := unsafe { scheduler.global_mask_cache() }
	gmc_hits, gmc_misses := gm_cache.stats()
	rl_stats := if a.req_logger != unsafe { nil } {
		a.req_logger.stats()
	} else {
		telemetry.RequestLogStats{}
	}
	buf_acq, buf_hits, buf_rel, buf_cur := if a.infra_telemetry_fn != unsafe { nil } {
		it := a.infra_telemetry_fn()
		it.buffer_acquires, it.buffer_hits, it.buffer_releases, it.buffer_pooled
	} else {
		a.buf_pool.stats()
	}
	bm_stats := if a.branch_memo != unsafe { nil } {
		a.branch_memo.stats()
	} else {
		infra.BranchReadoutStats{}
	}
	mut expert_top_n := 0
	mut expert_ent0 := 0.0
	if a.expert_heat != unsafe { nil } {
		expert_top_n = a.expert_heat.top_experts(8).len
		expert_ent0 = a.expert_heat.layer_entropy(0)
	}
	vision_cache_entries := tel.vision_cache_entries
	mut nvtx_events := []sys.NvtxTraceEvent{}
	if a.sched != unsafe { nil } {
		mut sched_ref := a.sched
		mut ev_ptr := &nvtx_events
		a.run_serialized(fn [mut sched_ref, mut ev_ptr] () {
			if sched_ref.stage_prof.nvtx.events.len > 0 {
				unsafe {
					*ev_ptr = sched_ref.stage_prof.nvtx.events.clone()
				}
			}
		})
	}
	mut nvtx_folded_json := '{}'
	if nvtx_events.len > 0 {
		mut nvtx_paths := []string{}
		mut nvtx_samples := []telemetry.StackFrameSample{cap: nvtx_events.len}
		for ev in nvtx_events {
			if ev.is_pop {
				if nvtx_paths.len > 0 {
					nvtx_paths.pop()
				}
				continue
			}
			if ev.name.len > 0 {
				next_path := if nvtx_paths.len == 0 {
					ev.name
				} else {
					'${nvtx_paths.last()};${ev.name}'
				}
				nvtx_paths << next_path
			}
			if nvtx_paths.len > 0 {
				nvtx_samples << telemetry.StackFrameSample{
					frames: [nvtx_paths.last()]
					weight: 1
				}
			}
		}
		nvtx_folded := telemetry.fold_stack_samples(nvtx_samples)
		mut nvtx_folded_keys := nvtx_folded.keys()
		nvtx_folded_keys.sort()
		mut nvtx_folded_pairs := []string{cap: nvtx_folded_keys.len}
		for fk in nvtx_folded_keys {
			nvtx_folded_pairs << '${infra.jstr(fk)}:${nvtx_folded[fk]}'
		}
		nvtx_folded_json = '{${nvtx_folded_pairs.join(',')}}'
	}
	shm_payload := '{"served_name":${infra.jstr(cfg.served_name)},"active_jobs":${active},"requests_total":${reqs},"last_decode_tps":${last_dec_tps:.2f},"vram_used_pages":${used_pages},"ram_pages":${ram_pages},"disk_pages":${disk_pages}}'
	shm_cand := telemetry.shm_telemetry_path(cfg.port)
	now_sec := time.now().unix()
	mut shm_path := ''
	mut shm_ok := false
	mut shm_fresh := false
	if os.is_file(shm_cand) && !os.is_link(shm_cand) && os.file_size(shm_cand) == 4096 {
		shm_mtime := os.file_last_mod_unix(shm_cand)
		if now_sec >= shm_mtime && (now_sec - shm_mtime) < 2 {
			read_back := telemetry.read_shm_telemetry(cfg.port) or {
				eprintln('[engine-synthesis] /v1/telemetry cached read_shm_telemetry failed: ${err}')
				''
			}
			if read_back.len > 0 && read_back.contains(infra.jstr(cfg.served_name)) {
				shm_fresh = true
				shm_path = shm_cand
				shm_ok = true
			}
		}
	}
	if !shm_fresh {
		shm_path = telemetry.write_shm_telemetry(cfg.port, shm_payload) or {
			eprintln('[engine-synthesis] /v1/telemetry write_shm_telemetry failed: ${err}')
			''
		}
		shm_ok = if shm_path.len > 0 {
			read_back := telemetry.read_shm_telemetry(cfg.port) or {
				eprintln('[engine-synthesis] /v1/telemetry read_shm_telemetry failed: ${err}')
				''
			}
			read_back.len > 0
		} else {
			false
		}
	}
	gpu_health_json := if a.gpu_health_json_fn != unsafe { nil } {
		a.gpu_health_json_fn()
	} else {
		'null'
	}
	api_monitor_json := if a.api_monitor_json_fn != unsafe { nil } {
		a.api_monitor_json_fn()
	} else {
		a.api_monitor.to_json()
	}
	body := '{"served_name":${infra.jstr(cfg.served_name)},"epoch":${cfg.epoch},"sm_count":${tel.sm_count},"prefill_jobs":${sm.prefill_jobs},"decode_jobs":${sm.decode_jobs},"active_slots":[${active_slots_json.join(',')}],"active_slot_count":${active_slots_json.len},"active_jobs":${active},"requests_total":${reqs},"prompt_tokens_total":${prompt_tot},"completion_tokens_total":${comp_tot},"last_decode_tps":${last_dec_tps:.3f},"last_prefill_tps":${last_pre_tps:.3f},"last_ttft_ms":${last_ttft:.3f},"hardware":${host_memory_json(host_mem)},"kv_tiers":{"vram_pages_used":${used_pages},"vram_pages_total":${total_pages},"ram_pages":${ram_pages},"disk_pages":${disk_pages},"disk_tier_bytes":${disk_bytes},"radix_prefix_hits":${sm.radix_prefix_hits},"prefix_ram_hits":${sm.prefix_ram_hits},"prefix_disk_hits":${sm.prefix_disk_hits},"kv_vram_bytes":${tel.kv_vram_bytes},"radix_index_bytes":${tel.radix_index_bytes},"evicted_pages":${tel.evicted_pages},"dropped_tokens":${tel.dropped_tokens},"xpool_evictions":${tel.xpool_evictions},"page_size":${tel.page_size},"disk_encrypted":${tel.disk_encrypted}},"vision_encoder_cache":{"entries":${vision_cache_entries}},"xgrammar_cache":{"hits":${gmc_hits},"misses":${gmc_misses}},"buffer_pool":{"acquires":${buf_acq},"hits":${buf_hits},"releases":${buf_rel},"pooled":${buf_cur}},"branch_memo":{"hits":${bm_stats.hits},"misses":${bm_stats.misses},"evictions":${bm_stats.evictions},"size":${bm_stats.size}},"request_log":{"enabled":${rl_stats.enabled},"written_count":${rl_stats.written_count},"rotation_count":${rl_stats.rotation_count}},"expert_heat":{"top_k_count":${expert_top_n},"layer0_entropy":${expert_ent0:.4f},"sampling_mode":${infra.jstr(tel.expert_heat_mode)},"qmc_mode":${infra.jstr(tel.telemetry_qmc_mode)}},"nvtx_folded":${nvtx_folded_json},"nvml":${nvml_json},"gpu_health":${gpu_health_json},"api_monitor":${api_monitor_json},"ecu":{"mode":${infra.jstr(cfg.power_mode)},"throttle_level":${ecu_act.throttle_level},"target_max_batch":${ecu_act.target_max_batch},"chunk_size_scale":${ecu_act.chunk_size_scale:.2f},"reason":${infra.jstr(ecu_act.reason)}},"shm_path":${infra.jstr(shm_path)},"shm_ok":${shm_ok},"recent_latency_max_ms":${recent_max_ms:.3f},"recent_latency_asap_window":${asap_win},"recent_latency_asap":${asap_json},"recent_requests":${recent_sb.str()}}'
	return infra.json_resp(.ok, body)
}

pub fn (mut a AdminHandler) handle_prewarm(req http.Request) http.Response {
	if req.method != .post {
		return infra.err_resp(.method_not_allowed, 'POST required on /v1/prewarm', 'method_not_allowed')
	}
	req_map := infra.decode_json_object(req.data) or {
		return infra.err_resp(.bad_request, 'Invalid JSON body', 'invalid_json')
	}
	mut prompt := (req_map['prompt'] or { json2.Any('') }).str()
	if prompt.len == 0 && 'messages' in req_map {
		msgs := infra.parse_messages(req_map)
		tools := scheduler.canonicalize_tools(infra.parse_tools(req_map))
		enable_think := (req_map['enable_thinking'] or { json2.Any(false) }).bool()
		prompt = tokenizer.render_chat_prompt(msgs, tools, enable_think, true, '')
	}
	if prompt.len == 0 {
		return infra.err_resp(.bad_request, 'prompt or messages is required on /v1/prewarm', 'missing_prompt')
	}
	toks := if a.encode_prompt_fn != unsafe { nil } {
		a.encode_prompt_fn(prompt)
	} else {
		[]u32{}
	}
	mut prefilled := false
	if (a.has_model || a.has_forward_fn) && a.run_scheduled_request_opts_fn != unsafe { nil } {
		params := scheduler.normalize_sampler_params(contracts.SamplerParams{
			temperature: 0.0
			max_tokens:  1
		})
		loop_dec := contracts.LoopDecision{
			enable_thinking: false
			passes:          1
		}
		fin := a.run_scheduled_request_opts_fn(prompt, &params, loop_dec, false, '', '',
			infra.resolve_request_id(a.req_id_state, req))
		if fin == 'overloaded' {
			return infra.err_resp(.service_unavailable, 'Scheduler queue/batch capacity exceeded', 'overloaded')
		}
		prefilled = true
	}
	return infra.json_resp(.ok, '{"ok":true,"tokens":${toks.len},"prefilled":${prefilled}}')
}

pub fn (mut a AdminHandler) handle_sleep(req http.Request) http.Response {
	if req.method != .post {
		return infra.err_resp(.method_not_allowed, 'POST required on /sleep', 'method_not_allowed')
	}
	if req.data.trim_space().len > 0 {
		_ = infra.decode_json_object(req.data) or {
			return infra.err_resp(.bad_request, 'Invalid JSON body', 'invalid_json')
		}
	}
	if !a.has_guest_guard || a.sleep_spill_fn == unsafe { nil } {
		return infra.err_resp(.internal_server_error, 'GuestModeGuard not initialized', 'guest_mode_unavailable')
	}
	spilled_pages, spilled_bytes, used_gpu_spill := a.sleep_spill_fn()
	return infra.json_resp(.ok, '{"ok":true,"sleeping":true,"spilled_pages":${spilled_pages},"spilled_bytes":${spilled_bytes},"gpu_spill":${used_gpu_spill}}')
}

pub fn (mut a AdminHandler) handle_wake(req http.Request) http.Response {
	if req.method != .post {
		return infra.err_resp(.method_not_allowed, 'POST required on /wake', 'method_not_allowed')
	}
	if req.data.trim_space().len > 0 {
		_ = infra.decode_json_object(req.data) or {
			return infra.err_resp(.bad_request, 'Invalid JSON body', 'invalid_json')
		}
	}
	if !a.has_guest_guard || a.wake_restore_fn == unsafe { nil } {
		return infra.err_resp(.internal_server_error, 'GuestModeGuard not initialized', 'guest_mode_unavailable')
	}
	restored_pages, used_gpu_restore := a.wake_restore_fn()
	return infra.json_resp(.ok, '{"ok":true,"sleeping":false,"restored_pages":${restored_pages},"gpu_restore":${used_gpu_restore}}')
}

pub fn (mut a AdminHandler) handle_cache_memory(req http.Request) http.Response {
	if req.method != .get {
		return infra.err_resp(.method_not_allowed, 'GET required on /v1/cache/memory', 'method_not_allowed')
	}
	cfg := a.cfg_store.snapshot()
	sm := if a.sched != unsafe { nil } { a.sched.metrics() } else { scheduler.SchedulerMetrics{} }
	cm := if a.cache_memory_fn != unsafe { nil } { a.cache_memory_fn() } else { CacheMemoryStats{} }
	return infra.json_resp(.ok, '{"vram_pages_used":${cm.used_pages},"vram_pages_total":${cm.total_pages},"ram_pages":${cm.ram_pages},"ram_budget_mb":${cfg.sysmem_kv_mb},"disk_pages":${cm.disk_pages},"disk_used_bytes":${cm.disk_bytes},"disk_cache_mb":${cfg.disk_cache_mb},"radix_prefix_hits":${sm.radix_prefix_hits},"prefix_ram_hits":${sm.prefix_ram_hits},"prefix_disk_hits":${sm.prefix_disk_hits},"host_kv_resident_pages":${cm.host_kv_stats.resident_pages},"host_kv_stored_pages":${cm.host_kv_stats.stored_pages},"host_kv_used_bytes":${cm.host_kv_stats.used_host_bytes},"host_kv_max_bytes":${cm.host_kv_stats.max_host_bytes},"host_kv_hits":${cm.host_kv_stats.hits},"host_kv_misses":${cm.host_kv_stats.misses},"photon_effective_tokens":${cm.photon_eff},"photon_bandwidth_savings":${cm.photon_save:.4f},"photon_compress_prefill":${cm.photon_compress},"pinned_sys_pages":${cm.pinned_sys_pages},"state_tier_cache_resident":${cm.state_tier_resident},"response_cache":{"entries":${cm.rc_entries},"hits":${cm.rc_hits},"misses":${cm.rc_misses},"bypass":${cm.rc_bypass}},"namespace_hash":"${a.namespace_hash:016x}"}')
}

pub const max_slot_saves = 64

pub fn (mut a AdminHandler) record_slot_save_locked(sid int, encoded_meta string) []int {
	if sid in a.slot_saves {
		mut kept := []int{cap: a.slot_saves_order.len}
		for existing_id in a.slot_saves_order {
			if existing_id != sid {
				kept << existing_id
			}
		}
		a.slot_saves_order = kept
	}
	a.slot_saves[sid] = encoded_meta
	a.slot_saves_order << sid
	mut evicted_snaps := []int{}
	for a.slot_saves.len > max_slot_saves && a.slot_saves_order.len > 0 {
		evict_sid := a.slot_saves_order[0]
		a.slot_saves_order.delete(0)
		if old_meta := a.slot_saves[evict_sid] {
			if decoded := decode_slot_save_meta(old_meta) {
				if decoded.snapshot_id > 0 {
					evicted_snaps << decoded.snapshot_id
				}
			}
			a.slot_saves.delete(evict_sid)
		}
	}
	for a.slot_saves.len > max_slot_saves {
		mut keys := a.slot_saves.keys()
		if keys.len == 0 {
			break
		}
		keys.sort()
		evict_sid := keys[0]
		if old_meta := a.slot_saves[evict_sid] {
			if decoded := decode_slot_save_meta(old_meta) {
				if decoded.snapshot_id > 0 {
					evicted_snaps << decoded.snapshot_id
				}
			}
		}
		a.slot_saves.delete(evict_sid)
	}
	return evicted_snaps
}

fn (mut a AdminHandler) release_evicted_slot_snapshots(snaps []int) {
	if snaps.len == 0 || a.release_snapshot_id_fn == unsafe { nil } {
		return
	}
	for snap_id in snaps {
		a.release_snapshot_id_fn(snap_id)
	}
}

pub fn (mut a AdminHandler) handle_slots_list(req http.Request) http.Response {
	if req.method != .get {
		return infra.err_resp(.method_not_allowed, 'GET required on /slots', 'method_not_allowed')
	}
	mut slots_json := []string{}
	mut sched_ref := a.sched
	mut slots_ptr := &slots_json
	a.run_serialized(fn [mut sched_ref, mut slots_ptr] () {
		mut items := []string{cap: sched_ref.jobs.len}
		for idx, j in sched_ref.jobs {
			phase := if j.prompt_left > 0 {
				'prefill'
			} else if j.is_generating {
				'decode'
			} else {
				'active'
			}
			items << '{"slot_id":${idx},"job_id":${j.id},"phase":${infra.jstr(phase)},"seq_len":${j.seq_len},"prompt_left":${j.prompt_left},"generated_tokens":${j.generated_tokens},"gdn_slot":${j.gdn_slot},"page_count":${j.page_ids.len},"snapshot_id":${j.snapshot_id}}'
		}
		unsafe {
			*slots_ptr = items
		}
	})
	a.mu.@lock()
	mut saved_ids := a.slot_saves.keys()
	saved_ids.sort()
	mut saved_json := []string{cap: saved_ids.len}
	for sid in saved_ids {
		raw_meta := a.slot_saves[sid] or { '' }
		if meta := decode_slot_save_meta(raw_meta) {
			saved_json << '{"slot_id":${sid},"snapshot_id":${meta.snapshot_id},"filename":${infra.jstr(meta.filename)}}'
		}
	}
	a.mu.unlock()
	return infra.json_resp(.ok, '{"slots":[${slots_json.join(',')}],"active_count":${slots_json.len},"saved_slots":[${saved_json.join(',')}]}')
}

pub fn (mut a AdminHandler) handle_slots_action(req http.Request, slot_id_str string, query map[string]string) http.Response {
	if req.method != .post {
		return infra.err_resp(.method_not_allowed, 'POST required on /slots/:id', 'method_not_allowed')
	}
	sid := slot_id_str.trim_space().int()
	if sid < 0 || (sid == 0 && slot_id_str.trim_space() != '0') {
		return infra.err_resp(.bad_request, 'Invalid slot id: ${slot_id_str}', 'invalid_slot_id')
	}
	action := (query['action'] or { '' }).trim_space().to_lower()
	if action !in ['save', 'restore', 'erase'] {
		return infra.err_resp(.bad_request, 'action query parameter must be save, restore, or erase', 'invalid_action')
	}
	mut req_filename := ''
	if req.data.trim_space().len > 0 {
		m := infra.decode_json_object(req.data) or {
			return infra.err_resp(.bad_request, 'Invalid JSON body on /slots/:id', 'invalid_json')
		}
		req_filename = (m['filename'] or { json2.Any('') }).str()
	}
	safe_fname := sanitize_slot_filename(req_filename, sid) or {
		return infra.err_resp(.bad_request, err.msg(), 'invalid_filename')
	}
	save_dir := a.slot_save_dir()

	match action {
		'save' {
			// Validate path/name and prepare the save directory BEFORE any state mutation.
			slot_file := slot_path_confined(save_dir, safe_fname) or {
				return infra.err_resp(.bad_request, err.msg(), 'invalid_slot_path')
			}
			os.mkdir_all(save_dir) or {
				return infra.err_resp(.internal_server_error, 'Failed to create slot save dir: ${err}', 'slot_save_failed')
			}
			if a.slot_save_fn == unsafe { nil } {
				return infra.err_resp(.service_unavailable, 'Slot save handler unavailable', 'slot_save_unavailable')
			}
			snap_id, num_toks, gdn_slot, gdn_milestone_id, page_hashes, _, pending_disk_hashes, pending_disk_payloads, tape_before, snap_err := a.slot_save_fn(sid, 0)
			if snap_err.len > 0 {
				return infra.err_resp(.conflict, snap_err, 'gdn_milestone_unavailable')
			}
			mut disk_persisted := 0
			mut disk_err := ''
			mut newly_persisted := []u64{}
			if a.disk_persist_slot_pages_fn != unsafe { nil } && pending_disk_hashes.len > 0 {
				disk_persisted, newly_persisted, disk_err = a.disk_persist_slot_pages_fn(pending_disk_hashes, pending_disk_payloads)
			}
			if disk_err.len > 0 {
				a.rollback_slot_save(snap_id, gdn_milestone_id, newly_persisted, tape_before)
				return infra.err_resp(.internal_server_error, disk_err, 'slot_disk_persist_failed')
			}
			mut hashes_json := []string{cap: page_hashes.len}
			for hs in page_hashes {
				hashes_json << infra.jstr(hs)
			}
			manifest := '{"slot_id":${sid},"snapshot_id":${snap_id},"filename":${infra.jstr(safe_fname)},"num_toks":${num_toks},"gdn_slot":${gdn_slot},"gdn_milestone_id":${gdn_milestone_id},"page_count":${page_hashes.len},"page_hashes":[${hashes_json.join(',')}]}'
			write_slot_manifest_atomic(slot_file, manifest) or {
				a.rollback_slot_save(snap_id, gdn_milestone_id, newly_persisted, tape_before)
				return infra.err_resp(.internal_server_error, 'Failed to write slot manifest: ${err}', 'slot_save_failed')
			}
			encoded_meta := encode_slot_save_meta(SlotSaveMeta{
				snapshot_id: snap_id
				filename:    safe_fname
				num_toks:    num_toks
				gdn_slot:    gdn_slot
				page_count:  page_hashes.len
				page_hashes: page_hashes
			})
			a.mu.@lock()
			evicted_snaps := a.record_slot_save_locked(sid, encoded_meta)
			a.mu.unlock()
			a.release_evicted_slot_snapshots(evicted_snaps)
			return infra.json_resp(.ok, '{"ok":true,"slot_id":${sid},"action":"save","snapshot_id":${snap_id},"filename":${infra.jstr(safe_fname)},"num_toks":${num_toks},"gdn_slot":${gdn_slot},"gdn_milestone_id":${gdn_milestone_id},"page_count":${page_hashes.len},"disk_persisted":${disk_persisted},"page_hashes":[${hashes_json.join(',')}]}')
		}
		'restore' {
			a.mu.@lock()
			saved_meta := a.slot_saves[sid] or { '' }
			a.mu.unlock()
			mut snap_id := 0
			mut fname := safe_fname
			mut num_toks := 0
			mut gdn_slot := -1
			mut page_count := 0
			mut found := false
			if meta := decode_slot_save_meta(saved_meta) {
				found = true
				snap_id = meta.snapshot_id
				if meta.filename.len > 0 {
					fname = meta.filename
				}
				num_toks = meta.num_toks
				gdn_slot = meta.gdn_slot
				page_count = meta.page_count
			} else if req_filename.len > 0 {
				mpath := slot_path_confined(save_dir, safe_fname) or {
					return infra.err_resp(.bad_request, err.msg(), 'invalid_slot_path')
				}
				if raw_m := os.read_file(mpath) {
					if mm := infra.decode_json_object(raw_m) {
						found = true
						snap_id = (mm['snapshot_id'] or { json2.Any(0) }).int()
						num_toks = (mm['num_toks'] or { json2.Any(0) }).int()
						gdn_slot = (mm['gdn_slot'] or { json2.Any(-1) }).int()
						page_count = (mm['page_count'] or { json2.Any(0) }).int()
						encoded_meta := encode_slot_save_meta(SlotSaveMeta{
							snapshot_id: snap_id
							filename:    safe_fname
							num_toks:    num_toks
							gdn_slot:    gdn_slot
							page_count:  page_count
						})
						a.mu.@lock()
						evicted_snaps := a.record_slot_save_locked(sid, encoded_meta)
						a.mu.unlock()
						a.release_evicted_slot_snapshots(evicted_snaps)
					}
				}
			}
			if !found {
				return infra.err_resp(.not_found, 'No saved state for slot ${sid}', 'slot_state_not_found')
			}
			mut attached_pages := 0
			mut attach_err := ''
			if snap_id > 0 && a.attach_snapshot_id_fn != unsafe { nil } {
				attached_pages, attach_err = a.attach_snapshot_id_fn(snap_id)
			}
			if attach_err.len > 0 {
				return infra.err_resp(.internal_server_error, 'Failed to attach snapshot ${snap_id}: ${attach_err}', 'slot_restore_failed')
			}
			return infra.json_resp(.ok, '{"ok":true,"slot_id":${sid},"action":"restore","snapshot_id":${snap_id},"filename":${infra.jstr(fname)},"num_toks":${num_toks},"gdn_slot":${gdn_slot},"page_count":${page_count},"attached_pages":${attached_pages}}')
		}
		'erase' {
			a.mu.@lock()
			saved_meta := a.slot_saves[sid] or { '' }
			a.slot_saves.delete(sid)
			if a.slot_saves_order.len > 0 {
				mut kept := []int{cap: a.slot_saves_order.len}
				for existing_id in a.slot_saves_order {
					if existing_id != sid {
						kept << existing_id
					}
				}
				a.slot_saves_order = kept
			}
			a.mu.unlock()
			mut snap_id := 0
			mut fname := ''
			if meta := decode_slot_save_meta(saved_meta) {
				snap_id = meta.snapshot_id
				fname = meta.filename
			}
			if snap_id > 0 && a.release_snapshot_id_fn != unsafe { nil } {
				a.release_snapshot_id_fn(snap_id)
			}
			if fname.len > 0 {
				slot_file := slot_path_confined(save_dir, fname) or {
					return infra.err_resp(.bad_request, err.msg(), 'invalid_slot_path')
				}
				if os.exists(slot_file) {
					os.rm(slot_file) or {
						return infra.err_resp(.internal_server_error, 'Failed to delete slot file: ${err}', 'slot_erase_failed')
					}
				}
			}
			return infra.json_resp(.ok, '{"ok":true,"slot_id":${sid},"action":"erase","snapshot_id":${snap_id},"filename":"erased"}')
		}
		else {
			return infra.err_resp(.bad_request, 'action query parameter must be save, restore, or erase', 'invalid_action')
		}
	}
}
