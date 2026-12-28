module server

import model
import multimodal
import net.http
import scheduler
import substrate
import time

fn (mut h Handler) handle_runtime_observability(req http.Request, query map[string]string) http.Response {
	if req.method != .get && req.method != .post {
		return err_resp(.method_not_allowed, 'GET or POST required', 'method_not_allowed')
	}
	if req.method == .post && req.data.trim_space().len > 0 {
		_ = decode_json_object(req.data) or {
			return err_resp(.bad_request, 'Invalid JSON body', 'invalid_json')
		}
	}

	wd_attached := h.kernel_watchdog != unsafe { nil }
	heat_attached := h.expert_heat != unsafe { nil }
	store_attached := h.store != unsafe { nil }
	sched_attached := h.sched != unsafe { nil }
	nvml_attached := h.nvml_probe != unsafe { nil }
	ecu_attached := h.ecu != unsafe { nil }
	tel_attached := h.tel_bus != unsafe { nil }
	metrics_attached := h.metrics != unsafe { nil }
	if !wd_attached && !heat_attached && !store_attached && !sched_attached && !nvml_attached
		&& !ecu_attached && !tel_attached && !metrics_attached {
		return err_resp(.service_unavailable, 'runtime observability state is unavailable',
			'unsupported_operation')
	}

	mut wd_json := '{}'
	mut wd_status := 'unattached'
	h.mu.@lock()
	if h.kernel_watchdog != unsafe { nil } {
		wd_json = h.kernel_watchdog.to_detailed_json()
		wd_status = h.kernel_watchdog.status()
	}
	h.mu.unlock()

	mut faults_contained := 0
	mut graph_resets := 0
	mut eager_fallback := false
	mut kv_util_pct := f64(0.0)
	mut active_jobs := 0
	mut total_pages := 0
	mut used_pages := 0
	mut have_tel_bus := false
	if tel_attached {
		if tel_snap := h.tel_bus.read() {
			have_tel_bus = true
			total_pages = tel_snap.total_pages
			used_pages = tel_snap.used_pages
			active_jobs = tel_snap.sched_m.active_jobs
		}
	}
	if sched_attached || (!have_tel_bus && h.pt != unsafe { nil }) {
		mut sched_ref := h.sched
		mut pt_ref := h.pt
		mut fc_ptr := &faults_contained
		mut gr_ptr := &graph_resets
		mut ef_ptr := &eager_fallback
		mut aj_ptr := &active_jobs
		mut tp_ptr := &total_pages
		mut up_ptr := &used_pages
		need_tel := !have_tel_bus
		h.run_serialized(fn [sched_ref, pt_ref, sched_attached, need_tel, mut fc_ptr, mut gr_ptr, mut ef_ptr, mut aj_ptr, mut tp_ptr, mut up_ptr] () {
			if sched_attached {
				rstats := sched_ref.recovery_stats()
				unsafe {
					*fc_ptr = rstats.total_faults
					*gr_ptr = rstats.graph_resets
					*ef_ptr = rstats.eager_fallback
				}
				if need_tel {
					sm := sched_ref.metrics()
					unsafe {
						*aj_ptr = sm.active_jobs
					}
				}
			}
			if need_tel && pt_ref != unsafe { nil } {
				tp := pt_ref.pages.len
				fp := pt_ref.free_list.len
				unsafe {
					*tp_ptr = tp
					*up_ptr = if tp >= fp { tp - fp } else { 0 }
				}
			}
		})
	}
	if total_pages > 0 {
		kv_util_pct = f64(used_pages) * 100.0 / f64(total_pages)
	}

	scoped_configured := h.scoped_auth.is_configured()
	scoped_ok := if scoped_configured {
		h.scoped_auth.authorize(query['api_key'] or { '' }, .read)
	} else {
		false
	}
	req_logger_attached := h.req_logger != unsafe { nil }

	mut heat_json_len := 0
	mut heat_entropy_l0 := f64(0.0)
	if heat_attached {
		heat_json_len = h.expert_heat.to_json(8).len
		heat_entropy_l0 = h.expert_heat.layer_entropy(0)
	}

	mut nvml_avail := false
	mut gpu_temp_c := 0
	mut gpu_util_pct := 0
	mut gpu_power_w := f64(0.0)
	if nvml_attached {
		sample := h.nvml_probe.sample()
		nvml_avail = sample.available
		gpu_temp_c = sample.temp_c
		gpu_util_pct = sample.gpu_util_pct
		gpu_power_w = sample.power_w
	}

	mut gs_hit := f64(0.0)
	mut gs_hits := u64(0)
	mut gs_misses := u64(0)
	mut gs_tokens := u64(0)
	mut epoch := u16(0)
	if store_attached {
		gs_hit = h.store.gs_hit_rate()
		gs_hits, gs_misses, gs_tokens = h.store.gs_stats()
		if query['bump_epoch'] or { '' } == '1' {
			epoch = h.store.bump_epoch()
		}
	}

	grafana := substrate.generate_grafana_dashboard_json('engine-synthesis')

	return json_resp(.ok, '{"wd_attached":${wd_attached},"wd_status":${jstr(wd_status)},"wd_len":${wd_json.len},"heat_attached":${heat_attached},"heat_json_len":${heat_json_len},"heat_entropy_l0":${heat_entropy_l0:.4f},"store_attached":${store_attached},"sched_attached":${sched_attached},"nvml_attached":${nvml_attached},"nvml_available":${nvml_avail},"gpu_temp_c":${gpu_temp_c},"gpu_util_pct":${gpu_util_pct},"gpu_power_w":${gpu_power_w:.2f},"ecu_attached":${ecu_attached},"tel_attached":${tel_attached},"metrics_attached":${metrics_attached},"req_logger_attached":${req_logger_attached},"scoped_configured":${scoped_configured},"scoped_ok":${scoped_ok},"cidr_rules":${h.cidr_rules.len},"trusted_proxies":${h.trusted_proxies.len},"faults_contained":${faults_contained},"graph_resets":${graph_resets},"eager_fallback":${eager_fallback},"active_jobs":${active_jobs},"used_pages":${used_pages},"total_pages":${total_pages},"kv_util_pct":${kv_util_pct:.4f},"grafana_len":${grafana.len},"gs_hit_rate":${gs_hit:.4f},"gs_hits":${gs_hits},"gs_misses":${gs_misses},"gs_tokens":${gs_tokens},"epoch":${epoch}}')
}

fn (mut h Handler) handle_runtime_stream_draft(req http.Request) http.Response {
	if req.method != .post && req.method != .get {
		return err_resp(.method_not_allowed, 'GET or POST required', 'method_not_allowed')
	}
	mut do_reset := false
	if req.method == .post && req.data.trim_space().len > 0 {
		m := decode_json_object(req.data) or {
			return err_resp(.bad_request, 'Invalid JSON body', 'invalid_json')
		}
		if rv := m['reset_compat'] {
			do_reset = rv.bool()
		}
	}
	if do_reset {
		return err_resp(.forbidden, 'reset_compat is disabled on live HTTP endpoints', 'forbidden')
	}

	sched_attached := h.sched != unsafe { nil }
	store_attached := h.store != unsafe { nil }
	if !sched_attached && !store_attached {
		return err_resp(.service_unavailable, 'runtime stream-draft state is unavailable',
			'unsupported_operation')
	}

	mut active_jobs := 0
	mut prefill_jobs := 0
	mut decode_jobs := 0
	mut acc_a := u64(0)
	mut acc_w := u64(0)
	mut draft_accept_rate := f64(0.0)
	mut replay_hits := u64(0)
	mut mtp_skipped_steps := u64(0)
	mut last_graph_bucket := 0
	mut gs_hits := u64(0)
	mut gs_misses := u64(0)
	mut gs_tokens := u64(0)
	mut gs_hit_rate := f64(0.0)
	mut sched_ref := h.sched
	mut store_ref := h.store
	mut aj_ptr := &active_jobs
	mut pj_ptr := &prefill_jobs
	mut dj_ptr := &decode_jobs
	mut aa_ptr := &acc_a
	mut aw_ptr := &acc_w
	mut dar_ptr := &draft_accept_rate
	mut rh_ptr := &replay_hits
	mut mss_ptr := &mtp_skipped_steps
	mut lgb_ptr := &last_graph_bucket
	mut gh_ptr := &gs_hits
	mut gm_ptr := &gs_misses
	mut gt_ptr := &gs_tokens
	mut ghr_ptr := &gs_hit_rate
	h.run_serialized(fn [sched_ref, store_ref, sched_attached, store_attached, mut aj_ptr, mut pj_ptr, mut dj_ptr, mut aa_ptr, mut aw_ptr, mut dar_ptr, mut rh_ptr, mut mss_ptr, mut lgb_ptr, mut gh_ptr, mut gm_ptr, mut gt_ptr, mut ghr_ptr] () {
		if sched_attached {
			sm := sched_ref.metrics()
			unsafe {
				*aj_ptr = sm.active_jobs
				*pj_ptr = sm.prefill_jobs
				*dj_ptr = sm.decode_jobs
				*aa_ptr = sm.acc_a
				*aw_ptr = sm.acc_w
				*dar_ptr = sm.draft_accept_rate
				*rh_ptr = sm.replay_hits
				*mss_ptr = sm.mtp_skipped_steps
				*lgb_ptr = sm.last_graph_bucket
			}
		}
		if store_attached {
			gh, gm, gt := store_ref.gs_stats()
			ghr := store_ref.gs_hit_rate()
			unsafe {
				*gh_ptr = gh
				*gm_ptr = gm
				*gt_ptr = gt
				*ghr_ptr = ghr
			}
		}
	})

	return json_resp(.ok, '{"sched_attached":${sched_attached},"store_attached":${store_attached},"active_jobs":${active_jobs},"prefill_jobs":${prefill_jobs},"decode_jobs":${decode_jobs},"acc_a":${acc_a},"acc_w":${acc_w},"draft_accept_rate":${draft_accept_rate:.4f},"replay_hits":${replay_hits},"mtp_skipped_steps":${mtp_skipped_steps},"last_graph_bucket":${last_graph_bucket},"gs_hits":${gs_hits},"gs_misses":${gs_misses},"gs_tokens":${gs_tokens},"gs_hit_rate":${gs_hit_rate:.4f}}')
}

fn (mut h Handler) handle_runtime_scheduler(req http.Request) http.Response {
	if req.method != .post && req.method != .get {
		return err_resp(.method_not_allowed, 'GET or POST required', 'method_not_allowed')
	}
	mut preempt_job_id := 0
	if req.method == .post && req.data.trim_space().len > 0 {
		m := decode_json_object(req.data) or {
			return err_resp(.bad_request, 'Invalid JSON body', 'invalid_json')
		}
		if pv := m['preempt_job_id'] {
			preempt_job_id = pv.int()
		}
	}

	sched_attached := h.sched != unsafe { nil }
	owner_attached := h.owner != unsafe { nil }
	pt_attached := h.pt != unsafe { nil }
	if !sched_attached && !owner_attached && !pt_attached {
		return err_resp(.service_unavailable, 'runtime scheduler state is unavailable',
			'unsupported_operation')
	}
	mut preempted_job_id := 0
	if owner_attached && preempt_job_id > 0 {
		h.owner.preempt(preempt_job_id)
		preempted_job_id = preempt_job_id
	}

	psi := scheduler.read_host_psi_memory()

	mut faults_contained := 0
	mut quarantined_jobs := 0
	mut graph_resets := 0
	mut eager_fallback := false
	mut active_jobs := 0
	mut prefill_jobs := 0
	mut decode_jobs := 0
	mut completed_jobs := u64(0)
	mut cancelled_jobs := u64(0)
	mut faulted_jobs := u64(0)
	mut preemptions := u64(0)
	mut active_in_flight_prefixes := 0
	mut radix_prefix_tokens := u64(0)
	mut radix_cached_pages := 0
	mut free_boundary := 0
	if sched_attached || pt_attached {
		mut sched_ref := h.sched
		mut pt_ref := h.pt
		mut fc_ptr := &faults_contained
		mut qj_ptr := &quarantined_jobs
		mut gr_ptr := &graph_resets
		mut ef_ptr := &eager_fallback
		mut aj_ptr := &active_jobs
		mut pj_ptr := &prefill_jobs
		mut dj_ptr := &decode_jobs
		mut cj_ptr := &completed_jobs
		mut xj_ptr := &cancelled_jobs
		mut fj_ptr := &faulted_jobs
		mut pr_ptr := &preemptions
		mut af_ptr := &active_in_flight_prefixes
		mut rt_ptr := &radix_prefix_tokens
		mut rc_ptr := &radix_cached_pages
		mut fb_ptr := &free_boundary
		h.run_serialized(fn [sched_ref, pt_ref, sched_attached, pt_attached, mut fc_ptr, mut qj_ptr, mut gr_ptr, mut ef_ptr, mut aj_ptr, mut pj_ptr, mut dj_ptr, mut cj_ptr, mut xj_ptr, mut fj_ptr, mut pr_ptr, mut af_ptr, mut rt_ptr, mut rc_ptr, mut fb_ptr] () {
			if sched_attached {
				sm := sched_ref.metrics()
				rstats := sched_ref.recovery_stats()
				af := sched_ref.active_in_flight_prefixes()
				rt := sched_ref.radix_prefix_tokens_atomic()
				unsafe {
					*fc_ptr = rstats.total_faults
					*qj_ptr = rstats.quarantined_jobs
					*gr_ptr = rstats.graph_resets
					*ef_ptr = rstats.eager_fallback
					*aj_ptr = sm.active_jobs
					*pj_ptr = sm.prefill_jobs
					*dj_ptr = sm.decode_jobs
					*cj_ptr = sm.completed_jobs
					*xj_ptr = sm.cancelled_jobs
					*fj_ptr = sm.faulted_jobs
					*pr_ptr = sm.preemptions
					*af_ptr = af
					*rt_ptr = rt
					*rc_ptr = sm.radix_cached_pages
				}
			}
			if pt_attached {
				fb := scheduler.free_pages_at_boundary_for_sched(pt_ref, []scheduler.Job{})
				unsafe {
					*fb_ptr = fb
				}
			}
		})
	}

	mut owner_mode := h.owner_mode.str()
	mut preemption_debt := 0
	mut ctrl_exec := 0
	mut step_index := 0
	mut overlap_rounds := u64(0)
	mut bubbles_avoided := u64(0)
	if owner_attached {
		owner_mode = h.owner.sched_mode().str()
		preemption_debt = h.owner.preemption_debt()
		ctrl_exec = h.owner.control_jobs_executed()
		step_index = h.owner.step_index()
		ov_stats := h.owner.overlap_stats()
		overlap_rounds = ov_stats.total_rounds
		bubbles_avoided = ov_stats.bubbles_avoided
	}

	return json_resp(.ok, '{"sched_attached":${sched_attached},"owner_attached":${owner_attached},"pt_attached":${pt_attached},"owner_mode":${jstr(owner_mode)},"psi_some_avg10":${psi.some_avg10:.2f},"psi_full_avg10":${psi.full_avg10:.2f},"active_jobs":${active_jobs},"prefill_jobs":${prefill_jobs},"decode_jobs":${decode_jobs},"completed_jobs":${completed_jobs},"cancelled_jobs":${cancelled_jobs},"faulted_jobs":${faulted_jobs},"preemptions":${preemptions},"faults_contained":${faults_contained},"quarantined_jobs":${quarantined_jobs},"graph_resets":${graph_resets},"eager_fallback":${eager_fallback},"active_in_flight_prefixes":${active_in_flight_prefixes},"radix_prefix_tokens":${radix_prefix_tokens},"radix_cached_pages":${radix_cached_pages},"free_boundary":${free_boundary},"preemption_debt":${preemption_debt},"preempted_job_id":${preempted_job_id},"ctrl_exec":${ctrl_exec},"step_index":${step_index},"overlap_rounds":${overlap_rounds},"bubbles_avoided":${bubbles_avoided}}')
}

fn (mut m ServerMetrics) record_step_us_ema(fwd_us f64, commit_us f64, aux_us f64, draft_us f64) {
	m.mu.@lock()
	m.step_fwd_us = if m.step_fwd_us <= 0 { fwd_us } else { m.step_fwd_us * 0.8 + fwd_us * 0.2 }
	m.step_commit_us = if m.step_commit_us <= 0 {
		commit_us
	} else {
		m.step_commit_us * 0.8 + commit_us * 0.2
	}
	m.step_aux_us = if m.step_aux_us <= 0 { aux_us } else { m.step_aux_us * 0.8 + aux_us * 0.2 }
	m.step_draft_us = if m.step_draft_us <= 0 {
		draft_us
	} else {
		m.step_draft_us * 0.8 + draft_us * 0.2
	}
	m.publish_snapshot_locked()
	m.mu.unlock()
}

fn (mut m ServerMetrics) sync_dflash_metrics(d &model.DFlashDrafter) {
	m.mu.@lock()
	m.dflash_drafts_total = d.total_drafts
	m.dflash_trimmed_tokens_total = d.trimmed_tokens
	m.dflash_ctx_kv_appends_total = d.ctx_kv_appends
	m.dflash_lm32k_active = if d.draft_short_vocab > 0 { 1 } else { 0 }
	m.dflash_block2_chains_total = d.total_block2_chains
	if d.total_drafts > 0 {
		m.dflash_avg_draft_us = d.total_draft_us / f64(d.total_drafts)
	}
	m.publish_snapshot_locked()
	m.mu.unlock()
}

// export_otlp_recent_requests formats real per-request spans recorded by the
// serving handler as OTLP JSON and posts them to the configured collector on
// shutdown. Returns the number of spans exported.
pub fn (mut h Handler) export_otlp_recent_requests(endpoint string) !int {
	ep := endpoint.trim_space()
	if ep.len == 0 {
		return 0
	}
	cfg := h.cfg_store.snapshot()
	h.metrics.mu.@lock()
	recent := h.recent_reqs.clone()
	req_total := h.metrics.requests_total
	h.metrics.mu.unlock()
	mut spans := []substrate.OtlpSpan{cap: recent.len}
	for i, r in recent {
		start_ns := if r.timestamp_ms > 0 {
			r.timestamp_ms * 1_000_000
		} else {
			time.now().unix_nano()
		}
		decode_ms := if r.decode_tps > 0.0 && r.completion_tokens > 0 {
			f64(r.completion_tokens) * 1000.0 / r.decode_tps
		} else {
			0.0
		}
		mut dur_ns := i64((r.ttft_ms + decode_ms) * 1_000_000.0)
		if dur_ns < 1 {
			dur_ns = 1
		}
		digest := substrate.sha256_hex_str('${cfg.served_name}|${req_total}|${r.timestamp_ms}|${i}|${r.prompt_tokens}')
		spans << substrate.OtlpSpan{
			trace_id:      digest[..32]
			span_id:       digest[32..48]
			name:          'request.${r.finish_reason}'
			start_unix_ns: start_ns
			end_unix_ns:   start_ns + dur_ns
			status_ok:     r.finish_reason in ['stop', 'length', 'tool_calls']
		}
	}
	if spans.len == 0 {
		return 0
	}
	payload := substrate.format_otlp_json_batch(spans, cfg.served_name)!
	ep_trim := ep.trim_right('/')
	url := if ep_trim.ends_with('/v1/traces') { ep_trim } else { '${ep_trim}/v1/traces' }
	resp := multimodal.http_post_json_pinned_capped(url, payload, multimodal.OutboundPinnedPostOptions{
		timeout:        5 * time.second
		max_resp_bytes: 64 * 1024
		allow_loopback: true
	})!
	if resp.status_code < 200 || resp.status_code >= 300 {
		return error('OTLP collector returned HTTP ${resp.status_code}')
	}
	return spans.len
}
