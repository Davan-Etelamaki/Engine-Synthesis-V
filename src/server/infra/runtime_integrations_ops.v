module infra
import contracts

import net.http
import server.security
import server.wire
import sys
import sys.telemetry
import time

fn (mut infra_st ServerInfraState) handle_runtime_observability(req http.Request, query map[string]string) http.Response {
	if req.method != .get && req.method != .post {
		return err_resp(.method_not_allowed, 'GET or POST required', 'method_not_allowed')
	}
	if req.method == .post && req.data.trim_space().len > 0 {
		_ = decode_json_object(req.data) or {
			return err_resp(.bad_request, 'Invalid JSON body', 'invalid_json')
		}
	}

	wd_attached := infra_st.kernel_watchdog != unsafe { nil }
	heat_attached := infra_st.expert_heat != unsafe { nil }
	store_cb := infra_st.store_snapshot_fn != unsafe { nil }
	sched_cb := infra_st.sched_snapshot_fn != unsafe { nil }
	kv_cb := infra_st.kv_snapshot_fn != unsafe { nil }
	nvml_attached := infra_st.nvml_probe != unsafe { nil }
	ecu_attached := infra_st.ecu != unsafe { nil }
	mut have_tel_bus := false
	mut total_pages := 0
	mut used_pages := 0
	mut active_jobs := 0
	if infra_st.tel_bus != unsafe { nil } {
		if tel_snap := infra_st.tel_bus.read() {
			have_tel_bus = true
			total_pages = tel_snap.total_pages
			used_pages = tel_snap.used_pages
			active_jobs = tel_snap.sched_m.active_jobs
		}
	}
	tel_attached := infra_st.tel_bus != unsafe { nil } && have_tel_bus
	metrics_attached := infra_st.metrics != unsafe { nil }
	if !wd_attached && !heat_attached && !store_cb && !sched_cb && !nvml_attached
		&& !ecu_attached && !tel_attached && !metrics_attached {
		return err_resp(.service_unavailable, 'runtime observability state is unavailable',
			'unsupported_operation')
	}
	bump_epoch := query['bump_epoch'] or { '' } == '1'
	store_snap := if store_cb {
		infra_st.store_snapshot_fn(bump_epoch)
	} else {
		InfraStoreSnapshot{}
	}
	sched_snap := if sched_cb {
		infra_st.sched_snapshot_fn()
	} else {
		InfraSchedSnapshot{}
	}
	store_attached := store_snap.attached
	sched_attached := sched_snap.attached
	if !wd_attached && !heat_attached && !store_attached && !sched_attached && !nvml_attached
		&& !ecu_attached && !tel_attached && !metrics_attached {
		return err_resp(.service_unavailable, 'runtime observability state is unavailable',
			'unsupported_operation')
	}

	mut wd_json := '{}'
	mut wd_status := 'unattached'
	infra_st.mu.@lock()
	if infra_st.kernel_watchdog != unsafe { nil } {
		wd_json = infra_st.kernel_watchdog.to_detailed_json()
		wd_status = infra_st.kernel_watchdog.status()
	}
	infra_st.mu.unlock()

	mut faults_contained := 0
	mut graph_resets := 0
	mut eager_fallback := false
	mut kv_util_pct := f64(0.0)
	if sched_attached {
		faults_contained = sched_snap.total_faults
		graph_resets = sched_snap.graph_resets
		eager_fallback = sched_snap.eager_fallback
		if !have_tel_bus {
			active_jobs = sched_snap.metrics.active_jobs
		}
	}
	if !have_tel_bus && kv_cb {
		kv_snap := infra_st.kv_snapshot_fn('')
		if kv_snap.pt_attached {
			total_pages = kv_snap.total_pages
			used_pages = if kv_snap.total_pages >= kv_snap.free_pages {
				kv_snap.total_pages - kv_snap.free_pages
			} else {
				0
			}
		}
	}
	if total_pages > 0 {
		kv_util_pct = f64(used_pages) * 100.0 / f64(total_pages)
	}

	scoped_configured := infra_st.scoped_auth.is_configured()
	scoped_ok := if scoped_configured {
		infra_st.scoped_auth.authorize(wire.extract_presented_api_key(req), .read)
	} else {
		false
	}
	req_logger_attached := infra_st.req_logger != unsafe { nil }

	mut heat_json_len := 0
	mut heat_entropy_l0 := f64(0.0)
	if heat_attached {
		heat_json_len = infra_st.expert_heat.to_json(8).len
		heat_entropy_l0 = infra_st.expert_heat.layer_entropy(0)
	}

	mut nvml_avail := false
	mut gpu_temp_c := 0
	mut gpu_util_pct := 0
	mut gpu_power_w := f64(0.0)
	if nvml_attached {
		sample := infra_st.nvml_probe.sample()
		nvml_avail = sample.available
		gpu_temp_c = sample.temp_c
		gpu_util_pct = sample.gpu_util_pct
		gpu_power_w = sample.power_w
	}

	gs_hit := if store_attached { store_snap.gs_hit_rate } else { f64(0.0) }
	gs_hits := if store_attached { store_snap.gs_hits } else { u64(0) }
	gs_misses := if store_attached { store_snap.gs_misses } else { u64(0) }
	gs_tokens := if store_attached { store_snap.gs_tokens } else { u64(0) }
	epoch := if store_attached { store_snap.epoch } else { u16(0) }

	grafana := telemetry.generate_grafana_dashboard_json('engine-synthesis')

	return json_resp(.ok, '{"wd_attached":${wd_attached},"wd_status":${jstr(wd_status)},"wd_len":${wd_json.len},"heat_attached":${heat_attached},"heat_json_len":${heat_json_len},"heat_entropy_l0":${heat_entropy_l0:.4f},"store_attached":${store_attached},"sched_attached":${sched_attached},"nvml_attached":${nvml_attached},"nvml_available":${nvml_avail},"gpu_temp_c":${gpu_temp_c},"gpu_util_pct":${gpu_util_pct},"gpu_power_w":${gpu_power_w:.2f},"ecu_attached":${ecu_attached},"tel_attached":${tel_attached},"metrics_attached":${metrics_attached},"req_logger_attached":${req_logger_attached},"scoped_configured":${scoped_configured},"scoped_ok":${scoped_ok},"cidr_rules":${infra_st.cidr_rules.len},"trusted_proxies":${infra_st.trusted_proxies.len},"faults_contained":${faults_contained},"graph_resets":${graph_resets},"eager_fallback":${eager_fallback},"active_jobs":${active_jobs},"used_pages":${used_pages},"total_pages":${total_pages},"kv_util_pct":${kv_util_pct:.4f},"grafana_len":${grafana.len},"gs_hit_rate":${gs_hit:.4f},"gs_hits":${gs_hits},"gs_misses":${gs_misses},"gs_tokens":${gs_tokens},"epoch":${epoch}}')
}

fn (mut infra_st ServerInfraState) handle_runtime_stream_draft(req http.Request) http.Response {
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

	sched_snap := if infra_st.sched_snapshot_fn != unsafe { nil } {
		infra_st.sched_snapshot_fn()
	} else {
		InfraSchedSnapshot{}
	}
	store_snap := if infra_st.store_snapshot_fn != unsafe { nil } {
		infra_st.store_snapshot_fn(false)
	} else {
		InfraStoreSnapshot{}
	}
	sched_attached := sched_snap.attached
	store_attached := store_snap.attached
	if !sched_attached && !store_attached {
		return err_resp(.service_unavailable, 'runtime stream-draft state is unavailable',
			'unsupported_operation')
	}

	sm := sched_snap.metrics
	active_jobs := if sched_attached { sm.active_jobs } else { 0 }
	prefill_jobs := if sched_attached { sm.prefill_jobs } else { 0 }
	decode_jobs := if sched_attached { sm.decode_jobs } else { 0 }
	acc_a := if sched_attached { sm.acc_a } else { u64(0) }
	acc_w := if sched_attached { sm.acc_w } else { u64(0) }
	draft_accept_rate := if sched_attached { sm.draft_accept_rate } else { f64(0.0) }
	replay_hits := if sched_attached { sm.replay_hits } else { u64(0) }
	mtp_skipped_steps := if sched_attached { sm.mtp_skipped_steps } else { u64(0) }
	last_graph_bucket := if sched_attached { sm.last_graph_bucket } else { 0 }
	gs_hits := if store_attached { store_snap.gs_hits } else { u64(0) }
	gs_misses := if store_attached { store_snap.gs_misses } else { u64(0) }
	gs_tokens := if store_attached { store_snap.gs_tokens } else { u64(0) }
	gs_hit_rate := if store_attached { store_snap.gs_hit_rate } else { f64(0.0) }

	return json_resp(.ok, '{"sched_attached":${sched_attached},"store_attached":${store_attached},"active_jobs":${active_jobs},"prefill_jobs":${prefill_jobs},"decode_jobs":${decode_jobs},"acc_a":${acc_a},"acc_w":${acc_w},"draft_accept_rate":${draft_accept_rate:.4f},"replay_hits":${replay_hits},"mtp_skipped_steps":${mtp_skipped_steps},"last_graph_bucket":${last_graph_bucket},"gs_hits":${gs_hits},"gs_misses":${gs_misses},"gs_tokens":${gs_tokens},"gs_hit_rate":${gs_hit_rate:.4f}}')
}

fn (mut infra_st ServerInfraState) handle_runtime_scheduler(req http.Request) http.Response {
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

	sched_snap := if infra_st.sched_snapshot_fn != unsafe { nil } {
		infra_st.sched_snapshot_fn()
	} else {
		InfraSchedSnapshot{}
	}
	owner_snap := if infra_st.owner_snapshot_fn != unsafe { nil } {
		infra_st.owner_snapshot_fn(preempt_job_id)
	} else {
		InfraOwnerSnapshot{}
	}
	kv_snap := if infra_st.kv_snapshot_fn != unsafe { nil } {
		infra_st.kv_snapshot_fn('')
	} else {
		InfraKvSnapshot{}
	}
	sched_attached := sched_snap.attached
	owner_attached := owner_snap.attached
	pt_attached := kv_snap.pt_attached
	if !sched_attached && !owner_attached && !pt_attached {
		return err_resp(.service_unavailable, 'runtime scheduler state is unavailable',
			'unsupported_operation')
	}
	preempted_job_id := if owner_attached && preempt_job_id > 0 {
		owner_snap.preempted_job_id
	} else {
		0
	}

	psi := sys.read_host_psi_memory()

	sm := sched_snap.metrics
	faults_contained := if sched_attached { sched_snap.total_faults } else { 0 }
	quarantined_jobs := if sched_attached { sched_snap.quarantined_jobs } else { 0 }
	graph_resets := if sched_attached { sched_snap.graph_resets } else { 0 }
	eager_fallback := if sched_attached { sched_snap.eager_fallback } else { false }
	active_jobs := if sched_attached { sm.active_jobs } else { 0 }
	prefill_jobs := if sched_attached { sm.prefill_jobs } else { 0 }
	decode_jobs := if sched_attached { sm.decode_jobs } else { 0 }
	completed_jobs := if sched_attached { sm.completed_jobs } else { u64(0) }
	cancelled_jobs := if sched_attached { sm.cancelled_jobs } else { u64(0) }
	faulted_jobs := if sched_attached { sm.faulted_jobs } else { u64(0) }
	preemptions := if sched_attached { sm.preemptions } else { u64(0) }
	active_in_flight_prefixes := if sched_attached { sched_snap.active_in_flight_prefixes } else { 0 }
	radix_prefix_tokens := if sched_attached { sched_snap.radix_prefix_tokens } else { u64(0) }
	radix_cached_pages := if sched_attached { sm.radix_cached_pages } else { 0 }
	free_boundary := if pt_attached { kv_snap.free_boundary } else { 0 }

	owner_mode := if owner_attached { owner_snap.owner_mode } else { infra_st.owner_mode }
	preemption_debt := if owner_attached { owner_snap.preemption_debt } else { 0 }
	ctrl_exec := if owner_attached { owner_snap.ctrl_exec } else { 0 }
	step_index := if owner_attached { owner_snap.step_index } else { 0 }
	overlap_rounds := if owner_attached { owner_snap.overlap_rounds } else { u64(0) }
	bubbles_avoided := if owner_attached { owner_snap.bubbles_avoided } else { u64(0) }

	return json_resp(.ok, '{"sched_attached":${sched_attached},"owner_attached":${owner_attached},"pt_attached":${pt_attached},"owner_mode":${jstr(owner_mode)},"psi_some_avg10":${psi.some_avg10:.2f},"psi_full_avg10":${psi.full_avg10:.2f},"active_jobs":${active_jobs},"prefill_jobs":${prefill_jobs},"decode_jobs":${decode_jobs},"completed_jobs":${completed_jobs},"cancelled_jobs":${cancelled_jobs},"faulted_jobs":${faulted_jobs},"preemptions":${preemptions},"faults_contained":${faults_contained},"quarantined_jobs":${quarantined_jobs},"graph_resets":${graph_resets},"eager_fallback":${eager_fallback},"active_in_flight_prefixes":${active_in_flight_prefixes},"radix_prefix_tokens":${radix_prefix_tokens},"radix_cached_pages":${radix_cached_pages},"free_boundary":${free_boundary},"preemption_debt":${preemption_debt},"preempted_job_id":${preempted_job_id},"ctrl_exec":${ctrl_exec},"step_index":${step_index},"overlap_rounds":${overlap_rounds},"bubbles_avoided":${bubbles_avoided}}')
}

pub fn (mut m ServerMetrics) record_step_us_ema(fwd_us f64, commit_us f64, aux_us f64, draft_us f64) {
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

pub fn (mut m ServerMetrics) sync_dflash_metrics(d contracts.DFlashMetricsSnapshot) {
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
pub fn (mut infra_st ServerInfraState) export_otlp_recent_requests(endpoint string) !int {
	ep := endpoint.trim_space()
	if ep.len == 0 {
		return 0
	}
	if infra_st.cfg_store == unsafe { nil } || infra_st.metrics == unsafe { nil } {
		return error('cfg_store or metrics is not wired')
	}
	cfg := infra_st.cfg_store.snapshot()
	recent := infra_st.snapshot_recent_requests()
	infra_st.metrics.mu.@lock()
	req_total := infra_st.metrics.requests_total
	infra_st.metrics.mu.unlock()
	mut spans := []telemetry.OtlpSpan{cap: recent.len}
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
		digest := security.sha256_hex_str('${cfg.served_name}|${req_total}|${r.timestamp_ms}|${i}|${r.prompt_tokens}')
		spans << telemetry.OtlpSpan{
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
	payload := telemetry.format_otlp_json_batch(spans, cfg.served_name)!
	ep_trim := ep.trim_right('/')
	url := if ep_trim.ends_with('/v1/traces') { ep_trim } else { '${ep_trim}/v1/traces' }
	resp := sys.http_post_json_pinned_capped(url, payload, sys.OutboundPinnedPostOptions{
		timeout:        5 * time.second
		max_resp_bytes: 64 * 1024
		allow_loopback: true
	})!
	if resp.status_code < 200 || resp.status_code >= 300 {
		return error('OTLP collector returned HTTP ${resp.status_code}')
	}
	return spans.len
}
