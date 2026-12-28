module server

import cognition
import config
import json2
import kv
import net.http
import os
import scheduler
import strings
import substrate
import tokenizer

fn (mut h Handler) handle_snapshots(req http.Request, query map[string]string) http.Response {
	if req.method == .post {
		mut page_ids := []int{}
		mut num_toks := 0
		mut gdn_slot := -1
		mut gdn_milestone_id := -1
		if req.data.trim_space().len > 0 {
			m := decode_json_object(req.data) or {
				return err_resp(.bad_request, 'Invalid JSON body', 'invalid_json')
			}
			if pids := m['page_ids'] {
				if pids !is []json2.Any {
					return err_resp(.bad_request, 'page_ids must be an array', 'invalid_page_ids')
				}
				for p in pids.as_array() {
					page_ids << p.int()
				}
			}
			num_toks = (m['num_toks'] or { json2.Any(0) }).int()
			gdn_slot = (m['gdn_slot'] or { json2.Any(-1) }).int()
			gdn_milestone_id = (m['gdn_milestone_id'] or { json2.Any(-1) }).int()
		}
		mut resp := http.Response{}
		mut pt_ref := h.pt
		mut sched_ref := h.sched
		mut resp_ptr := &resp
		h.run_serialized(fn [mut pt_ref, mut sched_ref, page_ids, num_toks, gdn_slot, gdn_milestone_id, mut resp_ptr] () {
			for pid in page_ids {
				if pid < 0 || pid >= pt_ref.pages.len {
					unsafe {
						*resp_ptr = err_resp(.bad_request, 'Invalid page_id ${pid}', 'invalid_page_id')
					}
					return
				}
			}
			mut ms_id := gdn_milestone_id
			if gdn_slot >= 0 {
				if sched_ref == unsafe { nil } {
					unsafe {
						*resp_ptr = err_resp(.conflict, 'Scheduler unavailable to capture GDN milestone for slot ${gdn_slot}', 'gdn_milestone_unavailable')
					}
					return
				}
				if ms_id >= 0 {
					if !sched_ref.gdn_milestones.contains(ms_id)
						&& ms_id !in sched_ref.gdn_milestones.id_to_slot {
						unsafe {
							*resp_ptr = err_resp(.bad_request, 'GDN milestone ${ms_id} not found', 'missing_gdn_milestone')
						}
						return
					}
				} else {
					ms_id = capture_gdn_milestone_for_slot(mut sched_ref, gdn_slot, num_toks, -1) or {
						unsafe {
							*resp_ptr = err_resp(.conflict, err.msg(), 'gdn_milestone_unavailable')
						}
						return
					}
				}
			}
			snap_id := pt_ref.create_snapshot_with_milestone(page_ids, num_toks, gdn_slot, ms_id)
			snap_page_count := if snap := pt_ref.snapshots[snap_id] {
				snap.page_ids.len
			} else {
				0
			}
			unsafe {
				*resp_ptr = json_resp(.ok, '{"snapshot_id":${snap_id},"num_toks":${num_toks},"gdn_slot":${gdn_slot},"gdn_milestone_id":${ms_id},"page_count":${snap_page_count},"active_snapshots":${pt_ref.snapshots.len}}')
			}
		})
		return resp
	}
	if req.method == .delete {
		mut sid := 0
		if sid_q := query['snapshot_id'] {
			sid = sid_q.int()
		} else if req.data.trim_space().len > 0 {
			m := decode_json_object(req.data) or {
				return err_resp(.bad_request, 'Invalid JSON body', 'invalid_json')
			}
			sid = (m['snapshot_id'] or { json2.Any(0) }).int()
		}
		mut resp := http.Response{}
		mut pt_ref := h.pt
		mut resp_ptr := &resp
		h.run_serialized(fn [mut pt_ref, sid, mut resp_ptr] () {
			if sid !in pt_ref.snapshots {
				unsafe {
					*resp_ptr = err_resp(.not_found, 'Snapshot ${sid} not found', 'snapshot_not_found')
				}
				return
			}
			pt_ref.release_snapshot(sid)
			unsafe {
				*resp_ptr = json_resp(.ok, '{"released":${sid},"active_snapshots":${pt_ref.snapshots.len}}')
			}
		})
		return resp
	}
	if req.method != .get {
		return err_resp(.method_not_allowed, 'Method not allowed', 'method_not_allowed')
	}
	mut resp := http.Response{}
	mut pt_ref := h.pt
	mut resp_ptr := &resp
	h.run_serialized(fn [mut pt_ref, mut resp_ptr] () {
		mut items := []string{}
		mut keys := pt_ref.snapshots.keys()
		keys.sort()
		for sid in keys {
			snap := pt_ref.snapshots[sid] or { continue }
			mut pids_s := []string{cap: snap.page_ids.len}
			for pid in snap.page_ids {
				pids_s << pid.str()
			}
			items << '{"id":${snap.id},"num_toks":${snap.num_toks},"gdn_slot":${snap.gdn_slot},"gdn_milestone_id":${snap.gdn_milestone_id},"page_ids":[${pids_s.join(',')}]}'
		}
		unsafe {
			*resp_ptr = json_resp(.ok, '{"active_snapshots":${pt_ref.snapshots.len},"snapshots":[${items.join(',')}]}')
		}
	})
	return resp
}

fn (mut h Handler) handle_kv_export(req http.Request) http.Response {
	if req.method != .post {
		return err_resp(.method_not_allowed, 'POST required on /v1/kv/export', 'method_not_allowed')
	}
	m := decode_json_object(req.data) or {
		return err_resp(.bad_request, 'Invalid JSON body', 'invalid_json')
	}
	snap_id := (m['snapshot_id'] or { json2.Any(0) }).int()
	job_id := (m['job_id'] or { json2.Any(0) }).int()
	if snap_id <= 0 && job_id <= 0 {
		return err_resp(.bad_request, 'snapshot_id or job_id is required', 'missing_id')
	}
	mut resp := http.Response{}
	mut pt_ref := h.pt
	mut resp_ptr := &resp
	h.run_serialized(fn [mut pt_ref, snap_id, job_id, mut resp_ptr] () {
		mut page_ids := []int{}
		mut seq_len := 0
		if snap_id > 0 {
			snap := pt_ref.snapshots[snap_id] or {
				unsafe {
					*resp_ptr = err_resp(.not_found, 'Snapshot ${snap_id} not found', 'snapshot_not_found')
				}
				return
			}
			page_ids = snap.page_ids.clone()
			seq_len = snap.num_toks
		} else {
			pids := pt_ref.seq_pages[job_id] or {
				unsafe {
					*resp_ptr = err_resp(.not_found, 'Job ${job_id} not found', 'job_not_found')
				}
				return
			}
			page_ids = pids.clone()
			seq_len = pt_ref.seq_lens[job_id] or { 0 }
		}
		mut hashes_json := []string{cap: page_ids.len}
		for pid in page_ids {
			if pid >= 0 && pid < pt_ref.pages.len {
				hashes_json << jstr('${pt_ref.pages[pid].phash:016x}')
			} else {
				hashes_json << jstr('0000000000000000')
			}
		}
		unsafe {
			*resp_ptr = json_resp(.ok, '{"snapshot_id":${snap_id},"job_id":${job_id},"page_size":${pt_ref.page_size},"seq_len":${seq_len},"page_count":${hashes_json.len},"page_hashes":[${hashes_json.join(',')}]}')
		}
	})
	return resp
}

fn (mut h Handler) handle_kv_import(req http.Request) http.Response {
	if req.method != .post {
		return err_resp(.method_not_allowed, 'POST required on /v1/kv/import', 'method_not_allowed')
	}
	_ := decode_json_object(req.data) or {
		return err_resp(.bad_request, 'Invalid JSON body', 'invalid_json')
	}
	return err_resp_status(501, 'KV page import is not wired to live GPU page table', 'unsupported_operation')
}

fn (mut h Handler) handle_kv_pivot(req http.Request) http.Response {
	if req.method != .post {
		return err_resp(.method_not_allowed, 'POST required on /v1/kv/pivot', 'method_not_allowed')
	}
	_ := decode_json_object(req.data) or {
		return err_resp(.bad_request, 'Invalid JSON body', 'invalid_json')
	}
	return err_resp_status(501, 'KV split-layer pivot is not wired to live disaggregated scheduler', 'unsupported_operation')
}

pub struct WiringAlarm {
pub:
	subsystem string
	code      string
	severity  string
	message   string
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

fn wiring_alarms_json(alarms []WiringAlarm) string {
	if alarms.len == 0 {
		return '[]'
	}
	mut items := []string{cap: alarms.len}
	for a in alarms {
		items << '{"subsystem":${jstr(a.subsystem)},"code":${jstr(a.code)},"severity":${jstr(a.severity)},"message":${jstr(a.message)}}'
	}
	return '[${items.join(',')}]'
}

fn (mut h Handler) log_new_wiring_alarms(alarms []WiringAlarm) {
	if alarms.len == 0 {
		return
	}
	h.metrics.mu.@lock()
	defer {
		h.metrics.mu.unlock()
	}
	for a in alarms {
		if !h.metrics.alarm_logged[a.code] {
			h.metrics.alarm_logged[a.code] = true
			eprintln('[WIRING-ALARM][${a.severity}][${a.subsystem}] ${a.code}: ${a.message}')
		}
	}
}

fn (mut h Handler) collect_wiring_alarms(cfg &config.RuntimeConfig, sched_m &scheduler.SchedulerMetrics, req_tot u64, acc_tot u64, prop_tot u64, dflash_drafts u64, dflash_ctx_appends u64, eager_fb bool) []WiringAlarm {
	has_mdl := h.opts.model != unsafe { nil }
	df_ready := has_mdl && h.opts.model.dflash_ready()
	df_bs := if df_ready { h.opts.model.dflash.cfg.block_size } else { 0 }
	mut p3 := p3_compat_state()
	p3.mu.@lock()
	vllm_ttft_n := p3.ttft_hist_count
	p3.mu.unlock()
	alarms := evaluate_wiring_alarms_from_input(&WiringAlarmInput{
		cfg:                  cfg
		has_model:            has_mdl
		dflash_ready:         df_ready
		dflash_block_size:    df_bs
		dflash_drafts:        dflash_drafts
		dflash_ctx_appends:   dflash_ctx_appends
		has_disk:             h.disk != unsafe { nil }
		requests_total:       req_tot
		decode_tokens_total:  sched_m.total_decode_tokens
		active_jobs:          sched_m.active_jobs
		faulted_jobs_total:   sched_m.faulted_jobs
		draft_proposed_total: prop_tot
		draft_accepted_total: acc_tot
		vllm_ttft_count:      vllm_ttft_n
		eager_fallback:       eager_fb
		is_nemochonk:         has_mdl && h.opts.model.active_arch.family == .nemochonk
		mtp_desync_skips:     if has_mdl && h.opts.model.active_arch.family == .nemochonk {
			h.opts.model.nc.mtp_desync_skips
		} else {
			u64(0)
		}
	})
	h.log_new_wiring_alarms(alarms)
	return alarms
}

fn (mut h Handler) handle_metrics(req http.Request, query map[string]string) http.Response {
	if req.method != .get && req.method != .head {
		return err_resp(.method_not_allowed, 'GET or HEAD required on /metrics', 'method_not_allowed')
	}
	cfg := h.cfg_store.snapshot()
	tel := h.get_telemetry_snapshot()
	used_pages := tel.used_pages
	total_pages := tel.total_pages
	disk_bytes := tel.disk_bytes
	sched_m := tel.sched_m
	rider_txt := tel.rider_prom

	ms := h.metrics.read_snapshot()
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
	dflash_ctx_appends := ms.dflash_ctx_kv_appends_total
	dflash_avg_us := ms.dflash_avg_draft_us
	dflash_lm32k, dflash_b2 := ms.dflash_lm32k_active, ms.dflash_block2_chains_total

	radix_hits := sched_m.radix_prefix_hits
	radix_toks := sched_m.radix_prefix_tokens
	radix_pages := sched_m.radix_cached_pages

	// Two DISJOINT populations are summed, never two views of one event: the
	// scheduler's engine-wide ledger (`sched_m`, snapshotted under h.mu above)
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
	// h.metrics.active_jobs stays exactly what /health has always reported:
	// in-flight HTTP requests.
	active_j := sched_m.active_jobs

	eager_fb := tel.eager_fallback
	mtp_desync_skips := tel.mtp_desync_skips
	alarms := h.collect_wiring_alarms(&cfg, &sched_m, req_tot, acc_tot, prop_tot, dflash_drafts,
		dflash_ctx_appends, eager_fb)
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
	if a := req.header.get(.accept) {
		accept_hdr = a
	}
	want_json := (query['format'] or { '' }).to_lower() == 'json' || accept_hdr.contains('application/json')
	if want_json {
		return json_resp(.ok, '{"epoch":${cfg.epoch},"requests_total":${req_tot},"tok_per_sec":${tok_per_sec:.3f},"prefill_tok_per_sec":${prefill_tok_per_sec:.3f},"ttft_ms":${ttft_ms:.3f},"draft_acc_rate":${acc_rate:.4f},"gs_hit_rate":${gs_rate:.4f},"active_jobs":${active_j},"xpool_pages":${used_pages},"kv_pages_total":${total_pages},"kv_cache_utilization_ratio":${kv_util_ratio:.4f},"disk_tier_bytes":${disk_bytes},"gdn_staged_discards":${gdn_discards},"radix_prefix_hits":${radix_hits},"radix_prefix_tokens":${radix_toks},"radix_cached_pages":${radix_pages},"prefix_ram_pages":${sched_m.prefix_ram_pages},"prefix_disk_pages":${sched_m.prefix_disk_pages},"prefix_ram_hits":${sched_m.prefix_ram_hits},"prefix_disk_hits":${sched_m.prefix_disk_hits},"sysmem_kv_mb":${cfg.sysmem_kv_mb},"sysmem_recurrent_mb":${cfg.sysmem_recurrent_mb},"disk_cache_mb":${cfg.disk_cache_mb},"tpl_ff_chunks":${tpl_ff_chunks},"tpl_ff_tokens":${tpl_ff_toks},"dflash_drafts_total":${dflash_drafts},"dflash_trimmed_tokens_total":${dflash_trimmed},"dflash_ctx_kv_appends_total":${dflash_ctx_appends},"dflash_avg_draft_us":${dflash_avg_us:.2f},"dflash_lm32k_active":${dflash_lm32k},"dflash_block2_chains_total":${dflash_b2},"eager_fallback":${eager_fb},"mtp_desync_skips_total":${mtp_desync_skips},"wiring_alarms_total":${alarms.len},"wiring_alarms":${alarms_json}}')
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
	for a in alarms {
		sb.write_string('es_wiring_alarm{subsystem="${prometheus_escape_label(a.subsystem)}",code="${prometheus_escape_label(a.code)}",severity="${prometheus_escape_label(a.severity)}"} 1\n')
	}
	sb.write_string('# HELP es_mtp_desync_skips_total NemoChonk MTP draft skips caused by KV length desync\n')
	sb.write_string('# TYPE es_mtp_desync_skips_total counter\n')
	sb.write_string('es_mtp_desync_skips_total ${mtp_desync_skips}\n')
	eager_fb_val := if eager_fb { 1 } else { 0 }
	sb.write_string('# HELP es_eager_fallback Whether scheduler recovery is currently in eager fallback mode (1 or 0)\n')
	sb.write_string('# TYPE es_eager_fallback gauge\n')
	sb.write_string('es_eager_fallback ${eager_fb_val}\n')
	sb.write_string('# HELP es_sysmem_kv_mb Configured host system memory budget for KV cache in MiB\n')
	sb.write_string('# TYPE es_sysmem_kv_mb gauge\n')
	sb.write_string('es_sysmem_kv_mb ${cfg.sysmem_kv_mb}\n')
	sb.write_string('# HELP es_sysmem_recurrent_mb Configured host system memory budget for recurrent state cache in MiB\n')
	sb.write_string('# TYPE es_sysmem_recurrent_mb gauge\n')
	sb.write_string('es_sysmem_recurrent_mb ${cfg.sysmem_recurrent_mb}\n')
	sb.write_string('# HELP es_disk_cache_mb Configured NVMe disk cache budget in MiB\n')
	sb.write_string('# TYPE es_disk_cache_mb gauge\n')
	sb.write_string('es_disk_cache_mb ${cfg.disk_cache_mb}\n')
	if h.lane_admission != unsafe { nil } {
		if lane_st := h.lane_admission.lane_snapshot('inference') {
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
	mut p3_st := p3_compat_state()
	sb.write_string(p3_st.render_vllm_prometheus_histograms())
	return text_resp(.ok, 'text/plain; version=0.0.4; charset=utf-8', sb.str())
}

fn (mut h Handler) handle_telemetry(req http.Request) http.Response {
	if req.method != .get {
		return err_resp(.method_not_allowed, 'GET required on /v1/telemetry', 'method_not_allowed')
	}
	cfg := h.cfg_store.snapshot()
	h.metrics.mu.@lock()
	active := h.metrics.active_jobs
	reqs := h.metrics.requests_total
	prompt_tot := h.metrics.prompt_tokens_total
	comp_tot := h.metrics.completion_tokens_total
	last_dec_tps := h.metrics.last_decode_tps
	last_pre_tps := h.metrics.last_prefill_tps
	last_ttft := h.metrics.last_ttft_ms
	recent := h.recent_reqs.clone()
	h.metrics.mu.unlock()

	tel := h.get_telemetry_snapshot()
	sm := tel.sched_m
	disk_bytes := tel.disk_bytes
	used_pages := tel.used_pages
	total_pages := tel.total_pages
	ram_pages := tel.ram_pages
	disk_pages := tel.disk_pages
	mut active_slots_json := []string{cap: tel.active_slots.len}
	for s in tel.active_slots {
		active_slots_json << '{"job_id":${s.job_id},"id":${s.job_id},"phase":${jstr(s.phase)},"state":${jstr(s.phase)},"seq_len":${s.seq_len},"prompt_left":${s.prompt_left},"generated_tokens":${s.generated_tokens},"gdn_slot":${s.gdn_slot},"pages":${s.pages}}'
	}
	nvml_s := if h.nvml_probe != unsafe { nil } {
		h.nvml_probe.sample()
	} else {
		substrate.NvmlSample{}
	}
	h.mu.@lock()
	ecu_act := if h.ecu != unsafe { nil } {
		h.ecu.mode = substrate.parse_power_mode(cfg.power_mode)
		h.ecu.evaluate(nvml_s.temp_c, active, false)
	} else {
		substrate.EcuAction{ reason: 'unavailable' }
	}
	h.mu.unlock()
	mut recent_sb := strings.new_builder(256)
	recent_sb.write_u8(`[`)
	for i, r in recent {
		if i > 0 {
			recent_sb.write_u8(`,`)
		}
		dec_ms := if r.completion_tokens > 0 && r.decode_tps > 0.0 {
			f64(r.completion_tokens) * 1000.0 / r.decode_tps
		} else {
			0.0
		}
		lat_ms := sanitize_log_f64(r.ttft_ms + dec_ms)
		recent_sb.write_string('{"timestamp_ms":${r.timestamp_ms},"prompt_tokens":${r.prompt_tokens},"completion_tokens":${r.completion_tokens},"ttft_ms":${r.ttft_ms:.3f},"decode_tps":${r.decode_tps:.3f},"latency_ms":${lat_ms:.3f},"finish_reason":${jstr(r.finish_reason)}}')
	}
	recent_sb.write_u8(`]`)
	mut gm_cache := unsafe { cognition.global_mask_cache() }
	gmc_hits, gmc_misses := gm_cache.stats()
	rl_stats := if h.req_logger != unsafe { nil } {
		h.req_logger.stats()
	} else {
		substrate.RequestLogStats{}
	}
	buf_acq, buf_hits, buf_rel, buf_cur := h.buf_pool.stats()
	bm_stats := if h.branch_memo != unsafe { nil } {
		h.branch_memo.stats()
	} else {
		BranchReadoutStats{}
	}
	mut expert_top_n := 0
	mut expert_ent0 := 0.0
	if h.expert_heat != unsafe { nil } {
		expert_top_n = h.expert_heat.top_experts(8).len
		expert_ent0 = h.expert_heat.layer_entropy(0)
	}
	vision_cache_entries := if h.opts.model != unsafe { nil }
		&& h.opts.model.vision_enc != unsafe { nil } {
		h.opts.model.vision_enc.encoder_cache.len()
	} else {
		0
	}
	h.mu.@lock()
	mut nvtx_events := []substrate.NvtxTraceEvent{}
	if h.sched != unsafe { nil } {
		nvtx_events = h.sched.stage_prof.nvtx.events.clone()
	}
	h.mu.unlock()
	mut nvtx_stack := []string{}
	mut nvtx_samples := []substrate.StackFrameSample{cap: nvtx_events.len}
	for ev in nvtx_events {
		if ev.is_pop {
			if nvtx_stack.len > 0 {
				nvtx_stack.pop()
			}
			continue
		}
		if ev.name.len > 0 {
			nvtx_stack << ev.name
		}
		if nvtx_stack.len > 0 {
			nvtx_samples << substrate.StackFrameSample{
				frames: nvtx_stack.clone()
				weight: 1
			}
		}
	}
	nvtx_folded := substrate.fold_stack_samples(nvtx_samples)
	mut nvtx_folded_keys := nvtx_folded.keys()
	nvtx_folded_keys.sort()
	mut nvtx_folded_pairs := []string{cap: nvtx_folded_keys.len}
	for fk in nvtx_folded_keys {
		nvtx_folded_pairs << '${jstr(fk)}:${nvtx_folded[fk]}'
	}
	nvtx_folded_json := '{${nvtx_folded_pairs.join(',')}}'
	shm_payload := '{"served_name":${jstr(cfg.served_name)},"active_jobs":${active},"requests_total":${reqs},"last_decode_tps":${last_dec_tps:.2f},"vram_used_pages":${used_pages},"ram_pages":${ram_pages},"disk_pages":${disk_pages}}'
	shm_path := substrate.write_shm_telemetry(cfg.port, shm_payload) or {
		eprintln('[engine-synthesis] /v1/telemetry write_shm_telemetry failed: ${err}')
		''
	}
	shm_ok := if shm_path.len > 0 {
		read_back := substrate.read_shm_telemetry(cfg.port) or {
			eprintln('[engine-synthesis] /v1/telemetry read_shm_telemetry failed: ${err}')
			''
		}
		read_back.len > 0
	} else {
		false
	}
	gpu_health_json := if h.metrics != unsafe { nil } && h.metrics.gpu_health != unsafe { nil } {
		mut gh_ref := h.metrics.gpu_health
		gh_ref.snapshot().to_json()
	} else {
		'null'
	}
	h.api_monitor_mu.@lock()
	api_monitor_json := h.api_monitor.to_json()
	h.api_monitor_mu.unlock()
	body := '{"served_name":${jstr(cfg.served_name)},"epoch":${cfg.epoch},"active_slots":[${active_slots_json.join(',')}],"active_slot_count":${active_slots_json.len},"active_jobs":${active},"requests_total":${reqs},"prompt_tokens_total":${prompt_tot},"completion_tokens_total":${comp_tot},"last_decode_tps":${last_dec_tps:.3f},"last_prefill_tps":${last_pre_tps:.3f},"last_ttft_ms":${last_ttft:.3f},"kv_tiers":{"vram_pages_used":${used_pages},"vram_pages_total":${total_pages},"ram_pages":${ram_pages},"disk_pages":${disk_pages},"disk_tier_bytes":${disk_bytes},"radix_prefix_hits":${sm.radix_prefix_hits},"prefix_ram_hits":${sm.prefix_ram_hits},"prefix_disk_hits":${sm.prefix_disk_hits}},"vision_encoder_cache":{"entries":${vision_cache_entries}},"xgrammar_cache":{"hits":${gmc_hits},"misses":${gmc_misses}},"buffer_pool":{"acquires":${buf_acq},"hits":${buf_hits},"releases":${buf_rel},"pooled":${buf_cur}},"branch_memo":{"hits":${bm_stats.hits},"misses":${bm_stats.misses},"evictions":${bm_stats.evictions},"size":${bm_stats.size}},"request_log":{"enabled":${rl_stats.enabled},"written_count":${rl_stats.written_count},"rotation_count":${rl_stats.rotation_count}},"expert_heat":{"top_k_count":${expert_top_n},"layer0_entropy":${expert_ent0:.4f}},"nvtx_folded":${nvtx_folded_json},"nvml":${nvml_s.to_json()},"gpu_health":${gpu_health_json},"api_monitor":${api_monitor_json},"ecu":{"mode":${jstr(cfg.power_mode)},"throttle_level":${ecu_act.throttle_level},"target_max_batch":${ecu_act.target_max_batch},"chunk_size_scale":${ecu_act.chunk_size_scale:.2f},"reason":${jstr(ecu_act.reason)}},"shm_path":${jstr(shm_path)},"shm_ok":${shm_ok},"recent_requests":${recent_sb.str()}}'
	return json_resp(.ok, body)
}

fn (mut h Handler) handle_prewarm(req http.Request) http.Response {
	if req.method != .post {
		return err_resp(.method_not_allowed, 'POST required on /v1/prewarm', 'method_not_allowed')
	}
	req_map := decode_json_object(req.data) or {
		return err_resp(.bad_request, 'Invalid JSON body', 'invalid_json')
	}
	mut prompt := (req_map['prompt'] or { json2.Any('') }).str()
	if prompt.len == 0 && 'messages' in req_map {
		msgs := parse_messages(req_map)
		tools := cognition.canonicalize_tools(parse_tools(req_map))
		enable_think := (req_map['enable_thinking'] or { json2.Any(false) }).bool()
		prompt = tokenizer.render_chat_prompt(msgs, tools, enable_think, true, '')
	}
	if prompt.len == 0 {
		return err_resp(.bad_request, 'prompt or messages is required on /v1/prewarm', 'missing_prompt')
	}
	toks := h.encode_prompt(prompt)
	mut prefilled := false
	if h.opts.model != unsafe { nil } || h.opts.forward_fn != none {
		params := cognition.normalize_sampler_params(cognition.SamplerParams{
			temperature: 0.0
			max_tokens:  1
		})
		loop_dec := cognition.LoopDecision{
			enable_thinking: false
			passes:          1
		}
		_, _, _, _, _, fin, _ := h.run_scheduled_request_opts(prompt, &params, loop_dec, false, '', '',
			&RequestForwardExtras{
				request_id: resolve_request_id(req)
			})
		if fin == 'overloaded' {
			return err_resp(.service_unavailable, 'Scheduler queue/batch capacity exceeded', 'overloaded')
		}
		prefilled = true
	}
	return json_resp(.ok, '{"ok":true,"tokens":${toks.len},"prefilled":${prefilled}}')
}

fn encode_page_meta_bytes(phash u64, seq_id int, tok_count int) []u8 {
	mut out := []u8{len: 16}
	for i := 0; i < 8; i++ {
		out[i] = u8((phash >> u64(i * 8)) & 0xff)
	}
	s_u := u32(seq_id)
	t_u := u32(tok_count)
	for i := 0; i < 4; i++ {
		out[8 + i] = u8((s_u >> u32(i * 8)) & 0xff)
		out[12 + i] = u8((t_u >> u32(i * 8)) & 0xff)
	}
	return out
}

fn (mut h Handler) handle_sleep(req http.Request) http.Response {
	if req.method != .post {
		return err_resp(.method_not_allowed, 'POST required on /sleep', 'method_not_allowed')
	}
	if req.data.trim_space().len > 0 {
		_ = decode_json_object(req.data) or {
			return err_resp(.bad_request, 'Invalid JSON body', 'invalid_json')
		}
	}
	if h.guest_guard == unsafe { nil } {
		return err_resp(.internal_server_error, 'GuestModeGuard not initialized', 'guest_mode_unavailable')
	}
	mut spilled_pages := 0
	mut spilled_bytes := u64(0)
	mut used_gpu_spill := false
	mut gg := h.guest_guard
	mut pt_ref := h.pt
	mut mdl_ref := h.opts.model
	mut sp_ptr := &spilled_pages
	mut sb_ptr := &spilled_bytes
	mut gpu_ptr := &used_gpu_spill
	h.run_serialized(fn [mut gg, mut pt_ref, mut mdl_ref, mut sp_ptr, mut sb_ptr, mut gpu_ptr] () {
		gg.active = true
		has_gpu_kv := mdl_ref != unsafe { nil } && mdl_ref.kv_bufs.k_nvfp4 != unsafe { nil }
		mut k_b := u64(0)
		if has_gpu_kv {
			_, kb, _, _, _, _, _ := mdl_ref.kv_page_byte_layout()
			k_b = kb
		}
		mut spill_err := ''
		for pid, p in pt_ref.pages {
			if p.state == .free_page {
				continue
			}
			if has_gpu_kv && k_b > 0 && u64(pid + 1) * k_b <= mdl_ref.kv_bufs.layer_k_stride {
				if gg.can_spill(k_b) {
					dev_ptr := unsafe { voidptr(u64(mdl_ref.kv_bufs.k_nvfp4) + u64(pid) * k_b) }
					gg.spill_device_page(pid, dev_ptr, k_b, mdl_ref.streams.compute) or {
						spill_err = 'device spill failed on page ${pid}: ${err}'
						break
					}
					unsafe {
						*gpu_ptr = true
					}
				}
			} else {
				payload := if p.data.len > 0 {
					p.data
				} else {
					encode_page_meta_bytes(p.phash, p.seq_id, p.tok_count)
				}
				if gg.can_spill(u64(payload.len)) {
					gg.spill_page(pid, payload) or {
						spill_err = 'host spill failed on page ${pid}: ${err}'
						break
					}
				}
			}
		}
		if spill_err.len > 0 {
			eprintln('[engine-synthesis] warning: /sleep spill stopped early: ${spill_err}')
		}
		unsafe {
			*sp_ptr = gg.spilled_page_count()
			*sb_ptr = gg.spilled_bytes
		}
	})
	return json_resp(.ok, '{"ok":true,"sleeping":true,"spilled_pages":${spilled_pages},"spilled_bytes":${spilled_bytes},"gpu_spill":${used_gpu_spill}}')
}

fn (mut h Handler) handle_wake(req http.Request) http.Response {
	if req.method != .post {
		return err_resp(.method_not_allowed, 'POST required on /wake', 'method_not_allowed')
	}
	if req.data.trim_space().len > 0 {
		_ = decode_json_object(req.data) or {
			return err_resp(.bad_request, 'Invalid JSON body', 'invalid_json')
		}
	}
	if h.guest_guard == unsafe { nil } {
		return err_resp(.internal_server_error, 'GuestModeGuard not initialized', 'guest_mode_unavailable')
	}
	mut restored_pages := 0
	mut used_gpu_restore := false
	mut gg := h.guest_guard
	mut pt_ref := h.pt
	mut mdl_ref := h.opts.model
	mut rp_ptr := &restored_pages
	mut gpu_ptr := &used_gpu_restore
	h.run_serialized(fn [mut gg, mut pt_ref, mut mdl_ref, mut rp_ptr, mut gpu_ptr] () {
		mut restored_cnt := 0
		has_gpu_kv := mdl_ref != unsafe { nil } && mdl_ref.kv_bufs.k_nvfp4 != unsafe { nil }
		if has_gpu_kv {
			_, k_b, _, _, _, _, _ := mdl_ref.kv_page_byte_layout()
			mut pids := []int{cap: gg.slices.len}
			for s in gg.slices {
				pids << s.page_id
			}
			for pid in pids {
				if k_b > 0 && pid >= 0 && u64(pid + 1) * k_b <= mdl_ref.kv_bufs.layer_k_stride {
					dev_ptr := unsafe { voidptr(u64(mdl_ref.kv_bufs.k_nvfp4) + u64(pid) * k_b) }
					if ok := gg.restore_device_page(pid, dev_ptr, mdl_ref.streams.compute) {
						if ok {
							restored_cnt++
							unsafe {
								*gpu_ptr = true
							}
						}
					}
				}
			}
		}
		rem := gg.restore_all()
		for pid, buf in rem {
			if pid >= 0 && pid < pt_ref.pages.len && pt_ref.pages[pid].data.len == 0 && buf.len > 0 {
				pt_ref.pages[pid].data = buf.clone()
			}
		}
		restored_cnt += rem.len
		unsafe {
			*rp_ptr = restored_cnt
		}
	})
	return json_resp(.ok, '{"ok":true,"sleeping":false,"restored_pages":${restored_pages},"gpu_restore":${used_gpu_restore}}')
}

fn (mut h Handler) handle_cache_memory(req http.Request) http.Response {
	if req.method != .get {
		return err_resp(.method_not_allowed, 'GET required on /v1/cache/memory', 'method_not_allowed')
	}
	cfg := h.cfg_store.snapshot()
	mut used_pages := 0
	mut total_pages := 0
	mut ram_pages := 0
	mut disk_pages := 0
	mut disk_bytes := u64(0)
	mut sm := h.sched.metrics()
	mut host_kv_stats := kv.HostKvPoolStats{}
	mut photon_eff := 0
	mut photon_save := f32(1.0)
	mut photon_compress := false
	mut pinned_sys_pages := 0
	mut rc_entries := 0
	mut rc_hits := u64(0)
	mut rc_misses := u64(0)
	mut rc_bypass := u64(0)
	mut state_tier_resident := 0
	mut pt_ref := h.pt
	mut disk_ref := h.disk
	mut sched_ref := h.sched
	mut up_ptr := &used_pages
	mut tp_ptr := &total_pages
	mut rp_ptr := &ram_pages
	mut dp_ptr := &disk_pages
	mut db_ptr := &disk_bytes
	mut sm_ptr := &sm
	mut hs_ptr := &host_kv_stats
	mut pe_ptr := &photon_eff
	mut ps_ptr := &photon_save
	mut pc_ptr := &photon_compress
	mut psp_ptr := &pinned_sys_pages
	mut rce_ptr := &rc_entries
	mut rch_ptr := &rc_hits
	mut rcm_ptr := &rc_misses
	mut rcb_ptr := &rc_bypass
	mut stc_ptr := &state_tier_resident
	h.run_serialized(fn [mut pt_ref, mut disk_ref, mut sched_ref, mut up_ptr, mut tp_ptr, mut rp_ptr, mut dp_ptr, mut db_ptr, mut sm_ptr, mut hs_ptr, mut pe_ptr, mut ps_ptr, mut pc_ptr, mut psp_ptr, mut rce_ptr, mut rch_ptr, mut rcm_ptr, mut rcb_ptr, mut stc_ptr] () {
		mut up := 0
		for p in pt_ref.pages {
			if p.state != .free_page {
				up++
			}
		}
		mut pinned_pages := 0
		for k in pt_ref.sys_stash.keys() {
			if entry := pt_ref.get_pinned_sys(k) {
				pinned_pages += entry.page_ids.len
			}
		}
		unsafe {
			*up_ptr = up
			*tp_ptr = pt_ref.pages.len
			*rp_ptr = pt_ref.ram_pages.len
			*dp_ptr = pt_ref.disk_prefix_pages_count()
			*db_ptr = if disk_ref != unsafe { nil } { disk_ref.stats().used_bytes } else { u64(0) }
			*sm_ptr = sched_ref.metrics()
			*hs_ptr = pt_ref.host_kv_pool_stats()
			*pe_ptr = pt_ref.photon_effective_tokens()
			*ps_ptr = pt_ref.photon_bandwidth_savings()
			*pc_ptr = pt_ref.photon_hier.should_compress_prefill(pt_ref.photon_hier.total_tokens)
			*psp_ptr = pinned_pages
			*rce_ptr = pt_ref.response_cache.entries.len
			*rch_ptr = pt_ref.response_cache.hits
			*rcm_ptr = pt_ref.response_cache.misses
			*rcb_ptr = pt_ref.response_cache.bypass
			*stc_ptr = sched_ref.gdn_mgr.state_tier_cache.resident_count()
		}
	})
	return json_resp(.ok, '{"vram_pages_used":${used_pages},"vram_pages_total":${total_pages},"ram_pages":${ram_pages},"ram_budget_mb":${cfg.sysmem_kv_mb},"disk_pages":${disk_pages},"disk_used_bytes":${disk_bytes},"disk_cache_mb":${cfg.disk_cache_mb},"radix_prefix_hits":${sm.radix_prefix_hits},"prefix_ram_hits":${sm.prefix_ram_hits},"prefix_disk_hits":${sm.prefix_disk_hits},"host_kv_resident_pages":${host_kv_stats.resident_pages},"host_kv_stored_pages":${host_kv_stats.stored_pages},"host_kv_used_bytes":${host_kv_stats.used_host_bytes},"host_kv_max_bytes":${host_kv_stats.max_host_bytes},"host_kv_hits":${host_kv_stats.hits},"host_kv_misses":${host_kv_stats.misses},"photon_effective_tokens":${photon_eff},"photon_bandwidth_savings":${photon_save:.4f},"photon_compress_prefill":${photon_compress},"pinned_sys_pages":${pinned_sys_pages},"state_tier_cache_resident":${state_tier_resident},"response_cache":{"entries":${rc_entries},"hits":${rc_hits},"misses":${rc_misses},"bypass":${rc_bypass}},"namespace_hash":"${h.namespace_hash:016x}"}')
}

const max_slot_saves = 64

fn (mut h Handler) record_slot_save_locked(sid int, encoded_meta string) []int {
	if sid in h.slot_saves {
		mut kept := []int{cap: h.slot_saves_order.len}
		for existing_id in h.slot_saves_order {
			if existing_id != sid {
				kept << existing_id
			}
		}
		h.slot_saves_order = kept
	}
	h.slot_saves[sid] = encoded_meta
	h.slot_saves_order << sid
	mut evicted_snaps := []int{}
	for h.slot_saves.len > max_slot_saves && h.slot_saves_order.len > 0 {
		evict_sid := h.slot_saves_order[0]
		h.slot_saves_order.delete(0)
		if old_meta := h.slot_saves[evict_sid] {
			if decoded := decode_slot_save_meta(old_meta) {
				if decoded.snapshot_id > 0 {
					evicted_snaps << decoded.snapshot_id
				}
			}
			h.slot_saves.delete(evict_sid)
		}
	}
	for h.slot_saves.len > max_slot_saves {
		mut keys := h.slot_saves.keys()
		if keys.len == 0 {
			break
		}
		keys.sort()
		evict_sid := keys[0]
		if old_meta := h.slot_saves[evict_sid] {
			if decoded := decode_slot_save_meta(old_meta) {
				if decoded.snapshot_id > 0 {
					evicted_snaps << decoded.snapshot_id
				}
			}
		}
		h.slot_saves.delete(evict_sid)
	}
	return evicted_snaps
}

fn (mut h Handler) release_evicted_slot_snapshots(snaps []int) {
	if snaps.len == 0 || h.pt == unsafe { nil } {
		return
	}
	mut pt_ref := h.pt
	h.run_serialized(fn [mut pt_ref, snaps] () {
		for snap_id in snaps {
			if snap_id in pt_ref.snapshots {
				pt_ref.release_snapshot(snap_id)
			}
		}
	})
}

fn (mut h Handler) handle_slots_list(req http.Request) http.Response {
	if req.method != .get {
		return err_resp(.method_not_allowed, 'GET required on /slots', 'method_not_allowed')
	}
	mut slots_json := []string{}
	mut sched_ref := h.sched
	mut slots_ptr := &slots_json
	h.run_serialized(fn [mut sched_ref, mut slots_ptr] () {
		mut items := []string{cap: sched_ref.jobs.len}
		for idx, j in sched_ref.jobs {
			phase := if j.prompt_left > 0 {
				'prefill'
			} else if j.is_generating {
				'decode'
			} else {
				'active'
			}
			items << '{"slot_id":${idx},"job_id":${j.id},"phase":${jstr(phase)},"seq_len":${j.seq_len},"prompt_left":${j.prompt_left},"generated_tokens":${j.generated_tokens},"gdn_slot":${j.gdn_slot},"page_count":${j.page_ids.len},"snapshot_id":${j.snapshot_id}}'
		}
		unsafe {
			*slots_ptr = items
		}
	})
	h.mu.@lock()
	mut saved_ids := h.slot_saves.keys()
	saved_ids.sort()
	mut saved_json := []string{cap: saved_ids.len}
	for sid in saved_ids {
		raw_meta := h.slot_saves[sid] or { '' }
		if meta := decode_slot_save_meta(raw_meta) {
			saved_json << '{"slot_id":${sid},"snapshot_id":${meta.snapshot_id},"filename":${jstr(meta.filename)}}'
		}
	}
	h.mu.unlock()
	return json_resp(.ok, '{"slots":[${slots_json.join(',')}],"active_count":${slots_json.len},"saved_slots":[${saved_json.join(',')}]}')
}

fn (mut h Handler) handle_slots_action(req http.Request, slot_id_str string, query map[string]string) http.Response {
	if req.method != .post {
		return err_resp(.method_not_allowed, 'POST required on /slots/:id', 'method_not_allowed')
	}
	sid := slot_id_str.trim_space().int()
	if sid < 0 || (sid == 0 && slot_id_str.trim_space() != '0') {
		return err_resp(.bad_request, 'Invalid slot id: ${slot_id_str}', 'invalid_slot_id')
	}
	action := (query['action'] or { '' }).trim_space().to_lower()
	if action !in ['save', 'restore', 'erase'] {
		return err_resp(.bad_request, 'action query parameter must be save, restore, or erase', 'invalid_action')
	}
	mut req_filename := ''
	if req.data.trim_space().len > 0 {
		m := decode_json_object(req.data) or {
			return err_resp(.bad_request, 'Invalid JSON body on /slots/:id', 'invalid_json')
		}
		req_filename = (m['filename'] or { json2.Any('') }).str()
	}
	safe_fname := sanitize_slot_filename(req_filename, sid) or {
		return err_resp(.bad_request, err.msg(), 'invalid_filename')
	}
	save_dir := h.slot_save_dir()

	match action {
		'save' {
			// Validate path/name and prepare the save directory BEFORE any state mutation.
			slot_file := slot_path_confined(save_dir, safe_fname) or {
				return err_resp(.bad_request, err.msg(), 'invalid_slot_path')
			}
			os.mkdir_all(save_dir) or {
				return err_resp(.internal_server_error, 'Failed to create slot save dir: ${err}', 'slot_save_failed')
			}
			mut snap_id := 0
			mut num_toks := 0
			mut gdn_slot := -1
			mut gdn_milestone_id := -1
			mut snap_err := ''
			mut page_hashes := []string{}
			mut disk_persisted := 0
			mut sched_ref := h.sched
			mut pt_ref := h.pt
			mut disk_ref := h.disk
			mut pending_disk_hashes := []u64{}
			mut pending_disk_payloads := [][]u8{}
			mut tape_before := []kv.RecurrentTapeFrame{}
			mut snap_ptr := &snap_id
			mut toks_ptr := &num_toks
			mut gdn_ptr := &gdn_slot
			mut ms_ptr := &gdn_milestone_id
			mut err_ptr := &snap_err
			mut hashes_ptr := &page_hashes
			mut pdh_ptr := &pending_disk_hashes
			mut pdp_ptr := &pending_disk_payloads
			mut tape_ptr := &tape_before
			// Clone/pin page payloads under barrier, then release barrier before disk I/O.
			h.run_serialized(fn [mut sched_ref, mut pt_ref, sid, mut snap_ptr, mut toks_ptr, mut gdn_ptr, mut ms_ptr, mut err_ptr, mut hashes_ptr, mut pdh_ptr, mut pdp_ptr, mut tape_ptr] () {
				mut page_ids := []int{}
				mut nt := 0
				mut gs := -1
				mut job_idx := -1
				for idx, j in sched_ref.jobs {
					if j.id == sid || idx == sid {
						page_ids = j.page_ids.clone()
						nt = j.seq_len
						gs = j.gdn_slot
						job_idx = idx
						break
					}
				}
				if page_ids.len == 0 {
					if pids := pt_ref.seq_pages[sid] {
						page_ids = pids.clone()
						nt = pt_ref.seq_lens[sid] or { 0 }
					} else {
						for pid, p in pt_ref.pages {
							if p.state != .free_page && p.seq_id == sid {
								page_ids << pid
								nt += p.tok_count
							}
						}
					}
				}
				mut ms_id := -1
				if gs >= 0 {
					ms_id = capture_gdn_milestone_for_slot(mut sched_ref, gs, nt, job_idx) or {
						unsafe {
							*err_ptr = err.msg()
						}
						return
					}
				}
				unsafe {
					*tape_ptr = pt_ref.recurrent_tape.frames.clone()
				}
				sn_id := pt_ref.create_snapshot_with_milestone(page_ids, nt, gs, ms_id)
				mut hashes := []string{cap: page_ids.len}
				mut pd_hashes := []u64{cap: page_ids.len}
				mut pd_payloads := [][]u8{cap: page_ids.len}
				for pid in page_ids {
					if pid >= 0 && pid < pt_ref.pages.len {
						p := pt_ref.pages[pid]
						hashes << '${p.phash:016x}'
						if p.phash != 0 {
							payload := if p.data.len > 0 {
								p.data.clone()
							} else {
								encode_page_meta_bytes(p.phash, p.seq_id, p.tok_count)
							}
							pd_hashes << p.phash
							pd_payloads << payload
						}
					}
				}
				unsafe {
					*snap_ptr = sn_id
					*toks_ptr = nt
					*gdn_ptr = gs
					*ms_ptr = ms_id
					*hashes_ptr = hashes
					*pdh_ptr = pd_hashes
					*pdp_ptr = pd_payloads
				}
			})
			if snap_err.len > 0 {
				return err_resp(.conflict, snap_err, 'gdn_milestone_unavailable')
			}
			mut disk_err := ''
			mut newly_persisted := []u64{}
			if disk_ref != unsafe { nil } {
				// Pre-flight unique new page bytes against the disk tier limit so a
				// failed save cannot evict unrelated cached pages before rollback.
				mut needed_new := u64(0)
				mut seen_new := map[u64]bool{}
				for pi, ph in pending_disk_hashes {
					if ph in seen_new {
						continue
					}
					seen_new[ph] = true
					if !disk_ref.has_page(ph) {
						needed_new += u64(pending_disk_payloads[pi].len)
					}
				}
				dstats := disk_ref.stats()
				if dstats.max_bytes > 0 && dstats.used_bytes + needed_new > dstats.max_bytes {
					disk_err = 'disk cache capacity exceeded for slot save (need ${needed_new} new bytes)'
				} else {
					for pi, ph in pending_disk_hashes {
						existed := disk_ref.has_page(ph)
						if _ := disk_ref.put_page(ph, pending_disk_payloads[pi]) {
							disk_persisted++
							if !existed && ph !in newly_persisted {
								newly_persisted << ph
							}
						} else {
							disk_err = 'disk page persist failed: ${err}'
							break
						}
					}
				}
			}
			if disk_err.len > 0 {
				h.rollback_slot_save(snap_id, gdn_milestone_id, newly_persisted, tape_before)
				return err_resp(.internal_server_error, disk_err, 'slot_disk_persist_failed')
			}
			mut hashes_json := []string{cap: page_hashes.len}
			for hs in page_hashes {
				hashes_json << jstr(hs)
			}
			manifest := '{"slot_id":${sid},"snapshot_id":${snap_id},"filename":${jstr(safe_fname)},"num_toks":${num_toks},"gdn_slot":${gdn_slot},"gdn_milestone_id":${gdn_milestone_id},"page_count":${page_hashes.len},"page_hashes":[${hashes_json.join(',')}]}'
			write_slot_manifest_atomic(slot_file, manifest) or {
				h.rollback_slot_save(snap_id, gdn_milestone_id, newly_persisted, tape_before)
				return err_resp(.internal_server_error, 'Failed to write slot manifest: ${err}', 'slot_save_failed')
			}
			encoded_meta := encode_slot_save_meta(SlotSaveMeta{
				snapshot_id: snap_id
				filename:    safe_fname
				num_toks:    num_toks
				gdn_slot:    gdn_slot
				page_count:  page_hashes.len
				page_hashes: page_hashes
			})
			h.mu.@lock()
			evicted_snaps := h.record_slot_save_locked(sid, encoded_meta)
			h.mu.unlock()
			h.release_evicted_slot_snapshots(evicted_snaps)
			return json_resp(.ok, '{"ok":true,"slot_id":${sid},"action":"save","snapshot_id":${snap_id},"filename":${jstr(safe_fname)},"num_toks":${num_toks},"gdn_slot":${gdn_slot},"gdn_milestone_id":${gdn_milestone_id},"page_count":${page_hashes.len},"disk_persisted":${disk_persisted},"page_hashes":[${hashes_json.join(',')}]}')
		}
		'restore' {
			h.mu.@lock()
			saved_meta := h.slot_saves[sid] or { '' }
			h.mu.unlock()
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
					return err_resp(.bad_request, err.msg(), 'invalid_slot_path')
				}
				if raw_m := os.read_file(mpath) {
					if mm := decode_json_object(raw_m) {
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
						h.mu.@lock()
						evicted_snaps := h.record_slot_save_locked(sid, encoded_meta)
						h.mu.unlock()
						h.release_evicted_slot_snapshots(evicted_snaps)
					}
				}
			}
			if !found {
				return err_resp(.not_found, 'No saved state for slot ${sid}', 'slot_state_not_found')
			}
			mut attached_pages := 0
			mut attach_err := ''
			mut pt_ref := h.pt
			mut ap_ptr := &attached_pages
			mut ae_ptr := &attach_err
			h.run_serialized(fn [mut pt_ref, snap_id, mut ap_ptr, mut ae_ptr] () {
				if snap_id > 0 {
					if pids := pt_ref.attach_snapshot(snap_id) {
						unsafe {
							*ap_ptr = pids.len
						}
					} else {
						unsafe {
							*ae_ptr = err.msg()
						}
					}
				}
			})
			if attach_err.len > 0 {
				return err_resp(.internal_server_error, 'Failed to attach snapshot ${snap_id}: ${attach_err}', 'slot_restore_failed')
			}
			return json_resp(.ok, '{"ok":true,"slot_id":${sid},"action":"restore","snapshot_id":${snap_id},"filename":${jstr(fname)},"num_toks":${num_toks},"gdn_slot":${gdn_slot},"page_count":${page_count},"attached_pages":${attached_pages}}')
		}
		'erase' {
			h.mu.@lock()
			saved_meta := h.slot_saves[sid] or { '' }
			h.slot_saves.delete(sid)
			if h.slot_saves_order.len > 0 {
				mut kept := []int{cap: h.slot_saves_order.len}
				for existing_id in h.slot_saves_order {
					if existing_id != sid {
						kept << existing_id
					}
				}
				h.slot_saves_order = kept
			}
			h.mu.unlock()
			mut snap_id := 0
			mut fname := ''
			if meta := decode_slot_save_meta(saved_meta) {
				snap_id = meta.snapshot_id
				fname = meta.filename
			}
			if snap_id > 0 {
				mut pt_ref := h.pt
				h.run_serialized(fn [mut pt_ref, snap_id] () {
					if snap_id in pt_ref.snapshots {
						pt_ref.release_snapshot(snap_id)
					}
				})
			}
			if fname.len > 0 {
				slot_file := slot_path_confined(save_dir, fname) or {
					return err_resp(.bad_request, err.msg(), 'invalid_slot_path')
				}
				if os.exists(slot_file) {
					os.rm(slot_file) or {
						return err_resp(.internal_server_error, 'Failed to delete slot file: ${err}', 'slot_erase_failed')
					}
				}
			}
			return json_resp(.ok, '{"ok":true,"slot_id":${sid},"action":"erase","snapshot_id":${snap_id},"filename":"erased"}')
		}
		else {
			return err_resp(.bad_request, 'action query parameter must be save, restore, or erase', 'invalid_action')
		}
	}
}
