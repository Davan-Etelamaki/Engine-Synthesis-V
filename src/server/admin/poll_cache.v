// Epoch/counter-keyed memoization cache and JSON/Prometheus payload builders
// for read-only admin, health, metrics, telemetry, and expert-heat polling routes.
module admin

import config
import math
import net.http as nhttp
import scheduler
import server.image_routes
import server.infra
import strings
import sync
import sync.stdatomic
import sys
import sys.telemetry
import time

pub const admin_poll_cache_ttl_ns = u64(1_500_000_000)

pub const poll_slot_health_auth = 0
pub const poll_slot_metrics_prom = 1
pub const poll_slot_metrics_json = 2
pub const poll_slot_telemetry = 3
pub const poll_slot_props_status = 4
pub const poll_slot_expert_heat = 5
const poll_slot_count = 6

const poll_fnv_offset = u64(14695981039346656037)
const poll_fnv_prime = u64(1099511628211)

struct AdminPollCacheEntry {
mut:
	valid      bool
	is_json    bool
	key        u64
	updated_ns u64
	base_hdr   nhttp.Header
	body       string
}

// AdminPollCache memoizes serialized read-only admin/telemetry HTTP payloads
// keyed by a monotonic telemetry epoch plus scalar counter/config fingerprints,
// bounded by a short TTL so wall-clock fields (RSS, GC, NVML, recent requests)
// stay fresh without per-poll JSON/Prometheus allocations or owner-loop locks.
@[heap]
pub struct AdminPollCache {
mut:
	mu        sync.RwMutex
	tel_epoch u64
	entries   [poll_slot_count]AdminPollCacheEntry
}

pub fn new_admin_poll_cache() &AdminPollCache {
	return &AdminPollCache{}
}

pub fn (mut c AdminPollCache) bump_telemetry_epoch() {
	stdatomic.add_u64(&c.tel_epoch, 1)
}

fn build_poll_cache_header(want_json bool, body_len int) nhttp.Header {
	mut hdr := nhttp.Header{}
	hdr.set(.content_type, if want_json {
		'application/json'
	} else {
		'text/plain; version=0.0.4; charset=utf-8'
	})
	if body_len > 0 {
		hdr.set(.content_length, body_len.str())
	}
	return hdr
}

pub fn (mut c AdminPollCache) get(slot int, key u64, now_ns u64, ttl_ns u64) ?string {
	if slot < 0 || slot >= poll_slot_count || ttl_ns == 0 {
		return none
	}
	c.mu.rlock()
	valid := c.entries[slot].valid
	ekey := c.entries[slot].key
	upd := c.entries[slot].updated_ns
	body := c.entries[slot].body
	c.mu.runlock()
	if !valid || ekey != key || now_ns < upd || (now_ns - upd) >= ttl_ns {
		return none
	}
	return body
}

fn (mut c AdminPollCache) put_typed(slot int, key u64, now_ns u64, want_json bool, body string) {
	if slot < 0 || slot >= poll_slot_count {
		return
	}
	hdr := build_poll_cache_header(want_json, body.len)
	c.mu.@lock()
	defer {
		c.mu.unlock()
	}
	prev := c.entries[slot]
	if prev.valid && now_ns < prev.updated_ns {
		return
	}
	c.entries[slot] = AdminPollCacheEntry{
		valid:      true
		is_json:    want_json
		key:        key
		updated_ns: now_ns
		base_hdr:   hdr
		body:       body
	}
}

pub fn (mut c AdminPollCache) put(slot int, key u64, now_ns u64, body string) {
	c.put_typed(slot, key, now_ns, true, body)
}

fn poll_mix_u64(acc u64, v u64) u64 {
	return (acc ^ v) * poll_fnv_prime
}

pub fn poll_mix_bool(acc u64, v bool) u64 {
	return poll_mix_u64(acc, if v { u64(1) } else { u64(0) })
}

fn poll_mix_f64(acc u64, v f64) u64 {
	return poll_mix_u64(acc, math.f64_bits(v))
}

pub fn poll_mix_str(acc u64, s string) u64 {
	mut h := poll_mix_u64(acc, u64(s.len))
	for b in s {
		h = (h ^ u64(b)) * poll_fnv_prime
	}
	return h
}

pub struct PollKeyOptions {
pub:
	include_p3_hist     bool
	include_image       bool
	include_expert_heat bool
	include_owner       bool
	include_lane        bool
}

pub struct PollKeyRefs {
pub:
	poll_cache &AdminPollCache                  = unsafe { nil }
	infra_st   &infra.ServerInfraState          = unsafe { nil }
	metrics    &infra.ServerMetrics             = unsafe { nil }
	admin_st   &AdminHandler                    = unsafe { nil }
	sched      &scheduler.Scheduler             = unsafe { nil }
	image_st   &image_routes.ImageRoutesHandler = unsafe { nil }
	owner      &scheduler.OwnerLoop             = unsafe { nil }
	owner_mode scheduler.SchedMode
	tel        infra.TelemetrySnapshot
}

pub fn compute_expert_heat_cache_key(admin_st &AdminHandler) u64 {
	mut acc := poll_mix_u64(poll_fnv_offset, u64(poll_slot_expert_heat))
	if admin_st != unsafe { nil } {
		if admin_st.expert_heat != unsafe { nil } {
			acc = poll_mix_u64(acc, u64(admin_st.expert_heat.num_layers))
			acc = poll_mix_u64(acc, u64(admin_st.expert_heat.num_experts))
			acc = poll_mix_u64(acc, admin_st.expert_heat.version())
		}
		if admin_st.expert_heat_map != unsafe { nil } {
			acc = poll_mix_u64(acc, u64(admin_st.expert_heat_map.num_layers))
			acc = poll_mix_u64(acc, u64(admin_st.expert_heat_map.num_experts))
			acc = poll_mix_u64(acc, admin_st.expert_heat_map.version())
		}
	}
	return acc
}

pub fn compute_poll_cache_key(slot int, cfg_epoch u64, kopts PollKeyOptions, refs PollKeyRefs) u64 {
	mut acc := poll_mix_u64(poll_fnv_offset, u64(slot))
	if refs.poll_cache != unsafe { nil } {
		acc = poll_mix_u64(acc, stdatomic.load_u64(&refs.poll_cache.tel_epoch))
	}
	if refs.infra_st != unsafe { nil } && refs.infra_st.tel_bus != unsafe { nil } {
		acc = poll_mix_u64(acc, refs.infra_st.tel_bus.seq())
	}
	acc = poll_mix_u64(acc, cfg_epoch)
	if refs.metrics != unsafe { nil } {
		mut metrics_ref := unsafe { refs.metrics }
		ms := metrics_ref.read_snapshot()
		acc = poll_mix_u64(acc, u64(ms.active_jobs))
		acc = poll_mix_u64(acc, ms.requests_total)
		acc = poll_mix_u64(acc, ms.prompt_tokens_total)
		acc = poll_mix_u64(acc, ms.completion_tokens_total)
		acc = poll_mix_f64(acc, ms.decode_ms_sum)
		acc = poll_mix_f64(acc, ms.ttft_ms_sum)
		acc = poll_mix_u64(acc, ms.ttft_samples)
		acc = poll_mix_f64(acc, ms.last_ttft_ms)
		acc = poll_mix_f64(acc, ms.last_decode_tps)
		acc = poll_mix_f64(acc, ms.last_prefill_tps)
		acc = poll_mix_u64(acc, ms.hook_accepted_draft)
		acc = poll_mix_u64(acc, ms.hook_proposed_draft)
		acc = poll_mix_u64(acc, ms.hook_gs_hits)
		acc = poll_mix_u64(acc, ms.hook_gs_lookups)
		acc = poll_mix_u64(acc, ms.hook_gdn_discards)
		acc = poll_mix_u64(acc, ms.tpl_ff_chunks)
		acc = poll_mix_u64(acc, ms.tpl_ff_tokens)
		acc = poll_mix_u64(acc, ms.dflash_drafts_total)
		acc = poll_mix_u64(acc, ms.dflash_trimmed_tokens_total)
		acc = poll_mix_u64(acc, ms.dflash_ctx_kv_appends_total)
		acc = poll_mix_f64(acc, ms.dflash_avg_draft_us)
		acc = poll_mix_u64(acc, u64(ms.dflash_lm32k_active))
		acc = poll_mix_u64(acc, ms.dflash_block2_chains_total)
		acc = poll_mix_f64(acc, ms.step_fwd_us)
		acc = poll_mix_f64(acc, ms.step_commit_us)
		acc = poll_mix_f64(acc, ms.step_aux_us)
		acc = poll_mix_f64(acc, ms.step_draft_us)
	}
	tel := refs.tel
	sm := tel.sched_m
	acc = poll_mix_u64(acc, tel.seq)
	acc = poll_mix_u64(acc, u64(tel.used_pages))
	acc = poll_mix_u64(acc, u64(tel.total_pages))
	acc = poll_mix_u64(acc, u64(tel.ram_pages))
	acc = poll_mix_u64(acc, u64(tel.disk_pages))
	acc = poll_mix_u64(acc, tel.disk_bytes)
	acc = poll_mix_bool(acc, tel.eager_fallback)
	acc = poll_mix_u64(acc, tel.mtp_desync_skips)
	acc = poll_mix_u64(acc, tel.kv_vram_bytes)
	acc = poll_mix_u64(acc, tel.radix_index_bytes)
	acc = poll_mix_u64(acc, tel.evicted_pages)
	acc = poll_mix_u64(acc, tel.dropped_tokens)
	acc = poll_mix_u64(acc, tel.xpool_evictions)
	acc = poll_mix_u64(acc, u64(tel.page_size))
	acc = poll_mix_u64(acc, u64(tel.sm_count))
	acc = poll_mix_bool(acc, tel.disk_encrypted)
	acc = poll_mix_u64(acc, tel.cuda_vram_used_bytes)
	acc = poll_mix_u64(acc, tel.cuda_vram_total_bytes)
	acc = poll_mix_u64(acc, u64(tel.active_slots.len))
	acc = poll_mix_u64(acc, u64(tel.vision_cache_entries))
	acc = poll_mix_u64(acc, u64(tel.rider_prom.len))
	acc = poll_mix_str(acc, tel.expert_heat_mode)
	acc = poll_mix_str(acc, tel.telemetry_qmc_mode)
	acc = poll_mix_u64(acc, u64(sm.active_jobs))
	acc = poll_mix_u64(acc, u64(sm.prefill_jobs))
	acc = poll_mix_u64(acc, u64(sm.decode_jobs))
	acc = poll_mix_u64(acc, sm.completed_jobs)
	acc = poll_mix_u64(acc, sm.cancelled_jobs)
	acc = poll_mix_u64(acc, sm.faulted_jobs)
	acc = poll_mix_u64(acc, sm.preemptions)
	acc = poll_mix_u64(acc, sm.total_decode_tokens)
	acc = poll_mix_u64(acc, sm.acc_a)
	acc = poll_mix_u64(acc, sm.acc_w)
	acc = poll_mix_u64(acc, sm.gs_hits)
	acc = poll_mix_u64(acc, sm.gs_misses)
	acc = poll_mix_u64(acc, sm.replay_hits)
	acc = poll_mix_u64(acc, sm.rewinds)
	acc = poll_mix_u64(acc, sm.mtp_skipped_steps)
	acc = poll_mix_u64(acc, u64(sm.last_graph_bucket))
	acc = poll_mix_u64(acc, sm.radix_prefix_hits)
	acc = poll_mix_u64(acc, sm.radix_prefix_tokens)
	acc = poll_mix_u64(acc, u64(sm.radix_cached_pages))
	acc = poll_mix_u64(acc, u64(sm.prefix_ram_pages))
	acc = poll_mix_u64(acc, u64(sm.prefix_disk_pages))
	acc = poll_mix_u64(acc, sm.prefix_ram_hits)
	acc = poll_mix_u64(acc, sm.prefix_disk_hits)
	if kopts.include_p3_hist && refs.admin_st != unsafe { nil } {
		mut admin_ref := unsafe { refs.admin_st }
		mut p3 := p3_compat_state(mut admin_ref)
		acc = poll_mix_u64(acc, stdatomic.load_u64(&p3.ttft_hist_count))
		acc = poll_mix_u64(acc, stdatomic.load_u64(&p3.tpot_hist_count))
		acc = poll_mix_u64(acc, stdatomic.load_u64(&p3.itl_hist_count))
		acc = poll_mix_u64(acc, stdatomic.load_u64(&p3.queue_hist_count))
		p3.mu.@lock()
		acc = poll_mix_u64(acc, p3.slo_state.total_requests)
		acc = poll_mix_u64(acc, p3.slo_state.total_errors)
		p3.mu.unlock()
		live_mtp_desync := if refs.sched != unsafe { nil } {
			refs.sched.mtp_desync_skips()
		} else {
			u64(0)
		}
		acc = poll_mix_u64(acc, live_mtp_desync)
		acc = poll_mix_u64(acc, admin_ref.model_mtp_desync_skips)
	}
	if kopts.include_expert_heat && refs.admin_st != unsafe { nil } {
		if refs.admin_st.expert_heat != unsafe { nil } {
			acc = poll_mix_u64(acc, u64(refs.admin_st.expert_heat.num_layers))
			acc = poll_mix_u64(acc, u64(refs.admin_st.expert_heat.num_experts))
			acc = poll_mix_u64(acc, refs.admin_st.expert_heat.version())
		}
		if refs.admin_st.expert_heat_map != unsafe { nil } {
			acc = poll_mix_u64(acc, u64(refs.admin_st.expert_heat_map.num_layers))
			acc = poll_mix_u64(acc, u64(refs.admin_st.expert_heat_map.num_experts))
			acc = poll_mix_u64(acc, refs.admin_st.expert_heat_map.version())
		}
		if refs.admin_st.branch_memo != unsafe { nil } {
			mut bm_ref := unsafe { refs.admin_st.branch_memo }
			bm_st := bm_ref.stats()
			acc = poll_mix_u64(acc, bm_st.hits)
			acc = poll_mix_u64(acc, bm_st.misses)
			acc = poll_mix_u64(acc, bm_st.evictions)
			acc = poll_mix_u64(acc, u64(bm_st.size))
		}
	}
	if kopts.include_image {
		if refs.image_st != unsafe { nil } && refs.image_st.image_state != unsafe { nil } {
			mut img_ref := unsafe { refs.image_st }
			acc = poll_mix_u64(acc, image_routes.image_engine_health_version(mut img_ref))
			acc = poll_mix_bool(acc, image_routes.image_engine_is_active(mut img_ref))
		} else {
			acc = poll_mix_bool(acc, false)
		}
	}
	if kopts.include_owner {
		acc = poll_mix_u64(acc, u64(int(refs.owner_mode)))
		has_owner := refs.owner != unsafe { nil }
		acc = poll_mix_bool(acc, has_owner)
		if has_owner {
			pid := refs.owner.process_identity()
			acc = poll_mix_bool(acc, pid.valid)
			acc = poll_mix_u64(acc, pid.start_ticks)
			acc = poll_mix_u64(acc, refs.owner.resilience_stats_version())
		}
	}
	if kopts.include_lane && refs.infra_st != unsafe { nil }
		&& refs.infra_st.lane_admission != unsafe { nil } {
		if lane_st := refs.infra_st.lane_admission.lane_snapshot('inference') {
			acc = poll_mix_u64(acc, u64(lane_st.in_flight_items))
			acc = poll_mix_u64(acc, lane_st.admitted_count)
			acc = poll_mix_u64(acc, lane_st.shadow_shed_count)
		}
	}
	return acc
}

pub fn health_hardware_json(tel_vram_used u64, tel_vram_total u64) string {
	hw := sys.probe_hardware_resources_cached('/', 2000)
	vram_total := if hw.gpu_vram_total_bytes > 0 { hw.gpu_vram_total_bytes } else { tel_vram_total }
	vram_free := if hw.gpu_vram_total_bytes > 0 {
		hw.gpu_vram_free_bytes
	} else if tel_vram_total >= tel_vram_used {
		tel_vram_total - tel_vram_used
	} else {
		u64(0)
	}
	gc := sys.read_host_gc_usage()
	denials, _, _ := sys.host_ram_guard_stats()
	return '{"host_ram_total_bytes":${hw.host_ram_total_bytes},"host_ram_available_bytes":${hw.host_ram_available_bytes},"effective_available_bytes":${hw.effective_available_bytes},"allocatable_bytes":${hw.allocatable_bytes},"reserve_headroom_bytes":${hw.reserve_headroom_bytes},"inflight_reserved_bytes":${hw.inflight_reserved_bytes},"pinned_live_bytes":${hw.pinned_live_bytes},"process_rss_bytes":${hw.process_rss_bytes},"gc_heap_bytes":${gc.heap_bytes},"gc_free_bytes":${gc.free_bytes},"gc_unmapped_bytes":${gc.unmapped_bytes},"cgroup_active":${hw.cgroup_active},"cgroup_limit_bytes":${hw.cgroup_limit_bytes},"cgroup_high_bytes":${hw.cgroup_high_bytes},"cgroup_max_bytes":${hw.cgroup_max_bytes},"gpu_vram_free_bytes":${vram_free},"gpu_vram_total_bytes":${vram_total},"disk_free_bytes":${hw.disk_free_bytes},"bottleneck":${infra.jstr(hw.bottleneck.str())},"host_ram_guard_denials_total":${denials}}'
}

pub fn owner_loop_metrics_prometheus(owner &scheduler.OwnerLoop) string {
	if owner == unsafe { nil } {
		return 'es_owner_loop_proc_identity_valid 0\n'
	}
	mut owner_ref := unsafe { owner }
	snap := owner_ref.resilience_stats_snapshot()
	pid := owner_ref.process_identity()
	mut keys := snap.payload.keys()
	keys.sort()
	mut sb := strings.new_builder(256)
	for k in keys {
		v := snap.payload[k]
		sb.write_string('es_owner_loop_${k} ${v}\n')
	}
	valid_i := if pid.valid { 1 } else { 0 }
	sb.write_string('es_owner_loop_proc_identity_valid ${valid_i}\n')
	return sb.str()
}

pub fn expert_heatmap_metrics_json(m &telemetry.ExpertHeatmap) string {
	if m == unsafe { nil } {
		return '"layer_imbalance":[],"layer_entropy_norm":[]'
	}
	mut sb := strings.new_builder(64 + m.num_layers * 20)
	sb.write_string('"layer_imbalance":[')
	for layer := 0; layer < m.num_layers; layer++ {
		if layer > 0 {
			sb.write_u8(`,`)
		}
		sb.write_string('${m.layer_imbalance_ratio(layer):.4f}')
	}
	sb.write_string('],"layer_entropy_norm":[')
	for layer := 0; layer < m.num_layers; layer++ {
		if layer > 0 {
			sb.write_u8(`,`)
		}
		sb.write_string('${m.layer_entropy_norm(layer):.4f}')
	}
	sb.write_u8(`]`)
	return sb.str()
}

pub fn build_expert_heat_json_body(admin_st &AdminHandler) string {
	if admin_st == unsafe { nil } {
		return '{"num_layers":0,"num_experts":0,"total_routes":0,"top_experts":[],"layer_entropy":[],"layer_imbalance":[],"layer_entropy_norm":[]}'
	}
	mut body := if admin_st.expert_heat != unsafe { nil } {
		admin_st.expert_heat.to_json(16)
	} else {
		'{"num_layers":0,"num_experts":0,"total_routes":0,"top_experts":[],"layer_entropy":[]}'
	}
	map_metrics := if admin_st.expert_heat_map != unsafe { nil } {
		expert_heatmap_metrics_json(admin_st.expert_heat_map)
	} else {
		'"layer_imbalance":[],"layer_entropy_norm":[]'
	}
	if body.ends_with('}') {
		mut sb := strings.new_builder(body.len + map_metrics.len + 2)
		sb.write_string(body[..body.len - 1])
		sb.write_u8(`,`)
		sb.write_string(map_metrics)
		sb.write_u8(`}`)
		return sb.str()
	}
	return body
}

pub fn build_health_full_body_json(cfg &config.RuntimeConfig, active int, owner_mode scheduler.SchedMode, owner &scheduler.OwnerLoop, h_tel &infra.TelemetrySnapshot, h_alarms []WiringAlarm, image_st &image_routes.ImageRoutesHandler, has_llm bool, has_vision bool) string {
	has_img := image_st != unsafe { nil } && image_st.image_state != unsafe { nil }
	mut caps_sb := strings.new_builder(256)
	if has_llm {
		caps_sb.write_string('"chat_completions","completions","responses","anthropic_messages",')
	}
	caps_sb.write_string('"streaming_sse","prompt_progress","prompt_logprobs","timings","tool_calling","structured_outputs","ollama_discovery","loopcd_override"')
	if has_vision {
		caps_sb.write_string(',"vision"')
	}
	mut img_health_json := '{"enabled":false}'
	if has_img {
		mut img_ref := unsafe { image_st }
		if image_routes.image_engine_is_active(mut img_ref) {
			caps_sb.write_string(',"image_gen"')
		}
		img_health_json = image_routes.image_engine_health_json(mut img_ref)
	}
	mut ol_valid := false
	mut ol_start_ticks := u64(0)
	if owner != unsafe { nil } {
		pid := owner.process_identity()
		ol_valid = pid.valid
		ol_start_ticks = pid.start_ticks
	}
	hw_json := health_hardware_json(h_tel.cuda_vram_used_bytes, h_tel.cuda_vram_total_bytes)
	alarms_json := wiring_alarms_json(h_alarms)
	mut sb := strings.new_builder(512 + hw_json.len + alarms_json.len + img_health_json.len)
	sb.write_string('{"status":"ok","served_name":${infra.jstr(cfg.served_name)},"epoch":${cfg.epoch},"draft_mode":${infra.jstr(cfg.draft_mode)},"active_jobs":${active},"sched_owner":"${owner_mode.mode_str()}","owner_loop_proc_identity_valid":${ol_valid},"owner_loop_proc_start_ticks":${ol_start_ticks},"eager_fallback":${h_tel.eager_fallback},"wiring_alarms_total":${h_alarms.len},"wiring_alarms":')
	sb.write_string(alarms_json)
	sb.write_string(',"image_engine":')
	sb.write_string(img_health_json)
	sb.write_string(',"hardware":')
	sb.write_string(hw_json)
	sb.write_string(',"capabilities":[')
	sb.write_string(caps_sb.str())
	sb.write_string(']}')
	return sb.str()
}

// serve_cached_poll_resp memoizes 200 OK read-only JSON or Prometheus polling
// responses with pre/post key validation so concurrent counter/config updates
// never populate stale entries under a mismatched key. Cache hits reuse the
// pre-built fixed-array nhttp.Header value copy with zero heap allocations.
pub fn serve_cached_poll_resp(cache &AdminPollCache, slot int, want_json bool, key_fn fn () u64, build_fn fn () nhttp.Response) nhttp.Response {
	if build_fn == unsafe { nil } {
		return infra.err_resp(.internal_server_error, 'poll cache missing builder', 'internal_error')
	}
	if key_fn == unsafe { nil } {
		return build_fn()
	}
	key := key_fn()
	now_ns := time.sys_mono_now()
	if cache != unsafe { nil } && slot >= 0 && slot < poll_slot_count {
		mut cache_ref := unsafe { cache }
		cache_ref.mu.rlock()
		valid := cache_ref.entries[slot].valid
		ekey := cache_ref.entries[slot].key
		upd := cache_ref.entries[slot].updated_ns
		is_json := cache_ref.entries[slot].is_json
		mut hdr := cache_ref.entries[slot].base_hdr
		body := cache_ref.entries[slot].body
		cache_ref.mu.runlock()
		if valid && ekey == key && now_ns >= upd && (now_ns - upd) < admin_poll_cache_ttl_ns {
			if is_json != want_json {
				hdr.set(.content_type, if want_json {
					'application/json'
				} else {
					'text/plain; version=0.0.4; charset=utf-8'
				})
			}
			return nhttp.Response{
				status_code:  200
				status_msg:   'OK'
				http_version: '1.1'
				header:       hdr
				body:         body
			}
		}
	}
	resp := build_fn()
	if resp.status_code == 200 && cache != unsafe { nil } && key_fn() == key {
		mut cache_ref := unsafe { cache }
		if want_json {
			cache_ref.put(slot, key, now_ns, resp.body)
		} else {
			cache_ref.put_typed(slot, key, now_ns, false, resp.body)
		}
	}
	return resp
}

fn canonical_trace_route_template(path string) string {
	match path {
		'/ping', '/ready', '/health/ready', '/health/live', '/health/startup',
		'/v1/consensus/select', '/health', '/',
		'/api/version', '/api/status', '/api/tags', '/api/ps', '/api/show', '/v1/model',
		'/v1/models', '/v1/chat/completions', '/v1/completions', '/v1/responses',
		'/v1/responses/input_tokens', '/v1/responses/compact', '/v1/messages', '/v1/messages/',
		'/v1/v1/messages', '/v1/v1/messages/', '/v1/messages/count_tokens',
		'/v1/messages/count_tokens/', '/v1/v1/messages/count_tokens',
		'/v1/v1/messages/count_tokens/', '/v1/embeddings', '/v1/rerank', '/v1/systemone',
		'/evaluate', '/api/system-one/config', '/v1/decisions', '/v1/extraction', '/extraction',
		'/tokenize', '/v1/tokenize',
		'/detokenize', '/v1/detokenize', '/apply-template', '/v1/apply-template', '/props',
		'/v1/status', '/v1/snapshots', '/v1/kv/export', '/v1/kv/import', '/v1/kv/pivot',
		'/v1/telemetry', '/v1/prewarm', '/api/expert-heat', '/debug/kernel-coverage', '/mcp',
		'/v1/ws/prefill', '/slots', '/sleep', '/wake', '/compact', '/v1/compact',
		'/v1/cache/peek', '/v1/cache/release', '/v1/cache/clear', '/v1/answer_now',
		'/v1/admin/hibernate', '/v1/admin/trace/activity', '/v1/admin/trace/treemap',
		'/v1/admin/trace/account', '/v1/admin/trace/export', '/v1/admin/trace/toggle',
		'/v1/cache/memory', '/v1/replica/identity', '/admin/knobs', '/knobs', '/v1/knobs',
		'/admin/reallocate', '/admin/loop_count', '/loop_count', '/admin/benchmark', '/metrics',
		'/favicon.ico', '/admin', '/admin/app.js', '/admin/config-schema', '/admin/session',
		'/admin/remote-ctl/plan', '/api/events', '/admin/hosts' {
			return path
		}
		else {
			return if path.starts_with('/admin/assets/') {
				'/admin/assets/*'
			} else if path.starts_with('/v1/models/') {
				'/v1/models/:id'
			} else if path.starts_with('/v1/cache/run/') {
				'/v1/cache/run/:id'
			} else if path.starts_with('/slots/') {
				'/slots/:id'
			} else if path.starts_with('/v1/responses/') {
				'/v1/responses/:id'
			} else if path.starts_with('/v1/image/') {
				'/v1/image/*'
			} else if path.starts_with('/v1/images/') {
				'/v1/images/*'
			} else if path.starts_with('/sdapi/') {
				'/sdapi/*'
			} else {
				'/unmatched'
			}
		}
	}
}

pub fn is_readonly_poll_path(method nhttp.Method, path string) bool {
	if method != .get && method != .head {
		return false
	}
	return path in ['/health', '/metrics', '/v1/telemetry', '/v1/status', '/props', '/api/expert-heat',
		'/ready', '/health/ready', '/health/live', '/health/startup', '/ping']
}

pub fn fast_trace_route_label(method nhttp.Method, path string) string {
	if method == .get {
		match path {
			'/health' { return 'GET /health' }
			'/metrics' { return 'GET /metrics' }
			'/v1/telemetry' { return 'GET /v1/telemetry' }
			'/v1/status' { return 'GET /v1/status' }
			'/props' { return 'GET /props' }
			'/api/expert-heat' { return 'GET /api/expert-heat' }
			'/ready' { return 'GET /ready' }
			'/health/ready' { return 'GET /health/ready' }
			'/health/live' { return 'GET /health/live' }
			'/health/startup' { return 'GET /health/startup' }
			'/ping' { return 'GET /ping' }
			else {}
		}
	}
	return '${method.str()} ${canonical_trace_route_template(path)}'
}

pub fn parse_cluster_hosts_json(raw string) string {
	trimmed := raw.trim_space()
	mut items := []string{}
	for part in trimmed.split(',') {
		p := part.trim_space()
		if p.len == 0 || p.contains('\r') || p.contains('\n') {
			continue
		}
		url := if p.contains('=') { p.all_after('=').trim_space() } else { p }
		raw_label := if p.contains('=') {
			p.all_before('=').trim_space()
		} else {
			url.all_after('://').all_before('/')
		}
		low := url.to_lower()
		if !(low.starts_with('http://') || low.starts_with('https://')) || url.contains(' ') {
			continue
		}
		label := if raw_label.len > 0 { raw_label } else { url }
		items << '{"label":${infra.jstr(label)},"url":${infra.jstr(url)}}'
	}
	return '{"hosts":[${items.join(',')}]}'
}
