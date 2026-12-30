// Composed AdminHandler owning slot-save registry, compatibility route state,
// NVML probe, adaptive ECU, MoE expert heat trackers, kernel watchdog, and
// active wiring alarms without process-global singletons.
module admin

import config
import contracts
import net.http
import scheduler
import server.image_routes
import server.infra
import strings
import sync
import sys.telemetry

// AdminMetricsSnapshot carries read-only server metrics for AdminHandler routes.
pub struct AdminMetricsSnapshot {
pub:
	active_jobs             int
	requests_total          u64
	prompt_tokens_total     u64
	completion_tokens_total u64
	decode_ms_sum           f64
	ttft_ms_sum             f64
	ttft_samples            u64
	last_ttft_ms            f64
	last_decode_tps         f64
	last_prefill_tps        f64
	hook_accepted_draft     u64
	hook_proposed_draft     u64
	hook_gs_hits                u64
	hook_gs_lookups             u64
	hook_gs_misses              u64
	hook_gdn_discards           u64
	tpl_ff_chunks               u64
	tpl_ff_tokens               u64
	dflash_drafts_total         u64
	dflash_trimmed_tokens_total u64
	dflash_ctx_kv_appends       u64
	dflash_avg_draft_us         f64
	dflash_lm32k_active         int
	dflash_block2_chains_total  u64
}

// AdminRecentReq carries one recent request sample for /v1/telemetry.
pub struct AdminRecentReq {
pub:
	timestamp_ms      i64
	prompt_tokens     int
	completion_tokens int
	ttft_ms           f64
	decode_tps        f64
	finish_reason     string
}

@[heap]
pub struct AdminHandler {
pub mut:
	mu                                      sync.Mutex
	slot_saves                              map[int]string
	slot_saves_order                        []int
	slot_save_base_dir                      string
	p3_state                                &P3CompatState                    = new_p3_compat_state()
	nvml_probe                              &telemetry.NvmlProbe              = unsafe { nil }
	ecu                                     &telemetry.AdaptiveEcu            = unsafe { nil }
	expert_heat                             &telemetry.ExpertHeatTracker      = unsafe { nil }
	expert_heat_map                         &telemetry.ExpertHeatmap          = unsafe { nil }
	kernel_watchdog                         &telemetry.KernelCoverageWatchdog = unsafe { nil }
	wiring_alarms                           []WiringAlarm
	cfg_store                               &config.ConfigStore              = unsafe { nil }
	req_id_state                            &infra.RequestIdStateBox         = unsafe { nil }
	sched                                   &scheduler.Scheduler             = unsafe { nil }
	buf_pool                                &infra.ServerBufferPool          = unsafe { nil }
	branch_memo                             &infra.BranchReadoutMemo         = unsafe { nil }
	lane_admission                          &infra.LaneAdmissionController   = unsafe { nil }
	image_st                                &image_routes.ImageRoutesHandler = unsafe { nil }
	req_logger                              &telemetry.RotatingRequestLogger       = unsafe { nil }
	namespace_hash                          u64
	api_monitor_mu                          sync.Mutex
	api_monitor                             telemetry.ApiMonitorRing = telemetry.new_api_monitor_ring(128)
	has_model                               bool
	has_forward_fn                          bool
	has_disk                                bool
	has_guest_guard                         bool
	model_dflash_ready                      bool
	model_dflash_block_size                 int
	model_is_nemochonk                      bool
	model_mtp_desync_skips                  u64
	set_model_cfg_fn                        fn (config.RuntimeConfig)                                                                        = unsafe { nil }
	metrics_snap_fn                         fn () AdminMetricsSnapshot                                                                       = unsafe { nil }
	recent_reqs_fn                          fn () []AdminRecentReq                                                                           = unsafe { nil }
	alarm_mark_logged_fn                    fn (string) bool                                                                                 = unsafe { nil }
	gpu_health_json_fn                      fn () string                                                                                     = unsafe { nil }
	api_monitor_json_fn                     fn () string                                                                                     = unsafe { nil }
	infra_telemetry_fn                      fn () contracts.InfraTelemetryCounts                                                             = unsafe { nil }
	get_telemetry_snapshot_fn               fn () infra.TelemetrySnapshot                                                                    = unsafe { nil }
	run_serialized_fn                       fn (fn ())                                                                                       = unsafe { nil }
	encode_prompt_fn                        fn (string) []u32                                                                                = unsafe { nil }
	run_scheduled_request_opts_fn           fn (string, &contracts.SamplerParams, contracts.LoopDecision, bool, string, string, string) string = unsafe { nil }
	try_handle_runtime_integration_route_fn fn (http.Request, string, map[string]string) ?http.Response                                      = unsafe { nil }
	snapshot_create_fn                      fn ([]int, int, int, int) http.Response                                                          = unsafe { nil }
	snapshot_release_fn                     fn (int) http.Response                                                                           = unsafe { nil }
	snapshot_list_fn                        fn () http.Response                                                                              = unsafe { nil }
	kv_export_fn                            fn (int, int) http.Response                                                                      = unsafe { nil }
	rollback_slot_save_fn                   fn (int, int, []u64, []contracts.RecurrentTapeFrame)                                             = unsafe { nil }
	sleep_spill_fn                          fn () (int, u64, bool)                                                                           = unsafe { nil }
	wake_restore_fn                         fn () (int, bool)                                                                                = unsafe { nil }
	cache_memory_fn                         fn () CacheMemoryStats                                                                           = unsafe { nil }
	release_snapshot_id_fn                  fn (int)                                                                                         = unsafe { nil }
	attach_snapshot_id_fn                   fn (int) (int, string)                                                                           = unsafe { nil }
	slot_save_fn                            fn (int, int) (int, int, int, int, []string, int, []u64, [][]u8, []contracts.RecurrentTapeFrame, string) = unsafe { nil }
	disk_persist_slot_pages_fn              fn ([]u64, [][]u8) (int, []u64, string)                                                          = unsafe { nil }
}

// CacheMemoryStats carries tiered KV memory stats for /v1/cache/memory.
pub struct CacheMemoryStats {
pub:
	used_pages          int
	total_pages         int
	ram_pages           int
	disk_pages          int
	disk_bytes          u64
	host_kv_stats       contracts.HostKvPoolStats
	photon_eff          int
	photon_save         f32 = 1.0
	photon_compress     bool
	pinned_sys_pages    int
	rc_entries          int
	rc_hits             u64
	rc_misses           u64
	rc_bypass           u64
	state_tier_resident int
}

pub fn (mut a AdminHandler) run_serialized(work fn ()) {
	if a.run_serialized_fn != unsafe { nil } {
		a.run_serialized_fn(work)
		return
	}
	a.mu.@lock()
	defer {
		a.mu.unlock()
	}
	work()
}

pub fn (a &AdminHandler) get_telemetry_snapshot() infra.TelemetrySnapshot {
	if a.get_telemetry_snapshot_fn != unsafe { nil } {
		return a.get_telemetry_snapshot_fn()
	}
	return infra.TelemetrySnapshot{}
}

pub fn (a &AdminHandler) read_metrics_snapshot() AdminMetricsSnapshot {
	if a.metrics_snap_fn != unsafe { nil } {
		return a.metrics_snap_fn()
	}
	return AdminMetricsSnapshot{}
}

// err_resp_status returns a JSON error response with an arbitrary HTTP status code.
pub fn err_resp_status(status int, message string, err_type string) http.Response {
	body := '{"error":{"message":${infra.jstr(message)},"type":${infra.jstr(err_type)},"code":${infra.jstr(err_type)}}}'
	mut resp := http.Response{
		header:      http.new_header(key: .content_type, value: 'application/json')
		status_code: status
		status_msg:  http.status_from_int(status).str()
		body:        body
	}
	resp.set_version(.v1_1)
	return resp
}

// prometheus_escape_label escapes backslash, double-quote, and newline per Prometheus text format.
pub fn prometheus_escape_label(s string) string {
	if !s.contains('\\') && !s.contains('"') && !s.contains('\n') {
		return s
	}
	mut sb := strings.new_builder(s.len + 8)
	for b in s.bytes() {
		match b {
			`\\` { sb.write_string('\\\\') }
			`"` { sb.write_string('\\"') }
			`\n` { sb.write_string('\\n') }
			else { sb.write_u8(b) }
		}
	}
	return sb.str()
}

pub fn new_admin_handler(nvml_probe &telemetry.NvmlProbe, ecu &telemetry.AdaptiveEcu, expert_heat &telemetry.ExpertHeatTracker, expert_heat_map &telemetry.ExpertHeatmap, kernel_watchdog &telemetry.KernelCoverageWatchdog) &AdminHandler {
	return &AdminHandler{
		slot_saves:       map[int]string{}
		slot_saves_order: []int{}
		p3_state:         new_p3_compat_state()
		nvml_probe:       unsafe { nvml_probe }
		ecu:              unsafe { ecu }
		expert_heat:      unsafe { expert_heat }
		expert_heat_map:  unsafe { expert_heat_map }
		kernel_watchdog:  unsafe { kernel_watchdog }
		wiring_alarms:    []WiringAlarm{}
	}
}

pub fn (mut a AdminHandler) close() {
	if a.nvml_probe != unsafe { nil } {
		a.nvml_probe.close()
	}
}

pub fn (mut a AdminHandler) record_expert_heat_by_layer(per_layer [][]int) {
	if a.expert_heat == unsafe { nil } && a.expert_heat_map == unsafe { nil } {
		return
	}
	for layer_idx, ids in per_layer {
		if ids.len == 0 {
			continue
		}
		if a.expert_heat != unsafe { nil } {
			a.expert_heat.record_route(layer_idx, ids)
		}
		if a.expert_heat_map != unsafe { nil } {
			for expert_id in ids {
				a.expert_heat_map.record_route(layer_idx, expert_id, 1)
			}
		}
	}
}
