// Scope: Unit tests for admin poll cache keys, health/metrics/expert-heat builders, cached poll responses, and staged host RSS watchdog eviction.
// Targets: poll_mix_bool, poll_mix_str, compute_expert_heat_cache_key, compute_poll_cache_key, health_hardware_json, owner_loop_metrics_prometheus, expert_heatmap_metrics_json, build_expert_heat_json_body, build_health_full_body_json, serve_cached_poll_resp, run_host_rss_watchdog_eviction, run_host_rss_emergency_eviction, emergency_cooldown_ms_for_streak, should_shed_after_reclaim, evict_ephemeral_caches_only, percent_of_u64, is_host_rss_emergency, is_memory_shed_route, build_memory_pressure_shed_resp, host_rss_soft_trim_watermark_bytes, should_run_host_rss_soft_trim_with_gc, is_image_subsystem_idle, run_host_rss_soft_trim, canonical_trace_route_template, is_readonly_poll_path, fast_trace_route_label, parse_cluster_hosts_json.
// Invariants: nil-safe fail-closed behavior, key sensitivity across all PollKeyRefs/options, A-B-A post-render cache skip, Content-Type parity, idle/stopping guards, and Stage 1/2/3 eviction.
// Roofline: host CPU unit tests; health/owner checks read local /proc and probe_hardware_resources_cached with zero model loads, network, or CUDA kernel launches.
module admin

import config
import contracts
import json2
import kv.alloc as kv_alloc
import kv.core as kv_core
import math
import net.http as nhttp
import scheduler
import server.image_routes
import server.infra
import sys
import sys.telemetry
import sync
import time

fn test_admin_poll_cache_get_put_boundaries() {
	mut cache := new_admin_poll_cache()
	key := u64(0xabc123)
	ttl := u64(100)
	// Invalid slots and zero TTL fail closed.
	cache.put(-1, key, 1000, 'bad')
	cache.put(poll_slot_count, key, 1000, 'bad')
	assert cache.get(-1, key, 1000, ttl) == none
	assert cache.get(poll_slot_count, key, 1000, ttl) == none
	assert cache.get(poll_slot_metrics_json, key, 1000, ttl) == none

	cache.put(poll_slot_metrics_json, key, 1000, 'v1')
	// Exact timestamp match (now_ns == updated_ns) must be a cache hit.
	assert (cache.get(poll_slot_metrics_json, key, 1000, ttl) or { '' }) == 'v1'
	assert (cache.get(poll_slot_metrics_json, key, 1099, ttl) or { '' }) == 'v1'
	assert cache.get(poll_slot_metrics_json, key, 1100, ttl) == none
	assert cache.get(poll_slot_metrics_json, key, 999, ttl) == none
	assert cache.get(poll_slot_metrics_json, key, 1000, 0) == none
	assert cache.get(poll_slot_metrics_json, key ^ u64(1), 1000, ttl) == none

	// Older put must not overwrite newer entry; equal-timestamp put refreshes entry.
	cache.put(poll_slot_metrics_json, key, 999, 'stale')
	assert (cache.get(poll_slot_metrics_json, key, 1000, ttl) or { '' }) == 'v1'
	cache.put(poll_slot_metrics_json, key, 1000, 'v2')
	assert (cache.get(poll_slot_metrics_json, key, 1000, ttl) or { '' }) == 'v2'
}

fn test_poll_mix_bool_and_expert_heat_cache_key() {
	base := u64(0x9e3779b97f4a7c15)
	h_false := poll_mix_bool(base, false)
	h_true := poll_mix_bool(base, true)
	assert h_false != h_true
	assert h_false != base
	assert h_true != base
	assert poll_mix_bool(u64(0), false) != poll_mix_bool(u64(0), true)

	// Nil AdminHandler and AdminHandler with nil trackers share the same baseline key.
	k_nil := compute_expert_heat_cache_key(unsafe { nil })
	empty_ah := new_admin_handler(unsafe { nil }, unsafe { nil }, unsafe { nil }, unsafe { nil },
		unsafe { nil })
	assert compute_expert_heat_cache_key(empty_ah) == k_nil

	mut ht := telemetry.new_expert_heat_tracker(4, 8)
	mut hm := telemetry.new_expert_heatmap(4, 8)
	mut ah := new_admin_handler(unsafe { nil }, unsafe { nil }, &ht, &hm, unsafe { nil })
	k_init := compute_expert_heat_cache_key(ah)
	assert k_init != k_nil

	// Recording a route on layer 0 and on a layer > 0 must each advance the key.
	ht.record_route(0, [1])
	k_ht_l0 := compute_expert_heat_cache_key(ah)
	assert k_ht_l0 != k_init

	ht.record_route(3, [5])
	k_ht_l3 := compute_expert_heat_cache_key(ah)
	assert k_ht_l3 != k_ht_l0

	assert hm.record_route(0, 2, 1)
	k_hm_l0 := compute_expert_heat_cache_key(ah)
	assert k_hm_l0 != k_ht_l3

	assert hm.record_route(2, 6, 4)
	k_hm_l2 := compute_expert_heat_cache_key(ah)
	assert k_hm_l2 != k_hm_l0
}

fn test_compute_poll_cache_key_sensitivity() {
	mut cache := new_admin_poll_cache()
	mut infra_st := infra.new_server_infra_state(infra.LogConfig{}, infra.TransportConfig{},
		infra.ServerToolConfig{}, unsafe { nil })
	mut metrics := &infra.ServerMetrics{}
	mut ht := telemetry.new_expert_heat_tracker(3, 4)
	mut hm := telemetry.new_expert_heatmap(3, 4)
	mut ah := new_admin_handler(unsafe { nil }, unsafe { nil }, &ht, &hm, unsafe { nil })
	cs := config.new_config_store(config.RuntimeConfig{})
	pt := kv_core.new_page_table(8, 4, false, false)
	sched := scheduler.new_scheduler(cs, unsafe { nil }, &pt)
	owner := scheduler.new_owner_loop(&sched, .serial)
	img_st := &image_routes.ImageRoutesHandler{}
	img_nil_state := &image_routes.ImageRoutesHandler{
		image_state: unsafe { nil }
	}

	full_opts := PollKeyOptions{
		include_p3_hist:     true
		include_image:       true
		include_expert_heat: true
		include_owner:       true
		include_lane:        true
	}
	base_refs := PollKeyRefs{
		poll_cache: cache
		infra_st:   infra_st
		metrics:    metrics
		admin_st:   ah
		sched:      &sched
		image_st:   unsafe { nil }
		owner:      unsafe { nil }
		owner_mode: .off
		tel:        infra.TelemetrySnapshot{
			seq: 1
		}
	}
	k0 := compute_poll_cache_key(poll_slot_metrics_json, 1, full_opts, base_refs)
	assert compute_poll_cache_key(poll_slot_metrics_prom, 1, full_opts, base_refs) != k0
	assert compute_poll_cache_key(poll_slot_metrics_json, 2, full_opts, base_refs) != k0

	cache.bump_telemetry_epoch()
	k_tel_epoch := compute_poll_cache_key(poll_slot_metrics_json, 1, full_opts, base_refs)
	assert k_tel_epoch != k0

	// tel_bus sequence sensitivity.
	infra_st.tel_bus.publish(&infra.TelemetrySnapshot{
		seq: 7
	})
	k_tel_bus := compute_poll_cache_key(poll_slot_metrics_json, 1, full_opts, base_refs)
	assert k_tel_bus != k_tel_epoch

	// metrics snapshot sensitivity.
	metrics.requests_total = 42
	metrics.publish_snapshot_locked()
	k_metrics := compute_poll_cache_key(poll_slot_metrics_json, 1, full_opts, base_refs)
	assert k_metrics != k_tel_bus

	// TelemetrySnapshot field sensitivity.
	refs_tel := PollKeyRefs{
		poll_cache: cache
		infra_st:   infra_st
		metrics:    metrics
		admin_st:   ah
		sched:      &sched
		image_st:   unsafe { nil }
		owner:      unsafe { nil }
		owner_mode: .off
		tel:        infra.TelemetrySnapshot{
			seq:            1
			eager_fallback: true
		}
	}
	assert compute_poll_cache_key(poll_slot_metrics_json, 1, full_opts, refs_tel) != k_metrics

	// p3 histogram, SLO counters, and model_mtp_desync_skips sensitivity.
	mut p3 := p3_compat_state(mut ah)
	p3.ttft_hist_count = 3
	k_p3 := compute_poll_cache_key(poll_slot_metrics_json, 1, full_opts, base_refs)
	assert k_p3 != k_metrics
	p3.observe_latency_histograms(0.05, 0.01, 0.002)
	k_itl_q := compute_poll_cache_key(poll_slot_metrics_json, 1, full_opts, base_refs)
	assert k_itl_q != k_p3
	p3.record_slo_outcome(1000, false)
	k_slo_ok := compute_poll_cache_key(poll_slot_metrics_json, 1, full_opts, base_refs)
	assert k_slo_ok != k_itl_q
	p3.record_slo_outcome(1000, true)
	k_slo_err := compute_poll_cache_key(poll_slot_metrics_json, 1, full_opts, base_refs)
	assert k_slo_err != k_slo_ok
	// Advancing last_heartbeat_s inside handle_metrics must NOT churn the poll cache key.
	p3.record_slo_heartbeat(1000, 1)
	k_slo_hb := compute_poll_cache_key(poll_slot_metrics_json, 1, full_opts, base_refs)
	assert k_slo_hb == k_slo_err
	ah.model_mtp_desync_skips = 5
	k_desync := compute_poll_cache_key(poll_slot_metrics_json, 1, full_opts, base_refs)
	assert k_desync != k_slo_hb

	// expert_heat / expert_heat_map / branch_memo sensitivity.
	ht.record_route(1, [2])
	k_eh := compute_poll_cache_key(poll_slot_metrics_json, 1, full_opts, base_refs)
	assert k_eh != k_desync
	assert hm.record_route(2, 1, 3)
	k_ehm := compute_poll_cache_key(poll_slot_metrics_json, 1, full_opts, base_refs)
	assert k_ehm != k_eh
	mut bm := infra.new_branch_readout_memo(4)
	ah.branch_memo = bm
	bm.put(infra.Digest128{
		hi: 9
		lo: 1
	}, infra.BranchReadoutValue{
		payload: 'p'
	})
	k_bm := compute_poll_cache_key(poll_slot_metrics_json, 1, full_opts, base_refs)
	assert k_bm != k_ehm

	// image_st nil vs non-nil with nil image_state vs populated image_state + version bump.
	refs_img_nil_state := PollKeyRefs{
		poll_cache: cache
		infra_st:   infra_st
		metrics:    metrics
		admin_st:   ah
		sched:      &sched
		image_st:   img_nil_state
		owner:      unsafe { nil }
		owner_mode: .off
		tel:        infra.TelemetrySnapshot{
			seq: 1
		}
	}
	assert compute_poll_cache_key(poll_slot_metrics_json, 1, full_opts, refs_img_nil_state) == k_bm

	refs_img_live := PollKeyRefs{
		poll_cache: cache
		infra_st:   infra_st
		metrics:    metrics
		admin_st:   ah
		sched:      &sched
		image_st:   img_st
		owner:      unsafe { nil }
		owner_mode: .off
		tel:        infra.TelemetrySnapshot{
			seq: 1
		}
	}
	k_img0 := compute_poll_cache_key(poll_slot_metrics_json, 1, full_opts, refs_img_live)
	assert k_img0 != k_bm
	image_routes.update_image_health_snapshot_locked(img_st.image_state)
	k_img1 := compute_poll_cache_key(poll_slot_metrics_json, 1, full_opts, refs_img_live)
	assert k_img1 != k_img0

	// owner_mode and owner pointer sensitivity.
	refs_owner_mode := PollKeyRefs{
		poll_cache: cache
		infra_st:   infra_st
		metrics:    metrics
		admin_st:   ah
		sched:      &sched
		image_st:   img_st
		owner:      unsafe { nil }
		owner_mode: .serial
		tel:        infra.TelemetrySnapshot{
			seq: 1
		}
	}
	k_omode := compute_poll_cache_key(poll_slot_metrics_json, 1, full_opts, refs_owner_mode)
	assert k_omode != k_img1

	refs_owner_live := PollKeyRefs{
		poll_cache: cache
		infra_st:   infra_st
		metrics:    metrics
		admin_st:   ah
		sched:      &sched
		image_st:   img_st
		owner:      owner
		owner_mode: .serial
		tel:        infra.TelemetrySnapshot{
			seq: 1
		}
	}
	k_owner := compute_poll_cache_key(poll_slot_metrics_json, 1, full_opts, refs_owner_live)
	assert k_owner != k_omode

	// lane_admission sensitivity.
	infra_st.lane_admission.configure_lane('inference', 16, false)
	resv := infra_st.lane_admission.admit('inference', 2) or { panic(err) }
	assert resv.outcome == .admitted
	k_lane := compute_poll_cache_key(poll_slot_metrics_json, 1, full_opts, refs_owner_live)
	assert k_lane != k_owner
	assert compute_poll_cache_key(poll_slot_metrics_json, 1, PollKeyOptions{}, refs_owner_live) != k_lane
}

fn test_expert_heat_and_hardware_and_owner_builders() {
	// expert_heatmap_metrics_json: nil vs populated heatmap with exact layer counts.
	assert expert_heatmap_metrics_json(unsafe { nil }) == '"layer_imbalance":[],"layer_entropy_norm":[]'
	mut hm := telemetry.new_expert_heatmap(3, 4)
	assert hm.record_route(0, 0, 2)
	assert hm.record_route(0, 1, 2)
	assert hm.record_route(2, 3, 5)
	hm_frag := expert_heatmap_metrics_json(&hm)
	hm_doc := json2.decode[json2.Any]('{${hm_frag}}') or { panic(err) }
	hm_map := hm_doc.as_map()
	imb_arr := (hm_map['layer_imbalance'] or { panic('missing layer_imbalance') }).as_array()
	ent_arr := (hm_map['layer_entropy_norm'] or { panic('missing layer_entropy_norm') }).as_array()
	assert imb_arr.len == 3
	assert ent_arr.len == 3
	// Layer 0: [2,2,0,0] -> mean=1.0, max=2 -> imb=2.0; ent=ln(2)/ln(4)=0.5.
	// Layer 1: [0,0,0,0] -> sum=0 -> imb=1.0; ent=0.0.
	// Layer 2: [0,0,0,5] -> mean=1.25, max=5 -> imb=4.0; ent=0.0.
	assert math.abs(imb_arr[0].f64() - 2.0) < 1e-6
	assert math.abs(imb_arr[1].f64() - 1.0) < 1e-6
	assert math.abs(imb_arr[2].f64() - 4.0) < 1e-6
	assert math.abs(ent_arr[0].f64() - 0.5) < 1e-6
	assert math.abs(ent_arr[1].f64() - 0.0) < 1e-6
	assert math.abs(ent_arr[2].f64() - 0.0) < 1e-6

	// build_expert_heat_json_body: nil AdminHandler and populated trackers.
	nil_eh_body := build_expert_heat_json_body(unsafe { nil })
	nil_eh_doc := (json2.decode[json2.Any](nil_eh_body) or { panic(err) }).as_map()
	assert (nil_eh_doc['total_routes'] or { panic('missing total_routes') }).int() == 0
	assert (nil_eh_doc['layer_imbalance'] or { panic('missing layer_imbalance') }).as_array().len == 0
	assert (nil_eh_doc['layer_entropy_norm'] or { panic('missing layer_entropy_norm') }).as_array().len == 0

	mut ht := telemetry.new_expert_heat_tracker(3, 4)
	ht.record_route(0, [1, 2])
	ht.record_route(2, [3])
	ah := new_admin_handler(unsafe { nil }, unsafe { nil }, &ht, &hm, unsafe { nil })
	eh_body := build_expert_heat_json_body(ah)
	assert eh_body.contains('"total_routes":')
	assert eh_body.contains('"layer_imbalance":')
	assert eh_body.contains('"layer_entropy_norm":')
	eh_doc := (json2.decode[json2.Any](eh_body) or { panic(err) }).as_map()
	assert (eh_doc['total_routes'] or { panic('missing total_routes') }).int() == 3
	assert (eh_doc['layer_imbalance'] or { panic('missing layer_imbalance') }).as_array().len == 3
	assert (eh_doc['layer_entropy_norm'] or { panic('missing layer_entropy_norm') }).as_array().len == 3

	// health_hardware_json: exact parity against cached hardware probe or fallback VRAM math.
	hw := sys.probe_hardware_resources_cached('/', 2000)
	hw_body := health_hardware_json(1024, 4096)
	assert hw_body.contains('"host_ram_total_bytes"')
	assert hw_body.contains('"gpu_vram_total_bytes"')
	assert hw_body.contains('"gpu_vram_free_bytes"')
	assert hw_body.contains('"bottleneck"')
	hw_doc := (json2.decode[json2.Any](hw_body) or { panic(err) }).as_map()
	assert (hw_doc['host_ram_total_bytes'] or { panic('missing host_ram_total_bytes') }).u64() == hw.host_ram_total_bytes
	assert (hw_doc['bottleneck'] or { panic('missing bottleneck') }).str() == hw.bottleneck.str()
	vram_tot := (hw_doc['gpu_vram_total_bytes'] or { panic('missing gpu_vram_total_bytes') }).u64()
	vram_free := (hw_doc['gpu_vram_free_bytes'] or { panic('missing gpu_vram_free_bytes') }).u64()
	hw_clamp := (json2.decode[json2.Any](health_hardware_json(8192, 4096)) or { panic(err) }).as_map()
	clamp_tot := (hw_clamp['gpu_vram_total_bytes'] or { panic('missing gpu_vram_total_bytes') }).u64()
	clamp_free := (hw_clamp['gpu_vram_free_bytes'] or { panic('missing gpu_vram_free_bytes') }).u64()
	if hw.gpu_vram_total_bytes > 0 {
		assert vram_tot == hw.gpu_vram_total_bytes
		assert vram_free == hw.gpu_vram_free_bytes
		assert clamp_tot == hw.gpu_vram_total_bytes
		assert clamp_free == hw.gpu_vram_free_bytes
	} else {
		assert vram_tot == u64(4096)
		assert vram_free == u64(3072)
		assert clamp_tot == u64(4096)
		assert clamp_free == u64(0)
	}

	// owner_loop_metrics_prometheus: nil, unstarted, and post-step sorted snapshot keys.
	assert owner_loop_metrics_prometheus(unsafe { nil }) == 'es_owner_loop_proc_identity_valid 0\n'
	cs := config.new_config_store(config.RuntimeConfig{})
	pt := kv_core.new_page_table(8, 4, false, false)
	sched := scheduler.new_scheduler(cs, unsafe { nil }, &pt)
	mut owner := scheduler.new_owner_loop(&sched, .serial)
	expected_valid := if owner.process_identity().valid { 1 } else { 0 }
	assert owner_loop_metrics_prometheus(owner) == 'es_owner_loop_proc_identity_valid ${expected_valid}\n'
	owner.start()
	ack := owner.submit_ack(scheduler.SubmitReq{
		prompt_tokens:  [u32(1), 2]
		max_new_tokens: 1
	}) or {
		owner.stop()
		panic(err)
	}
	mut got_frame := false
	mut got_job_id := -1
	select {
		frame := <-ack.ch {
			got_frame = true
			got_job_id = frame.job_id
		}
		2 * time.second {
		}
	}
	if got_frame {
		owner.run_barrier(fn () {})
	}
	owner.stop()
	assert got_frame, 'timed out waiting for OwnerLoop step frame'
	assert got_job_id == ack.job_id
	snap := owner.resilience_stats_snapshot()
	prom := owner_loop_metrics_prometheus(owner)
	expected_keys := [
		'active_jobs',
		'active_timeouts',
		'admitted_total',
		'blocked_ticks',
		'blocked_total_us',
		'dropped_stale_retries',
		'free_pages_no_radix',
		'gdn_milestones',
		'kv_hwm_pages',
		'kv_hwm_raised',
		'last_step_us',
		'recovery_faults',
		'recovery_quarantined',
		'step_rto_ms',
		'suspended_turns',
		'tail_steps_run',
	]
	assert snap.payload.len == expected_keys.len
	assert prom.ends_with('es_owner_loop_proc_identity_valid ${expected_valid}\n')
	prom_lines := prom.trim_right('\n').split('\n')
	assert prom_lines.len == expected_keys.len + 1
	for i, k in expected_keys {
		v := snap.payload[k] or { panic('missing owner resilience key ${k}') }
		assert prom_lines[i] == 'es_owner_loop_${k} ${v}'
	}
	assert prom_lines[expected_keys.len] == 'es_owner_loop_proc_identity_valid ${expected_valid}'
}

fn test_build_health_full_body_json() {
	cfg := config.RuntimeConfig{
		served_name: 'unit-test-model'
		epoch:       17
		draft_mode:  'hybrid'
	}
	tel_eager := infra.TelemetrySnapshot{
		eager_fallback:        true
		cuda_vram_used_bytes:  512
		cuda_vram_total_bytes: 2048
	}
	alarms := [
		WiringAlarm{
			subsystem: 'kv'
			code:      'test_alarm'
			severity:  'WARN'
			message:   'sample'
		},
	]
	body_no_img := build_health_full_body_json(&cfg, 3, .continuous, unsafe { nil }, &tel_eager,
		alarms, unsafe { nil }, true, true)
	assert body_no_img.contains('"image_engine":{"enabled":false}')
	assert body_no_img.contains('"served_name":"unit-test-model"')
	assert body_no_img.contains('"epoch":17')
	assert body_no_img.contains('"eager_fallback":true')
	doc1 := (json2.decode[json2.Any](body_no_img) or { panic(err) }).as_map()
	assert (doc1['status'] or { panic('missing status') }).str() == 'ok'
	assert (doc1['draft_mode'] or { panic('missing draft_mode') }).str() == 'hybrid'
	assert (doc1['sched_owner'] or { panic('missing sched_owner') }).str() == 'continuous'
	assert (doc1['active_jobs'] or { panic('missing active_jobs') }).int() == 3
	assert (doc1['wiring_alarms_total'] or { panic('missing wiring_alarms_total') }).int() == 1
	alarms1 := (doc1['wiring_alarms'] or { panic('missing wiring_alarms') }).as_array()
	assert alarms1.len == 1
	alarm0 := alarms1[0].as_map()
	assert (alarm0['subsystem'] or { panic('missing subsystem') }).str() == 'kv'
	assert (alarm0['code'] or { panic('missing code') }).str() == 'test_alarm'
	assert (alarm0['severity'] or { panic('missing severity') }).str() == 'WARN'
	assert (alarm0['message'] or { panic('missing message') }).str() == 'sample'
	assert (doc1['owner_loop_proc_identity_valid'] or { panic('missing owner valid') }).bool() == false
	assert (doc1['owner_loop_proc_start_ticks'] or { panic('missing owner start_ticks') }).u64() == 0
	hw1 := (doc1['hardware'] or { panic('missing hardware') }).as_map()
	assert 'host_ram_total_bytes' in hw1 && 'bottleneck' in hw1
	caps1 := (doc1['capabilities'] or { panic('missing capabilities') }).as_array().map(it.str())
	assert 'chat_completions' in caps1
	assert 'completions' in caps1
	assert 'responses' in caps1
	assert 'anthropic_messages' in caps1
	assert 'vision' in caps1

	cs := config.new_config_store(cfg)
	pt := kv_core.new_page_table(8, 4, false, false)
	sched := scheduler.new_scheduler(cs, unsafe { nil }, &pt)
	owner := scheduler.new_owner_loop(&sched, .serial)
	owner_pid := owner.process_identity()
	img_st := &image_routes.ImageRoutesHandler{}
	tel_norm := infra.TelemetrySnapshot{
		eager_fallback: false
	}
	cfg_off := config.RuntimeConfig{
		served_name: 'unit-test-model'
		epoch:       18
		draft_mode:  'off'
	}
	body_minimal := build_health_full_body_json(&cfg_off, 0, .serial, owner, &tel_norm, []WiringAlarm{},
		img_st, false, false)
	doc2 := (json2.decode[json2.Any](body_minimal) or { panic(err) }).as_map()
	assert (doc2['status'] or { panic('missing status') }).str() == 'ok'
	assert (doc2['draft_mode'] or { panic('missing draft_mode') }).str() == 'off'
	assert (doc2['sched_owner'] or { panic('missing sched_owner') }).str() == 'serial'
	assert (doc2['owner_loop_proc_identity_valid'] or { panic('missing owner valid') }).bool() == owner_pid.valid
	assert (doc2['owner_loop_proc_start_ticks'] or { panic('missing owner start_ticks') }).u64() == owner_pid.start_ticks
	img2 := (doc2['image_engine'] or { panic('missing image_engine') }).as_map()
	assert (img2['enabled'] or { panic('missing image_engine.enabled') }).bool() == false
	assert (doc2['eager_fallback'] or { panic('missing eager_fallback') }).bool() == false
	assert (doc2['wiring_alarms_total'] or { panic('missing wiring_alarms_total') }).int() == 0
	caps2 := (doc2['capabilities'] or { panic('missing capabilities') }).as_array().map(it.str())
	assert 'chat_completions' !in caps2
	assert 'completions' !in caps2
	assert 'responses' !in caps2
	assert 'anthropic_messages' !in caps2
	assert 'vision' !in caps2
}

fn test_serve_cached_poll_resp() {
	cache := new_admin_poll_cache()
	// Nil build_fn returns 500.
	r_nil_build := serve_cached_poll_resp(cache, poll_slot_metrics_json, true, fn () u64 {
		return u64(1)
	}, unsafe { nil })
	assert r_nil_build.status_code == 500

	// Nil key_fn bypasses cache and invokes build_fn every time.
	mut bypass_calls := [0]
	r_bypass_1 := serve_cached_poll_resp(cache, poll_slot_metrics_json, true, unsafe { nil },
		fn [mut bypass_calls] () nhttp.Response {
			bypass_calls[0]++
			return infra.json_resp(.ok, '{"n":${bypass_calls[0]}}')
		})
	r_bypass_2 := serve_cached_poll_resp(cache, poll_slot_metrics_json, true, unsafe { nil },
		fn [mut bypass_calls] () nhttp.Response {
			bypass_calls[0]++
			return infra.json_resp(.ok, '{"n":${bypass_calls[0]}}')
		})
	assert bypass_calls[0] == 2
	assert r_bypass_1.body == '{"n":1}' && r_bypass_2.body == '{"n":2}'

	// 200 OK caches hit and sets Content-Type for want_json=true and want_json=false.
	mut json_calls := [0]
	r_j1 := serve_cached_poll_resp(cache, poll_slot_metrics_json, true, fn () u64 {
		return u64(42)
	}, fn [mut json_calls] () nhttp.Response {
		json_calls[0]++
		return infra.json_resp(.ok, '{"ok":true}')
	})
	r_j2 := serve_cached_poll_resp(cache, poll_slot_metrics_json, true, fn () u64 {
		return u64(42)
	}, fn [mut json_calls] () nhttp.Response {
		json_calls[0]++
		return infra.json_resp(.ok, '{"ok":false}')
	})
	assert json_calls[0] == 1
	assert r_j1.status_code == 200 && r_j2.body == '{"ok":true}'
	assert r_j2.header.get(.content_type) or { '' } == 'application/json'

	mut prom_calls := [0]
	r_p1 := serve_cached_poll_resp(cache, poll_slot_metrics_prom, false, fn () u64 {
		return u64(77)
	}, fn [mut prom_calls] () nhttp.Response {
		prom_calls[0]++
		return infra.text_resp(.ok, 'text/plain; version=0.0.4; charset=utf-8', 'm 1\n')
	})
	r_p2 := serve_cached_poll_resp(cache, poll_slot_metrics_prom, false, fn () u64 {
		return u64(77)
	}, fn [mut prom_calls] () nhttp.Response {
		prom_calls[0]++
		return infra.text_resp(.ok, 'text/plain; version=0.0.4; charset=utf-8', 'm 2\n')
	})
	assert prom_calls[0] == 1
	assert r_p1.status_code == 200 && r_p2.body == 'm 1\n'
	assert r_p2.header.get(.content_type) or { '' } == 'text/plain; version=0.0.4; charset=utf-8'

	// Non-200 responses must not be cached.
	mut err_calls := [0]
	r_e1 := serve_cached_poll_resp(cache, poll_slot_health_auth, true, fn () u64 {
		return u64(88)
	}, fn [mut err_calls] () nhttp.Response {
		err_calls[0]++
		return infra.err_resp(.service_unavailable, 'busy', 'unavailable')
	})
	r_e2 := serve_cached_poll_resp(cache, poll_slot_health_auth, true, fn () u64 {
		return u64(88)
	}, fn [mut err_calls] () nhttp.Response {
		err_calls[0]++
		return infra.json_resp(.ok, '{"recovered":true}')
	})
	assert err_calls[0] == 2
	assert r_e1.status_code == 503 && r_e2.status_code == 200 && r_e2.body == '{"recovered":true}'

	// A-B-A guard: key change between pre-render and post-render skips caching.
	mut aba_keys := [u64(100), 101, 100, 100, 100]
	mut aba_idx := [0]
	mut aba_calls := [0]
	key_aba := fn [mut aba_keys, mut aba_idx] () u64 {
		i := aba_idx[0]
		aba_idx[0]++
		return aba_keys[i]
	}
	build_aba := fn [mut aba_calls] () nhttp.Response {
		aba_calls[0]++
		return infra.json_resp(.ok, '{"pass":${aba_calls[0]}}')
	}
	r_a1 := serve_cached_poll_resp(cache, poll_slot_telemetry, true, key_aba, build_aba)
	assert r_a1.body == '{"pass":1}' && aba_calls[0] == 1
	r_a2 := serve_cached_poll_resp(cache, poll_slot_telemetry, true, key_aba, build_aba)
	assert r_a2.body == '{"pass":2}' && aba_calls[0] == 2
	r_a3 := serve_cached_poll_resp(cache, poll_slot_telemetry, true, key_aba, build_aba)
	assert r_a3.body == '{"pass":2}' && aba_calls[0] == 2
}

fn test_run_host_rss_watchdog_eviction() {
	true_fn := fn () bool {
		return true
	}
	false_fn := fn () bool {
		return false
	}
	noop_lock := fn (work fn ()) {
		work()
	}

	// Nil callbacks fail closed with rollback_ms=true.
	assert run_host_rss_watchdog_eviction(HostRssWatchdogDeps{}, 2000, 1000, false, 0, true).rollback_ms
	assert run_host_rss_watchdog_eviction(HostRssWatchdogDeps{
		is_stopping_fn: false_fn
		is_idle_fn:     true_fn
	}, 2000, 1000, false, 0, true).rollback_ms
	assert run_host_rss_watchdog_eviction(HostRssWatchdogDeps{
		is_stopping_fn: false_fn
		with_lock_fn:   noop_lock
	}, 2000, 1000, false, 0, true).rollback_ms

	// Stopping or non-idle outer guards return rollback_ms=true.
	assert run_host_rss_watchdog_eviction(HostRssWatchdogDeps{
		is_stopping_fn: true_fn
		is_idle_fn:     true_fn
		with_lock_fn:   noop_lock
	}, 2000, 1000, false, 0, true).rollback_ms
	assert run_host_rss_watchdog_eviction(HostRssWatchdogDeps{
		is_stopping_fn: false_fn
		is_idle_fn:     false_fn
		with_lock_fn:   noop_lock
	}, 2000, 1000, false, 0, true).rollback_ms

	// Inner-lock idle recheck failure rolls back without evicting.
	mut idle_calls := [0]
	mut web_calls_inner := [0]
	res_inner := run_host_rss_watchdog_eviction(HostRssWatchdogDeps{
		is_stopping_fn:      false_fn
		is_idle_fn:          fn [mut idle_calls] () bool {
			idle_calls[0]++
			return idle_calls[0] == 1
		}
		with_lock_fn:        noop_lock
		evict_web_caches_fn: fn [mut web_calls_inner] () (int, int) {
			web_calls_inner[0]++
			return 1, 1
		}
	}, 2000, 1000, false, 0, true)
	assert res_inner.rollback_ms && !res_inner.did_gc && web_calls_inner[0] == 0

	// Below threshold with empty Stage 1 caches skips Stage 2/3 and GC.
	mut below_locks := [0]
	mut below_web := [0]
	res_below := run_host_rss_watchdog_eviction(HostRssWatchdogDeps{
		is_stopping_fn:      false_fn
		is_idle_fn:          true_fn
		with_lock_fn:        fn [mut below_locks] (work fn ()) {
			below_locks[0]++
			work()
		}
		evict_web_caches_fn: fn [mut below_web] () (int, int) {
			below_web[0]++
			return 0, 0
		}
	}, 500, 1000, false, 100, false)
	assert !res_below.rollback_ms && !res_below.did_gc
	assert below_web[0] == 1 && below_locks[0] == 1

	// Above threshold exercises Stage 1, Stage 2, and Stage 3 eviction callbacks and GC unmap.
	mut infra_st := infra.new_server_infra_state(infra.LogConfig{}, infra.TransportConfig{},
		infra.ServerToolConfig{}, unsafe { nil })
	expired_rec := infra.StoredResponse{
		id:         'expired-1'
		created_at: 1
	}
	infra_st.resp_store.entries['expired-1'] = expired_rec
	infra_st.resp_store.order << 'expired-1'
	infra_st.resp_store.total_bytes = infra.estimate_stored_response_bytes(&expired_rec)
	assert infra_st.resp_store.entries.len == 1
	mut ah := new_admin_handler(unsafe { nil }, unsafe { nil }, unsafe { nil }, unsafe { nil },
		unsafe { nil })
	ah.p3_state.learned_400_map['k'] = ['v']
	mut bm := infra.new_branch_readout_memo(8)
	bm.put(infra.Digest128{
		hi: 1
		lo: 2
	}, infra.BranchReadoutValue{
		payload:       'memo'
		input_tokens:  2
		output_tokens: 3
	})
	assert bm.stats().size == 1
	cs := config.new_config_store(config.RuntimeConfig{})
	mut pt := kv_core.new_page_table(8, 4, false, false)
	pt.host_chats_pool = kv_alloc.new_host_chats_pool(1)
	pt.host_chats_pool.put_chat('pt-chat', [u8(1), 2], [u8(3)]) or { panic(err) }
	assert pt.host_chats_pool.len() == 1
	pt.response_cache.entries[u64(9)] = contracts.ResponseCacheEntry{}
	pt.response_cache.order << u64(9)
	pt.response_cache.total_bytes = 64
	pt.response_cache.tick = 4
	mut sched := scheduler.new_scheduler(cs, unsafe { nil }, &pt)
	sched.host_chats = kv_alloc.new_host_chats_pool(1)
	sched.host_chats.put_chat('sc-chat', [u8(4), 5], [u8(6)]) or { panic(err) }
	assert sched.host_chats.len() == 1
	sched.suffix_drafter.ingest([u32(10), 11, 12, 13])
	assert sched.suffix_drafter.nodes.len > 1
	assert sched.spec_ctrl.session_patterns.ingest_turn('s1', [u32(20), 21, 22, 23], 1000)
	mut scratch_h := sched.scratch_pool.acquire(64)
	scratch_bucket := scratch_h.bucket
	assert scratch_bucket == 6
	sched.scratch_pool.release(mut scratch_h)
	assert sched.scratch_pool.free_count(scratch_bucket) == 1
	assert sched.scratch_pool.retained_bytes == u64(64)

	mut locks := [0]
	mut web_calls := [0]
	res_above := run_host_rss_watchdog_eviction(HostRssWatchdogDeps{
		admin_st:            ah
		infra_st:            infra_st
		pt:                  &pt
		sched:               &sched
		branch_memo:         bm
		is_stopping_fn:      false_fn
		is_idle_fn:          true_fn
		with_lock_fn:        fn [mut locks] (work fn ()) {
			locks[0]++
			work()
		}
		evict_web_caches_fn: fn [mut web_calls] () (int, int) {
			web_calls[0]++
			return 2, 1
		}
	}, 4096, 1, true, 0, true)
	assert !res_above.rollback_ms
	assert res_above.did_gc
	assert res_above.post_gc_bytes > 0
	assert web_calls[0] == 1
	assert locks[0] == 3
	assert infra_st.resp_store.entries.len == 0
	assert ah.p3_state.learned_400_map.len == 0
	assert bm.stats().size == 0
	assert pt.response_cache.entries.len == 0 && pt.response_cache.total_bytes == 0
	assert pt.host_chats_pool.len() == 0
	assert sched.host_chats.len() == 0
	assert sched.suffix_drafter.nodes.len == 1
	assert sched.spec_ctrl.session_patterns.sessions.len == 0
	assert sched.scratch_pool.free_count(scratch_bucket) == 0
	assert sched.scratch_pool.retained_bytes == 0
}

fn test_slo_burn_rates_histograms_and_poll_cache_burst_under_10_mib() {
	// 1. Multi-window burn-rate SLOs (SRE Workbook Table 5-8) + cold-boot grace + backward clock + 5m rollover smoothing.
	mut st := new_p3_compat_state()
	t0 := i64(1_700_000_000)
	s_cold := st.evaluate_slo_burn_rates(t0)
	assert !s_cold.heartbeat_missing && !s_cold.heartbeat_stale
	assert !s_cold.rules[0].firing && !s_cold.rules[1].firing && !s_cold.rules[2].firing
	s_missing := st.evaluate_slo_burn_rates(t0 + slo_heartbeat_stale_sec)
	assert s_missing.heartbeat_missing && !s_missing.heartbeat_stale

	// Advancing telemetry seq refreshes heartbeat even after a backward wall-clock jump;
	// repeated same seq goes stale after >300s.
	st.record_slo_heartbeat(t0 + 100, 1)
	assert !st.evaluate_slo_burn_rates(t0 + 160).heartbeat_stale
	st.record_slo_heartbeat(t0 + 500, 1)
	s_stale := st.evaluate_slo_burn_rates(t0 + 500)
	assert s_stale.heartbeat_stale && !s_stale.heartbeat_missing && s_stale.heartbeat_age_s == 400
	st.record_slo_heartbeat(t0 + 450, 2)
	s_back := st.evaluate_slo_burn_rates(t0 + 451)
	assert !s_back.heartbeat_stale && s_back.heartbeat_age_s == 1
	// Direct SloBurnState.record_heartbeat call covers telemetry_snapshot.v entrypoint.
	mut raw_slo := SloBurnState{}
	raw_slo.record_heartbeat(t0, 0)
	assert raw_slo.last_heartbeat_s == 0 && raw_slo.last_tel_seq == 0
	raw_slo.record_heartbeat(t0 + 50, 3)
	assert raw_slo.last_heartbeat_s == t0 + 50 && raw_slo.last_tel_seq == 3
	raw_slo.record_heartbeat(t0 + 20, 4)
	assert raw_slo.last_heartbeat_s == t0 + 20 && raw_slo.last_tel_seq == 4

	// Record 2% errors (burn = 20x > 14.4x, 6x, 1x) in current 5m bucket.
	// Breach starts at t1, does NOT fire before for_sec, and stays breaching at :00 rollover.
	t1 := (t0 / slo_bucket_sec + 10) * slo_bucket_sec
	for i := 0; i < 100; i++ {
		st.record_slo_outcome(t1, i < 2)
	}
	s_edge := st.evaluate_slo_burn_rates(t1)
	assert math.abs(s_edge.rules[0].long_burn - 20.0) < 1e-6
	assert math.abs(s_edge.rules[0].short_burn - 20.0) < 1e-6
	assert !s_edge.rules[0].firing && s_edge.rules[0].breach_since_s == t1
	assert !st.evaluate_slo_burn_rates(t1 + 119).rules[0].firing
	s_120 := st.evaluate_slo_burn_rates(t1 + 120)
	assert s_120.rules[0].firing && !s_120.rules[1].firing && !s_120.rules[2].firing
	// Exact 5m boundary rollover with 0 new requests must NOT cliff-drop short_burn to 0.0.
	s_roll := st.evaluate_slo_burn_rates(t1 + slo_bucket_sec)
	assert math.abs(s_roll.rules[0].short_burn - 20.0) < 1e-6
	assert s_roll.rules[0].firing && s_roll.rules[1].firing && !s_roll.rules[2].firing
	// Absurd future clock skew (>30d) is ignored cleanly without poisoning max_seen_s.
	st.record_slo_outcome(t1 + 40 * 86400, true)
	assert st.slo_state.total_requests == 100
	prom_slo := render_slo_prometheus(&s_roll)
	assert prom_slo.contains('es_slo_burn_alert{window="1h_5m",severity="page"} 1\n')
	assert prom_slo.contains('es_slo_burn_alert{window="6h_30m",severity="page"} 1\n')
	assert prom_slo.contains('es_slo_heartbeat_stale ')

	// 2. Fixed-bucket ITL and queue-wait histograms reject NaN/Inf/negative/overflow sums.
	st.observe_latency_histograms(math.nan(), math.inf(1), -0.5)
	assert st.ttft_hist_count == 0 && st.itl_hist_count == 0 && st.queue_hist_count == 0
	st.observe_latency_histograms(0.08, 0.02, 0.004)
	assert st.ttft_hist_count == 1 && st.itl_hist_count == 1 && st.queue_hist_count == 1
	st.observe_latency_histograms(1e308, 1e308, 1e308)
	st.observe_latency_histograms(1e308, 1e308, 1e308)
	assert st.ttft_hist_count == 2 && math.is_finite(math.f64_from_bits(st.ttft_hist_sum_bits))
	prom_h := st.render_vllm_prometheus_histograms()
	assert prom_h.contains('es_itl_seconds_bucket{le="0.025"} 1\n')
	assert prom_h.contains('es_queue_wait_seconds_bucket{le="0.005"} 1\n')

	// 3. 2,000 cache-hit serve_cached_poll_resp calls stay strictly under 5 MiB (< 10 MiB target).
	cache := new_admin_poll_cache()
	key_fn := fn () u64 {
		return u64(0x55aa)
	}
	build_fn := fn () nhttp.Response {
		return infra.json_resp(.ok, '{"status":"ok","requests_total":123}')
	}
	warm := serve_cached_poll_resp(cache, poll_slot_metrics_json, true, key_fn, build_fn)
	assert warm.status_code == 200
	want_len_str := warm.body.len.str()
	gc_before := sys.read_host_gc_usage()
	for _ in 0 .. 2000 {
		r := serve_cached_poll_resp(cache, poll_slot_metrics_json, true, key_fn, build_fn)
		assert r.status_code == 200 && r.status_msg == 'OK' && r.http_version == '1.1'
		assert r.body.len == warm.body.len
	}
	gc_mid := sys.read_host_gc_usage()
	for _ in 0 .. 2000 {
		r := serve_cached_poll_resp(cache, poll_slot_metrics_json, true, key_fn, build_fn)
		assert (r.header.get(.content_type) or { '' }) == 'application/json'
		assert (r.header.get(.content_length) or { '' }) == want_len_str
	}
	gc_after := sys.read_host_gc_usage()
	delta_pure := if gc_mid.total_bytes >= gc_before.total_bytes {
		gc_mid.total_bytes - gc_before.total_bytes
	} else {
		u64(0)
	}
	delta_hdr := if gc_after.total_bytes >= gc_mid.total_bytes {
		gc_after.total_bytes - gc_mid.total_bytes
	} else {
		u64(0)
	}
	limit := u64(5) * 1024 * 1024
	eprintln('[poll_cache_unit] 2000 hits: pure=${delta_pure} B (${f64(delta_pure) / (1024.0 * 1024.0):.3f} MiB) with_hdr_get=${delta_hdr} B (${f64(delta_hdr) / (1024.0 * 1024.0):.3f} MiB)')
	$if gcboehm ? {
		assert delta_pure < limit, '2000 pure cached poll hits allocated ${delta_pure} bytes (limit ${limit})'
		assert delta_hdr < limit, '2000 cached poll hits with header.get allocated ${delta_hdr} bytes (limit ${limit})'
	} $else {
		assert warm.body.len > 0 && delta_pure == 0 && delta_hdr == 0
		eprintln('[poll_cache_unit] non-Boehm build: functional burst assertions passed (GC_get_heap_usage_safe unavailable)')
	}
}

fn test_host_rss_soft_trim_watermark_cooldown_and_zero_thrash() {
	gib := u64(1024 * 1024 * 1024)
	mib := u64(1024 * 1024)
	// Overflow-safe 3/8 watermark math (strictly below hard cap for threshold > 0).
	assert host_rss_soft_trim_watermark_bytes(0) == 0
	assert host_rss_soft_trim_watermark_bytes(8 * gib) == 3 * gib
	assert host_rss_soft_trim_watermark_bytes(768 * mib) == 288 * mib
	max_u := ~u64(0)
	wm_max := host_rss_soft_trim_watermark_bytes(max_u)
	assert wm_max < max_u && wm_max > max_u / 3

	// Watermark boundary (< vs >=) and hard-cap upper bound (> threshold handled by hard eviction).
	threshold := u64(8) * gib
	wm := host_rss_soft_trim_watermark_bytes(threshold)
	assert !should_run_host_rss_soft_trim_with_gc(wm - 1, threshold, 0, 0, 100_000, 0,
		host_rss_soft_trim_cooldown_ms)
	assert should_run_host_rss_soft_trim_with_gc(wm, threshold, 0, 0, 100_000, 0,
		host_rss_soft_trim_cooldown_ms)
	assert should_run_host_rss_soft_trim_with_gc(u64(4270) * mib, threshold, 0, 0, 100_000, 0,
		host_rss_soft_trim_cooldown_ms)
	assert should_run_host_rss_soft_trim_with_gc(threshold, threshold, 0, 0, 100_000, 0,
		host_rss_soft_trim_cooldown_ms)
	assert !should_run_host_rss_soft_trim_with_gc(threshold + 1, threshold, 0, 0, 100_000, 0,
		host_rss_soft_trim_cooldown_ms)
	assert !should_run_host_rss_soft_trim_with_gc(wm, 0, 0, 0, 100_000, 0,
		host_rss_soft_trim_cooldown_ms)

	// Cooldown gating, GC-heap delta below watermark (e.g. 3.99 GiB < 4.5 GiB on 12 GiB cap), and backward-clock guard.
	assert !should_run_host_rss_soft_trim_with_gc(wm, threshold, 0, 0,
		100_000 + host_rss_soft_trim_cooldown_ms - 1, 100_000, host_rss_soft_trim_cooldown_ms)
	assert should_run_host_rss_soft_trim_with_gc(wm, threshold, 0, 0,
		100_000 + host_rss_soft_trim_cooldown_ms, 100_000, host_rss_soft_trim_cooldown_ms)
	assert !should_run_host_rss_soft_trim_with_gc(wm, threshold, 0, 0, 99_999, 100_000,
		host_rss_soft_trim_cooldown_ms)
	cap_12g := u64(12) * gib
	rss_below_12g_wm := u64(4085) * mib // 3.99 GiB < 4.5 GiB (3/8 * 12 GiB)
	assert rss_below_12g_wm < host_rss_soft_trim_watermark_bytes(cap_12g)
	base_gc := u64(256) * mib
	assert !should_run_host_rss_soft_trim_with_gc(rss_below_12g_wm, cap_12g, base_gc, 0,
		100_000, 0, host_rss_soft_trim_cooldown_ms)
	assert !should_run_host_rss_soft_trim_with_gc(rss_below_12g_wm, cap_12g,
		base_gc + host_rss_soft_trim_gc_delta_bytes - 1, base_gc, 100_000, 0,
		host_rss_soft_trim_cooldown_ms)
	assert should_run_host_rss_soft_trim_with_gc(rss_below_12g_wm, cap_12g,
		base_gc + host_rss_soft_trim_gc_delta_bytes, base_gc, 100_000, 0,
		host_rss_soft_trim_cooldown_ms)
	assert !should_run_host_rss_soft_trim_with_gc(rss_below_12g_wm, cap_12g,
		base_gc + host_rss_soft_trim_gc_delta_bytes, base_gc,
		100_000 + host_rss_soft_trim_cooldown_ms - 1, 100_000, host_rss_soft_trim_cooldown_ms)
	assert !should_run_host_rss_soft_trim_with_gc(cap_12g + 1, cap_12g,
		base_gc + host_rss_soft_trim_gc_delta_bytes, base_gc, 200_000, 0,
		host_rss_soft_trim_cooldown_ms)

	// is_image_subsystem_idle checks active progress flag and non-blocking preproc_mu -> mu.
	assert is_image_subsystem_idle(unsafe { nil })
	mut img_idle := image_routes.ImageRoutesHandler{
		image_state: image_routes.new_image_server_state()
		image_ext:   &image_routes.ImageExtState{}
	}
	assert is_image_subsystem_idle(&img_idle)
	image_routes.set_image_gen_progress(mut img_idle, true, 1, 10, 5.0)
	assert !is_image_subsystem_idle(&img_idle)
	image_routes.set_image_gen_progress(mut img_idle, false, 0, 0, 0.0)
	assert is_image_subsystem_idle(&img_idle)
	img_idle.image_state.preproc_mu.@lock()
	assert !is_image_subsystem_idle(&img_idle)
	img_idle.image_state.preproc_mu.unlock()
	img_idle.image_state.mu.@lock()
	assert !is_image_subsystem_idle(&img_idle)
	img_idle.image_state.mu.unlock()
	assert is_image_subsystem_idle(&img_idle)

	// run_host_rss_soft_trim guards: nil (incl. with_lock_fn), stopping, non-idle, inner recheck busy.
	true_fn := fn () bool {
		return true
	}
	false_fn := fn () bool {
		return false
	}
	noop_lock := fn (work fn ()) {
		work()
	}
	before_live := sys.read_host_memory_breakdown()
	assert before_live.rss_bytes > 0 && before_live.rss_anon_bytes > 0
	assert run_host_rss_soft_trim(HostRssWatchdogDeps{}, before_live, wm, threshold, 0, 100_000, 0,
		host_rss_soft_trim_cooldown_ms).rollback_ms
	assert run_host_rss_soft_trim(HostRssWatchdogDeps{
		is_stopping_fn: false_fn
		is_idle_fn:     true_fn
	}, before_live, wm, threshold, 0, 100_000, 0, host_rss_soft_trim_cooldown_ms).rollback_ms
	assert run_host_rss_soft_trim(HostRssWatchdogDeps{
		is_stopping_fn: true_fn
		is_idle_fn:     true_fn
		with_lock_fn:   noop_lock
	}, before_live, wm, threshold, 0, 100_000, 0, host_rss_soft_trim_cooldown_ms).rollback_ms
	assert run_host_rss_soft_trim(HostRssWatchdogDeps{
		is_stopping_fn: false_fn
		is_idle_fn:     false_fn
		with_lock_fn:   noop_lock
	}, before_live, wm, threshold, 0, 100_000, 0, host_rss_soft_trim_cooldown_ms).rollback_ms
	mut idle_calls := [0]
	res_busy := run_host_rss_soft_trim(HostRssWatchdogDeps{
		is_stopping_fn: false_fn
		is_idle_fn:     fn [mut idle_calls] () bool {
			idle_calls[0]++
			return idle_calls[0] == 1
		}
		with_lock_fn:   noop_lock
	}, before_live, wm, threshold, 0, 100_000, 0, host_rss_soft_trim_cooldown_ms)
	assert res_busy.rollback_ms && !res_busy.did_trim

	// Below watermark does not acquire barrier or trim.
	mut locks := [0]
	deps_ok := HostRssWatchdogDeps{
		is_stopping_fn: false_fn
		is_idle_fn:     true_fn
		with_lock_fn:   fn [mut locks] (work fn ()) {
			locks[0]++
			work()
		}
	}
	res_low := run_host_rss_soft_trim(deps_ok, before_live, wm - 1, threshold, 0, 100_000, 0,
		host_rss_soft_trim_cooldown_ms)
	assert !res_low.did_trim && !res_low.rollback_ms && res_low.watermark_bytes == wm && locks[0] == 0

	// At watermark triggers trim once under barrier; repeated calls within cooldown are suppressed.
	res_trim := run_host_rss_soft_trim(deps_ok, before_live, wm, threshold, 0, 100_000, 0,
		host_rss_soft_trim_cooldown_ms)
	assert res_trim.did_trim && !res_trim.rollback_ms && res_trim.watermark_bytes == wm && locks[0] == 1
	assert res_trim.after.rss_bytes > 0 && res_trim.after.rss_anon_bytes > 0
	res_cool := run_host_rss_soft_trim(deps_ok, before_live, wm, threshold, 0,
		100_000 + host_rss_soft_trim_cooldown_ms - 1, 100_000, host_rss_soft_trim_cooldown_ms)
	assert !res_cool.did_trim && !res_cool.rollback_ms && locks[0] == 1
	res_again := run_host_rss_soft_trim(deps_ok, before_live, wm, threshold, 0,
		100_000 + host_rss_soft_trim_cooldown_ms, 100_000, host_rss_soft_trim_cooldown_ms)
	assert res_again.did_trim && !res_again.rollback_ms && locks[0] == 2
	// GC-delta trigger fires below watermark once growth >= 128 MiB past baseline.
	before_gc_jump := sys.HostMemoryBreakdown{
		rss_bytes:      before_live.rss_bytes
		rss_anon_bytes: wm - 1
		gc_heap_bytes:  base_gc + host_rss_soft_trim_gc_delta_bytes
	}
	res_gc_delta := run_host_rss_soft_trim(deps_ok, before_gc_jump, wm - 1, threshold, base_gc,
		100_000 + 2 * host_rss_soft_trim_cooldown_ms, 100_000 + host_rss_soft_trim_cooldown_ms,
		host_rss_soft_trim_cooldown_ms)
	assert res_gc_delta.did_trim && locks[0] == 3
}

fn test_route_labels_readonly_poll_and_cluster_hosts_json() {
	assert is_readonly_poll_path(.get, '/health')
	assert is_readonly_poll_path(.head, '/metrics')
	assert is_readonly_poll_path(.get, '/health/live')
	assert !is_readonly_poll_path(.post, '/health')
	assert !is_readonly_poll_path(.get, '/v1/chat/completions')

	assert canonical_trace_route_template('/v1/chat/completions') == '/v1/chat/completions'
	assert canonical_trace_route_template('/admin/hosts') == '/admin/hosts'
	assert canonical_trace_route_template('/admin/assets/app.css') == '/admin/assets/*'
	assert canonical_trace_route_template('/v1/models/qwen') == '/v1/models/:id'
	assert canonical_trace_route_template('/v1/cache/run/run42') == '/v1/cache/run/:id'
	assert canonical_trace_route_template('/slots/3') == '/slots/:id'
	assert canonical_trace_route_template('/v1/responses/resp9') == '/v1/responses/:id'
	assert canonical_trace_route_template('/v1/image/ops') == '/v1/image/*'
	assert canonical_trace_route_template('/v1/images/generations') == '/v1/images/*'
	assert canonical_trace_route_template('/sdapi/v1/txt2img') == '/sdapi/*'
	assert canonical_trace_route_template('/does/not/exist') == '/unmatched'

	assert fast_trace_route_label(.get, '/health') == 'GET /health'
	assert fast_trace_route_label(.get, '/metrics') == 'GET /metrics'
	assert fast_trace_route_label(.get, '/v1/telemetry') == 'GET /v1/telemetry'
	assert fast_trace_route_label(.get, '/v1/status') == 'GET /v1/status'
	assert fast_trace_route_label(.get, '/props') == 'GET /props'
	assert fast_trace_route_label(.get, '/api/expert-heat') == 'GET /api/expert-heat'
	assert fast_trace_route_label(.get, '/ready') == 'GET /ready'
	assert fast_trace_route_label(.get, '/health/ready') == 'GET /health/ready'
	assert fast_trace_route_label(.get, '/health/live') == 'GET /health/live'
	assert fast_trace_route_label(.get, '/health/startup') == 'GET /health/startup'
	assert fast_trace_route_label(.get, '/ping') == 'GET /ping'
	assert fast_trace_route_label(.post, '/health') == 'POST /health'
	assert fast_trace_route_label(.post, '/v1/models/qwen') == 'POST /v1/models/:id'
	assert fast_trace_route_label(.get, '/admin/assets/app.css') == 'GET /admin/assets/*'
	assert fast_trace_route_label(.get, '/does/not/exist') == 'GET /unmatched'

	assert parse_cluster_hosts_json('') == '{"hosts":[]}'
	assert parse_cluster_hosts_json('   ,  ') == '{"hosts":[]}'
	assert parse_cluster_hosts_json('[]') == '{"hosts":[]}'
	assert parse_cluster_hosts_json('ftp://bad.host,http://bad host,ok\nline=http://good.local,ok\rline=http://good.local') == '{"hosts":[]}'
	got := parse_cluster_hosts_json('gpu1=http://127.0.0.1:8889,https://example.org/api,=http://bare.local:9000,UP1=HTTP://up1.local,UP2=HTTPS://up2.local,a"b\\c=http://esc.local/q"x\\y')
	assert got == '{"hosts":[{"label":"gpu1","url":"http://127.0.0.1:8889"},{"label":"example.org","url":"https://example.org/api"},{"label":"http://bare.local:9000","url":"http://bare.local:9000"},{"label":"UP1","url":"HTTP://up1.local"},{"label":"UP2","url":"HTTPS://up2.local"},{"label":"a\\"b\\\\c","url":"http://esc.local/q\\"x\\\\y"}]}'
}

fn test_host_rss_emergency_and_shed_helpers() {
	gib := u64(1024 * 1024 * 1024)
	cg_16g := u64(16) * gib
	assert percent_of_u64(0, 88) == 0
	assert percent_of_u64(cg_16g, 0) == 0
	assert percent_of_u64(cg_16g, 100) == cg_16g
	assert percent_of_u64(cg_16g, 85) == (cg_16g / 100) * 85 + ((cg_16g % 100) * 85) / 100
	max_u := ~u64(0)
	p88 := percent_of_u64(max_u, 88)
	assert p88 < max_u && p88 > (max_u / 10) * 8

	// Emergency trigger: idle-only below 85% * cgroup_high, unlocked at >= 85% or PSI full_avg10 >= 5.0.
	em_lim := percent_of_u64(cg_16g, host_rss_emergency_cgroup_pct)
	psi_ok := sys.PsiPressure{
		full_avg10: 4.9
		available:  true
	}
	psi_hot := sys.PsiPressure{
		full_avg10: 5.0
		available:  true
	}
	assert !is_host_rss_emergency(em_lim - 1, cg_16g, psi_ok, true)
	assert is_host_rss_emergency(em_lim, cg_16g, psi_ok, true)
	assert !is_host_rss_emergency(em_lim - 1, 0, psi_hot, false)
	assert is_host_rss_emergency(em_lim - 1, 0, psi_hot, true)
	assert !is_host_rss_emergency(em_lim - 1, 0, sys.PsiPressure{
		full_avg10: 99.0
		available:  false
	}, true)

	// Route classification: only heavy LLM inference endpoints shed.
	for p in ['/v1/chat/completions', '/v1/completions', '/v1/messages', '/v1/messages/',
		'/v1/v1/messages', '/v1/v1/messages/', '/v1/responses'] {
		assert is_memory_shed_route(p), 'expected ${p} to be shed-eligible'
	}
	for p in ['/health', '/health/live', '/health/ready', '/health/startup', '/metrics', '/v1/status',
		'/v1/models', '/admin', '/admin/hosts', '/ping', '/ready'] {
		assert !is_memory_shed_route(p), 'expected ${p} to never shed'
	}
	shed_resp := build_memory_pressure_shed_resp()
	assert shed_resp.status_code == 503
	assert infra.header_get_opt(shed_resp.header, .retry_after) == '5'
	assert shed_resp.body == '{"error":{"type":"server_overloaded","code":"memory_pressure_high","message":"Server under memory pressure; retry shortly"}}'

	// Exponential emergency cooldown backoff (5s -> 15s -> 30s -> 60s cap) and post-reclaim shed guard.
	assert emergency_cooldown_ms_for_streak(0) == 5_000
	assert emergency_cooldown_ms_for_streak(1) == 15_000
	assert emergency_cooldown_ms_for_streak(2) == 30_000
	assert emergency_cooldown_ms_for_streak(3) == 60_000
	assert emergency_cooldown_ms_for_streak(10) == 60_000
	assert !should_shed_after_reclaim(100, 100, 0)
	assert !should_shed_after_reclaim(99, 99, 100)
	assert !should_shed_after_reclaim(120, 99, 100) // admit-after-reclaim
	assert should_shed_after_reclaim(120, 100, 100)
	assert should_shed_after_reclaim(120, 0, 100) // fail-closed on transient 0

	// Emergency eviction runs while !is_idle and NEVER invokes with_lock_fn (owner.run_barrier),
	// NEVER touches draft_windows, preserves image_files/tool_media, and clears only ephemeral caches.
	mut infra_st := &infra.ServerInfraState{
		resp_store: infra.new_response_state_store()
	}
	infra_st.resp_store.put(&infra.StoredResponse{
		id:         'resp-em-exp'
		created_at: time.now().unix() - infra.resp_store_default_ttl_sec - 10
		model:      'test'
		status:     'completed'
		stored:     true
	})
	mut ah := new_admin_handler(unsafe { nil }, unsafe { nil }, unsafe { nil }, unsafe { nil },
		unsafe { nil })
	ah.p3_state.image_files['img1'] = [u8(1), 2, 3]
	ah.p3_state.image_files_order << 'img1'
	ah.p3_state.image_files_bytes = 3
	ah.p3_state.tool_media['tm1'] = [u8(4), 5]
	ah.p3_state.learned_400_map['k400'] = ['v']
	ah.p3_state.learned_400_order << 'k400'
	mut dw := &scheduler.DraftWindowRuntime{
		mu:               sync.new_mutex()
		windows:          {
			1: [f32(1.0)]
		}
		prefix_snapshots: {
			'pf1': scheduler.DraftWindowSnapshot{}
		}
	}
	mut bm := infra.new_branch_readout_memo(16)
	bm.put(infra.Digest128{
		hi: 42
		lo: 1
	}, infra.BranchReadoutValue{
		payload:       'memo'
		input_tokens:  1
		output_tokens: 1
	})
	mut pt := kv_core.new_page_table(16, 4, false, false)
	pt.response_cache.entries[u64(7)] = contracts.ResponseCacheEntry{}
	mut web_ev_calls := [0]
	mut barrier_calls := [0]
	false_fn := fn () bool {
		return false
	}
	true_fn := fn () bool {
		return true
	}
	deps_stop := HostRssWatchdogDeps{
		is_stopping_fn: true_fn
		is_idle_fn:     false_fn
		with_lock_fn:   fn [mut barrier_calls] (work fn ()) {
			barrier_calls[0]++
			work()
		}
	}
	assert run_host_rss_emergency_eviction(deps_stop, em_lim, cg_16g, cg_16g, 0.0, true).rollback_ms
	assert barrier_calls[0] == 0

	deps_em := HostRssWatchdogDeps{
		admin_st:            &ah
		infra_st:            infra_st
		pt:                  &pt
		draft_windows:       dw
		branch_memo:         bm
		is_stopping_fn:      false_fn
		is_idle_fn:          false_fn
		with_lock_fn:        fn [mut barrier_calls] (work fn ()) {
			barrier_calls[0]++
			work()
		}
		evict_web_caches_fn: fn [mut web_ev_calls] () (int, int) {
			web_ev_calls[0]++
			return 1, 2
		}
	}
	// Cache-only tick (run_gc=false): evicts ephemeral caches, skips GC, preserves draft_windows/media.
	em_cache_only := run_host_rss_emergency_eviction(deps_em, em_lim, (cg_16g / 4) * 3, cg_16g,
		6.2, false)
	assert !em_cache_only.did_gc && !em_cache_only.rollback_ms
	assert barrier_calls[0] == 0
	assert web_ev_calls[0] == 1
	assert 'resp-em-exp' !in infra_st.resp_store.entries
	assert bm.stats().size == 0
	assert 'k400' !in ah.p3_state.learned_400_map
	assert 'img1' in ah.p3_state.image_files
	assert 'tm1' in ah.p3_state.tool_media
	assert 1 in dw.windows && 'pf1' in dw.prefix_snapshots
	assert u64(7) in pt.response_cache.entries

	// Direct evict_ephemeral_caches_only test + run_gc=true tick.
	ah.p3_state.learned_400_map['k401'] = ['v2']
	assert ah.p3_state.evict_ephemeral_caches_only() == 1
	assert 'k401' !in ah.p3_state.learned_400_map
	assert 'img1' in ah.p3_state.image_files && 'tm1' in ah.p3_state.tool_media
	ah.p3_state.learned_400_map['k402'] = ['v3']
	em_res := run_host_rss_emergency_eviction(deps_em, em_lim, (cg_16g / 4) * 3, cg_16g, 6.2, true)
	assert em_res.did_gc && !em_res.rollback_ms
	assert barrier_calls[0] == 0
	assert web_ev_calls[0] == 2
	assert 'k402' !in ah.p3_state.learned_400_map
	assert 'img1' in ah.p3_state.image_files && 'tm1' in ah.p3_state.tool_media
	assert 1 in dw.windows && 'pf1' in dw.prefix_snapshots
	assert u64(7) in pt.response_cache.entries
}
