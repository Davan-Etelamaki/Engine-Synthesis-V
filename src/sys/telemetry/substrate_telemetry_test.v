// Scope: Pure-V telemetry, API monitor redaction, hardware fit, and alert hub checks.
// Targets: ApiMonitorRing, sanitize_monitor_headers, TelemetryHub, OtlpSpan, ExpertHeatmap,
//          compute_power_efficiency, fold_stack_samples, UsageLedger, predict_hardware_fit,
//          autotune_runtime_knobs, run_operator_doctor, probe_host_ram_gib, probe_nvme_free_gib.
// Invariants: secrets are redacted from ring records, alert ring stays bounded, OTLP/power math holds,
//             and invalid inputs fail closed.
module telemetry

import math
import os

fn test_telemetry_api_monitor_hub_otlp_and_fit() {
	mut ring := new_api_monitor_ring(2)
	ring.record(ApiMonitorRecord{
		request_id: 's1'
		method:     'POST'
		path:       '/v1/chat/completions'
		status:     200
		headers:    {
			'Authorization': 'Bearer secret-xyz'
			'X-Api-Key':     'key-123'
			'Accept':        'application/json'
		}
	})
	assert ring.records[0].headers['Authorization'] == '[REDACTED]'
	assert ring.records[0].headers['X-Api-Key'] == '[REDACTED]'
	assert ring.records[0].headers['Accept'] == 'application/json'
	assert ring.to_json().contains('"request_id"') || ring.to_json().contains('"id":"s1"')
	assert !ring.to_json().contains('secret-xyz')

	mut hub := new_telemetry_hub(8, [
		AlertRule{
			name:       'hot'
			metric:     'gpu_temp_c'
			threshold:  80.0
			cooldown_s: 60
		},
	])
	assert hub.ingest(NodeTelemetrySample{ node_id: 'n1', ts_unix: 100, gpu_temp_c: 85 }).len == 1
	assert hub.ingest(NodeTelemetrySample{ node_id: 'n1', ts_unix: 120, gpu_temp_c: 86 }).len == 0
	assert hub.replay_node('n1', 110).len == 1

	otlp := format_otlp_json_batch([
		OtlpSpan{
			trace_id:      '4bf92f3577b34da6a3ce929d0e0e4736'
			span_id:       '00f067aa0ba902b7'
			name:          's'
			start_unix_ns: 1
			end_unix_ns:   2
		},
	], 'esv') or { panic(err) }
	assert otlp.contains('"resourceSpans"')
	if _ := format_otlp_json_batch([
		OtlpSpan{
			trace_id:      '00000000000000000000000000000000'
			span_id:       '00f067aa0ba902b7'
			name:          'bad'
			start_unix_ns: 1
			end_unix_ns:   2
		},
	], 'esv') {
		assert false, 'all-zero trace_id must be rejected'
	}

	pwr := compute_power_efficiency(PowerSample{ nvml_gpu_watts: 200.0, rapl_pkg_watts: 50.0 }, 50.0)
	assert math.abs(pwr.joules_per_tok * pwr.tok_per_watt - 1.0) < 1e-9

	mut hm := new_expert_heatmap(1, 2)
	assert hm.record_route(0, 0, 10) && hm.record_route(0, 1, 10)
	assert !hm.record_route(5, 0, 1)
	assert math.abs(hm.layer_entropy_norm(0) - 1.0) < 1e-9
	assert math.abs(hm.layer_imbalance_ratio(0) - 1.0) < 1e-9
	assert fold_stack_samples([StackFrameSample{ frames: ['a', 'b'], weight: 4 }])['a;b'] == 4
	assert generate_grafana_dashboard_json('esv').contains('es_decode_tps')

	fit := predict_hardware_fit(ModelFitSpec{ params_b: 35.0, active_params_b: 3.0 }, 95.6, 1792.0, 2.0)
	assert fit.fits && fit.verdict == 'FIT_OK'
	fit_oom := predict_hardware_fit(ModelFitSpec{ params_b: 35.0 }, 8.0, 500.0, 1.0)
	assert !fit_oom.fits && fit_oom.verdict == 'OOM_RISK'
	rec := autotune_runtime_knobs(ModelFitSpec{ params_b: 35.0, active_params_b: 3.0 }, HostCapabilities{}, 1792.0)
	assert rec.kv_codec == 'nvfp4'
	assert run_operator_doctor(HostCapabilities{}, '', 8888).overall_ok
	assert !run_operator_doctor(HostCapabilities{ vram_gib: 2.0 }, '/nonexistent/esv/dir', 99999).overall_ok

	tmp_dir := os.join_path(os.temp_dir(), 'es_tel_usage_${os.getpid()}')
	os.mkdir_all(tmp_dir) or { panic(err) }
	defer {
		os.rmdir_all(tmp_dir) or {}
	}
	usage_path := os.join_path(tmp_dir, 'usage.json')
	persist_usage_json(usage_path, UsageLedger{
		prompt_tokens:     12
		completion_tokens: 34
		cached_tokens:     5
		requests:          2
		uptime_s:          99
	}) or { panic(err) }
	loaded := load_usage_json(usage_path) or { panic(err) }
	assert loaded.prompt_tokens == 12 && loaded.completion_tokens == 34 && loaded.requests == 2

	assert check_volume_ready(tmp_dir)
	assert !check_volume_ready(os.join_path(tmp_dir, 'missing'))
	assert probe_nvme_free_gib(tmp_dir) > 0.0
}

fn test_telemetry_hub_alerts_bounded_across_1500_events() {
	mut hub := new_telemetry_hub(64, [
		AlertRule{
			name:       'hot'
			metric:     'gpu_temp_c'
			threshold:  80.0
			cooldown_s: 1
		},
	])
	total := 1600
	for i in 0 .. total {
		fired := hub.ingest(NodeTelemetrySample{
			node_id:    'n1'
			ts_unix:    i64(i * 2 + 10)
			gpu_temp_c: 90
		})
		assert fired.len == 1
		assert hub.alerts.len <= telemetry_hub_default_max_alerts
	}
	assert hub.alerts.len == telemetry_hub_default_max_alerts
	assert hub.alerts[0].ts_unix == i64((total - telemetry_hub_default_max_alerts) * 2 + 10)
	assert hub.alerts[hub.alerts.len - 1].ts_unix == i64((total - 1) * 2 + 10)
}

fn test_api_monitor_and_telemetry_hub_copy_share_mutex() {
	mut r_def := ApiMonitorRing{}
	assert r_def.mu != unsafe { nil }
	mut h_def := TelemetryHub{}
	assert h_def.mu != unsafe { nil }

	mut r1 := new_api_monitor_ring(4)
	mut r2 := r1
	assert r1.mu != unsafe { nil }
	assert voidptr(r1.mu) == voidptr(r2.mu)
	r1.record(ApiMonitorRecord{
		request_id: 'm1'
		method:     'GET'
		path:       '/health'
		status:     200
	})
	rt := spawn fn (mut r ApiMonitorRing) {
		for i in 0 .. 50 {
			r.record(ApiMonitorRecord{
				request_id: 'r${i}'
				method:     'GET'
				path:       '/health'
				status:     200
			})
		}
	}(mut r2)
	rt.wait()
	assert r2.to_json().contains('"dropped":46')

	mut h1 := new_telemetry_hub(8, [
		AlertRule{
			name:       'hot'
			metric:     'gpu_temp_c'
			threshold:  80.0
			cooldown_s: 1
		},
	])
	mut h2 := h1
	assert h1.mu != unsafe { nil }
	assert voidptr(h1.mu) == voidptr(h2.mu)
	ht1 := spawn fn (mut h TelemetryHub) {
		for i in 0 .. 50 {
			_ = h.ingest(NodeTelemetrySample{
				node_id:    'n1_${i}'
				ts_unix:    i64(i * 2 + 1)
				gpu_temp_c: 90
			})
		}
	}(mut h1)
	ht2 := spawn fn (mut h TelemetryHub) {
		for i in 0 .. 50 {
			_ = h.ingest(NodeTelemetrySample{
				node_id:    'n2_${i}'
				ts_unix:    i64(i * 2 + 1)
				gpu_temp_c: 90
			})
		}
	}(mut h2)
	ht1.wait()
	ht2.wait()
	assert h1.last_fired.len == 100
	assert h2.last_fired.len == 100
}
