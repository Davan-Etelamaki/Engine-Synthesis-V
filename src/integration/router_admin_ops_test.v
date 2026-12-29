// Direct unit tests for server router_admin_ops endpoints: /metrics (Prometheus & JSON
// with es_eager_fallback), /v1/snapshots lifecycle, /v1/cache/memory, /slots, and /v1/telemetry.
// Exercises method guards, JSON parsing, error codes, and gauge parity without heavy suites.
module integration

import config
import json2
import kv.core
import net.http
import server.http as srv_http
import server.infra

fn rao_new_handler() (&config.ConfigStore, srv_http.Handler) {
	mut cs := config.new_config_store(config.RuntimeConfig{
		served_name: 'router-admin-ops-test'
	})
	mut pt := core.new_page_table(16, 256, true, true)
	h := srv_http.new_handler(mut cs, mut pt, srv_http.ServerOptions{})
	return cs, h
}

fn rao_req(method http.Method, url string, body string) http.Request {
	mut hdr := http.new_header(key: .content_type, value: 'application/json')
	return http.Request{
		method: method
		url:    url
		header: hdr
		data:   body
	}
}

fn test_router_admin_ops_metrics_prometheus_and_json_eager_fallback() {
	_, mut h := rao_new_handler()
	defer { h.close_resources() }

	// 1. Prometheus text format must include es_eager_fallback 0 and core counters.
	r_prom := h.handle(rao_req(.get, '/metrics', ''))
	assert r_prom.status_code == 200
	assert r_prom.body.contains('es_eager_fallback 0\n')
	assert r_prom.body.contains('es_wiring_alarms_total 0\n')
	assert r_prom.body.contains('es_xpool_pages ')

	// 2. JSON format via query param must include eager_fallback=false.
	r_json := h.handle(rao_req(.get, '/metrics?format=json', ''))
	assert r_json.status_code == 200
	obj := infra.decode_json_object(r_json.body) or { panic('metrics json decode failed: ${err}') }
	assert (obj['eager_fallback'] or { json2.Any(true) }).bool() == false
	assert (obj['wiring_alarms_total'] or { json2.Any(-1) }).int() == 0

	// 3. JSON format via Accept header also works.
	mut req_accept := rao_req(.get, '/metrics', '')
	req_accept.header.add(.accept, 'application/json')
	r_acc := h.handle(req_accept)
	assert r_acc.status_code == 200
	assert r_acc.body.contains('"eager_fallback":false')
}

fn test_router_admin_ops_snapshots_lifecycle_and_validation() {
	_, mut h := rao_new_handler()
	defer { h.close_resources() }

	// Invalid JSON body -> 400.
	r_bad := h.handle(rao_req(.post, '/v1/snapshots', '{not-json'))
	assert r_bad.status_code == 400

	// Out-of-range page_id -> 400.
	r_oob := h.handle(rao_req(.post, '/v1/snapshots', '{"page_ids":[9999]}'))
	assert r_oob.status_code == 400

	// Create valid snapshot -> 200.
	r_create := h.handle(rao_req(.post, '/v1/snapshots', '{"page_ids":[0,1],"num_toks":128}'))
	assert r_create.status_code == 200
	created := infra.decode_json_object(r_create.body) or { panic('snapshot create json: ${err}') }
	sid := (created['snapshot_id'] or { json2.Any(-1) }).int()
	assert sid >= 0
	assert (created['page_count'] or { json2.Any(-1) }).int() >= 0
	assert (created['active_snapshots'] or { json2.Any(0) }).int() == 1

	// GET lists active snapshots.
	r_list := h.handle(rao_req(.get, '/v1/snapshots', ''))
	assert r_list.status_code == 200
	assert r_list.body.contains('"id":${sid}')

	// DELETE missing snapshot -> 404.
	r_miss := h.handle(rao_req(.delete, '/v1/snapshots?snapshot_id=999999', ''))
	assert r_miss.status_code == 404

	// DELETE created snapshot -> 200 and active_snapshots drops to 0.
	r_del := h.handle(rao_req(.delete, '/v1/snapshots?snapshot_id=${sid}', ''))
	assert r_del.status_code == 200
	assert r_del.body.contains('"active_snapshots":0')

	// Unsupported method -> 405.
	r_put := h.handle(rao_req(.put, '/v1/snapshots', ''))
	assert r_put.status_code == 405
}

fn test_router_admin_ops_cache_memory_slots_and_telemetry() {
	_, mut h := rao_new_handler()
	defer { h.close_resources() }

	r_mem := h.handle(rao_req(.get, '/v1/cache/memory', ''))
	assert r_mem.status_code == 200
	assert r_mem.body.contains('"vram_pages_total":16')

	r_slots := h.handle(rao_req(.get, '/slots', ''))
	assert r_slots.status_code == 200

	r_tel := h.handle(rao_req(.get, '/v1/telemetry', ''))
	assert r_tel.status_code == 200
	assert r_tel.body.contains('"served_name":"router-admin-ops-test"')
	assert r_tel.body.contains('"kv_tiers"')

	// Unwired KV import fails closed with 501 unsupported_operation.
	r_imp := h.handle(rao_req(.post, '/v1/kv/import', '{"snapshot_id":1,"page_hashes":["0000000000000001"]}'))
	assert r_imp.status_code == 501
	assert r_imp.body.contains('unsupported_operation')
}

fn test_router_admin_ops_metrics_lockfree_snapshot_propagation() {
	_, mut h := rao_new_handler()
	defer { h.close_resources() }
	h.metrics.mu.@lock()
	h.metrics.requests_total = 7
	h.metrics.prompt_tokens_total = 120
	h.metrics.completion_tokens_total = 64
	h.metrics.decode_ms_sum = 2000.0
	h.metrics.ttft_ms_sum = 350.0
	h.metrics.ttft_samples = 7
	h.metrics.dflash_drafts_total = 19
	h.metrics.publish_snapshot_locked()
	h.metrics.mu.unlock()

	snap := h.metrics.read_snapshot()
	assert snap.requests_total == 7
	assert snap.dflash_drafts_total == 19
	assert snap.prompt_tokens_total == 120
	assert snap.completion_tokens_total == 64

	r_json := h.handle(rao_req(.get, '/metrics?format=json', ''))
	assert r_json.status_code == 200
	obj := infra.decode_json_object(r_json.body) or { panic('metrics json decode failed: ${err}') }
	assert (obj['requests_total'] or { json2.Any(0) }).int() == 7
	assert (obj['dflash_drafts_total'] or { json2.Any(0) }).int() == 19
	assert (obj['tok_per_sec'] or { json2.Any(0.0) }).f64() > 31.9
	assert (obj['ttft_ms'] or { json2.Any(0.0) }).f64() > 49.9

	r_prom := h.handle(rao_req(.get, '/metrics', ''))
	assert r_prom.status_code == 200
	assert r_prom.body.contains('es_dflash_drafts_total 19\n')
	assert r_prom.body.contains('es_tok_per_sec 32.000\n')
}
