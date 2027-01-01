// Scope: End-to-end HTTP router dispatch tests for POST /v1/extraction and POST /extraction.
// Targets: Handler.handle, router_dispatch, admin.is_memory_shed_route, P3CompatState.check_supervisor_inference_gate,
//          admin.fast_trace_route_label, and X-Request-Id telemetry correlation.
// Method: Exercises POST /v1/extraction, POST /extraction, POST /v1/extraction/, GET 405 + Allow: POST,
//         sleeping guest_guard_active_fn (503), lane_admission shed (429), and !has_llm_backend() (503).
module http

import config
import contracts
import kv.core as kv_core
import net.http as nhttp
import server.admin
import server.infra

fn ext_router_post(path string) nhttp.Request {
	return nhttp.Request{
		method: .post
		url:    path
		header: nhttp.new_header(key: .content_type, value: 'application/json')
		data:   '{"model":"clairic","state":"Order 77 paid 19.99","fields":{"order_id":{"type":"text"},"amount":{"type":"number","decimals":2}}}'
	}
}

fn new_ext_router_handler(with_llm bool) Handler {
	mut cs := config.new_config_store(config.RuntimeConfig{
		served_name: 'router-model'
		max_seq_len: 4096
		loop_passes: 1
	})
	mut pt := kv_core.new_page_table(16, 256, true, true)
	opts := if with_llm {
		ServerOptions{
			infer_fn: fn (_ []u32, _ contracts.SamplerParams, _ contracts.LoopDecision) InferenceResult {
				return InferenceResult{
					chunks:            ['{"order_id":"77","amount":19.99}']
					completion_tokens: 6
					finish_reason:     'stop'
				}
			}
		}
	} else {
		ServerOptions{}
	}
	return new_handler(mut cs, mut pt, opts)
}

fn test_extraction_router_dispatch_guards_and_admin_gates() {
	mut h := new_ext_router_handler(true)

	// Happy paths across canonical, alias, and trailing-slash routes + X-Request-Id monitor sync.
	for path in ['/v1/extraction', '/extraction', '/v1/extraction/'] {
		r := h.handle(ext_router_post(path))
		assert r.status_code == 200, 'expected 200 on ${path}, got ${r.status_code}: ${r.body}'
		assert r.body.contains('"order_id":"77"') && r.body.contains('"amount":19.99')
		rid := r.header.get_custom('X-Request-Id') or { '' }
		assert rid.starts_with('s1_')
		assert h.infra_st.api_monitor_json().contains(rid)
	}

	// Non-POST returns 405 with Allow: POST (even while guards would block POST).
	r_get := h.handle(nhttp.Request{
		method: .get
		url:    '/v1/extraction'
	})
	assert r_get.status_code == 405
	assert (r_get.header.get(.allow) or { '' }) == 'POST'

	// Sleeping guest guard blocks POST with 503 while GET stays 405.
	h.guest_guard_active_fn = fn () bool {
		return true
	}
	r_sleep := h.handle(ext_router_post('/v1/extraction'))
	assert r_sleep.status_code == 503 && r_sleep.body.contains('server_sleeping')
	assert h.handle(nhttp.Request{
		method: .get
		url:    '/v1/extraction'
	}).status_code == 405
	h.guest_guard_active_fn = unsafe { nil }

	// Saturated inference lane_admission sheds POST with 429 while GET stays 405.
	mut la := infra.new_lane_admission_controller()
	la.configure_lane('inference', 1, true)
	held := la.admit('inference', 2) or { panic('expected lane admission slot') }
	h.infra_st.lane_admission = la
	r_shed := h.handle(ext_router_post('/extraction'))
	assert r_shed.status_code == 429 && r_shed.body.contains('lane_admission_shed')
	assert h.handle(nhttp.Request{
		method: .get
		url:    '/extraction'
	}).status_code == 405
	mut held_mut := held
	la.release(mut held_mut)
	h.infra_st.lane_admission = unsafe { nil }

	// Missing LLM backend returns 503 llm_backend_unavailable on POST.
	mut h_no_llm := new_ext_router_handler(false)
	r_no_llm := h_no_llm.handle(ext_router_post('/v1/extraction'))
	assert r_no_llm.status_code == 503 && r_no_llm.body.contains('llm_backend_unavailable')

	// Admin gates and canonical trace labels cover extraction and decision/systemone routes.
	for p in ['/v1/decisions', '/v1/systemone', '/evaluate', '/v1/extraction', '/extraction'] {
		assert admin.is_memory_shed_route(p), 'expected ${p} in is_memory_shed_route'
		assert admin.fast_trace_route_label(.post, p) == 'POST ${p}'
	}
	mut p3 := admin.new_p3_compat_state()
	p3.supervisor.paused = true
	for p in ['/v1/decisions', '/v1/systemone', '/evaluate', '/v1/extraction', '/extraction'] {
		sup := p3.check_supervisor_inference_gate(p) or {
			panic('expected supervisor gate on ${p}')
		}
		assert sup.status_code == 503
	}
	assert format_capture_diag(&JobCapture{}) == 'kv_prefix_preserved=true adaptive_tier=0 adaptive_promotions=0'
	assert format_capture_diag(&JobCapture{
		kv_prefix_preserved: false
		adaptive_tier:       2
		adaptive_promotions: 3
	}) == 'kv_prefix_preserved=false adaptive_tier=2 adaptive_promotions=3'
}
