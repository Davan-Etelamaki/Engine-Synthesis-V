// Scope: Real Handler.handle() coverage for 37 previously untested HTTP routes.
// Targets: core router_dispatch, compat_routes /api/hf/search, and all 9 runtime_integrations routes.
// Invariants: real status codes, JSON shapes, 400/404/405/auth negative controls, and auth discrepancy checks.
// No live GPU required; uses InferenceHook where completion generation is invoked.
// Every assertion verifies exact response fields without mocking the dispatcher.
module integration

import cognition.policy
import config
import json2
import kv.core
import net
import net.http
import server.http as shttp
import server.infra
import server.security

fn arc_new_handler(infer ?shttp.InferenceHook) (&config.ConfigStore, shttp.Handler) {
	mut cs := config.new_config_store(config.RuntimeConfig{
		served_name:       'arc-test-model'
		max_seq_len:       4096
		chunk_size:        1024
		shared_chunk_size: 512
		page_size:         256
	})
	mut pt := core.new_page_table(32, 256, true, true)
	h := shttp.new_handler(mut cs, mut pt, shttp.ServerOptions{
		infer_fn: infer
	})
	return cs, h
}

fn arc_new_authed_handler(api_key string) (&config.ConfigStore, shttp.Handler) {
	mut cs := config.new_config_store(config.RuntimeConfig{
		served_name:       'arc-auth-model'
		api_key:           api_key
		max_seq_len:       4096
		chunk_size:        1024
		shared_chunk_size: 512
		page_size:         256
	})
	mut pt := core.new_page_table(32, 256, true, true)
	h := shttp.new_handler(mut cs, mut pt, shttp.ServerOptions{
		dry_run: true
	})
	return cs, h
}

fn arc_req(method http.Method, url string, body string) http.Request {
	mut hdr := http.new_header()
	if body.len > 0 {
		hdr.set(.content_type, 'application/json')
	}
	return http.Request{
		method: method
		url:    url
		header: hdr
		data:   body
	}
}

fn arc_req_key(method http.Method, url string, api_key string, body string) http.Request {
	mut hdr := http.new_header()
	if body.len > 0 {
		hdr.set(.content_type, 'application/json')
	}
	if api_key.len > 0 {
		hdr.set(.authorization, 'Bearer ${api_key}')
	}
	return http.Request{
		method: method
		url:    url
		header: hdr
		data:   body
	}
}

fn arc_json(resp http.Response) map[string]json2.Any {
	return infra.decode_json_object(resp.body) or {
		panic('expected valid JSON body (status=${resp.status_code}): ${err}; body=${resp.body}')
	}
}

fn arc_mock_infer(_p []u32, _params policy.SamplerParams, _ld policy.LoopDecision) shttp.InferenceResult {
	return shttp.InferenceResult{
		chunks:            ['Compact summary text']
		completion_tokens: 3
		finish_reason:     'stop'
	}
}

// ===== Group A1: Health, Readiness, Status & Auth Discrepancy =====

fn test_group_a_ping_ready_health_ready_and_auth_discrepancy() {
	// Ready handler (with infer_fn -> decode_ready=true)
	_, mut h := arc_new_handler(arc_mock_infer)

	r_ping := h.handle(arc_req(.get, '/ping', ''))
	assert r_ping.status_code == 200
	mp := arc_json(r_ping)
	assert (mp['status'] or { json2.Any('') }).str() == 'ok'
	assert (mp['phase'] or { json2.Any('') }).str() == 'liveness'
	assert (mp['prefill_ready'] or { json2.Any(false) }).bool() == true
	assert (mp['decode_ready'] or { json2.Any(false) }).bool() == true

	r_ping_head := h.handle(arc_req(.head, '/ping', ''))
	assert r_ping_head.status_code == 200

	r_ping_405 := h.handle(arc_req(.post, '/ping', ''))
	assert r_ping_405.status_code == 405

	r_ready := h.handle(arc_req(.get, '/ready', ''))
	assert r_ready.status_code == 200
	mr := arc_json(r_ready)
	assert (mr['status'] or { json2.Any('') }).str() == 'ok'
	assert (mr['phase'] or { json2.Any('') }).str() == 'readiness'
	assert (mr['decode_ready'] or { json2.Any(false) }).bool() == true
	assert (mr['served_name'] or { json2.Any('') }).str() == 'arc-test-model'

	r_hready := h.handle(arc_req(.get, '/health/ready', ''))
	assert r_hready.status_code == 200
	mhr := arc_json(r_hready)
	assert (mhr['status'] or { json2.Any('') }).str() == 'ok'
	assert (mhr['decode_ready'] or { json2.Any(false) }).bool() == true

	r_hready_405 := h.handle(arc_req(.post, '/health/ready', ''))
	assert r_hready_405.status_code == 405

	// Not-ready handler (no backend -> decode_ready=false -> 503 on /ready and /health/ready, 200 on /ping)
	_, mut h_unready := arc_new_handler(none)
	r_ping_nr := h_unready.handle(arc_req(.get, '/ping', ''))
	assert r_ping_nr.status_code == 200
	assert (arc_json(r_ping_nr)['decode_ready'] or { json2.Any(true) }).bool() == false

	r_ready_503 := h_unready.handle(arc_req(.get, '/ready', ''))
	assert r_ready_503.status_code == 503
	assert (arc_json(r_ready_503)['status'] or { json2.Any('') }).str() == 'not_ready'

	r_hready_503 := h_unready.handle(arc_req(.get, '/health/ready', ''))
	assert r_hready_503.status_code == 503
	assert (arc_json(r_hready_503)['status'] or { json2.Any('') }).str() == 'not_ready'

	// Auth parity between check_scoped_auth and legacy check_auth when api_key is set:
	// both exempt GET/HEAD on /health, /ping, /ready, /health/ready, /health/live, and /health/startup.
	_, mut h_auth := arc_new_authed_handler('secret-arc-key')
	for p in ['/health', '/ping', '/ready', '/health/ready', '/health/live', '/health/startup'] {
		assert h_auth.handle(arc_req(.get, p, '')).status_code == 200
		assert h_auth.handle(arc_req(.head, p, '')).status_code == 200
		assert h_auth.check_auth(arc_req(.get, p, ''), p) == true
		assert h_auth.check_auth(arc_req(.head, p, ''), p) == true
		assert h_auth.check_auth(arc_req(.post, p, ''), p) == false
	}
	// Protected route still rejects without key and succeeds with key:
	assert h_auth.handle(arc_req(.get, '/api/status', '')).status_code == 401
	assert h_auth.handle(arc_req_key(.get, '/api/status', 'secret-arc-key', '')).status_code == 200
}

fn test_group_a_api_status_props_and_v1_status() {
	_, mut h := arc_new_handler(arc_mock_infer)

	r_status := h.handle(arc_req(.get, '/api/status', ''))
	assert r_status.status_code == 200
	ms := arc_json(r_status)
	assert (ms['status'] or { json2.Any('') }).str() == 'ok'
	assert (ms['served_name'] or { json2.Any('') }).str() == 'arc-test-model'
	assert (ms['version'] or { json2.Any('') }).str().trim_space().len > 0
	assert (ms['active_jobs'] or { json2.Any(-1) }).int() == 0
	assert h.handle(arc_req(.post, '/api/status', '')).status_code == 405

	for route in ['/props', '/v1/status'] {
		rp := h.handle(arc_req(.get, route, ''))
		assert rp.status_code == 200
		mp := arc_json(rp)
		assert (mp['status'] or { json2.Any('') }).str() == 'ok'
		assert (mp['served_name'] or { json2.Any('') }).str() == 'arc-test-model'
		assert (mp['model'] or { json2.Any('') }).str() == 'arc-test-model'
		assert (mp['kv_pages_total'] or { json2.Any(0) }).int() == 32
		assert (mp['page_size'] or { json2.Any(0) }).int() == 256
		assert h.handle(arc_req(.post, route, '')).status_code == 405
	}
}

// ===== Group A2: Consensus, Responses Compact, Count Tokens, Detokenize, Template =====

fn test_group_a_consensus_select() {
	_, mut h := arc_new_handler(arc_mock_infer)
	body := '{"metric":"f1","candidates":[{"index":0,"text":"answer alpha beta","finish_reason":"stop","logprob_sum":-1.0},{"index":1,"text":"answer alpha beta","finish_reason":"stop","logprob_sum":-0.5},{"index":2,"text":"completely different","finish_reason":"stop","logprob_sum":-2.0}]}'
	r := h.handle(arc_req(.post, '/v1/consensus/select', body))
	assert r.status_code == 200
	m := arc_json(r)
	assert (m['ok'] or { json2.Any(false) }).bool() == true
	assert (m['selected_text'] or { json2.Any('') }).str() == 'answer alpha beta'
	assert (m['checked_candidates'] or { json2.Any(0) }).int() == 3
	assert (m['resolution_path'] or { json2.Any('') }).str().trim_space().len > 0
	assert (m['canonical_fingerprint'] or { json2.Any('') }).str().trim_space().len > 0

	// Error / method cases
	assert h.handle(arc_req(.get, '/v1/consensus/select', '')).status_code == 405
	assert h.handle(arc_req(.post, '/v1/consensus/select', '{bad')).status_code == 400
	assert h.handle(arc_req(.post, '/v1/consensus/select', '{"candidates":[]}')).status_code == 400
	assert h.handle(arc_req(.post, '/v1/consensus/select', '{}')).status_code == 400
	assert h.handle(arc_req(.post, '/v1/consensus/select', '{"threshold":1.5,"candidates":[{"text":"a"}]}')).status_code == 400
}

fn test_group_a_consensus_select_lexical_consensus_unanimous_vs_divergent() {
	_, mut h := arc_new_handler(arc_mock_infer)

	// Unanimous candidates (canonical normalization merges case/quotes/trailing punct)
	unanimous_body := '{"threshold":0.25,"candidates":[{"index":0,"text":"Answer Alpha.","finish_reason":"stop"},{"index":1,"text":"  answer alpha  ","finish_reason":"stop"},{"index":2,"text":"\\"answer alpha!\\"","finish_reason":"stop"}]}'
	ru := h.handle(arc_req(.post, '/v1/consensus/select', unanimous_body))
	assert ru.status_code == 200
	mu := arc_json(ru)
	lex_u_any := mu['lexical_consensus'] or { panic('missing lexical_consensus in unanimous response') }
	assert lex_u_any is map[string]json2.Any
	lex_u := lex_u_any.as_map()
	assert (lex_u['sample_count'] or { json2.Any(0) }).int() == 3
	assert (lex_u['cluster_count'] or { json2.Any(0) }).int() == 1
	assert (lex_u['modal_dominance'] or { json2.Any(-1.0) }).f64() == 1.0
	assert (lex_u['normalized_entropy'] or { json2.Any(-1.0) }).f64() == 0.0
	assert (lex_u['risk_score'] or { json2.Any(-1.0) }).f64() == 0.0
	assert (lex_u['uncertain'] or { json2.Any(true) }).bool() == false
	assert (lex_u['winning_text'] or { json2.Any('') }).str() == 'Answer Alpha.'

	// Maximally divergent candidates (3 distinct clusters -> dominance=1/3, entropy=1.0, risk=5/6)
	divergent_body := '{"threshold":0.5,"candidates":[{"index":0,"text":"alpha","finish_reason":"stop"},{"index":1,"text":"beta","finish_reason":"stop"},{"index":2,"text":"gamma","finish_reason":"stop"}]}'
	rd := h.handle(arc_req(.post, '/v1/consensus/select', divergent_body))
	assert rd.status_code == 200
	md := arc_json(rd)
	lex_d_any := md['lexical_consensus'] or { panic('missing lexical_consensus in divergent response') }
	assert lex_d_any is map[string]json2.Any
	lex_d := lex_d_any.as_map()
	assert (lex_d['sample_count'] or { json2.Any(0) }).int() == 3
	assert (lex_d['cluster_count'] or { json2.Any(0) }).int() == 3
	dom_d := (lex_d['modal_dominance'] or { json2.Any(-1.0) }).f64()
	ent_d := (lex_d['normalized_entropy'] or { json2.Any(-1.0) }).f64()
	risk_d := (lex_d['risk_score'] or { json2.Any(-1.0) }).f64()
	assert dom_d > 0.3333 && dom_d < 0.3334
	assert ent_d == 1.0
	assert risk_d > 0.8333 && risk_d < 0.8334
	assert (lex_d['uncertain'] or { json2.Any(false) }).bool() == true
	assert (lex_d['winning_text'] or { json2.Any('') }).str() == 'alpha'
}

fn test_group_a_responses_compact_and_anthropic_count_tokens() {
	_, mut h := arc_new_handler(arc_mock_infer)

	r_cmp := h.handle(arc_req(.post, '/v1/responses/compact', '{"model":"arc-test-model","input":"Summarize our deployment plan."}'))
	assert r_cmp.status_code == 200
	mc := arc_json(r_cmp)
	assert (mc['object'] or { json2.Any('') }).str() == 'response.compaction'
	out_arr := (mc['output'] or { panic('missing output') }).as_array()
	assert out_arr.len == 1
	out0 := out_arr[0].as_map()
	assert (out0['type'] or { json2.Any('') }).str() == 'compaction'
	assert (out0['encrypted_content'] or { json2.Any('') }).str().len > 0
	usage_any := mc['usage'] or { panic('missing usage') }
	assert usage_any is map[string]json2.Any
	usage_map := usage_any.as_map()
	assert (usage_map['input_tokens'] or { json2.Any(-1) }).int() >= 0

	assert h.handle(arc_req(.get, '/v1/responses/compact', '')).status_code == 405
	assert h.handle(arc_req(.post, '/v1/responses/compact', '{bad')).status_code == 400

	r_ct := h.handle(arc_req(.post, '/v1/v1/messages/count_tokens', '{"model":"arc-test-model","messages":[{"role":"user","content":"Hello world"}]}'))
	assert r_ct.status_code == 200
	mct := arc_json(r_ct)
	assert (mct['input_tokens'] or { json2.Any(0) }).int() > 0

	assert h.handle(arc_req(.get, '/v1/v1/messages/count_tokens', '')).status_code == 405
	assert h.handle(arc_req(.post, '/v1/v1/messages/count_tokens', '{bad')).status_code == 400
	assert h.handle(arc_req(.post, '/v1/v1/messages/count_tokens', '{"model":"arc-test-model","messages":[]}')).status_code == 400
}

fn test_group_a_detokenize_and_apply_template() {
	_, mut h := arc_new_handler(arc_mock_infer)

	for route in ['/detokenize', '/v1/detokenize'] {
		r := h.handle(arc_req(.post, route, '{"tokens":[1,2,3]}'))
		assert r.status_code == 200
		m := arc_json(r)
		text_any := m['text'] or { panic('missing text') }
		assert text_any is string
		assert text_any.str() == ''
		assert h.handle(arc_req(.get, route, '')).status_code == 405
		assert h.handle(arc_req(.post, route, '{bad')).status_code == 400
	}

	for route in ['/apply-template', '/v1/apply-template'] {
		r := h.handle(arc_req(.post, route, '{"messages":[{"role":"user","content":"Ping template"}],"enable_thinking":false}'))
		assert r.status_code == 200
		m := arc_json(r)
		prompt := (m['prompt'] or { json2.Any('') }).str()
		assert prompt.contains('Ping template')
		assert h.handle(arc_req(.get, route, '')).status_code == 405
		assert h.handle(arc_req(.post, route, '{bad')).status_code == 400
	}
}

// ===== Group A3: Snapshots, KV Import/Pivot, Compact, Cache & Hibernate =====

fn test_group_a_snapshots_and_kv_import_pivot() {
	_, mut h := arc_new_handler(arc_mock_infer)

	// Empty GET
	r_get0 := h.handle(arc_req(.get, '/v1/snapshots', ''))
	assert r_get0.status_code == 200
	assert (arc_json(r_get0)['active_snapshots'] or { json2.Any(-1) }).int() == 0

	// POST create snapshot (free pages are skipped by create_snapshot, so allocate 2 pages first)
	p0 := h.pt.alloc_page(false) or { panic(err) }
	p1 := h.pt.alloc_page(false) or { panic(err) }
	r_post := h.handle(arc_req(.post, '/v1/snapshots', '{"page_ids":[${p0},${p1}],"num_toks":128,"gdn_slot":-1}'))
	assert r_post.status_code == 200
	mp := arc_json(r_post)
	sid := (mp['snapshot_id'] or { json2.Any(0) }).int()
	assert sid > 0
	assert (mp['page_count'] or { json2.Any(0) }).int() == 2
	assert (mp['active_snapshots'] or { json2.Any(0) }).int() == 1

	// GET lists snapshot
	r_get1 := h.handle(arc_req(.get, '/v1/snapshots', ''))
	assert r_get1.status_code == 200
	assert (arc_json(r_get1)['active_snapshots'] or { json2.Any(0) }).int() == 1

	// POST invalid page_id -> 400
	assert h.handle(arc_req(.post, '/v1/snapshots', '{"page_ids":[9999]}')).status_code == 400
	assert h.handle(arc_req(.post, '/v1/snapshots', '{bad')).status_code == 400
	assert h.handle(arc_req(.put, '/v1/snapshots', '')).status_code == 405

	// DELETE snapshot
	r_del := h.handle(arc_req(.delete, '/v1/snapshots?snapshot_id=${sid}', ''))
	assert r_del.status_code == 200
	assert (arc_json(r_del)['released'] or { json2.Any(0) }).int() == sid
	assert h.handle(arc_req(.delete, '/v1/snapshots?snapshot_id=${sid}', '')).status_code == 404

	// /v1/kv/import (unwired -> fail-closed 501; GET -> 405)
	r_imp := h.handle(arc_req(.post, '/v1/kv/import', '{"snapshot_id":1,"page_size":256,"seq_len":128,"page_hashes":["0000000000000001"]}'))
	assert r_imp.status_code == 501
	assert r_imp.body.contains('unsupported_operation')
	assert h.handle(arc_req(.get, '/v1/kv/import', '')).status_code == 405

	// /v1/kv/pivot (unwired -> fail-closed 501; GET -> 405)
	r_piv := h.handle(arc_req(.post, '/v1/kv/pivot', '{"snapshot_id":"s1","split_layer":8,"prefill_load":0.25,"decode_load":0.75}'))
	assert r_piv.status_code == 501
	assert r_piv.body.contains('unsupported_operation')
	assert h.handle(arc_req(.get, '/v1/kv/pivot', '')).status_code == 405
}

fn test_group_a_compact_cache_and_hibernate() {
	_, mut h := arc_new_handler(arc_mock_infer)

	// /compact and /v1/compact
	for route in ['/compact', '/v1/compact'] {
		r := h.handle(arc_req(.post, route, '{"session_id":"s-arc","messages":[{"role":"user","content":"Hello","tokens":100},{"role":"assistant","content":"Hi there","tokens":100}],"max_context_tokens":4096}'))
		assert r.status_code == 200
		mc := arc_json(r)
		assert (mc['ok'] or { json2.Any(false) }).bool() == true
		assert (mc['compacted'] or { json2.Any(true) }).bool() == false
		msgs_any := mc['messages'] or { panic('missing messages') }
		assert msgs_any is []json2.Any
		assert msgs_any.as_array().len == 2
		assert (mc['compacted_tokens'] or { json2.Any(-1) }).int() == 0
		assert (mc['reason'] or { json2.Any('') }).str().trim_space().len > 0
		assert h.handle(arc_req(.get, route, '')).status_code == 405
		assert h.handle(arc_req(.post, route, '{bad')).status_code == 400
	}

	// /v1/cache/peek
	r_peek := h.handle(arc_req(.post, '/v1/cache/peek', '{"prompt":"hello cache peek","cache_salt":"tenant-a"}'))
	assert r_peek.status_code == 200
	mpk := arc_json(r_peek)
	assert (mpk['cache_salt_applied'] or { json2.Any(false) }).bool() == true
	hit_tier := (mpk['hit_tier'] or { json2.Any('') }).str()
	assert hit_tier.len > 0
	assert (mpk['matched_tokens'] or { json2.Any(-1) }).int() == 0
	pc_any := mpk['prompt_cache'] or { panic('missing prompt_cache') }
	assert pc_any is map[string]json2.Any
	pc_map := pc_any.as_map()
	assert (pc_map['tier'] or { json2.Any('') }).str() == hit_tier
	assert (pc_map['salt_applied'] or { json2.Any(false) }).bool() == true
	assert h.handle(arc_req(.get, '/v1/cache/peek', '')).status_code == 405
	assert h.handle(arc_req(.post, '/v1/cache/peek', '{"tokens":"not-an-array"}')).status_code == 400

	// /v1/cache/release (empty cache -> 0 released, then real snapshot -> 2 released)
	r_rel := h.handle(arc_req(.post, '/v1/cache/release', '{"evict_pages":1}'))
	assert r_rel.status_code == 200
	mrl := arc_json(r_rel)
	assert (mrl['ok'] or { json2.Any(false) }).bool() == true
	assert (mrl['released_pages'] or { json2.Any(-1) }).int() == 0
	assert (mrl['released_sys'] or { json2.Any(true) }).bool() == false

	rp0 := h.pt.alloc_page(false) or { panic(err) }
	rp1 := h.pt.alloc_page(false) or { panic(err) }
	r_snap_rel := h.handle(arc_req(.post, '/v1/snapshots', '{"page_ids":[${rp0},${rp1}],"num_toks":64,"gdn_slot":-1}'))
	assert r_snap_rel.status_code == 200
	rel_sid := (arc_json(r_snap_rel)['snapshot_id'] or { json2.Any(0) }).int()
	assert rel_sid > 0
	r_rel2 := h.handle(arc_req(.post, '/v1/cache/release', '{"snapshot_id":${rel_sid}}'))
	assert r_rel2.status_code == 200
	assert (arc_json(r_rel2)['released_pages'] or { json2.Any(-1) }).int() == 2
	assert (arc_json(h.handle(arc_req(.get, '/v1/snapshots', '')))['active_snapshots'] or {
		json2.Any(-1)
	}).int() == 0
	assert h.handle(arc_req(.get, '/v1/cache/release', '')).status_code == 405
	assert h.handle(arc_req(.post, '/v1/cache/release', '{bad')).status_code == 400

	// /v1/cache/clear (seed ephemeral run -> verify real state delta >= 1 cleared)
	r_seed := h.handle(arc_req_key(.put, '/v1/cache/run/arc-clear-seed', 'arc-owner-key',
		'{"payload":"seed-bytes","ttl_sec":60}'))
	assert r_seed.status_code == 200
	r_clr := h.handle(arc_req(.post, '/v1/cache/clear', '{"include_pinned":false}'))
	assert r_clr.status_code == 200
	mcl := arc_json(r_clr)
	assert (mcl['ok'] or { json2.Any(false) }).bool() == true
	assert (mcl['cleared_radix_pages'] or { json2.Any(-1) }).int() == 0
	assert (mcl['cleared_ram_pages'] or { json2.Any(-1) }).int() == 0
	assert (mcl['preserved_pinned_sys'] or { json2.Any(-1) }).int() == 0
	assert (mcl['cleared_ephemeral_runs'] or { json2.Any(0) }).int() >= 1
	assert h.handle(arc_req(.get, '/v1/cache/clear', '')).status_code == 405
	// Malformed JSON must fail closed with 400 (do not silently ignore decode error).
	assert h.handle(arc_req(.post, '/v1/cache/clear', '{bad')).status_code == 400

	// /v1/cache/run/{id}: handler supports GET, PUT, DELETE; POST returns 405
	rid := 'arc-run-1'
	r_put := h.handle(arc_req_key(.put, '/v1/cache/run/${rid}', 'arc-owner-key',
		'{"payload":"cached-bytes","ttl_sec":60}'))
	assert r_put.status_code == 200
	assert (arc_json(r_put)['ok'] or { json2.Any(false) }).bool() == true

	r_run_get := h.handle(arc_req_key(.get, '/v1/cache/run/${rid}', 'arc-owner-key', ''))
	assert r_run_get.status_code == 200
	assert (arc_json(r_run_get)['run_id'] or { json2.Any('') }).str() == rid

	assert h.handle(arc_req_key(.post, '/v1/cache/run/${rid}', 'arc-owner-key', '{}')).status_code == 405

	r_run_del := h.handle(arc_req_key(.delete, '/v1/cache/run/${rid}', 'arc-owner-key', ''))
	assert r_run_del.status_code == 200
	assert (arc_json(r_run_del)['fenced'] or { json2.Any(false) }).bool() == true

	assert h.handle(arc_req_key(.put, '/v1/cache/run/${rid}-empty', 'arc-owner-key', '{}')).status_code == 400

	// /v1/admin/hibernate
	r_hib := h.handle(arc_req(.post, '/v1/admin/hibernate', '{}'))
	assert r_hib.status_code == 200
	mh := arc_json(r_hib)
	assert (mh['ok'] or { json2.Any(false) }).bool() == true
	assert (mh['hibernated'] or { json2.Any(false) }).bool() == true
	assert (mh['non_draining'] or { json2.Any(false) }).bool() == true
	assert h.handle(arc_req(.get, '/v1/admin/hibernate', '')).status_code == 405
}

// ===== Group A4: Knobs, Reallocate, Loop Count & Benchmark =====

fn test_group_a_knobs_reallocate_loop_count_and_benchmark() {
	_, mut h := arc_new_handler(arc_mock_infer)

	// /v1/knobs GET and POST
	r_kg := h.handle(arc_req(.get, '/v1/knobs', ''))
	assert r_kg.status_code == 200
	mkg := arc_json(r_kg)
	assert (mkg['loop_passes'] or { json2.Any(0) }).int() == 1

	r_kp := h.handle(arc_req(.post, '/v1/knobs', '{"loop_passes":2}'))
	assert r_kp.status_code == 200
	mkp := arc_json(r_kp)
	assert (mkp['ok'] or { json2.Any(false) }).bool() == true
	assert (mkp['epoch'] or { json2.Any(0) }).int() > 0
	assert (arc_json(h.handle(arc_req(.get, '/v1/knobs', '')))['loop_passes'] or { json2.Any(0) }).int() == 2
	assert h.handle(arc_req(.post, '/v1/knobs', '{bad')).status_code == 400
	assert h.handle(arc_req(.post, '/v1/knobs', '{"loop_passes":0}')).status_code == 400
	assert h.handle(arc_req(.post, '/v1/knobs', '{"loop_passes":9999}')).status_code == 400
	assert h.handle(arc_req(.delete, '/v1/knobs', '')).status_code == 405
	assert h.handle(arc_req(.put, '/v1/knobs', '{}')).status_code == 405

	// /admin/reallocate
	r_re := h.handle(arc_req(.post, '/admin/reallocate', '{"max_batch_size":2,"max_seq_len":2048,"total_kv_tokens":4096}'))
	assert r_re.status_code == 200
	mre := arc_json(r_re)
	assert (mre['ok'] or { json2.Any(false) }).bool() == true
	assert (mre['max_batch_size'] or { json2.Any(0) }).int() == 2
	assert (mre['max_seq_len'] or { json2.Any(0) }).int() == 2048
	// Failed /admin/reallocate must not partially commit vram_reserve_gib, capacity, or epoch.
	snap_before_fail := h.cfg_store.snapshot()
	r_re_bad_res := h.handle(arc_req(.post, '/admin/reallocate', '{"vram_reserve_gib":-1.0,"max_batch_size":4}'))
	assert r_re_bad_res.status_code == 400
	snap_after_bad_res := h.cfg_store.snapshot()
	assert snap_after_bad_res.epoch == snap_before_fail.epoch
	assert snap_after_bad_res.vram_reserve_gib == snap_before_fail.vram_reserve_gib
	assert snap_after_bad_res.max_batch_size == snap_before_fail.max_batch_size
	r_re_bad_cap := h.handle(arc_req(.post, '/admin/reallocate', '{"vram_reserve_gib":2.5,"max_batch_size":4,"max_seq_len":99999999}'))
	assert r_re_bad_cap.status_code == 400
	snap_after_bad_cap := h.cfg_store.snapshot()
	assert snap_after_bad_cap.epoch == snap_before_fail.epoch
	assert snap_after_bad_cap.vram_reserve_gib == snap_before_fail.vram_reserve_gib
	assert snap_after_bad_cap.max_batch_size == snap_before_fail.max_batch_size
	assert snap_after_bad_cap.max_seq_len == snap_before_fail.max_seq_len
	assert h.handle(arc_req(.get, '/admin/reallocate', '')).status_code == 405
	assert h.handle(arc_req(.post, '/admin/reallocate', '{bad')).status_code == 400

	// /admin/loop_count GET and POST
	r_lg := h.handle(arc_req(.get, '/admin/loop_count', ''))
	assert r_lg.status_code == 200
	assert (arc_json(r_lg)['loop_passes'] or { json2.Any(0) }).int() == 2

	r_lp := h.handle(arc_req(.post, '/admin/loop_count', '{"loop_count":3}'))
	assert r_lp.status_code == 200
	mlp := arc_json(r_lp)
	assert (mlp['ok'] or { json2.Any(false) }).bool() == true
	assert (mlp['loop_passes'] or { json2.Any(0) }).int() == 3
	assert (arc_json(h.handle(arc_req(.get, '/admin/loop_count', '')))['loop_passes'] or {
		json2.Any(0)
	}).int() == 3
	assert h.handle(arc_req(.post, '/admin/loop_count', '{bad')).status_code == 400
	assert h.handle(arc_req(.post, '/admin/loop_count', '{"loop_count":0}')).status_code == 400
	assert h.handle(arc_req(.post, '/admin/loop_count', '{"loop_count":9999}')).status_code == 400
	assert h.handle(arc_req(.delete, '/admin/loop_count', '')).status_code == 405
	assert h.handle(arc_req(.put, '/admin/loop_count', '{}')).status_code == 405

	// /admin/benchmark
	r_bm := h.handle(arc_req(.get, '/admin/benchmark', ''))
	assert r_bm.status_code == 200
	mbm := arc_json(r_bm)
	assert (mbm['epoch'] or { json2.Any(-1) }).int() >= 0
	assert (mbm['requests_total'] or { json2.Any(-1) }).int() == 0
	stages_any := mbm['stages'] or { panic('missing stages') }
	assert stages_any is map[string]json2.Any || stages_any is []json2.Any
	assert h.handle(arc_req(.post, '/admin/benchmark', '')).status_code == 405
}

// ===== Group B: compat_routes.v /api/hf/search =====

fn test_group_b_hf_search() {
	_, mut h := arc_new_handler(arc_mock_infer)

	for method in [http.Method.get, http.Method.post] {
		r := h.handle(arc_req(method, '/api/hf/search', ''))
		assert r.status_code == 200
		m := arc_json(r)
		models := (m['models'] or { panic('missing models') }).as_array()
		assert models.len == 1
		m0 := models[0].as_map()
		assert (m0['repo_id'] or { json2.Any('') }).str() == 'arc-test-model'
		assert (m0['local'] or { json2.Any(false) }).bool() == true
	}
	assert h.handle(arc_req(.delete, '/api/hf/search', '')).status_code == 405
}

// ===== Group C: runtime_integrations.v (all 9 routes) =====

fn test_group_c_runtime_integrations_all_9_routes() {
	_, mut h := arc_new_handler(arc_mock_infer)

	// 1. /v1/runtime/multimodal (fails closed 503 when vision encoder is unavailable)
	for method in [http.Method.get, http.Method.post] {
		r := h.handle(arc_req(method, '/v1/runtime/multimodal', '{"text":"<|image_pad|>hi","request_id":7}'))
		assert r.status_code == 503
		m := arc_json(r)
		assert m['error'] or { json2.Any('') } is map[string]json2.Any
		assert 'cached_tokens' !in m
		assert 'audio_wav_bytes' !in m
	}
	assert h.handle(arc_req(.post, '/v1/runtime/multimodal', '{bad-json')).status_code == 400
	assert h.handle(arc_req(.delete, '/v1/runtime/multimodal', '')).status_code == 405

	// 2. /v1/runtime/tokenizer (fails closed 503 when tok and vocab_strs are unavailable)
	for method in [http.Method.get, http.Method.post] {
		r := h.handle(arc_req(method, '/v1/runtime/tokenizer', '{"text":"hello"}'))
		assert r.status_code == 503
		m := arc_json(r)
		assert m['error'] or { json2.Any('') } is map[string]json2.Any
		assert 'shortcut_mask_words' !in m
		assert 'streamed' !in m
	}
	assert h.handle(arc_req(.post, '/v1/runtime/tokenizer', '{bad-json')).status_code == 400
	assert h.handle(arc_req(.delete, '/v1/runtime/tokenizer', '')).status_code == 405
	mut h_tok := h
	h_tok.infra_st.vocab_strs = ['alpha', 'beta']
	r_tok := h_tok.handle(arc_req(.get, '/v1/runtime/tokenizer', ''))
	assert r_tok.status_code == 200
	mtok := arc_json(r_tok)
	assert (mtok['vocab_size'] or { json2.Any(0) }).int() == 2
	assert (mtok['tok_attached'] or { json2.Any(true) }).bool() == false
	assert 'decoded' in mtok
	assert 'shortcut_mask_words' !in mtok
	assert 'streamed' !in mtok

	// 3. /v1/runtime/cognition
	for method in [http.Method.get, http.Method.post] {
		r := h.handle(arc_req(method, '/v1/runtime/cognition', '{"prompt":"Summarize"}'))
		assert r.status_code == 200
		m := arc_json(r)
		assert (m['regex_valid'] or { json2.Any(false) }).bool() == true
	}
	assert h.handle(arc_req(.delete, '/v1/runtime/cognition', '')).status_code == 405

	// 4. /v1/runtime/cognition/parser-splade
	for method in [http.Method.get, http.Method.post] {
		r := h.handle(arc_req(method, '/v1/runtime/cognition/parser-splade', '{"text":"hi <tool> there"}'))
		assert r.status_code == 200
		m := arc_json(r)
		assert (m['seeded'] or { json2.Any(false) }).bool() == true
		assert (m['unpacked_len'] or { json2.Any(0) }).int() == 4
	}
	assert h.handle(arc_req(.delete, '/v1/runtime/cognition/parser-splade', '')).status_code == 405

	// 5. /v1/runtime/kv (live PageTable/Scheduler/GuestGuard state; fails closed 503 when absent)
	for method in [http.Method.get, http.Method.post] {
		r := h.handle(arc_req(method, '/v1/runtime/kv', '{"session_id":"arc-kv"}'))
		assert r.status_code == 200
		m := arc_json(r)
		assert (m['pt_attached'] or { json2.Any(false) }).bool() == true
		assert 'total_pages' in m
		assert 'free_pages' in m
		assert 'page_size' in m
		assert 'ram_prefix_pages' in m
		assert 'host_kv_hits' in m
		assert 'radix_prefix_tokens' in m
		assert 'guest_mode' !in m
		assert 'mm_inserted_pages' !in m
		assert 'mm_matched_tokens' !in m
		assert 'ephemeral_swept' !in m
	}
	assert h.handle(arc_req(.post, '/v1/runtime/kv', '{bad-json')).status_code == 400
	assert h.handle(arc_req(.delete, '/v1/runtime/kv', '')).status_code == 405
	mut h_kv_unavail := h
	h_kv_unavail.pt = unsafe { nil }
	h_kv_unavail.sched = unsafe { nil }
	h_kv_unavail.guest_guard_active_fn = unsafe { nil }
	orig_kv_snap := h_kv_unavail.infra_st.kv_snapshot_fn
	orig_sched_snap := h_kv_unavail.infra_st.sched_snapshot_fn
	h_kv_unavail.infra_st.kv_snapshot_fn = unsafe { nil }
	h_kv_unavail.infra_st.sched_snapshot_fn = unsafe { nil }
	h_kv_unavail.callbacks_bound_ptr = voidptr(&h_kv_unavail)
	r_kv_unavail := h_kv_unavail.handle(arc_req(.get, '/v1/runtime/kv', ''))
	h_kv_unavail.infra_st.kv_snapshot_fn = orig_kv_snap
	h_kv_unavail.infra_st.sched_snapshot_fn = orig_sched_snap
	assert r_kv_unavail.status_code == 503
	assert arc_json(r_kv_unavail)['error'] or { json2.Any('') } is map[string]json2.Any

	// 6. /v1/runtime/storage (live PageTable/DiskTier/Scheduler state; fails closed 503 when absent)
	for method in [http.Method.get, http.Method.post] {
		r := h.handle(arc_req(method, '/v1/runtime/storage', '{}'))
		assert r.status_code == 200
		m := arc_json(r)
		assert (m['pt_attached'] or { json2.Any(false) }).bool() == true
		assert (m['disk_attached'] or { json2.Any(false) }).bool() == true
		assert 'ram_prefix_pages' in m
		assert 'disk_prefix_pages' in m
		assert 'disk_total_pages' in m
		assert 'disk_used_bytes' in m
		assert 'host_kv_used_bytes' in m
		assert 'radix_prefix_tokens' in m
		assert 'drained' !in m
		assert 'q4_tokens' !in m
	}
	assert h.handle(arc_req(.delete, '/v1/runtime/storage', '')).status_code == 405
	assert h.handle(arc_req(.post, '/v1/runtime/storage', '{bad-json')).status_code == 400
	mut h_unavail := h
	h_unavail.pt = unsafe { nil }
	h_unavail.sched = unsafe { nil }
	orig_st_kv_snap := h_unavail.infra_st.kv_snapshot_fn
	orig_st_disk_snap := h_unavail.infra_st.disk_snapshot_fn
	orig_st_sched_snap := h_unavail.infra_st.sched_snapshot_fn
	h_unavail.infra_st.kv_snapshot_fn = unsafe { nil }
	h_unavail.infra_st.disk_snapshot_fn = unsafe { nil }
	h_unavail.infra_st.sched_snapshot_fn = unsafe { nil }
	h_unavail.callbacks_bound_ptr = voidptr(&h_unavail)
	r_unavail := h_unavail.handle(arc_req(.get, '/v1/runtime/storage', ''))
	h_unavail.infra_st.kv_snapshot_fn = orig_st_kv_snap
	h_unavail.infra_st.disk_snapshot_fn = orig_st_disk_snap
	h_unavail.infra_st.sched_snapshot_fn = orig_st_sched_snap
	assert r_unavail.status_code == 503
	assert arc_json(r_unavail)['error'] or { json2.Any('') } is map[string]json2.Any
}

fn test_group_c_runtime_observability() {
	_, mut h := arc_new_handler(arc_mock_infer)
	for method in [http.Method.get, http.Method.post] {
		r := h.handle(arc_req(method, '/v1/runtime/observability', '{}'))
		assert r.status_code == 200
		m := arc_json(r)
		assert (m['wd_attached'] or { json2.Any(false) }).bool() == true
		assert (m['heat_attached'] or { json2.Any(false) }).bool() == true
		assert (m['store_attached'] or { json2.Any(false) }).bool() == true
		assert (m['grafana_len'] or { json2.Any(0) }).int() > 0
		assert 'metrics_tok_ok' !in m
		assert 'cookie_ok' !in m
		assert 'peer_ok' !in m
	}
	assert h.handle(arc_req(.post, '/v1/runtime/observability', '{bad-json')).status_code == 400
	assert h.handle(arc_req(.delete, '/v1/runtime/observability', '')).status_code == 405
	mut h_unavail := h
	h_unavail.sched = unsafe { nil }
	h_unavail.metrics = unsafe { nil }
	orig_wd := h_unavail.infra_st.kernel_watchdog
	orig_heat := h_unavail.infra_st.expert_heat
	orig_store_cb := h_unavail.infra_st.store_snapshot_fn
	orig_sched_cb := h_unavail.infra_st.sched_snapshot_fn
	orig_nvml := h_unavail.infra_st.nvml_probe
	orig_ecu := h_unavail.infra_st.ecu
	orig_tel := h_unavail.infra_st.tel_bus
	orig_met := h_unavail.infra_st.metrics
	h_unavail.infra_st.kernel_watchdog = unsafe { nil }
	h_unavail.infra_st.expert_heat = unsafe { nil }
	h_unavail.infra_st.store_snapshot_fn = unsafe { nil }
	h_unavail.infra_st.sched_snapshot_fn = unsafe { nil }
	h_unavail.infra_st.nvml_probe = unsafe { nil }
	h_unavail.infra_st.ecu = unsafe { nil }
	h_unavail.infra_st.tel_bus = unsafe { nil }
	h_unavail.infra_st.metrics = unsafe { nil }
	h_unavail.callbacks_bound_ptr = voidptr(&h_unavail)
	r_unavail := h_unavail.handle(arc_req(.get, '/v1/runtime/observability', ''))
	h_unavail.infra_st.kernel_watchdog = orig_wd
	h_unavail.infra_st.expert_heat = orig_heat
	h_unavail.infra_st.store_snapshot_fn = orig_store_cb
	h_unavail.infra_st.sched_snapshot_fn = orig_sched_cb
	h_unavail.infra_st.nvml_probe = orig_nvml
	h_unavail.infra_st.ecu = orig_ecu
	h_unavail.infra_st.tel_bus = orig_tel
	h_unavail.infra_st.metrics = orig_met
	assert r_unavail.status_code == 503
	assert arc_json(r_unavail)['error'] or { json2.Any('') } is map[string]json2.Any

	_, mut h_auth := arc_new_handler(arc_mock_infer)
	mut obs_store := security.new_scoped_api_key_store()
	obs_store.register_key('arc-obs-key', [.read], 'obs')
	h_auth.infra_st.scoped_auth = obs_store
	r_qkey := h_auth.handle(arc_req(.get, '/v1/runtime/observability?api_key=arc-obs-key', ''))
	assert r_qkey.status_code == 200
	m_qkey := arc_json(r_qkey)
	assert (m_qkey['scoped_configured'] or { json2.Any(false) }).bool() == true
	assert (m_qkey['scoped_ok'] or { json2.Any(true) }).bool() == false
	mut xkey_req := arc_req(.get, '/v1/runtime/observability', '')
	xkey_req.header.add_custom('X-API-Key', 'arc-obs-key') or { panic(err) }
	r_xkey := h_auth.handle(xkey_req)
	assert r_xkey.status_code == 200
	assert (arc_json(r_xkey)['scoped_ok'] or { json2.Any(false) }).bool() == true
	r_bkey := h_auth.handle(arc_req_key(.get, '/v1/runtime/observability', 'arc-obs-key', ''))
	assert r_bkey.status_code == 200
	assert (arc_json(r_bkey)['scoped_ok'] or { json2.Any(false) }).bool() == true
}

fn test_group_c_runtime_stream_draft() {
	_, mut h := arc_new_handler(arc_mock_infer)
	// 8. /v1/runtime/stream-draft (live Scheduler/MmapStore state; fails closed 503 when absent)
	for method in [http.Method.get, http.Method.post] {
		r := h.handle(arc_req(method, '/v1/runtime/stream-draft', '{}'))
		assert r.status_code == 200
		m := arc_json(r)
		assert (m['sched_attached'] or { json2.Any(false) }).bool() == true
		assert (m['store_attached'] or { json2.Any(false) }).bool() == true
		assert 'active_jobs' in m
		assert 'draft_accept_rate' in m
		assert 'gs_hits' in m
		assert 'gs_hit_rate' in m
		assert 'prompt_logprobs' !in m
		assert 'win_len' !in m
		assert 'snap_restored' !in m
		assert 'holdback_max' !in m
	}
	// reset_compat forbidden guard:
	assert h.handle(arc_req(.post, '/v1/runtime/stream-draft', '{"reset_compat":true}')).status_code == 403
	assert h.handle(arc_req(.post, '/v1/runtime/stream-draft', '{bad-json')).status_code == 400
	assert h.handle(arc_req(.delete, '/v1/runtime/stream-draft', '')).status_code == 405
	mut h_unavail := h
	h_unavail.sched = unsafe { nil }
	orig_sd_sched := h_unavail.infra_st.sched_snapshot_fn
	orig_sd_store := h_unavail.infra_st.store_snapshot_fn
	h_unavail.infra_st.sched_snapshot_fn = unsafe { nil }
	h_unavail.infra_st.store_snapshot_fn = unsafe { nil }
	h_unavail.callbacks_bound_ptr = voidptr(&h_unavail)
	r_unavail := h_unavail.handle(arc_req(.get, '/v1/runtime/stream-draft', ''))
	h_unavail.infra_st.sched_snapshot_fn = orig_sd_sched
	h_unavail.infra_st.store_snapshot_fn = orig_sd_store
	assert r_unavail.status_code == 503
	assert arc_json(r_unavail)['error'] or { json2.Any('') } is map[string]json2.Any
}

fn test_group_c_runtime_scheduler() {
	_, mut h := arc_new_handler(arc_mock_infer)
	// 9. /v1/runtime/scheduler (live Scheduler/OwnerLoop/PageTable state; fails closed 503 when absent)
	for method in [http.Method.get, http.Method.post] {
		r := h.handle(arc_req(method, '/v1/runtime/scheduler', '{}'))
		assert r.status_code == 200
		m := arc_json(r)
		assert (m['sched_attached'] or { json2.Any(false) }).bool() == true
		assert (m['pt_attached'] or { json2.Any(false) }).bool() == true
		assert 'faults_contained' in m
		assert 'free_boundary' in m
		assert 'active_in_flight_prefixes' in m
		assert 'radix_prefix_tokens' in m
		assert 'owner_mode' in m
		assert 'cmd_ok' !in m
		assert 'topo_ok' !in m
		assert 'oracle_violations' !in m
	}
	assert h.handle(arc_req(.post, '/v1/runtime/scheduler', '{bad-json')).status_code == 400
	assert h.handle(arc_req(.delete, '/v1/runtime/scheduler', '')).status_code == 405
	mut h_unavail := h
	h_unavail.sched = unsafe { nil }
	h_unavail.owner = unsafe { nil }
	h_unavail.pt = unsafe { nil }
	orig_sc_sched := h_unavail.infra_st.sched_snapshot_fn
	orig_sc_kv := h_unavail.infra_st.kv_snapshot_fn
	orig_sc_owner := h_unavail.infra_st.owner_snapshot_fn
	h_unavail.infra_st.sched_snapshot_fn = unsafe { nil }
	h_unavail.infra_st.kv_snapshot_fn = unsafe { nil }
	h_unavail.infra_st.owner_snapshot_fn = unsafe { nil }
	h_unavail.callbacks_bound_ptr = voidptr(&h_unavail)
	r_unavail := h_unavail.handle(arc_req(.get, '/v1/runtime/scheduler', ''))
	h_unavail.infra_st.sched_snapshot_fn = orig_sc_sched
	h_unavail.infra_st.kv_snapshot_fn = orig_sc_kv
	h_unavail.infra_st.owner_snapshot_fn = orig_sc_owner
	assert r_unavail.status_code == 503
	assert arc_json(r_unavail)['error'] or { json2.Any('') } is map[string]json2.Any
}

// ===== Group D: Auth Edge Cases & Path Hardening =====

fn test_group_d_auth_edge_cases_and_path_hardening() {
	secret := 'secret-arc-key-full'
	_, mut h_auth := arc_new_authed_handler(secret)

	// Wrong and truncated API keys must fail with 401; full key succeeds.
	assert h_auth.handle(arc_req_key(.get, '/api/status', 'wrong-key', '')).status_code == 401
	assert h_auth.handle(arc_req_key(.get, '/api/status', secret[..secret.len - 1], '')).status_code == 401
	assert h_auth.handle(arc_req_key(.get, '/api/status', secret, '')).status_code == 200

	// Trailing slash normalization preserves route behavior and auth exemptions.
	assert h_auth.handle(arc_req(.get, '/ping/', '')).status_code == 200
	assert h_auth.handle(arc_req(.head, '/ping/', '')).status_code == 200
	assert h_auth.handle(arc_req(.head, '/ready/', '')).status_code == 200
	assert h_auth.handle(arc_req(.get, '/api/status/', '')).status_code == 401
	assert h_auth.handle(arc_req_key(.get, '/api/status/', secret, '')).status_code == 200

	// Double-slash and percent-encoded separator/traversal paths must fail closed.
	assert h_auth.handle(arc_req_key(.get, '/v1/%2fstatus', secret, '')).status_code == 400
	assert h_auth.handle(arc_req_key(.get, '/v1/..%2fadmin', secret, '')).status_code == 400
	r_dbl := h_auth.handle(arc_req_key(.get, '//ping', secret, ''))
	assert r_dbl.status_code == 400 || r_dbl.status_code == 404

	// Auth enforcement on all /v1/runtime/* routes.
	runtime_routes := [
		'/v1/runtime/multimodal',
		'/v1/runtime/tokenizer',
		'/v1/runtime/cognition',
		'/v1/runtime/cognition/parser-splade',
		'/v1/runtime/kv',
		'/v1/runtime/storage',
		'/v1/runtime/observability',
		'/v1/runtime/stream-draft',
		'/v1/runtime/scheduler',
	]
	for route in runtime_routes {
		assert h_auth.handle(arc_req(.get, route, '')).status_code == 401
		assert h_auth.handle(arc_req(.post, route, '{}')).status_code == 401
		assert h_auth.handle(arc_req_key(.post, route, 'wrong-key', '{}')).status_code == 401
		assert h_auth.handle(arc_req_key(.post, route, secret[..6], '{}')).status_code == 401
		expected_ok := if route in ['/v1/runtime/multimodal', '/v1/runtime/tokenizer',
			'/v1/runtime/cognition'] {
			503
		} else {
			200
		}
		assert h_auth.handle(arc_req_key(.post, route, secret, '{}')).status_code == expected_ok
	}

	// Auth enforcement on /admin/* and /v1/admin/* mutations.
	admin_mutations := [
		'/admin/knobs',
		'/admin/reallocate',
		'/admin/loop_count',
		'/v1/admin/hibernate',
	]
	for route in admin_mutations {
		assert h_auth.handle(arc_req(.post, route, '{}')).status_code == 401
		assert h_auth.handle(arc_req_key(.post, route, 'wrong-key', '{}')).status_code == 401
		assert h_auth.handle(arc_req_key(.post, route, secret[..6], '{}')).status_code == 401
	}
}

fn test_export_otlp_recent_requests_empty_endpoint_is_noop() {
	_, mut h := arc_new_handler(none)
	assert (h.export_otlp_recent_requests('') or { -1 }) == 0
	assert (h.export_otlp_recent_requests('   ') or { -1 }) == 0
	// Non-empty recent_reqs with SSRF metadata or userinfo URL must fail closed.
	h.metrics.mu.@lock()
	h.infra_st.recent_reqs << infra.RecentRequestEntry{
		timestamp_ms:      1700000000000
		prompt_tokens:     4
		completion_tokens: 2
		ttft_ms:           1.0
		decode_tps:        10.0
		finish_reason:     'stop'
	}
	h.metrics.mu.unlock()
	for bad_ep in ['http://user:pass@127.0.0.1:4318', 'http://169.254.169.254/latest/meta-data/'] {
		if _ := h.export_otlp_recent_requests(bad_ep) {
			assert false, 'OTLP export must reject ${bad_ep}'
		}
	}
	// Valid loopback collector succeeds through pinned client.
	mut listener := net.listen_tcp(.ip, '127.0.0.1:0') or { panic(err) }
	port := (listener.addr() or { panic(err) }).port() or { panic(err) }
	srv := spawn fn (mut l net.TcpListener) {
		mut conn := l.accept() or { return }
		mut buf := []u8{len: 4096}
		_ := conn.read(mut buf) or { 0 }
		conn.write_string('HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}') or {}
		conn.close() or {}
	}(mut listener)
	exported := h.export_otlp_recent_requests('http://127.0.0.1:${port}') or { panic(err) }
	listener.close() or {}
	srv.wait()
	assert exported == 1
}
