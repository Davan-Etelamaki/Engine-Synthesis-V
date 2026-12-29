// Tests thinking_control.v: answer-reserve thinking budget calculation,
// live POST /v1/answer_now signal registry and HTTP route with auth scope,
// and 128-bit digest LRU BranchReadoutMemo eviction, stats, and decision wiring.
module integration

import config
import contracts
import net.http
import cognition.policy
import kv.core
import server.http as server_http
import server.infra
import server.protocols.anthropic
import server.protocols.openai
import server.security
import tokenizer

fn tc_make_handler(scoped security.ScopedApiKeyStore) server_http.Handler {
	mut cfg := config.RuntimeConfig{
		served_name: 'tc-test-model'
	}
	mut cfg_store := config.new_config_store(cfg)
	mut pt := core.new_page_table(16, 256, true, true)
	return server_http.new_handler(mut cfg_store, mut pt, server_http.ServerOptions{
		dry_run:     true
		scoped_auth: scoped
		infer_fn:    fn (prompt_tokens []u32, params policy.SamplerParams, loop_dec policy.LoopDecision) server_http.InferenceResult {
			return server_http.InferenceResult{
				chunks:            ['Yes']
				completion_tokens: 1
				finish_reason:     'stop'
			}
		}
	})
}

fn tc_http_req(method http.Method, url string, body string, api_key string) http.Request {
	mut hdr := http.new_header()
	if api_key.len > 0 {
		hdr.add_custom('X-API-Key', api_key) or {}
	}
	return http.Request{
		method: method
		url:    url
		data:   body
		header: hdr
	}
}

fn test_compute_effective_thinking_budget_bounds_and_reserves() {
	// Zero / negative budget or max_tokens pass through unchanged.
	assert infra.compute_effective_thinking_budget(0, 512, 256, 16) == 0
	assert infra.compute_effective_thinking_budget(-10, 512, 256, 16) == -10
	assert infra.compute_effective_thinking_budget(500, 0, 256, 16) == 500
	assert infra.compute_effective_thinking_budget(500, -1, 256, 16) == 500

	// Standard large max_tokens: reserve = min(256, max(64, 32768/3)) = 256, headroom = 16 -> avail = 32496.
	assert infra.compute_effective_thinking_budget(12288, 32768, 0, 16) == 12288
	assert infra.compute_effective_thinking_budget(40000, 32768, 0, 16) == 32496

	// Medium max_tokens=512: max(64, 512/3=170)=170, min(256, 170)=170, + 16 headroom -> 512 - 186 = 326.
	assert infra.compute_effective_thinking_budget(1000, 512, 0, 16) == 326
	// Explicit smaller reserve=100: min(100, 170)=100, + 16 headroom -> 512 - 116 = 396.
	assert infra.compute_effective_thinking_budget(1000, 512, 100, 16) == 396

	// Small max_tokens=128: max(64, 128/3=42)=64, min(256, 64)=64, + 16 headroom -> 128 - 80 = 48.
	assert infra.compute_effective_thinking_budget(1000, 128, 0, 16) == 48

	// Very small max_tokens=80: 80 - 64 - 16 = 0 -> returns 0 (never negative).
	assert infra.compute_effective_thinking_budget(1000, 80, 0, 16) == 0
	assert infra.compute_effective_thinking_budget(1000, 64, 0, 16) == 0

	// Headroom clamped to [0, 16]: negative -> 0, >16 -> 16, exact 8 -> 8.
	assert infra.compute_effective_thinking_budget(1000, 512, 0, -5) == 342 // 512 - 170 - 0
	assert infra.compute_effective_thinking_budget(1000, 512, 0, 0) == 342
	assert infra.compute_effective_thinking_budget(1000, 512, 0, 8) == 334 // 512 - 170 - 8
	assert infra.compute_effective_thinking_budget(1000, 512, 0, 64) == 326 // capped at 16

	// Wired through clamp_thinking_budget_for_max_tokens and resolve_thinking_budget_controller.
	assert anthropic.clamp_thinking_budget_for_max_tokens(1000, 512, 0) == 326
	has_ctrl, ctrl := server_http.resolve_thinking_budget_controller(1000, '', 512, -1.0, true)
	assert has_ctrl && ctrl.budget_tokens == 326
}

fn test_answer_now_registry_lifecycle_and_eviction() {
	mut reg := infra.new_answer_now_registry(2)
	assert !reg.register('')
	assert !reg.register('   ')
	assert !reg.signal('')
	assert !reg.signal('missing')
	assert !reg.consume_signal('')
	assert !reg.consume_signal('missing')

	assert reg.register('req-1')
	assert reg.register('req-1') // idempotent re-register
	assert reg.active_count() == 1
	assert !reg.consume_signal('req-1')

	assert reg.signal('req-1')
	assert reg.total_signals() == 1
	assert reg.consume_signal('req-1') // one-shot consume
	assert !reg.consume_signal('req-1')

	// Bounded FIFO eviction when cap=2 is exceeded.
	assert reg.register('req-2')
	assert reg.active_count() == 2
	assert reg.register('req-3')
	assert reg.active_count() == 2
	assert !reg.signal('req-1') // req-1 evicted
	assert reg.signal('req-2')
	assert reg.signal('req-3')
	assert reg.total_signals() == 3

	// Unregister removes exact key from order (unregister index 1, not index 0) and ignores unknown/empty.
	reg.unregister('')
	reg.unregister('nonexistent')
	reg.unregister('req-3')
	assert reg.active_count() == 1
	assert !reg.signal('req-3')
	assert reg.consume_signal('req-2')
	assert reg.register('req-4')
	assert reg.register('req-5') // evicts req-2 (oldest remaining), keeping req-4 and req-5
	assert !reg.signal('req-2')
	assert reg.signal('req-4') && reg.signal('req-5')
	reg.unregister('req-4')
	reg.unregister('req-5')
	assert reg.active_count() == 0

	// Default capacity fallback when <= 0.
	mut reg_def := infra.new_answer_now_registry(0)
	assert reg_def.max_entries == infra.default_answer_now_max_entries
}

fn test_answer_now_http_route_auth_and_decode_step_injection() {
	mut scoped := security.new_scoped_api_key_store()
	scoped.register_key('k-read', [.read], 'reader')
	scoped.register_key('k-infer', [.inference], 'inferer')
	scoped.register_key('k-admin', [.admin], 'admin')
	mut h := tc_make_handler(scoped)
	defer { h.close_resources() }

	// Method validation & auth scope (POST /v1/answer_now requires .admin scope).
	r_unauth := h.handle(tc_http_req(.post, '/v1/answer_now', '{"request_id":"r1"}', ''))
	assert r_unauth.status_code == 401
	r_read := h.handle(tc_http_req(.post, '/v1/answer_now', '{"request_id":"r1"}', 'k-read'))
	assert r_read.status_code == 403
	r_infer := h.handle(tc_http_req(.post, '/v1/answer_now', '{"request_id":"r1"}', 'k-infer'))
	assert r_infer.status_code == 403

	// Admin key: GET rejected 405, invalid JSON 400, missing request_id 400, unknown id 404.
	assert h.handle(tc_http_req(.get, '/v1/answer_now', '', 'k-admin')).status_code == 405
	assert h.handle(tc_http_req(.post, '/v1/answer_now', '{bad', 'k-admin')).status_code == 400
	assert h.handle(tc_http_req(.post, '/v1/answer_now', '{}', 'k-admin')).status_code == 400
	assert h.handle(tc_http_req(.post, '/v1/answer_now', '{"request_id":null}', 'k-admin')).status_code == 400
	assert h.handle(tc_http_req(.post, '/v1/answer_now', '{"request_id":"unknown"}', 'k-admin')).status_code == 404

	// Register an active reasoning request, signal via HTTP, verify observe_step_guards closes </think>.
	assert h.answer_now.register('req-live-42')
	r_ok := h.handle(tc_http_req(.post, '/v1/answer_now', '{"request_id":"req-live-42"}', 'k-admin'))
	assert r_ok.status_code == 200
	assert r_ok.body.contains('"ok":true')
	assert r_ok.body.contains('"signaled":true')

	mut st := server_http.JobForwardState{
		in_think:            true
		has_think_ctrl:      true
		think_ctrl:          policy.new_thinking_budget_controller(1024, 'high', -1.0, true)
		has_tok_close_think: true
		tok_close_think:     u32(999)
		guard_toks_resolved: true
		guard_toks_single:   true
		request_id:          'req-live-42'
		answer_now:          h.answer_now
	}
	mut extra := []u32{}
	aborted := server_http.observe_step_guards(mut st, []u32{}, 0, u32(42), f32(0.0), false, unsafe { &tokenizer.BpeTokenizer(nil) }, mut
		extra)
	assert !aborted
	assert extra.len == 1 && extra[0] == u32(999)
	assert !st.in_think
	assert !st.think_ctrl.in_thinking
	assert st.first_forced_at == 0

	// Subsequent step without new signal does not re-inject close tag.
	mut extra2 := []u32{}
	_ = server_http.observe_step_guards(mut st, []u32{}, 0, u32(43), f32(0.0), false, unsafe { &tokenizer.BpeTokenizer(nil) }, mut
		extra2)
	assert extra2.len == 0
	h.answer_now.unregister('req-live-42')
}

fn test_branch_readout_memo_digest_lru_and_stats() {
	d1 := infra.compute_digest128_parts(['ns1', 'ep1', 'prefix', 'q1'])
	d2 := infra.compute_digest128_parts(['ns1', 'ep1', 'prefix', 'q2'])
	d3 := infra.compute_digest128_parts(['ns1', 'ep1', 'prefix', 'q3'])
	assert d1.hex().len == 32
	assert d1 != d2 && d2 != d3
	assert d1 == infra.compute_digest128_parts(['ns1', 'ep1', 'prefix', 'q1'])
	// Length-prefixed framing prevents part-boundary collision ('ab'+'c' != 'a'+'bc').
	assert infra.compute_digest128_parts(['ab', 'c']) != infra.compute_digest128_parts(['a', 'bc'])

	mut memo := infra.new_branch_readout_memo(2)
	assert memo.get(d1) == none
	s0 := memo.stats()
	assert s0.misses == 1 && s0.hits == 0 && s0.evictions == 0 && s0.size == 0

	memo.put(d1, infra.BranchReadoutValue{
		payload:       '{"ans":"one"}'
		input_tokens:  10
		output_tokens: 1
	})
	memo.put(d2, infra.BranchReadoutValue{
		payload:       '{"ans":"two"}'
		input_tokens:  12
		output_tokens: 1
	})
	// Access d1 (slot 0) to make it MRU (head=0, tail=1), then access d2 (slot 1, prev=0)
	// and d1 again to exercise detach_node when prev_i == 0.
	v1 := memo.get(d1) or { panic('expected hit for d1') }
	assert v1.payload == '{"ans":"one"}' && v1.input_tokens == 10
	v2_mid := memo.get(d2) or { panic('expected hit for d2') }
	assert v2_mid.payload == '{"ans":"two"}'
	v1_again := memo.get(d1) or { panic('expected hit for d1 again') }
	assert v1_again.payload == '{"ans":"one"}'

	// Insert d3 -> evicts LRU (d2), keeps d1 and d3.
	memo.put(d3, infra.BranchReadoutValue{
		payload:       '{"ans":"three"}'
		input_tokens:  14
		output_tokens: 1
	})
	assert memo.get(d2) == none
	v3 := memo.get(d3) or { panic('expected hit for d3') }
	assert v3.payload == '{"ans":"three"}'

	// Overwriting existing key updates value without eviction.
	memo.put(d3, infra.BranchReadoutValue{
		payload:       '{"ans":"three-v2"}'
		input_tokens:  15
		output_tokens: 1
	})
	v3b := memo.get(d3) or { panic('expected hit for updated d3') }
	assert v3b.payload == '{"ans":"three-v2"}' && v3b.input_tokens == 15

	st := memo.stats()
	assert st.hits == 5 && st.misses == 2 && st.evictions == 1 && st.size == 2

	memo.clear()
	assert memo.stats().size == 0
	assert memo.get(d1) == none

	// Default capacity when cap <= 0.
	mut memo_def := infra.new_branch_readout_memo(0)
	assert memo_def.cap == infra.default_branch_memo_cap
}

fn test_branch_readout_memo_wired_into_decisions_and_cache_clear() {
	mut h := tc_make_handler(security.new_scoped_api_key_store())
	defer { h.close_resources() }
	h.bind_handler_callbacks()
	q := openai.OaiDecisionQuestion{
		qtype:        'predicate'
		name:         'healthy'
		instructions: 'Is service healthy?'
	}
	r1 := openai.eval_oai_decision_question(mut h.openai_st, 'Input:\nstatus=ok\n\n', q)
	assert r1.err_msg.len == 0 && r1.answer_json.len > 0
	st1 := h.branch_memo.stats()
	assert st1.misses == 1 && st1.hits == 0 && st1.size == 1

	r2 := openai.eval_oai_decision_question(mut h.openai_st, 'Input:\nstatus=ok\n\n', q)
	assert r2.answer_json == r1.answer_json
	st2 := h.branch_memo.stats()
	assert st2.hits == 1 && st2.size == 1

	// POST /v1/cache/clear clears branch_memo to zero residual entries.
	clr := h.handle(tc_http_req(.post, '/v1/cache/clear', '{"include_pinned":false}', ''))
	assert clr.status_code == 200
	assert h.branch_memo.stats().size == 0
}

fn test_live_request_forward_extras_answer_now_registration_and_signal() {
	// Helper preservation: with_grammar_src and with_capture_and_media must preserve request_id.
	base_ex := infra.RequestForwardExtras{
		request_id: 'req-preserve-99'
	}
	assert openai.with_grammar_src(&base_ex, 'root ::= "ok"').request_id == 'req-preserve-99'
	assert openai.with_capture_and_media(&base_ex, unsafe { nil }, []contracts.ImageEmbedSpan{}, []u32{}).request_id == 'req-preserve-99'

	mut h := tc_make_handler(security.new_scoped_api_key_store())
	defer { h.close_resources() }
	mut h_ptr := &h
	mut active_id_box := ['']
	mut signaled_ok := [false]
	mut consumed_ok := [false]
	h.opts.infer_fn = fn [mut h_ptr, mut active_id_box, mut signaled_ok, mut consumed_ok] (_ []u32, _ policy.SamplerParams, _ policy.LoopDecision) server_http.InferenceResult {
		target_id := active_id_box[0]
		if target_id.len > 0 && h_ptr.answer_now.signal(target_id) {
			signaled_ok[0] = true
			consumed_ok[0] = h_ptr.answer_now.consume_signal(target_id)
		}
		return server_http.InferenceResult{
			chunks:            ['done']
			completion_tokens: 1
			finish_reason:     'stop'
		}
	}

	endpoints := [
		['/v1/chat/completions', '{"model":"tc-test-model","messages":[{"role":"user","content":"think"}]}', 'trace-an-chat-1'],
		['/v1/messages', '{"model":"tc-test-model","max_tokens":16,"messages":[{"role":"user","content":"think"}]}', 'trace-an-msg-2'],
		['/v1/responses', '{"model":"tc-test-model","input":"think"}', 'trace-an-resp-3'],
	]
	for ep in endpoints {
		active_id_box[0] = ep[2]
		signaled_ok[0] = false
		consumed_ok[0] = false
		mut req := tc_http_req(.post, ep[0], ep[1], '')
		req.header.add_custom('X-Request-Id', ep[2]) or {}
		resp := h.handle(req)
		assert resp.status_code == 200
		assert (resp.header.get_custom('X-Request-Id') or { '' }) == ep[2]
		assert signaled_ok[0]
		assert consumed_ok[0]
		// Cleanly unregistered after request finishes.
		assert h.answer_now.active_count() == 0
		assert !h.answer_now.signal(ep[2])
	}
}
