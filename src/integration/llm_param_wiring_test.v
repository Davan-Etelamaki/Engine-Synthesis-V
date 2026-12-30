// Runtime behavioral propagation tests for W-AUDIT-2 LLM API, sampling,
// regex-to-GBNF, seed determinism, min_tokens, logprobs, n/best_of, audio
// fail-closed, video_fps/image detail, embeddings base64, and responses metadata.
module integration

import cognition.grammar
import cognition.policy
import config
import draft.store
import encoding.base64
import kv.core
import math
import net
import net.http
import os
import scheduler.core as sched_core
import server.http as srv_http
import server.infra
import server.protocols.anthropic
import server.protocols.openai
import server.security

fn lpw_emit_param_receipt(name string, test_name string) {
	dir := os.getenv('ESV_BEHAVIORAL_RECEIPT_DIR')
	if dir.len == 0 {
		return
	}
	os.mkdir_all(dir) or { panic('failed to create receipt dir ${dir}: ${err}') }
	path := os.join_path(dir, 'llm_param_wiring.receipt')
	mut f := os.open_append(path) or { panic('failed to open receipt ${path}: ${err}') }
	f.writeln('PASS|param_prop|${name}|${test_name}') or {
		f.close()
		panic('failed to write receipt ${path}: ${err}')
	}
	f.close()
}

fn make_wiring_test_handler(infer_fn ?srv_http.InferenceHook) (&config.ConfigStore, srv_http.Handler) {
	mut cs := config.new_config_store(config.RuntimeConfig{
		served_name: 'test-model'
		max_seq_len: 4096
		page_size:   64
	})
	mut pt := core.new_page_table(32, 64, true, true)
	mut h := srv_http.new_handler(mut cs, mut pt, srv_http.ServerOptions{
		dry_run:  true
		infer_fn: infer_fn
	})
	h.vocab_strs = ['<pad>', 'hello', 'world', 'forbidden', 'ok']
	return cs, h
}

fn wiring_post(path string, body string) http.Request {
	return http.Request{
		method: .post
		url:    path
		data:   body
	}
}

fn wiring_get(path string) http.Request {
	return http.Request{
		method: .get
		url:    path
	}
}

fn test_decode_mode_nospec_suppresses_drafting_in_scheduler() {
	m := infra.decode_json_object('{"decode_mode":"nospec","min_tokens":5}') or { panic(err) }
	ex := srv_http.parse_request_budget_extras_with_draft_confidence(m, map[int]f32{}, false, 0, '') or { panic(err) }
	assert ex.decode_mode == 'nospec'
	assert ex.min_tokens == 5

	mut cs := config.new_config_store(config.RuntimeConfig{
		page_size:     64
		max_seq_len:   2048
		draft_mode:    'ngram'
		hybrid_tokens: 4
		draft_tokens:  4
	})
	mut pt := core.new_page_table(32, 64, true, true)
	gs := store.new_mmap_store('', 64)
	mut sched := sched_core.new_scheduler(cs, &gs, &pt)
	mut seen_draft_lens := []int{}
	mut seen_skip_mtp := []bool{}
	mut dl_ptr := &seen_draft_lens
	mut sm_ptr := &seen_skip_mtp
	sched.set_forward_fn(fn [mut dl_ptr, mut sm_ptr] (inp sched_core.ForwardVerifyInput) !sched_core.ForwardVerifyOutput {
		if !inp.is_prefill {
			unsafe {
				*dl_ptr << inp.draft_tokens.len
				*sm_ptr << inp.skip_mtp
			}
		}
		return sched_core.ForwardVerifyOutput{
			accepted_count: 0
			next_token:     u32(7)
			finished:       false
		}
	})
	jid := sched.submit_request(sched_core.SubmitReq{
		prompt_tokens:  [u32(1), 2, 3, 4]
		max_new_tokens: 4
		decode_mode:    'nospec'
		top_k:          1
		temperature:    f32(0.8)
	}) or { panic(err) }
	sched.set_job_decode_mode(jid, 'nospec')
	// Force draft tokens on the job to prove nospec suppresses even forced drafts.
	for mut j in sched.jobs {
		if j.id == jid {
			j.forced_draft_tokens = [u32(10), 11, 12]
		}
	}
	// Step 1: prefill; Step 2: decode
	_ = sched.step_batch() or { panic(err) }
	_ = sched.step_batch() or { panic(err) }
	assert seen_draft_lens.len > 0
	assert seen_draft_lens[0] == 0, 'nospec must force draft_w=0, got ${seen_draft_lens[0]}'
	assert seen_skip_mtp[0] == true, 'nospec must set skip_mtp=true'
	lpw_emit_param_receipt('llm.decode_mode_nospec_scheduler', 'test_decode_mode_nospec_suppresses_drafting_in_scheduler')
}

fn test_submit_req_top_k_1_is_greedy_and_sampling_fields() {
	req := sched_core.SubmitReq{
		prompt_tokens: [u32(1), 2]
		temperature:   f32(0.8)
		top_p:         f32(0.9)
		top_k:         1
		min_p:         f32(0.05)
		freq_penalty:  f32(0.3)
		pres_penalty:  f32(0.2)
		seed:          u64(42)
		decode_mode:   'spec'
	}
	sp := req.sample_params()
	assert sp.is_greedy(), 'top_k=1 must mark SubmitReq greedy even with temperature=0.8'
	assert sp.top_k == 1
	assert math.abs(f64(sp.min_p) - 0.05) < 1e-5
	assert math.abs(f64(sp.freq_penalty) - 0.3) < 1e-5
	assert math.abs(f64(sp.pres_penalty) - 0.2) < 1e-5
	assert sp.seed == u64(42)
	lpw_emit_param_receipt('llm.submit_req_top_k_1_greedy', 'test_submit_req_top_k_1_is_greedy_and_sampling_fields')
}

fn test_explicit_seed_determinism_across_job_ids() {
	s1 := srv_http.compute_step_rng_seed(f32(0.8), i64(42), 1, u64(1))
	s2 := srv_http.compute_step_rng_seed(f32(0.8), i64(42), 9999, u64(1))
	assert s1 != 0
	assert s1 == s2, 'explicit seed=42 must produce identical step_seed across different job_ids'
	s3 := srv_http.compute_step_rng_seed(f32(0.8), i64(42), 1, u64(2))
	assert s3 != s1, 'distinct rng_step must advance deterministic seed'
	// Unseeded (seed = -1) diverges across job_ids
	u1 := srv_http.compute_step_rng_seed(f32(0.8), i64(-1), 1, u64(1))
	u2 := srv_http.compute_step_rng_seed(f32(0.8), i64(-1), 2, u64(1))
	assert u1 != u2
	// Greedy (temp <= 0) yields 0
	assert srv_http.compute_step_rng_seed(f32(0.0), i64(42), 1, u64(1)) == u64(0)
	lpw_emit_param_receipt('llm.explicit_seed_determinism', 'test_explicit_seed_determinism_across_job_ids')
}

fn test_min_tokens_masks_eos_and_blocks_batch_bypass() {
	stop_ids := [u32(2), u32(151645)]
	base := {
		10: f32(1.5)
	}
	// While decoded_tokens < min_tokens, EOS/stop IDs are masked to -1e9
	masked := srv_http.effective_logit_bias_with_min_tokens(base, 5, 2, stop_ids)
	assert masked[2] <= f32(-1e8)
	assert masked[151645] <= f32(-1e8)
	assert masked[10] == f32(1.5)
	// Once decoded_tokens >= min_tokens, stop IDs are no longer masked
	unmasked := srv_http.effective_logit_bias_with_min_tokens(base, 5, 5, stop_ids)
	assert 2 !in unmasked
	assert 151645 !in unmasked
	// Batch eligibility routes active min_tokens lanes to single-forward
	mut st := srv_http.JobForwardState{
		min_tokens:     5
		decoded_tokens: 2
	}
	assert !srv_http.batch_lane_eligible_for_multi(&st)
	st.decoded_tokens = 5
	assert srv_http.batch_lane_eligible_for_multi(&st)
	lpw_emit_param_receipt('llm.min_tokens_eos_mask_and_batch', 'test_min_tokens_masks_eos_and_blocks_batch_bypass')
}

fn test_guided_regex_and_structured_outputs_regex_compile_to_gbnf() {
	m1 := infra.decode_json_object('{"guided_regex":"[0-9]+"}') or { panic(err) }
	g1_src := srv_http.extract_grammar_spec(m1) or { panic(err) }
	g1 := grammar.parse_gbnf(g1_src) or { panic('parse_gbnf failed for `${g1_src}`: ${err}') }
	mut st := g1.new_state()
	for b in '12345'.bytes() {
		st = g1.advance_byte(st, b) or { panic('expected digit match') }
	}
	assert g1.is_complete(st)
	mut st_bad := g1.new_state()
	if _ := g1.advance_byte(st_bad, `a`) {
		assert false, 'expected [0-9]+ grammar to reject "a"'
	}

	m2 := infra.decode_json_object('{"structured_outputs":{"regex":"(yes|no)"}}') or { panic(err) }
	g2_src := srv_http.extract_grammar_spec(m2) or { panic(err) }
	g2 := grammar.parse_gbnf(g2_src) or { panic(err) }
	mut st2 := g2.new_state()
	for b in 'yes'.bytes() {
		st2 = g2.advance_byte(st2, b) or { panic('expected yes match') }
	}
	assert g2.is_complete(st2)

	// Invalid regex fails closed
	mbad := infra.decode_json_object('{"guided_regex":"[unclosed"}') or { panic(err) }
	if _ := srv_http.extract_grammar_spec(mbad) {
		assert false, 'expected malformed guided_regex to fail closed'
	}
	lpw_emit_param_receipt('llm.guided_regex_gbnf', 'test_guided_regex_and_structured_outputs_regex_compile_to_gbnf')
}

fn test_w9c1_04_structured_outputs_degenerate_and_wrong_types_rejected() {
	deep_schema := '{"a":'.repeat(70) + '1' + '}'.repeat(70)
	bad_specs := [
		'{"structured_outputs":{}}',
		'{"structured_outputs":{"grammar":""}}',
		'{"structured_outputs":{"grammar":"   "}}',
		'{"structured_outputs":{"grammar":42}}',
		'{"structured_outputs":{"choice":[]}}',
		'{"structured_outputs":{"choice":"yes"}}',
		'{"structured_outputs":{"choice":[1,"a"]}}',
		'{"structured_outputs":{"regex":""}}',
		'{"structured_outputs":{"regex":"[unclosed"}}',
		'{"structured_outputs":{"regex":true}}',
		'{"structured_outputs":{"json":{}}}',
		'{"structured_outputs":{"json":"{}"}}',
		'{"structured_outputs":{"json":"{\\"type\\":\\"object\\",\\"type\\":\\"string\\"}"}}',
		'{"structured_outputs":{"json":"{\\"\\\\uD83D\\\\uDE00\\":1,\\"😀\\":2}"}}',
		'{"structured_outputs":{"json":"{\\"\\\\uD800\\":1}"}}',
		'{"structured_outputs":{"json":"{\\"\\\\uDC00\\":1}"}}',
		'{"structured_outputs":{"json":"{\\"\\\\uD83D\\\\u0041\\":1}"}}',
		'{"structured_outputs":{"json":"' + deep_schema.replace('"', '\\"') + '"}}',
		'{"structured_outputs":{"schema":{}}}',
		'{"structured_outputs":{"schema":{"type":"object"}}}',
		'{"structured_outputs":{"json_schema":{}}}',
		'{"structured_outputs":{"json_schema":{"type":"object"}}}',
		'{"structured_outputs":{"json_object":false}}',
		'{"structured_outputs":{"json_object":true}}',
		'{"structured_outputs":{"json_object":"yes"}}',
		'{"structured_outputs":"not-an-object"}',
		'{"structured_outputs":[1,2]}',
		'{"structured_outputs":null}',
		'{"structured_outputs":{"grammar":"root ::= \\"a\\"","json_object":false}}',
		'{"structured_outputs":{"grammar":"root ::= \\"a\\"","regex":"[0-9]+"}}',
		'{"structured_outputs":{"grammar":"root ::= \\"a\\"","regex":"[unclosed"}}',
		'{"structured_outputs":{"choice":["a"],"json":{"type":"object"}}}',
		'{"guided_choice":[]}',
		'{"guided_choice":[1,"a"]}',
		'{"guided_choice":"not-an-array"}',
	]
	_, mut h := make_wiring_test_handler(fn (_ []u32, _ policy.SamplerParams, _ policy.LoopDecision) srv_http.InferenceResult {
		return srv_http.InferenceResult{
			chunks:            ['ok']
			completion_tokens: 1
		}
	})
	for spec in bad_specs {
		m := infra.decode_json_object(spec) or { panic('decode failed for ${spec}: ${err}') }
		if _ := srv_http.extract_grammar_spec(m) {
			assert false, 'expected extract_grammar_spec to reject ${spec}'
		}
		chat_body := '{"model":"test-model","messages":[{"role":"user","content":"hi"}],' + spec[1..]
		resp := h.handle_chat_completions(wiring_post('/v1/chat/completions', chat_body))
		assert resp.status_code == 400, 'expected HTTP 400 for ${spec}, got ${resp.status_code}: ${resp.body}'
	}
	lpw_emit_param_receipt('llm.structured_outputs_fail_closed_400', 'test_w9c1_04_structured_outputs_degenerate_and_wrong_types_rejected')
}

fn test_audio_input_fails_closed_400_across_endpoints() {
	_, mut h := make_wiring_test_handler(fn (_ []u32, _ policy.SamplerParams, _ policy.LoopDecision) srv_http.InferenceResult {
		return srv_http.InferenceResult{
			chunks:            ['ok']
			completion_tokens: 1
		}
	})
	// 1. /v1/chat/completions with input_audio
	r_chat := h.handle_chat_completions(wiring_post('/v1/chat/completions', '{"model":"test-model","messages":[{"role":"user","content":[{"type":"input_audio","input_audio":{"data":"AAAA","format":"wav"}}]}]}'))
	assert r_chat.status_code == 400
	assert r_chat.body.contains('unsupported_feature')

	// 2. /v1/responses with audio_url
	r_resp := h.handle_responses(wiring_post('/v1/responses', '{"model":"test-model","input":[{"role":"user","content":[{"type":"audio_url","audio_url":{"url":"https://example.com/a.wav"}}]}]}'))
	assert r_resp.status_code == 400
	assert r_resp.body.contains('unsupported_feature')

	// 3. Anthropic parser with input_audio
	am := infra.decode_json_object('{"messages":[{"role":"user","content":[{"type":"input_audio","source":{"type":"base64","data":"AAAA"}}]}]}') or {
		panic(err)
	}
	mut nil_sig := &security.AnthropicSigSecretState(unsafe { nil })
	if _, _, _, _ := anthropic.parse_anthropic_messages_full_with_ttls_in(mut nil_sig, anthropic.AnthropicSigConfig{}, am) {
		assert false, 'expected Anthropic parser to reject input_audio'
	}
	lpw_emit_param_receipt('llm.audio_input_fail_closed_400', 'test_audio_input_fails_closed_400_across_endpoints')
}

fn test_video_fps_image_detail_and_text_logit_bias() {
	req_m := infra.decode_json_object('{"video_fps":5.0,"messages":[{"role":"user","content":[{"type":"video_url","video_url":{"url":"https://example.com/v.mp4"}},{"type":"video_url","video_fps":12.0,"video_url":{"url":"https://example.com/v2.mp4"}},{"type":"image_url","image_url":{"url":"https://example.com/i.png","detail":"low"}}]}]}') or {
		panic(err)
	}
	_, media := infra.parse_messages_with_media_validated(req_m) or { panic(err) }
	assert media.len == 3
	assert math.abs(f64(media[0].fps) - 5.0) < 1e-4, 'top-level video_fps must propagate'
	assert math.abs(f64(media[1].fps) - 12.0) < 1e-4, 'part-level video_fps must override top-level'
	assert media[2].detail == 'low', 'image_url.detail must be parsed onto MediaAttachment'

	_, h := make_wiring_test_handler(none)
	lb_m := infra.decode_json_object('{"logit_bias":{"1":2.5,"forbidden":-50.0}}') or { panic(err) }
	lb := h.parse_logit_bias_with_text(lb_m)
	assert math.abs(f64(lb[1]) - 2.5) < 1e-4
	assert math.abs(f64(lb[3]) - (-50.0)) < 1e-4, 'text key "forbidden" must resolve to vocab index 3'
	lpw_emit_param_receipt('llm.video_fps_image_detail_text_logit_bias', 'test_video_fps_image_detail_and_text_logit_bias')
}

fn test_completions_n_best_of_stream_options_and_real_logprob_slicing() {
	_, mut h := make_wiring_test_handler(fn (_ []u32, params policy.SamplerParams, _ policy.LoopDecision) srv_http.InferenceResult {
		return srv_http.InferenceResult{
			chunks:            ['seed_${params.seed}']
			completion_tokens: 1
		}
	})
	// best_of > 1 with stream=true fails closed 400
	r_bad := h.handle_completions(wiring_post('/v1/completions', '{"model":"test-model","prompt":"hi","stream":true,"best_of":2}'))
	assert r_bad.status_code == 400

	// n=2 non-streaming returns 2 choices with indices 0 and 1
	r_n2 := h.handle_completions(wiring_post('/v1/completions', '{"model":"test-model","prompt":"hi","n":2,"seed":10}'))
	assert r_n2.status_code == 200
	assert r_n2.body.contains('"index":0') && r_n2.body.contains('"index":1')

	// stream_options.include_usage=false omits usage on /v1/completions stream
	r_no_u := h.handle_completions(wiring_post('/v1/completions', '{"model":"test-model","prompt":"hi","stream":true,"stream_options":{"include_usage":false}}'))
	assert r_no_u.status_code == 200
	assert !r_no_u.body.contains('"usage":')

	// Buffered streaming /v1/chat/completions n=2 emits both choice indices
	r_chat_n2 := h.handle_chat_completions(wiring_post('/v1/chat/completions', '{"model":"test-model","stream":true,"n":2,"messages":[{"role":"user","content":"hi"}]}'))
	assert r_chat_n2.status_code == 200
	assert r_chat_n2.body.contains('"index":0') && r_chat_n2.body.contains('"index":1')

	// Real logprob cursor slicing preserves non-zero logprobs across chunks
	real_lps := [
		infra.TokenLogprob{ token_id: 1, logprob: f32(-0.25) },
		infra.TokenLogprob{ token_id: 2, logprob: f32(-1.75) },
	]
	mut cur := 0
	s0, c1 := openai.slice_real_logprobs_for_chunk(mut h.openai_st, real_lps, cur, 'a', false)
	cur = c1
	s1, _ := openai.slice_real_logprobs_for_chunk(mut h.openai_st, real_lps, cur, 'b', true)
	assert s0.len == 1 && math.abs(f64(s0[0].logprob) - (-0.25)) < 1e-5
	assert s1.len == 1 && math.abs(f64(s1[0].logprob) - (-1.75)) < 1e-5
	lpw_emit_param_receipt('llm.completions_n_best_of_stream_logprobs', 'test_completions_n_best_of_stream_options_and_real_logprob_slicing')
}

fn test_responses_n_reject_logprobs_prompt_cache_key_and_metadata() {
	_, mut h := make_wiring_test_handler(fn (_ []u32, _ policy.SamplerParams, _ policy.LoopDecision) srv_http.InferenceResult {
		return srv_http.InferenceResult{
			chunks:            ['hello']
			completion_tokens: 1
		}
	})
	// n > 1 fails closed 400 on /v1/responses
	r_bad_n := h.handle_responses(wiring_post('/v1/responses', '{"model":"test-model","input":"hi","n":2}'))
	assert r_bad_n.status_code == 400

	// prompt_cache_key wires into fwd_extras.sys_stash_key + logit_bias & top_logprobs parsed
	m_prep := infra.decode_json_object('{"model":"test-model","input":"hi","prompt_cache_key":"sess_abc","logit_bias":{"1":3.0,"forbidden":-9.0},"top_logprobs":2,"metadata":{"env":"prod","tier":"gold"}}') or {
		panic(err)
	}
	// prompt_cache_key skips unauthenticated callers and scopes authenticated callers by owner principal hash.
	prep_anon := h.infra_st.prepare_responses_prompt_for_req(http.Request{}, m_prep, none, false) or { panic(err) }
	assert prep_anon.fwd_extras.sys_stash_key == ''
	mut pck_req := wiring_post('/v1/responses', '{}')
	pck_req.header.set_custom('Authorization', 'Bearer owner-key-pck') or { panic(err) }
	owner_pck_hash := openai.request_owner_principal_hash(mut h.openai_st, pck_req)
	prep := h.infra_st.prepare_responses_prompt_for_req(pck_req, m_prep, none, false) or { panic(err) }
	assert owner_pck_hash.len > 0
	assert prep.fwd_extras.sys_stash_key == 'pck:${owner_pck_hash}:sess_abc'
	assert prep.fwd_extras.want_logprobs
	assert prep.fwd_extras.top_logprobs == 2
	assert math.abs(f64(prep.fwd_extras.logit_bias[1]) - 3.0) < 1e-4
	assert math.abs(f64(prep.fwd_extras.logit_bias[3]) - (-9.0)) < 1e-4
	assert prep.metadata_json.contains('"env":"prod"')

	// POST /v1/responses echoes metadata + output_text logprobs; GET /v1/responses/:id requires matching owner principal
	mut req_post := wiring_post('/v1/responses', '{"model":"test-model","input":"hi","store":true,"top_logprobs":2,"metadata":{"trace":"t-123"}}')
	req_post.header.set_custom('Authorization', 'Bearer owner-key-1') or { panic(err) }
	r_post := h.handle_responses(req_post)
	assert r_post.status_code == 200
	assert r_post.body.contains('"metadata":{"trace":"t-123"}')
	assert r_post.body.contains('"logprobs":[')
	post_obj := infra.decode_json_object(r_post.body) or { panic(err) }
	rid := (post_obj['id'] or { panic('missing id') }).str()
	r_get_anon := h.handle_get_response(wiring_get('/v1/responses/${rid}'), rid)
	assert r_get_anon.status_code == 404
	mut req_get_wrong := wiring_get('/v1/responses/${rid}')
	req_get_wrong.header.set_custom('Authorization', 'Bearer wrong-key') or { panic(err) }
	r_get_wrong := h.handle_get_response(req_get_wrong, rid)
	assert r_get_wrong.status_code == 404
	mut req_get := wiring_get('/v1/responses/${rid}')
	req_get.header.set_custom('Authorization', 'Bearer owner-key-1') or { panic(err) }
	r_get := h.handle_get_response(req_get, rid)
	assert r_get.status_code == 200
	assert r_get.body.contains('"metadata":{"trace":"t-123"}')
	lpw_emit_param_receipt('llm.responses_n_logprobs_cache_key_metadata', 'test_responses_n_reject_logprobs_prompt_cache_key_and_metadata')
}

fn test_embeddings_base64_and_invalid_encoding_format() {
	vec := [f32(1.0), f32(-2.5), f32(0.25)]
	b64 := openai.encode_embedding_f32_base64(vec)
	raw := base64.decode(b64)
	assert raw.len == 12
	for i, want in vec {
		off := i * 4
		bits := u32(raw[off]) | (u32(raw[off + 1]) << 8) | (u32(raw[off + 2]) << 16) | (u32(raw[off + 3]) << 24)
		got := math.f32_from_bits(bits)
		assert math.abs(f64(got) - f64(want)) < 1e-6
	}
	_, mut h := make_wiring_test_handler(none)
	r_bad := h.handle_embeddings(wiring_post('/v1/embeddings', '{"input":"hello","encoding_format":"xml"}'))
	assert r_bad.status_code == 400

	// /v1/rerank return_documents: true includes document text & title; false omits it
	res := [openai.RerankResult{ index: 1, relevance_score: 0.9 },
		openai.RerankResult{ index: 0, relevance_score: 0.2 }]
	docs := ['alpha doc', 'beta doc']
	titles := ['', 'Beta Title']
	with_docs := openai.format_rerank_results_json(res, docs, titles, 2, true)
	assert with_docs.contains('"document":{"text":"beta doc","title":"Beta Title"}')
	assert with_docs.contains('"document":{"text":"alpha doc"}')
	without_docs := openai.format_rerank_results_json(res, docs, titles, 2, false)
	assert !without_docs.contains('"document":')
	lpw_emit_param_receipt('llm.embeddings_base64_rerank_docs', 'test_embeddings_base64_and_invalid_encoding_format')
}

fn test_h422_max_tokens_validation_and_structured_outputs_type_guard() {
	// 1. validate_max_tokens_fields accepts absent, explicit null, and positive integers (>= 1).
	for ok_json in [
		'{}',
		'{"max_tokens":null}',
		'{"max_completion_tokens":null}',
		'{"max_new_tokens":null}',
		'{"max_tokens":null,"max_completion_tokens":32}',
		'{"max_tokens":1}',
		'{"max_tokens":128}',
		'{"max_new_tokens":"64"}',
	] {
		m := infra.decode_json_object(ok_json) or { panic(err) }
		_ = infra.validate_max_tokens_fields(m) or {
			assert false, 'expected valid max_tokens for ${ok_json}, got ${err}'
			return
		}
	}
	null_m := infra.decode_json_object('{"max_tokens":null}') or { panic(err) }
	assert (infra.validate_max_tokens_fields(null_m) or { panic(err) }) == -1
	combo_m := infra.decode_json_object('{"max_tokens":null,"max_completion_tokens":32}') or { panic(err) }
	assert (infra.validate_max_tokens_fields(combo_m) or { panic(err) }) == 32

	// 2. Invalid non-null values fail closed with HTTP 400 across all 3 aliases.
	_, mut h := make_wiring_test_handler(fn (_ []u32, _ policy.SamplerParams, _ policy.LoopDecision) srv_http.InferenceResult {
		return srv_http.InferenceResult{
			chunks:            ['ok']
			completion_tokens: 1
		}
	})
	for key in ['max_tokens', 'max_completion_tokens', 'max_new_tokens'] {
		for bad_val in ['"abc"', '1.5', '{}', '[]', 'true', '0', '-1'] {
			bad_obj := '{"${key}":${bad_val}}'
			bm := infra.decode_json_object(bad_obj) or { panic(err) }
			if _ := infra.validate_max_tokens_fields(bm) {
				assert false, 'expected validate_max_tokens_fields error for ${bad_obj}'
			}
			sp := infra.parse_sampler_params(bm)
			assert sp.max_tokens >= 1, 'parse_sampler_params must not store invalid/zero ${bad_obj}'
			chat_body := '{"model":"test-model","messages":[{"role":"user","content":"hi"}],"${key}":${bad_val}}'
			resp := h.handle_chat_completions(wiring_post('/v1/chat/completions', chat_body))
			assert resp.status_code == 400, 'expected HTTP 400 for ${bad_obj}, got ${resp.status_code}: ${resp.body}'
		}
	}
	// Live SSE stream_chat_completions_map also rejects invalid/zero max_tokens with HTTP 400.
	mut listener := net.listen_tcp(.ip, '127.0.0.1:0') or { panic(err) }
	defer {
		listener.close() or {}
	}
	addr := listener.addr() or { panic(err) }
	for s_bad in [
		'{"model":"test-model","stream":true,"max_tokens":"abc","messages":[{"role":"user","content":"hi"}]}',
		'{"model":"test-model","stream":true,"max_completion_tokens":0,"messages":[{"role":"user","content":"hi"}]}',
	] {
		mut cli := net.dial_tcp(addr.str()) or { panic(err) }
		mut srv := listener.accept() or { panic(err) }
		sm_req := infra.decode_json_object(s_bad) or { panic(err) }
		openai.stream_chat_completions_map(mut h.openai_st, sm_req, mut srv)
		srv.close() or {}
		mut buf := []u8{len: 1024}
		n := cli.read(mut buf) or { 0 }
		cli.close() or {}
		raw_resp := buf[..n].bytestr()
		assert raw_resp.contains('400 Bad Request') && raw_resp.contains('invalid_max_tokens'), 'expected stream 400 for ${s_bad}: ${raw_resp}'
	}
	// Mixed valid + invalid alias must also fail closed.
	mix_m := infra.decode_json_object('{"max_tokens":64,"max_completion_tokens":"abc"}') or { panic(err) }
	if _ := infra.validate_max_tokens_fields(mix_m) {
		assert false, 'expected mixed valid+invalid max_tokens aliases to fail closed'
	}
	// Explicit null remains HTTP 200 (default).
	r_null := h.handle_chat_completions(wiring_post('/v1/chat/completions', '{"model":"test-model","messages":[{"role":"user","content":"hi"}],"max_tokens":null}'))
	assert r_null.status_code == 200

	// 3. extract_template_json_validated fails closed on non-object structured_outputs without panicking.
	for bad_so in ['"bad"', '[1,2]', '42', 'true', 'null'] {
		sm := infra.decode_json_object('{"structured_outputs":${bad_so}}') or { panic(err) }
		if _, _ := infra.extract_template_json_validated(sm) {
			assert false, 'expected extract_template_json_validated to reject structured_outputs=${bad_so}'
		}
	}
	good_so := infra.decode_json_object('{"structured_outputs":{"json":{"type":"object"}}}') or { panic(err) }
	_, good_rf := infra.extract_template_json_validated(good_so) or { panic(err) }
	assert good_rf.contains('"json_schema"') && good_rf.contains('"type":"object"')
	lpw_emit_param_receipt('llm.h422_max_tokens_and_so_guard', 'test_h422_max_tokens_validation_and_structured_outputs_type_guard')
}
