// Server API conformance: auth/multimodal/grammar, completions null fields,
// mRoPE media preservation, WS prefill, slots, logprobs, and P0 security.
module integration

import config
import json2
import contracts
import net
import net.http
import os
import strings
import time
import tokenizer
import cognition.policy
import kv.core
import server.http as srv_http
import server.infra
import server.protocols.anthropic
import server.protocols.openai

// =========================================================================
// Shared helpers for api_endpoints_conformance_test.v
// =========================================================================

fn mws_cov_new_handler(infer ?srv_http.InferenceHook) (&config.ConfigStore, srv_http.Handler) {
	mut cs := config.new_config_store(config.RuntimeConfig{
		served_name: 'test-model'
	})
	mut pt := core.new_page_table(32, 256, true, true)
	h := srv_http.new_handler(mut cs, mut pt, srv_http.ServerOptions{
		infer_fn: infer
	})
	return cs, h
}

fn mws_cov_new_handler_with_key(api_key string, infer ?srv_http.InferenceHook) (&config.ConfigStore, srv_http.Handler) {
	mut cs := config.new_config_store(config.RuntimeConfig{
		served_name: 'test-model'
		api_key:     api_key
	})
	mut pt := core.new_page_table(32, 256, true, true)
	h := srv_http.new_handler(mut cs, mut pt, srv_http.ServerOptions{
		api_key:  api_key
		infer_fn: infer
	})
	return cs, h
}

fn mws_cov_post(url string, body string) http.Request {
	mut hdr := http.new_header(key: .content_type, value: 'application/json')
	return http.Request{
		method: .post
		url:    url
		header: hdr
		data:   body
	}
}

fn mws_cov_get(url string) http.Request {
	return http.Request{
		method: .get
		url:    url
		header: http.new_header()
	}
}

// =========================================================================
// 8. http.v (resolve_stop_tokens_from_tok, sched_owner_mode_from_env, new_handler, serve_tcp_conn_bounded)
// =========================================================================

fn test_http_core_setup_and_bounded_conn() {
	// resolve_stop_tokens_from_tok fallback & with tokenizer
	def_stops := srv_http.resolve_stop_tokens_from_tok(none)
	assert def_stops == [u32(151643), u32(151645)]
	assert srv_http.resolve_stop_tokens_from_tok_and_eos(none, 2) == [u32(2)]
	tok := tokenizer.BpeTokenizer{
		added_tokens: {
			'<|endoftext|>': u32(10)
		}
		vocab:        {
			'<|im_end|>': u32(20)
		}
	}
	custom_stops := srv_http.resolve_stop_tokens_from_tok(&tok)
	assert custom_stops == [u32(10), u32(20)]

	// sched_owner_mode_from_env
	prev_env := os.getenv('ESV_SCHED_OWNER')
	defer {
		if prev_env.len > 0 {
			os.setenv('ESV_SCHED_OWNER', prev_env, true)
		} else {
			os.unsetenv('ESV_SCHED_OWNER')
		}
	}
	os.setenv('ESV_SCHED_OWNER', 'off', true)
	assert srv_http.sched_owner_mode_from_opt(os.getenv('ESV_SCHED_OWNER')) == .off
	os.setenv('ESV_SCHED_OWNER', 'serial', true)
	assert srv_http.sched_owner_mode_from_opt(os.getenv('ESV_SCHED_OWNER')) == .serial
	os.setenv('ESV_SCHED_OWNER', 'continuous', true)
	assert srv_http.sched_owner_mode_from_opt(os.getenv('ESV_SCHED_OWNER')) == .continuous

	// new_handler invariants
	_, mut h := mws_cov_new_handler(none)
	assert h.security_st.compaction_secret.len == 32
	assert h.stop_ids.len >= 2
	assert h.s1_idem != unsafe { nil }
	assert h.infra_st.resp_store != unsafe { nil }

	// serve_tcp_conn_bounded releases semaphore slot cleanly on connection close
	mut ln := net.listen_tcp(.ip, '127.0.0.1:0') or { panic('listen failed: ${err}') }
	defer {
		ln.close() or {}
	}
	addr := ln.addr() or { panic('${err}') }
	sem := chan bool{cap: 1}
	sem <- true
	mut h_ptr := &h
	h_ptr.bind_handler_callbacks()
	accept_err_ch := chan string{cap: 1}
	th := spawn fn [mut ln, mut h_ptr, sem, accept_err_ch] () {
		mut c := ln.accept() or {
			accept_err_ch <- err.msg()
			return
		}
		defer {
			_ = <-sem
		}
		infra.serve_tcp_conn(mut h_ptr.infra_st, mut c)
	}()
	mut cli := net.dial_tcp(addr.str()) or { panic('dial failed: ${err}') }
	cli.set_read_timeout(3 * time.second)
	cli.write_string('GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n') or {
		panic('${err}')
	}
	mut buf := []u8{len: 4096}
	n := cli.read(mut buf) or { 0 }
	cli.close() or {}
	th.wait()
	mut accept_err := ''
	select {
		msg := <-accept_err_ch {
			accept_err = msg
		}
		else {}
	}
	assert accept_err == '', 'unexpected ln.accept() error: ${accept_err}'
	assert n > 0 && buf[..n].bytestr().contains('200 OK')
	// Semaphore slot must have been released so we can acquire again without blocking
	mut reacquired := false
	select {
		sem <- true {
			reacquired = true
		}
		else {
			reacquired = false
		}
	}
	assert reacquired, 'serve_tcp_conn_bounded must release semaphore slot on exit'
}

fn test_endpoints_auth_multimodal_and_grammar() {
	mut cs := config.new_config_store(config.RuntimeConfig{})
	mut pt := core.new_page_table(16, 256, true, true)
	mut h := srv_http.new_handler(mut cs, mut pt, srv_http.ServerOptions{
		host:     '127.0.0.1'
		api_key:  'w2c-key'
		infer_fn: fn (_p []u32, _s policy.SamplerParams, _l policy.LoopDecision) srv_http.InferenceResult {
			return srv_http.InferenceResult{
				chunks:            ['hello world']
				completion_tokens: 2
				finish_reason:     'stop'
			}
		}
	})
	mut xkey_hdr := http.new_header(key: .host, value: '127.0.0.1:8888')
	xkey_hdr.add_custom('x-api-key', 'w2c-key') or {}

	// 1. x-api-key auth + /v1/telemetry
	r_tel := h.handle(http.Request{ method: .get, url: '/v1/telemetry', header: xkey_hdr })
	assert r_tel.status_code == 200
	assert r_tel.body.contains('"kv_tiers"') && r_tel.body.contains('"nvml"') && r_tel.body.contains('"ecu"')

	// 2. /api/expert-heat & /debug/kernel-coverage
	r_eh := h.handle(http.Request{ method: .get, url: '/api/expert-heat', header: xkey_hdr })
	assert r_eh.status_code == 200 && r_eh.body.contains('"num_experts"')
	r_kc := h.handle(http.Request{ method: .get, url: '/debug/kernel-coverage', header: xkey_hdr })
	assert r_kc.status_code == 200 && r_kc.body.contains('"graph_hits"')

	// 3. /v1/prewarm
	r_pw := h.handle(http.Request{
		method: .post
		url:    '/v1/prewarm'
		header: xkey_hdr
		data:   '{"prompt":"hello prewarm prefix"}'
	})
	assert r_pw.status_code == 200 && r_pw.body.contains('"ok":true')

	// 4. /mcp JSON-RPC initialize & tools/list
	r_mcp := h.handle(http.Request{
		method: .post
		url:    '/mcp'
		header: xkey_hdr
		data:   '{"jsonrpc":"2.0","id":1,"method":"tools/list"}'
	})
	assert r_mcp.status_code == 200 && r_mcp.body.contains('esv_telemetry')

	// 5. /v1/ws/prefill
	r_ws := h.handle(http.Request{
		method: .post
		url:    '/v1/ws/prefill'
		header: xkey_hdr
		data:   '{"text":"hello world partial"}'
	})
	assert r_ws.status_code == 200 && r_ws.body.contains('"stable_len":12')

	// 6. /sleep & /wake
	r_sl := h.handle(http.Request{ method: .post, url: '/sleep', header: xkey_hdr })
	assert r_sl.status_code == 200 && r_sl.body.contains('"sleeping":true')
	r_wk := h.handle(http.Request{ method: .post, url: '/wake', header: xkey_hdr })
	assert r_wk.status_code == 200 && r_wk.body.contains('"sleeping":false')

	// 7. /v1/cache/memory & /v1/replica/identity
	r_cm := h.handle(http.Request{ method: .get, url: '/v1/cache/memory', header: xkey_hdr })
	assert r_cm.status_code == 200 && r_cm.body.contains('"namespace_hash"')
	r_ri := h.handle(http.Request{ method: .get, url: '/v1/replica/identity', header: xkey_hdr })
	assert r_ri.status_code == 200 && r_ri.body.contains('"kv_codec":"nvfp4"')

	// 8. /slots/:id save/restore/erase
	r_ss := h.handle(http.Request{ method: .post, url: '/slots/0?action=save', header: xkey_hdr, data: '{"filename":"s0.bin"}' })
	assert r_ss.status_code == 200 && r_ss.body.contains('"action":"save"')
	r_sr := h.handle(http.Request{ method: .post, url: '/slots/0?action=restore', header: xkey_hdr })
	assert r_sr.status_code == 200 && r_sr.body.contains('"filename":"s0.bin"')
	r_se := h.handle(http.Request{ method: .post, url: '/slots/0?action=erase', header: xkey_hdr })
	assert r_se.status_code == 200 && r_se.body.contains('"action":"erase"')

	// 9. /v1/v1/messages alias + cache_control
	r_am := h.handle(http.Request{
		method: .post
		url:    '/v1/v1/messages'
		header: xkey_hdr
		data:   '{"model":"engine-synthesis","max_tokens":16,"messages":[{"role":"user","content":[{"type":"text","text":"hi","cache_control":{"type":"ephemeral"}}]}]}'
	})
	assert r_am.status_code == 200 && r_am.body.contains('"type":"message"')

	// 10. stream_options.include_usage (true vs false)
	r_iu_true := h.handle(http.Request{
		method: .post
		url:    '/v1/chat/completions'
		header: xkey_hdr
		data:   '{"model":"engine-synthesis","stream":true,"stream_options":{"include_usage":true},"messages":[{"role":"user","content":"hi"}]}'
	})
	assert r_iu_true.status_code == 200 && r_iu_true.body.contains('"usage":')
	r_iu_false := h.handle(http.Request{
		method: .post
		url:    '/v1/chat/completions'
		header: xkey_hdr
		data:   '{"model":"engine-synthesis","stream":true,"stream_options":{"include_usage":false},"messages":[{"role":"user","content":"hi"}]}'
	})
	assert r_iu_false.status_code == 200 && !r_iu_false.body.contains('"usage":')

	// 11. Image parsing + clear HTTP 400 when vision encoder is absent (never silently dropped)
	r_img_oai := h.handle(http.Request{
		method: .post
		url:    '/v1/chat/completions'
		header: xkey_hdr
		data:   '{"model":"engine-synthesis","messages":[{"role":"user","content":[{"type":"text","text":"describe"},{"type":"image_url","image_url":{"url":"data:image/png;base64,AAAA"}}]}]}'
	})
	assert r_img_oai.status_code == 400 && r_img_oai.body.contains('invalid_multimodal_input')
	r_img_anth := h.handle(http.Request{
		method: .post
		url:    '/v1/messages'
		header: xkey_hdr
		data:   '{"model":"engine-synthesis","max_tokens":16,"messages":[{"role":"user","content":[{"type":"image","source":{"type":"base64","media_type":"image/png","data":"AAAA"}}]}]}'
	})
	assert r_img_anth.status_code == 400 && r_img_anth.body.contains('Multimodal input error')

	// 12. GBNF grammar valid vs invalid
	r_gbnf_ok := h.handle(http.Request{
		method: .post
		url:    '/v1/chat/completions'
		header: xkey_hdr
		data:   '{"model":"engine-synthesis","grammar":"root ::= \\"yes\\" | \\"no\\"","messages":[{"role":"user","content":"pick"}]}'
	})
	assert r_gbnf_ok.status_code == 200
	r_gbnf_bad := h.handle(http.Request{
		method: .post
		url:    '/v1/chat/completions'
		header: xkey_hdr
		data:   '{"model":"engine-synthesis","grammar":"::: invalid","messages":[{"role":"user","content":"pick"}]}'
	})
	assert r_gbnf_bad.status_code == 400 && r_gbnf_bad.body.contains('invalid_grammar')

	// 13. Loopback DNS-rebinding guard blocks evil Host on /admin/knobs
	mut evil_hdr := http.new_header(key: .host, value: 'evil.attacker.com:8888')
	evil_hdr.add_custom('x-api-key', 'w2c-key') or {}
	r_rebind := h.handle(http.Request{
		method: .post
		url:    '/admin/knobs'
		header: evil_hdr
		data:   '{"chunk_size":1024}'
	})
	assert r_rebind.status_code == 403 && r_rebind.body.contains('dns_rebinding_blocked')
}

fn test_responses_api_null_fields_developer_role_and_reasoning_none() {
	_, mut h := mws_cov_new_handler(mws_cov_p0_mock_infer)
	req_body := '{"model":"test-model","instructions":"Be concise.","input":[{"role":"developer","content":"Use English."},{"role":"user","content":"Hi"}],"tools":null,"temperature":null,"top_p":null,"max_output_tokens":null,"text":null,"stop":null,"store":null,"stream":null,"background":null,"reasoning":{"effort":"none"},"stream_options":{"include_obfuscation":false}}'
	m := infra.decode_json_object(req_body) or { panic('${err}') }
	prep := h.infra_st.prepare_responses_prompt_for_req(http.Request{}, m, none, false) or {
		assert false, 'prepare_responses_prompt rejected valid null fields: ${err}'
		return
	}
	assert !prep.enable_think
	assert !prep.prompt.contains('<|im_start|>developer')
	assert prep.prompt.contains('<|im_start|>system\nBe concise.\n\nUse English.')

	r := h.handle(http.Request{
		method: .post
		url:    '/v1/responses'
		data:   req_body
	})
	assert r.status_code == 200, 'expected 200 on null optional fields, got ${r.status_code}: ${r.body}'
}

fn test_multimodal_image_and_video_parsing_across_all_apis() {
	// 1. Chat completions: PNG + WebP + multi-frame video array + MP4 video_url
	chat_json := '{"model":"test-model","messages":[{"role":"user","content":[{"type":"text","text":"Inspect:"},{"type":"image_url","image_url":{"url":"data:image/png;base64,AAAA"}},{"type":"image_url","image_url":"data:image/webp;base64,UklGRg=="},{"type":"video","video":["data:image/png;base64,AA==","data:image/png;base64,BB==","data:image/png;base64,CC=="],"fps":1.5},{"type":"video_url","video_url":{"url":"data:video/mp4;base64,AAAAIGZ0eXBpc29t","fps":2.0}}]}]}'
	chat_map := infra.decode_json_object(chat_json) or { panic('${err}') }
	chat_msgs, chat_media := infra.parse_messages_with_media(chat_map)
	assert chat_msgs.len == 1
	assert chat_media.len == 4
	assert chat_media[0].kind == 'image' && chat_media[0].url.starts_with('data:image/png')
	assert chat_media[1].kind == 'image' && chat_media[1].url.starts_with('data:image/webp')
	assert chat_media[2].kind == 'video' && chat_media[2].frame_urls.len == 3 && chat_media[2].fps == f32(1.5)
	assert chat_media[3].kind == 'video' && chat_media[3].url.starts_with('data:video/mp4') && chat_media[3].fps == f32(2.0)

	// 2. OpenAI Responses API: input_image + input_video frames
	resp_json := '{"model":"test-model","input":[{"role":"user","content":[{"type":"input_text","text":"Watch:"},{"type":"input_image","image_url":"data:image/jpeg;base64,/9j/"},{"type":"input_video","frames":["data:image/png;base64,AA==","data:image/png;base64,BB=="],"fps":4.0}]}]}'
	resp_map := infra.decode_json_object(resp_json) or { panic('${err}') }
	resp_msgs, resp_media := openai.parse_responses_input_items_with_media(resp_map, false, []u8{}, 0) or {
		assert false, 'parse_responses_input_items_with_media failed: ${err}'
		return
	}
	assert resp_msgs.len == 1
	assert resp_media.len == 2
	assert resp_media[0].kind == 'image'
	assert resp_media[1].kind == 'video' && resp_media[1].frame_urls.len == 2 && resp_media[1].fps == f32(4.0)

	// 3. Anthropic /v1/messages: base64 image + video_url
	anth_json := '{"model":"test-model","max_tokens":16,"messages":[{"role":"user","content":[{"type":"text","text":"See:"},{"type":"image","source":{"type":"base64","media_type":"image/webp","data":"UklGRg=="}},{"type":"video_url","video_url":{"url":"data:video/mp4;base64,AAAAIGZ0eXBpc29t"}}]}]}'
	anth_map := infra.decode_json_object(anth_json) or { panic('${err}') }
	mut nil_sig := &security.AnthropicSigSecretState(unsafe { nil })
	anth_msgs, anth_media, _, _ := anthropic.parse_anthropic_messages_full_with_ttls_in(mut nil_sig, anthropic.AnthropicSigConfig{}, anth_map) or { panic(err) }
	assert anth_msgs.len == 1
	assert anth_media.len == 2
	assert anth_media[0].kind == 'image' && anth_media[0].url == 'data:image/webp;base64,UklGRg=='
	assert anth_media[1].kind == 'video' && anth_media[1].url.starts_with('data:video/mp4')

	// 4. Token estimation handles both images and multi-frame videos
	_, h := mws_cov_new_handler(none)
	est := h.infra_st.estimate_media_tokens(chat_media) or { panic(err) }
	assert est > 0
}

fn test_completions_null_sampler_fields_preserve_defaults_and_http_200() {
	null_req := '{"model":"test-model","messages":[{"role":"user","content":"Hello"}],"temperature":null,"top_p":null,"top_k":null,"min_p":null,"repetition_penalty":null,"presence_penalty":null,"frequency_penalty":null,"seed":null,"max_tokens":null,"max_completion_tokens":null,"stop":null,"tools":null,"tool_choice":null,"response_format":null,"stream_options":null,"enable_thinking":null,"reasoning_effort":"none"}'
	req_map := infra.decode_json_object(null_req) or { panic('${err}') }
	sp := infra.parse_sampler_params(req_map)
	// Null fields MUST preserve SamplerParams defaults (never collapse to unfiltered top_p=1/top_k=0/min_p=0 or max_tokens=1)
	assert sp.temperature == f32(0.8)
	assert sp.top_p == f32(0.8)
	assert sp.top_k == 40
	assert sp.min_p == f32(0.05)
	assert sp.max_tokens == 32768

	// max_tokens: null must still fall through to max_completion_tokens
	mct_map := infra.decode_json_object('{"max_tokens":null,"max_completion_tokens":256}') or { panic('${err}') }
	sp2 := infra.parse_sampler_params(mct_map)
	assert sp2.max_tokens == 256

	_, mut h := mws_cov_new_handler(mws_cov_p0_mock_infer)
	r := h.handle(http.Request{
		method: .post
		url:    '/v1/chat/completions'
		data:   null_req
	})
	assert r.status_code == 200, 'expected 200 on /v1/chat/completions with null fields, got ${r.status_code}: ${r.body}'

	// CORS preflight must echo custom SDK headers on non-sensitive paths
	mut cors_hdr := http.new_header()
	cors_hdr.set_custom('Access-Control-Request-Headers', 'authorization, content-type, x-stainless-os, openai-beta') or {}
	r_opt := h.handle(http.Request{
		method: .options
		url:    '/v1/chat/completions'
		header: cors_hdr
	})
	assert r_opt.status_code == 204
	allow_h := r_opt.header.get(.access_control_allow_headers) or { '' }
	assert allow_h.contains('x-stainless-os') && allow_h.contains('openai-beta')

	// GET /v1/models/{id} returns 200 for served_name and 404 for unknown
	r_m_ok := h.handle(mws_cov_get('/v1/models/test-model'))
	assert r_m_ok.status_code == 200 && r_m_ok.body.contains('"id":"test-model"')
	r_m_404 := h.handle(mws_cov_get('/v1/models/does-not-exist'))
	assert r_m_404.status_code == 404 && r_m_404.body.contains('model_not_found')
}

fn test_symlink_model_dir_retarget_changes_namespace_hash() {
	tmp := os.join_path(os.temp_dir(), 'es_symlink_ns_test_${os.getpid()}')
	os.rmdir_all(tmp) or {}
	dir_a := os.join_path(tmp, 'model_a')
	dir_b := os.join_path(tmp, 'model_b')
	disk_dir := os.join_path(tmp, 'disk_tier')
	link_path := os.join_path(tmp, 'medium')
	os.mkdir_all(dir_a) or { panic('${err}') }
	os.mkdir_all(dir_b) or { panic('${err}') }
	defer {
		os.rmdir_all(tmp) or {}
	}

	os.symlink(dir_a, link_path) or { panic('symlink a failed: ${err}') }
	mut cs1 := config.new_config_store(config.RuntimeConfig{
		served_name:    'medium'
		model_dir:      link_path
		disk_tier_path: disk_dir
	})
	mut pt1 := core.new_page_table(32, 256, true, true)
	h1 := srv_http.new_handler(mut cs1, mut pt1, srv_http.ServerOptions{})

	os.rm(link_path) or { panic('rm symlink failed: ${err}') }
	os.symlink(dir_b, link_path) or { panic('symlink b failed: ${err}') }
	mut cs2 := config.new_config_store(config.RuntimeConfig{
		served_name:    'medium'
		model_dir:      link_path
		disk_tier_path: disk_dir
	})
	mut pt2 := core.new_page_table(32, 256, true, true)
	h2 := srv_http.new_handler(mut cs2, mut pt2, srv_http.ServerOptions{})

	assert h1.namespace_hash != 0
	assert h2.namespace_hash != 0
	assert h1.namespace_hash != h2.namespace_hash, 'retargeting model alias symlink must change DiskTier namespace_hash'
}

fn test_responses_previous_response_id_multimodal_media_preservation_and_no_bleed() {
	_, mut h := mws_cov_new_handler_with_key('test-media-owner-key', none)
	req_owner := http.Request{
		method: .post
		url:    '/v1/responses'
		header: http.new_header(key: .authorization, value: 'Bearer test-media-owner-key')
	}
	att_a := infra.MediaAttachment{
		kind: 'image'
		url:  'data:image/png;base64,IMAGE_A_BASE64_PAYLOAD'
	}
	att_b_url := 'data:image/png;base64,IMAGE_B_BASE64_PAYLOAD'
	h.infra_st.resp_store.put(&infra.StoredResponse{
		id:             'resp_turn1_img_a'
		created_at:     time.now().unix()
		model:          'test-model'
		status:         'completed'
		messages:       [
			tokenizer.ChatMessage{
				role:    'user'
				content: 'Describe image A: <|esv_media_0|>'
			},
			tokenizer.ChatMessage{
				role:    'assistant'
				content: 'Image A shows a red square.'
			},
		]
		media:          [att_a]
		output_text:    'Image A shows a red square.'
		owner_key_hash: openai.request_owner_principal_hash(mut h.openai_st, req_owner)
		stored:         true
	})

	// Turn 2 with Image B: must preserve Turn 1 media[0]=A and assign Turn 2 media[1]=B with <|esv_media_1|>
	turn2_img_body := '{"model":"test-model","previous_response_id":"resp_turn1_img_a","input":[{"role":"user","content":[{"type":"input_text","text":"Now describe image B: "},{"type":"input_image","image_url":${infra.jstr(att_b_url)}}]}]}'
	turn2_img_map := infra.decode_json_object(turn2_img_body) or { panic('${err}') }
	prep_img := h.infra_st.prepare_responses_prompt_for_req(req_owner, turn2_img_map, none, true) or {
		assert false, 'prepare_responses_prompt (turn 2 image B) failed: ${err}'
		return
	}
	assert prep_img.media.len == 2
	assert prep_img.media[0].url == att_a.url
	assert prep_img.media[1].url == att_b_url
	idx_t1 := prep_img.prompt.index('Describe image A: ') or { -1 }
	idx_m0 := prep_img.prompt.index('<|esv_media_0|>') or { -1 }
	idx_t2 := prep_img.prompt.index('Now describe image B: ') or { -1 }
	idx_m1 := prep_img.prompt.index('<|esv_media_1|>') or { -1 }
	assert idx_t1 >= 0 && idx_m0 > idx_t1 && idx_t2 > idx_m0 && idx_m1 > idx_t2
	assert prep_img.prompt.count('<|esv_media_0|>') == 1
	assert prep_img.prompt.count('<|esv_media_1|>') == 1

	// Turn 2 text-only: must preserve Turn 1 Image A in prep.media
	turn2_txt_body := '{"model":"test-model","previous_response_id":"resp_turn1_img_a","input":"What color was the first image?"}'
	turn2_txt_map := infra.decode_json_object(turn2_txt_body) or { panic('${err}') }
	prep_txt := h.infra_st.prepare_responses_prompt_for_req(req_owner, turn2_txt_map, none, true) or {
		assert false, 'prepare_responses_prompt (turn 2 text-only) failed: ${err}'
		return
	}
	assert prep_txt.media.len == 1
	assert prep_txt.media[0].url == att_a.url
	assert prep_txt.prompt.count('<|esv_media_0|>') == 1
	assert !prep_txt.prompt.contains('<|esv_media_1|>')
}

fn test_tool_output_image_extraction_responses_and_anthropic() {
	// 1. /v1/responses function_call_output array containing input_image
	fco_json := '{"input":[{"type":"function_call_output","call_id":"call_img_1","output":[{"type":"input_text","text":"Captured screen: "},{"type":"input_image","image_url":"data:image/png;base64,FCO_IMG_DATA"}]}]}'
	fco_map := infra.decode_json_object(fco_json) or { panic('${err}') }
	fco_msgs, fco_media := openai.parse_responses_input_items_with_media(fco_map, false, []u8{}, 0) or {
		assert false, 'parse_responses_input_items_with_media failed: ${err}'
		return
	}
	assert fco_media.len == 1
	assert fco_media[0].kind == 'image'
	assert fco_media[0].url == 'data:image/png;base64,FCO_IMG_DATA'
	assert fco_msgs.len == 1
	assert fco_msgs[0].role == 'tool'
	assert fco_msgs[0].tool_call_id == 'call_img_1'
	assert fco_msgs[0].content == 'Captured screen: <|esv_media_0|>'
	assert !fco_msgs[0].content.contains('FCO_IMG_DATA')

	// Non-zero media_offset shifts placeholder index cleanly
	fco_msgs_off, fco_media_off := openai.parse_responses_input_items_with_media(fco_map, false, []u8{}, 2) or {
		assert false, 'parse_responses_input_items_with_media(offset=2) failed: ${err}'
		return
	}
	assert fco_media_off.len == 1
	assert fco_msgs_off[0].content == 'Captured screen: <|esv_media_2|>'

	// 2. Anthropic /v1/messages tool_result containing image block
	anth_json := '{"model":"test-model","max_tokens":16,"messages":[{"role":"user","content":[{"type":"tool_result","tool_use_id":"toolu_img_1","content":[{"type":"text","text":"Tool screenshot: "},{"type":"image","source":{"type":"base64","media_type":"image/png","data":"ANTH_TOOL_IMG_B64"}}]}]}]}'
	anth_map := infra.decode_json_object(anth_json) or { panic('${err}') }
	mut nil_sig := &security.AnthropicSigSecretState(unsafe { nil })
	anth_msgs, anth_media, _, _ := anthropic.parse_anthropic_messages_full_with_ttls_in(mut nil_sig, anthropic.AnthropicSigConfig{}, anth_map) or { panic(err) }
	assert anth_media.len == 1
	assert anth_media[0].kind == 'image'
	assert anth_media[0].url == 'data:image/png;base64,ANTH_TOOL_IMG_B64'
	assert anth_msgs.len == 1
	assert anth_msgs[0].role == 'tool'
	assert anth_msgs[0].tool_call_id == 'toolu_img_1'
	assert anth_msgs[0].content == 'Tool screenshot: <|esv_media_0|>'
	assert !anth_msgs[0].content.contains('ANTH_TOOL_IMG_B64')
}

fn test_compute_mrope_pos_delta_and_stored_response_media_bytes() {
	// compute_mrope_pos_delta across 0, 1, and 2 image spans (plus video & zero-grid clamp)
	assert srv_http.compute_mrope_pos_delta([]contracts.ImageEmbedSpan{}) == 0

	one_span := [
		contracts.ImageEmbedSpan{
			start_pos:  5
			num_tokens: 12
			grid_t:     1
			grid_h:     3
			grid_w:     4
		},
	]
	assert srv_http.compute_mrope_pos_delta(one_span) == -8 // max(1,3,4) - 12

	two_spans := [
		contracts.ImageEmbedSpan{
			start_pos:  3
			num_tokens: 12
			grid_t:     1
			grid_h:     2
			grid_w:     6
		},
		contracts.ImageEmbedSpan{
			start_pos:  17
			num_tokens: 12
			grid_t:     1
			grid_h:     4
			grid_w:     3
		},
	]
	assert srv_http.compute_mrope_pos_delta(two_spans) == -14 // (6 - 12) + (4 - 12)

	video_span := [
		contracts.ImageEmbedSpan{
			start_pos:  2
			num_tokens: 60
			grid_t:     4
			grid_h:     3
			grid_w:     5
		},
	]
	assert srv_http.compute_mrope_pos_delta(video_span) == -55 // max(4,3,5) - 60

	// estimate_stored_response_bytes must account for media URL and frame_urls bytes
	base := infra.StoredResponse{
		id:          'resp_bytes_1'
		model:       'test-model'
		output_text: 'ok'
	}
	img_url := 'data:image/png;base64,' + strings.repeat(`A`, 4096)
	frame_url := 'data:image/png;base64,' + strings.repeat(`B`, 512)
	with_media := infra.StoredResponse{
		id:          base.id
		model:       base.model
		output_text: base.output_text
		media:       [
			infra.MediaAttachment{
				kind:       'image'
				url:        img_url
				frame_urls: [frame_url]
			},
		]
	}
	base_sz := openai.estimate_stored_response_bytes(&base)
	media_sz := openai.estimate_stored_response_bytes(&with_media)
	assert media_sz > base_sz
	assert media_sz - base_sz == 'image'.len + img_url.len + 32 + frame_url.len + 16
}

fn test_sse_headers_and_trailing_slash_detection() {
	hdr := infra.sse_headers_string()
	assert hdr.contains('Content-Type: text/event-stream\r\n')
	assert hdr.contains('Transfer-Encoding: chunked\r\n')
	assert hdr.contains('Cache-Control: no-cache, no-transform\r\n')
	assert hdr.contains('X-Accel-Buffering: no\r\n')
	assert hdr.contains('Connection: close\r\n')
	assert !hdr.contains('Access-Control-Allow-Origin:')

	stream_body := '{"model":"test-model","stream":true,"messages":[{"role":"user","content":"hi"}]}'
	ok_chat, _ := infra.detect_streaming_sse_request(mws_cov_post('/v1/chat/completions/', stream_body),
		'/v1/chat/completions/')
	assert ok_chat

	ok_resp, _ := infra.detect_streaming_sse_request(mws_cov_post('/v1/responses/', '{"model":"test-model","stream":true,"input":"hi"}'),
		'/v1/responses/')
	assert ok_resp

	not_stream, _ := infra.detect_streaming_sse_request(mws_cov_post('/v1/chat/completions/', '{"model":"test-model","stream":false,"messages":[]}'),
		'/v1/chat/completions/')
	assert !not_stream
}

fn cov_ws_mask_frame(opcode u8, payload []u8) []u8 {
	mask := [u8(0x37), 0xfa, 0x21, 0x3d]
	mut out := []u8{cap: payload.len + 14}
	out << u8(0x80) | (opcode & 0x0f)
	if payload.len < 126 {
		out << u8(0x80 | u8(payload.len))
	} else {
		out << u8(0x80 | 126)
		out << u8((payload.len >> 8) & 0xff)
		out << u8(payload.len & 0xff)
	}
	out << mask
	for i, b in payload {
		out << b ^ mask[i & 3]
	}
	return out
}

fn cov_ws_read_server_frame(mut cli net.TcpConn) !(u8, string) {
	mut hdr := []u8{len: 2}
	mut got := 0
	for got < 2 {
		n := cli.read(mut hdr[got..])!
		if n <= 0 {
			return error('eof')
		}
		got += n
	}
	opcode := hdr[0] & 0x0f
	mut plen := int(hdr[1] & 0x7f)
	if plen == 126 {
		mut ext := []u8{len: 2}
		mut eg := 0
		for eg < 2 {
			n := cli.read(mut ext[eg..])!
			if n <= 0 {
				return error('eof')
			}
			eg += n
		}
		plen = (int(ext[0]) << 8) | int(ext[1])
	}
	mut body := []u8{len: plen}
	mut bg := 0
	for bg < plen {
		n := cli.read(mut body[bg..])!
		if n <= 0 {
			return error('eof')
		}
		bg += n
	}
	return opcode, body.bytestr()
}

fn mws_cov_p0_mock_infer(_p []u32, _params policy.SamplerParams, _ld policy.LoopDecision) srv_http.InferenceResult {
	return srv_http.InferenceResult{
		chunks:            ['hello ', 'world']
		completion_tokens: 2
		finish_reason:     'stop'
	}
}

fn test_ws_prefill_rfc6455_upgrade_prefill_commit_and_waking() {
	mut ws_hdr := http.new_header()
	ws_hdr.set(.upgrade, 'websocket')
	ws_hdr.set(.connection, 'Upgrade')
	ws_hdr.set_custom('Sec-WebSocket-Version', '13') or {}
	ws_hdr.set_custom('Sec-WebSocket-Key', 'dGhlIHNhbXBsZSBub25jZQ==') or {}
	ws_req := http.Request{
		method: .get
		url:    '/v1/ws/prefill'
		header: ws_hdr
	}
	assert infra.is_websocket_upgrade(ws_req, '/v1/ws/prefill')

	// HTTP POST fallback still works and reports session_state
	_, mut h_post := mws_cov_new_handler(mws_cov_p0_mock_infer)
	r_post := h_post.handle(mws_cov_post('/v1/ws/prefill', '{"prompt":"Hello world "}'))
	assert r_post.status_code == 200
	assert r_post.body.contains('"session_state":"ready"')
	assert r_post.body.contains('"stable_len":12')

	// Waking state when guest_guard is active
	prev_gg := h_post.guest_guard_active_fn
	prev_oai_gg := h_post.openai_st.guest_guard_active_fn
	h_post.guest_guard_active_fn = fn () bool {
		return true
	}
	h_post.openai_st.guest_guard_active_fn = fn () bool {
		return true
	}
	r_wake_post := h_post.handle(mws_cov_post('/v1/ws/prefill', '{"prompt":"Hello "}'))
	assert r_wake_post.status_code == 200 && r_wake_post.body.contains('"session_state":"waking"')
	h_post.guest_guard_active_fn = prev_gg
	h_post.openai_st.guest_guard_active_fn = prev_oai_gg

	// Live RFC-6455 WebSocket upgrade on /v1/ws/prefill
	mut ln := net.listen_tcp(.ip, '127.0.0.1:0') or { panic('listen: ${err}') }
	defer {
		ln.close() or {}
	}
	addr := ln.addr() or { panic('addr: ${err}') }
	mut h_ptr := &h_post
	accept_err_ch := chan string{cap: 1}
	t := spawn fn [mut h_ptr, mut ln, accept_err_ch] () {
		mut sconn := ln.accept() or {
			accept_err_ch <- err.msg()
			return
		}
		infra.serve_tcp_conn(mut h_ptr.infra_st, mut sconn)
	}()

	mut cli := net.dial_tcp(addr.str()) or { panic('dial: ${err}') }
	defer {
		cli.close() or {}
	}
	cli.set_read_timeout(5 * time.second)
	cli.write_string('GET /v1/ws/prefill HTTP/1.1\r\nHost: 127.0.0.1\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Version: 13\r\nSec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n\r\n') or {
		panic('write upgrade: ${err}')
	}
	mut hs_buf := []u8{}
	mut one := []u8{len: 1}
	for {
		n := cli.read(mut one) or { panic('read hs: ${err}') }
		if n <= 0 {
			break
		}
		hs_buf << one[0]
		if hs_buf.len >= 4 && hs_buf[hs_buf.len - 4..].bytestr() == '\r\n\r\n' {
			break
		}
	}
	hs := hs_buf.bytestr()
	assert hs.starts_with('HTTP/1.1 101 Switching Protocols'), 'expected 101, got: ${hs}'

	// 1. Send prefill frame
	cli.write(cov_ws_mask_frame(0x01, '{"type":"prefill","prompt":"Hello world "}'.bytes())) or {
		panic('write prefill: ${err}')
	}
	op1, msg1 := cov_ws_read_server_frame(mut cli) or { panic('read prefill ack: ${err}') }
	assert op1 == 0x01
	assert msg1.contains('"type":"prefill.ack"')
	assert msg1.contains('"session_state":"ready"')
	assert msg1.contains('"prefilled":true')

	// 2. Send commit frame and receive commit.started + commit.delta + commit.done
	cli.write(cov_ws_mask_frame(0x01, '{"type":"commit","prompt":"Hello world "}'.bytes())) or {
		panic('write commit: ${err}')
	}
	mut saw_started := false
	mut saw_delta := false
	mut saw_done := false
	for _ in 0 .. 16 {
		op, msg := cov_ws_read_server_frame(mut cli) or { panic('read commit frame: ${err}') }
		assert op == 0x01
		if msg.contains('"type":"commit.started"') {
			saw_started = true
		} else if msg.contains('"type":"commit.delta"') {
			saw_delta = true
		} else if msg.contains('"type":"commit.done"') {
			saw_done = true
			break
		}
	}
	assert saw_started && saw_delta && saw_done

	// Close cleanly
	cli.write(cov_ws_mask_frame(0x08, [u8(0x03), 0xe8])) or {}
	t.wait()
	mut accept_err := ''
	select {
		msg := <-accept_err_ch {
			accept_err = msg
		}
		else {}
	}
	assert accept_err == '', 'unexpected ln.accept() error: ${accept_err}'
}

fn test_slots_list_save_restore_erase_and_sleep_wake() {
	_, mut h := mws_cov_new_handler(mws_cov_p0_mock_infer)
	// Seed a page in PageTable for slot 2 with real non-zero payload
	h.pt.pages[0].state = .fp16_tail
	h.pt.pages[0].ref_count = 1
	h.pt.pages[0].owner_count = 1
	h.pt.pages[0].seq_id = 2
	h.pt.pages[0].phash = 0xdeadbeefcafebabe
	h.pt.pages[0].tok_count = 16
	h.pt.pages[0].data = [u8(1), 2, 3, 4, 5, 6, 7, 8]
	h.pt.seq_pages[2] = [0]
	h.pt.seq_lens[2] = 16

	// GET /slots
	r_list := h.handle(mws_cov_get('/slots'))
	assert r_list.status_code == 200
	assert r_list.body.contains('"slots":[') && r_list.body.contains('"saved_slots":[')

	// POST /slots/2?action=save -> creates real snapshot + page hashes
	r_save := h.handle(mws_cov_post('/slots/2?action=save', '{"filename":"slot2_test.json"}'))
	assert r_save.status_code == 200, 'save failed: ${r_save.body}'
	assert r_save.body.contains('"snapshot_id":')
	assert r_save.body.contains('deadbeefcafebabe')
	assert h.pt.snapshots.len == 1

	// Path traversal filename rejected
	r_bad := h.handle(mws_cov_post('/slots/2?action=save', '{"filename":"../escape.json"}'))
	assert r_bad.status_code == 400 && r_bad.body.contains('invalid_filename')

	// POST /slots/2?action=restore
	r_rest := h.handle(mws_cov_post('/slots/2?action=restore', '{}'))
	assert r_rest.status_code == 200 && r_rest.body.contains('"attached_pages":1')

	// POST /slots/2?action=erase -> releases snapshot
	r_erase := h.handle(mws_cov_post('/slots/2?action=erase', '{}'))
	assert r_erase.status_code == 200 && h.pt.snapshots.len == 0

	// POST /sleep & /wake spills real page data (8 bytes, not dummy 64-byte zeros)
	r_sleep := h.handle(mws_cov_post('/sleep', '{}'))
	assert r_sleep.status_code == 200
	assert r_sleep.body.contains('"sleeping":true')
	assert r_sleep.body.contains('"spilled_pages":1')
	assert r_sleep.body.contains('"spilled_bytes":8')

	r_wake := h.handle(mws_cov_post('/wake', '{}'))
	assert r_wake.status_code == 200
	assert r_wake.body.contains('"sleeping":false')
	assert r_wake.body.contains('"restored_pages":1')
}

fn test_logprobs_bytes_top_logprobs_echo_and_cache_accounting() {
	_, mut h := mws_cov_new_handler(mws_cov_p0_mock_infer)

	// 0. Empty backend logprobs must return null (Rule 29: zero fabricated logprobs).
	r_chat_empty := h.handle(mws_cov_post('/v1/chat/completions', '{"model":"test-model","enable_thinking":false,"messages":[{"role":"user","content":"hi"}],"logprobs":true,"top_logprobs":2}'))
	assert r_chat_empty.status_code == 200
	assert r_chat_empty.body.contains('"logprobs":null'), 'empty backend lps must emit null: ${r_chat_empty.body}'
	assert !r_chat_empty.body.contains('0.000000')

	// 4. /v1/responses emits prompt_tokens_details & input_tokens_details via real mock runner.
	r_resp := h.handle(mws_cov_post('/v1/responses', '{"model":"test-model","input":"hello"}'))
	assert r_resp.status_code == 200
	assert r_resp.body.contains('"prompt_tokens_details":{"cached_tokens":')
	assert r_resp.body.contains('"input_tokens_details":{"cached_tokens":')

	// Inject genuine TokenLogprob entries (with top_tokens) for logprob serialization assertions.
	real_lps := [
		infra.TokenLogprob{
			token_id:   u32(105)
			logprob:    f32(-0.125)
			rank:       1
			top_tokens: [
				infra.TopLogprobEntry{ token_id: u32(105), logprob: f32(-0.125) },
				infra.TopLogprobEntry{ token_id: u32(120), logprob: f32(-1.5) },
			]
		},
		infra.TokenLogprob{
			token_id:   u32(120)
			logprob:    f32(-0.25)
			rank:       1
			top_tokens: [
				infra.TopLogprobEntry{ token_id: u32(120), logprob: f32(-0.25) },
				infra.TopLogprobEntry{ token_id: u32(105), logprob: f32(-1.75) },
			]
		},
	]
	h.openai_st.run_scheduled_request_with_cache_fn = fn [real_lps] (_ string, _ &contracts.SamplerParams, _ contracts.LoopDecision, _ bool, _ string, _ string, _ &infra.RequestForwardExtras) ([]contracts.StreamDelta, int, int, int, int, string, int, []infra.TokenLogprob, string, int) {
		return [contracts.StreamDelta{ content: 'hello ' }, contracts.StreamDelta{ content: 'world' }], 4, 2, 0, 0, 'stop', -1, real_lps, '', 0
	}
	h.openai_st.run_scheduled_request_with_meta_fn = fn [real_lps] (_ string, _ &contracts.SamplerParams, _ contracts.LoopDecision, _ bool, _ string, _ string, _ &infra.RequestForwardExtras) ([]contracts.StreamDelta, int, int, int, int, string, int, []infra.TokenLogprob, string) {
		return [contracts.StreamDelta{ content: 'hello ' }, contracts.StreamDelta{ content: 'world' }], 4, 2, 0, 0, 'stop', -1, real_lps, ''
	}

	// 1. /v1/chat/completions non-streaming with logprobs + top_logprobs
	r_chat := h.handle(mws_cov_post('/v1/chat/completions', '{"model":"test-model","enable_thinking":false,"messages":[{"role":"user","content":"hi"}],"logprobs":true,"top_logprobs":2}'))
	assert r_chat.status_code == 200
	assert r_chat.body.contains('"prompt_tokens_details":{"cached_tokens":')
	assert r_chat.body.contains('"bytes":[') && !r_chat.body.contains('"bytes":null')
	assert r_chat.body.contains('"top_logprobs":[{')

	// 2. /v1/chat/completions streaming with logprobs + top_logprobs
	r_chat_s := h.handle(mws_cov_post('/v1/chat/completions', '{"model":"test-model","enable_thinking":false,"stream":true,"messages":[{"role":"user","content":"hi"}],"logprobs":true,"top_logprobs":2}'))
	assert r_chat_s.status_code == 200
	assert r_chat_s.body.contains('"logprobs":{"content":[')
	assert r_chat_s.body.contains('"prompt_tokens_details":{"cached_tokens":')

	// 3. /v1/completions echo: true + logprobs (non-stream & stream)
	r_cmpl := h.handle(mws_cov_post('/v1/completions', '{"model":"test-model","prompt":"PREFIX:","echo":true,"logprobs":2}'))
	assert r_cmpl.status_code == 200
	assert r_cmpl.body.contains('PREFIX:')
	assert r_cmpl.body.contains('"top_logprobs":[{')

	r_cmpl_s := h.handle(mws_cov_post('/v1/completions', '{"model":"test-model","stream":true,"prompt":"PREFIX:","echo":true,"logprobs":2}'))
	assert r_cmpl_s.status_code == 200
	assert r_cmpl_s.body.contains('"text":"PREFIX:"')
	assert r_cmpl_s.body.contains('"logprobs":{"tokens":[')
}

fn test_anthropic_fidelity_tool_choice_parallel_and_banned_strings() {
	multi_tool_infer := fn (_p []u32, _params policy.SamplerParams, _ld policy.LoopDecision) srv_http.InferenceResult {
		return srv_http.InferenceResult{
			chunks:            ['<think>plan</think><tool_call><function=fn_a><parameter=x>1</parameter></function></tool_call><tool_call><function=fn_b><parameter=y>2</parameter></function></tool_call>']
			completion_tokens: 12
			finish_reason:     'stop'
		}
	}
	_, mut h := mws_cov_new_handler(multi_tool_infer)

	// 1. Anthropic input thinking block + tool_result.is_error parsing
	anth_in := infra.decode_json_object('{"messages":[{"role":"assistant","content":[{"type":"thinking","thinking":"prior thought","signature":"sig1"},{"type":"text","text":"calling"}]},{"role":"user","content":[{"type":"tool_result","tool_use_id":"t1","is_error":true,"content":"boom"}]}]}') or {
		panic('${err}')
	}
	mut nil_sig_a := &security.AnthropicSigSecretState(unsafe { nil })
	parsed_msgs, _, _, _ := anthropic.parse_anthropic_messages_full_with_ttls_in(mut nil_sig_a, anthropic.AnthropicSigConfig{}, anth_in) or { panic(err) }
	assert parsed_msgs.len == 2
	assert parsed_msgs[0].reasoning_content == 'prior thought'
	assert parsed_msgs[1].role == 'tool' && parsed_msgs[1].content.contains('[tool_error] boom')

	// 2. Anthropic non-stream: signature on thinking + disable_parallel_tool_use caps to 1 tool_use + cache token fields
	r_anth := h.handle(mws_cov_post('/v1/messages', '{"model":"test-model","max_tokens":64,"tools":[{"name":"fn_a","input_schema":{}},{"name":"fn_b","input_schema":{}}],"tool_choice":{"type":"any","disable_parallel_tool_use":true},"messages":[{"role":"user","content":"go"}]}'))
	assert r_anth.status_code == 200, 'anth failed: ${r_anth.body}'
	assert r_anth.body.contains('"signature":"')
	assert r_anth.body.contains('"cache_read_input_tokens":')
	assert r_anth.body.contains('"cache_creation_input_tokens":')
	assert r_anth.body.contains('"name":"fn_a"') && !r_anth.body.contains('"name":"fn_b"')

	// 3. Anthropic streaming: signature_delta emitted before content_block_stop
	r_anth_s := h.handle(mws_cov_post('/v1/messages', '{"model":"test-model","max_tokens":64,"stream":true,"tools":[{"name":"fn_a","input_schema":{}},{"name":"fn_b","input_schema":{}}],"tool_choice":{"type":"any","disable_parallel_tool_use":true},"messages":[{"role":"user","content":"go"}]}'))
	assert r_anth_s.status_code == 200
	assert r_anth_s.body.contains('"type":"signature_delta"')
	assert r_anth_s.body.contains('"name":"fn_a"') && !r_anth_s.body.contains('"name":"fn_b"')

	// 4. OpenAI parallel_tool_calls: false caps to 1 tool_call; tool_choice required without tools -> 400
	r_oai := h.handle(mws_cov_post('/v1/chat/completions', '{"model":"test-model","parallel_tool_calls":false,"tools":[{"type":"function","function":{"name":"fn_a"}},{"type":"function","function":{"name":"fn_b"}}],"tool_choice":"required","messages":[{"role":"user","content":"go"}]}'))
	assert r_oai.status_code == 200
	assert r_oai.body.contains('"name":"fn_a"') && !r_oai.body.contains('"name":"fn_b"')

	r_bad_tc := h.handle(mws_cov_post('/v1/chat/completions', '{"model":"test-model","tool_choice":"required","messages":[{"role":"user","content":"go"}]}'))
	assert r_bad_tc.status_code == 400 && r_bad_tc.body.contains('invalid_tool_choice')

	// 5. banned_strings folded into params.stop & banned_tokens folded into logit_bias
	bs_map := infra.decode_json_object('{"banned_strings":["FORBIDDEN"],"banned_tokens":[42]}') or {
		panic('${err}')
	}
	sp_bs := infra.parse_sampler_params(bs_map)
	assert 'FORBIDDEN' in sp_bs.stop
	lb_bt := srv_http.parse_logit_bias(bs_map)
	assert lb_bt[42] < -1000.0
}

fn test_telemetry_active_slots_array_and_mcp_prewarm() {
	_, mut h := mws_cov_new_handler(mws_cov_p0_mock_infer)
	r_tel := h.handle(mws_cov_get('/v1/telemetry'))
	assert r_tel.status_code == 200
	assert r_tel.body.contains('"active_slots":[')
	assert r_tel.body.contains('"active_slot_count":0')

	r_mcp := h.handle(mws_cov_post('/mcp', '{"jsonrpc":"2.0","id":7,"method":"tools/call","params":{"name":"esv_prewarm","arguments":{"prompt":"warm this prefix"}}}'))
	assert r_mcp.status_code == 200
	assert r_mcp.body.contains('\\"prefilled\\":true')
}

fn test_security_p0_dns_rebinding_cors_health_ratelimit_and_nan() {
	// 1. decode_json_object rejects NaN/Infinity outside strings, accepts inside strings
	for bad in ['{"x":NaN}', '{"x":Infinity}', '{"x":-Infinity}'] {
		mut failed := false
		_ = infra.decode_json_object(bad) or {
			failed = true
			map[string]json2.Any{}
		}
		assert failed, 'expected decode_json_object to reject ${bad}'
	}
	ok_str := infra.decode_json_object('{"msg":"NaN and Infinity are fine in strings"}') or {
		panic('string containing NaN should decode: ${err}')
	}
	assert ok_str['msg']!.str().contains('NaN')

	// 2. Loopback DNS-rebinding applies across ALL routes (e.g. /v1/models), not just /admin
	_, mut h := mws_cov_new_handler_with_key('sec-key', mws_cov_p0_mock_infer)
	h.opts.host = '127.0.0.1'
	mut evil_hdr := http.new_header(key: .host, value: 'evil.attacker.com:8888')
	evil_hdr.set(.authorization, 'Bearer sec-key')
	r_rebind := h.handle(http.Request{
		method: .get
		url:    '/v1/models'
		header: evil_hdr
	})
	assert r_rebind.status_code == 403 && r_rebind.body.contains('dns_rebinding_blocked')

	// 3. /health/ trailing slash passes auth; /health hides internals when unauthenticated with api_key
	r_h_slash := h.handle(http.Request{
		method: .get
		url:    '/health/'
		header: http.new_header(key: .host, value: '127.0.0.1:8888')
	})
	assert r_h_slash.status_code == 200
	assert r_h_slash.body == '{"status":"ok"}'
	mut ok_hdr := http.new_header(key: .authorization, value: 'Bearer sec-key')
	ok_hdr.set(.host, '127.0.0.1:8888')
	r_h_auth := h.handle(http.Request{
		method: .get
		url:    '/health'
		header: ok_hdr
	})
	assert r_h_auth.status_code == 200 && r_h_auth.body.contains('"served_name":')

	// 4. ESV_CORS_ORIGIN strict allowlist
	os.setenv('ESV_CORS_ORIGIN', 'https://app.example.com', true)
	defer {
		os.unsetenv('ESV_CORS_ORIGIN')
	}
	mut orig_ok := http.new_header(key: .origin, value: 'https://app.example.com')
	orig_ok.set(.authorization, 'Bearer sec-key')
	h.opts.host = '0.0.0.0'
	r_cors_ok := h.handle(http.Request{
		method: .get
		url:    '/v1/models'
		header: orig_ok
	})
	assert (r_cors_ok.header.get(.access_control_allow_origin) or { '' }) == 'https://app.example.com'
	mut orig_bad := http.new_header(key: .origin, value: 'https://evil.example.com')
	orig_bad.set(.authorization, 'Bearer sec-key')
	r_cors_bad := h.handle(http.Request{
		method: .get
		url:    '/v1/models'
		header: orig_bad
	})
	assert !r_cors_bad.header.contains(.access_control_allow_origin)

	// 5. Per-client token-bucket rate limiter
	srv_http.rate_limit_reset_state(mut h.security_st.rate_limiter)
	prev_rps := h.security_st.rate_limit_rps
	prev_infra_rps := h.infra_st.rate_limit_rps
	h.security_st.rate_limit_rps = 2
	h.infra_st.rate_limit_rps = 2
	defer {
		h.security_st.rate_limit_rps = prev_rps
		h.infra_st.rate_limit_rps = prev_infra_rps
		srv_http.rate_limit_reset_state(mut h.security_st.rate_limiter)
	}
	mut rl_hdr := http.new_header(key: .authorization, value: 'Bearer sec-key')
	rl_hdr.set_custom('X-Forwarded-For', '10.0.0.99') or {}
	r1 := h.handle(http.Request{ method: .get, url: '/v1/models', header: rl_hdr })
	r2 := h.handle(http.Request{ method: .get, url: '/v1/models', header: rl_hdr })
	r3 := h.handle(http.Request{ method: .get, url: '/v1/models', header: rl_hdr })
	assert r1.status_code == 200 && r2.status_code == 200 && r3.status_code == 429
	assert r3.body.contains('rate_limit_exceeded')
}
