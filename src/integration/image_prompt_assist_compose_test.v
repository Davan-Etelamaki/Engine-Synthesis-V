// Unit tests for compositional reference naming, named_references validation,
// save_references/composite_ops/base_image normalization, named ControlNet source
// identifiers, Case B background-label invert_mask safety guard, and HTTP round-trip.
module integration

import config
import diffusion.core
import encoding.base64
import json2
import net
import net.http
import kv.core as kv_core
import server.http as srv_http
import server.image_routes
import server.infra
import server.prompt_assist

fn compose_format_prompt_assist_response_ex(action string, raw_content string, fallback_prompt string, fallback_neg string, ctx prompt_assist.PromptAssistModelContext, rev prompt_assist.PromptAssistReviewCtx) string {
	_, out := prompt_assist.format_prompt_assist_response_typed(action, raw_content, fallback_prompt, fallback_neg, &ctx, &rev)
	return out
}

fn compose_test_new_handler() (&config.ConfigStore, srv_http.Handler) {
	mut cs := config.new_config_store(config.RuntimeConfig{
		served_name: 'test-model'
	})
	mut pt := kv_core.new_page_table(32, 256, true, true)
	h := srv_http.new_handler(mut cs, mut pt, srv_http.ServerOptions{})
	return cs, h
}

fn compose_test_read_http_request(mut conn net.TcpConn) string {
	mut raw := []u8{cap: 65536}
	mut chunk := []u8{len: 16384}
	mut header_end := -1
	mut content_len := -1
	for raw.len < 1048576 {
		n := conn.read(mut chunk) or { break }
		if n <= 0 {
			break
		}
		raw << chunk[..n]
		if header_end < 0 {
			s := raw.bytestr()
			idx := s.index('\r\n\r\n') or { -1 }
			if idx >= 0 {
				header_end = idx + 4
				for line in s[..idx].split('\r\n') {
					if line.to_lower().starts_with('content-length:') {
						content_len = line['content-length:'.len..].trim_space().int()
						break
					}
				}
			}
		}
		if header_end >= 0 && content_len >= 0 && raw.len >= header_end + content_len {
			break
		}
		if header_end >= 0 && content_len < 0 {
			break
		}
	}
	return raw.bytestr()
}

fn compose_test_capture_server(reply_json string, cap_ch chan string) !(u16, thread) {
	mut listener := net.listen_tcp(.ip, '127.0.0.1:0')!
	port := listener.addr()!.port()!
	t := spawn fn (mut l net.TcpListener, body string, out chan string) {
		mut conn := l.accept() or {
			out <- ''
			return
		}
		out <- compose_test_read_http_request(mut conn)
		resp := 'HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: ${body.len}\r\nConnection: close\r\n\r\n${body}'
		conn.write_string(resp) or {}
		conn.close() or {}
		l.close() or {}
	}(mut listener, reply_json, cap_ch)
	return port, t
}

fn test_compose_ref_name_sanitization_and_named_refs() {
	assert prompt_assist.sanitize_prompt_assist_ref_name('  good_face-v2!@#  ') == 'good_face-v2'
	assert prompt_assist.sanitize_prompt_assist_ref_name('***') == ''
	assert prompt_assist.sanitize_prompt_assist_ref_name('a'.repeat(80)).len == 48
	assert prompt_assist.normalize_prompt_assist_cn_source('original') == 'original'
	assert prompt_assist.normalize_prompt_assist_cn_source('latest') == 'latest'
	assert prompt_assist.normalize_prompt_assist_cn_source('good_pose-1') == 'good_pose-1'
	assert prompt_assist.normalize_prompt_assist_cn_source('***') == 'original'

	valid_png := [u8(0x89), 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0x00, 0x00]
	png_b64 := base64.encode(valid_png)

	// null -> empty.
	s0, m0, b0, l0 := prompt_assist.parse_prompt_assist_named_refs_ex(json2.Any(json2.Null{}), []string{},
		[]string{}, []string{}) or { panic(err) }
	assert s0 == '' && m0.len == 0 && b0.len == 0 && l0.len == 0

	// Valid named reference with region, note, and image_b64.
	raw_ok := json2.decode[json2.Any]('[{"name":"face_v1","note":"sharp eyes","region":[0.2,0.1,0.6,0.5],"image_b64":"${png_b64}"},{"name":"arm_pose","note":"clean hand"}]') or {
		panic(err)
	}
	summary, mimes, b64s, labels := prompt_assist.parse_prompt_assist_named_refs_ex(raw_ok, ['image/png'],
		['__ex_0__'], ['ref_1']) or { panic(err) }
	assert summary.contains('face_v1 (ref slot #2) [0.20,0.10,0.60,0.50]: sharp eyes')
	assert summary.contains('arm_pose: clean hand')
	assert mimes.len == 2 && b64s.len == 2 && labels == ['ref_1', 'face_v1']

	// Exceeding 12 metadata entries fails closed.
	mut too_many := []string{}
	for i := 0; i < 13; i++ {
		too_many << '{"name":"ref_${i}"}'
	}
	if _, _, _, _ := prompt_assist.parse_prompt_assist_named_refs_ex(json2.decode[json2.Any]('[${too_many.join(',')}]') or {
		panic(err)
	}, []string{}, []string{}, []string{}) {
		assert false, 'expected >12 named_references error'
	}

	// Combined attached ref image limit (existing + distinct named_references <= 4) fails closed.
	png_b64_2 := base64.encode([u8(0x89), 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0x01, 0x02])
	raw_img_cap := json2.decode[json2.Any]('[{"name":"r1","image_b64":"${png_b64}"},{"name":"r2","image_b64":"${png_b64_2}"}]') or {
		panic(err)
	}
	if _, _, _, _ := prompt_assist.parse_prompt_assist_named_refs_ex(raw_img_cap, ['image/png', 'image/png',
		'image/png'], ['__ex_0__', '__ex_1__', '__ex_2__'], ['ref_1', 'ref_2', 'ref_3']) {
		assert false, 'expected combined >4 reference image limit error'
	}

	// Bad inputs fail closed.
	for bad in [
		'"not-array"',
		'["not-object"]',
		'[{"note":"missing name"}]',
		'[{"name":"***"}]',
		'[{"name":"ok","note":123}]',
		'[{"name":"ok","image_b64":123}]',
	] {
		if _, _, _, _ := prompt_assist.parse_prompt_assist_named_refs_ex(json2.decode[json2.Any](bad) or {
			panic(err)
		}, []string{}, []string{}, []string{}) {
			assert false, 'expected named_references rejection for ${bad}'
		}
	}
}

fn test_compose_save_refs_ops_and_case_b_invert_mask_guard() {
	// save_references (capped at 4) and composite_ops (capped at 8, feather [0,64], opacity [0,1]).
	save_raw := json2.decode[json2.Any]('[{"name":"face_ok!","source":"latest","region":[0.3,0.1,0.7,0.5],"note":"good face"},{"name":"bad","source":"***"},{"name":"r2","source":"original"},{"name":"r3","source":"face_ok"},{"name":"r4","source":"latest"},{"name":"r5","source":"latest"}]') or {
		panic(err)
	}
	save_ops := prompt_assist.parse_raw_save_references(save_raw)
	assert save_ops.len == 4
	assert save_ops[0].name == 'face_ok' && save_ops[0].source == 'latest' && save_ops[0].has_region
	assert save_ops[1].name == 'r2' && save_ops[1].source == 'original'

	comp_raw := json2.decode[json2.Any]('[{"ref":"face_ok","src_region":{"x1":0.2,"y1":0.1,"x2":0.6,"y2":0.5},"dst_region":[0.2,0.1,0.6,0.5],"feather":99,"opacity":1.5,"protect":true}]') or {
		panic(err)
	}
	comp_ops := prompt_assist.parse_raw_composite_ops(comp_raw)
	assert comp_ops.len == 1
	assert comp_ops[0].ref_name == 'face_ok' && comp_ops[0].feather == 64 && comp_ops[0].opacity == 1.0
		&& comp_ops[0].protect

	// Case B guard: all background labels flip invert_mask=true -> false.
	assert prompt_assist.prompt_assist_regions_all_background_labels([
		prompt_assist.PromptAssistRegion{ label: 'background', x1: 0.0, y1: 0.0, x2: 1.0, y2: 0.6 },
		prompt_assist.PromptAssistRegion{ label: 'Sky', x1: 0.0, y1: 0.0, x2: 1.0, y2: 0.4 },
	])
	assert !prompt_assist.prompt_assist_regions_all_background_labels([
		prompt_assist.PromptAssistRegion{ label: 'woman', x1: 0.3, y1: 0.1, x2: 0.7, y2: 0.9 },
	])

	ctx := prompt_assist.resolve_prompt_assist_model_context_with_state(&prompt_assist.PromptAssistState{}, 'RealVisXL_V5.0_Lightning_EXL3-5bit.safetensors',
		'sdxl', false, ['diffusers_xl_canny_full-EXL3-5bit'], [])
	case_b := compose_format_prompt_assist_response_ex('plan_edit',
		'{"edit_mode":"inpaint","prompt":"sunset sky","regions":[{"label":"background","x1":0.0,"y1":0.0,"x2":1.0,"y2":0.65}],"mask_params":{"invert_mask":true},"base_image":"good_base!","save_references":[{"name":"face_ok","source":"latest","region":[0.3,0.1,0.7,0.5],"note":"keep"}],"composite_ops":[{"ref":"face_ok","protect":true,"feather":16,"opacity":1.0}],"suggested_controlnets":[{"model":"diffusers_xl_canny_full-EXL3-5bit","preprocessor":"canny","weight":0.55,"source":"good_pose"}]}',
		'street', '', ctx, prompt_assist.PromptAssistReviewCtx{})
	cbm := (json2.decode[json2.Any](case_b) or { panic(err) }).as_map()
	assert (cbm['mask_params'] or { panic('missing') }).as_map()['invert_mask'] or {
		panic('missing')
	}.bool() == false
	assert (cbm['base_image'] or { panic('missing') }).str() == 'good_base'
	assert (cbm['save_references'] or { panic('missing') }).as_array().len == 1
	assert (cbm['composite_ops'] or { panic('missing') }).as_array().len == 1
	assert (cbm['suggested_controlnet'] or { panic('missing') }).as_map()['source'] or {
		panic('missing')
	}.str() == 'good_pose'

	// Foreground subject label with invert_mask=true stays intact.
	fg_out := compose_format_prompt_assist_response_ex('plan_edit',
		'{"edit_mode":"inpaint","prompt":"woman on beach","regions":[{"label":"woman","x1":0.3,"y1":0.1,"x2":0.7,"y2":0.95}],"mask_params":{"invert_mask":true}}',
		'woman', '', ctx, prompt_assist.PromptAssistReviewCtx{})
	fgm := (json2.decode[json2.Any](fg_out) or { panic(err) }).as_map()
	assert (fgm['mask_params'] or { panic('missing') }).as_map()['invert_mask'] or {
		panic('missing')
	}.bool() == true

	// HTTP 400 on invalid named_references and HTTP 200 round-trip forwarding summary + image.
	valid_png := [u8(0x89), 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0x00, 0x00]
	png_b64 := base64.encode(valid_png)
	mock_resp := '{"choices":[{"finish_reason":"stop","message":{"content":"{\\"satisfied\\":false,\\"edit_mode\\":\\"inpaint\\",\\"prompt\\":\\"final\\",\\"base_image\\":\\"original\\",\\"save_references\\":[{\\"name\\":\\"good_arm\\",\\"source\\":\\"latest\\"}],\\"composite_ops\\":[{\\"ref\\":\\"face_v1\\",\\"protect\\":true}]}"}}]}'
	cap_ch := chan string{cap: 1}
	port, t := compose_test_capture_server(mock_resp, cap_ch) or { panic(err) }
	_, mut h := compose_test_new_handler()
	prompt_assist.configure_prompt_assist_with_state(mut h.image_st.prompt_assist_st, 'http://127.0.0.1:${port}/v1/chat/completions',
		'workstation', '', '127.0.0.0/8') or { panic(err) }
	defer {
		prompt_assist.configure_prompt_assist_with_state(mut h.image_st.prompt_assist_st, '', '', '', '') or {}
	}
	r_bad := h.handle(http.Request{
		method: .post
		url:    '/v1/image/prompt-assist'
		data:   '{"action":"review_edit","prompt":"x","named_references":"bad"}'
	})
	assert r_bad.status_code == 400 && r_bad.body.contains('invalid_named_references')

	r_ok := h.handle(http.Request{
		method: .post
		url:    '/v1/image/prompt-assist'
		data:   '{"action":"review_edit","prompt":"x","named_references":[{"name":"face_v1","note":"sharp","image_b64":"${png_b64}"}]}'
	})
	assert r_ok.status_code == 200
	got_wire := <-cap_ch
	t.wait()
	assert got_wire.contains('Saved named references: face_v1 (ref slot #1): sharp')
	assert got_wire.contains('Image 1 (face_v1):')
	assert got_wire.count('"type":"image_url"') == 1
	assert r_ok.body.contains('"base_image":"original"')
	assert r_ok.body.contains('"save_references":[{"name":"good_arm"')
	assert r_ok.body.contains('"composite_ops":[{"ref":"face_v1"')
}

fn test_compose_workflow_plan_validation_and_roundtrip() {
	// null -> empty summary.
	assert (prompt_assist.parse_prompt_assist_workflow_plan_input(json2.Any(json2.Null{})) or { panic(err) }) == ''

	// Valid multi-step workflow plan formats cleanly into summary.
	raw_ok := json2.decode[json2.Any]('[{"step":1,"title":"Fix pose","goal":"clean arm","edit_mode":"inpaint","base_image":"original","save_as":"arm_v1!","status":"done"},{"step":2,"title":"Swap bg","goal":"sunset","edit_mode":"composite","base_image":"arm_v1","save_as":"final","status":"active"}]') or {
		panic(err)
	}
	sum := prompt_assist.parse_prompt_assist_workflow_plan_input(raw_ok) or { panic(err) }
	assert sum.contains('Step 1 [done, mode=inpaint, base=original, save_as=arm_v1]: Fix pose')
	assert sum.contains('Step 2 [active, mode=composite, base=arm_v1, save_as=final]: Swap bg')

	// >12 steps, non-array, and non-object entry fail closed.
	mut too_many := []string{}
	for i := 1; i <= 13; i++ {
		too_many << '{"step":${i},"title":"s${i}"}'
	}
	for bad in ['[${too_many.join(',')}]', '"bad"', '["not-obj"]'] {
		if _ := prompt_assist.parse_prompt_assist_workflow_plan_input(json2.decode[json2.Any](bad) or {
			panic(err)
		}) {
			assert false, 'expected workflow_plan rejection for ${bad}'
		}
	}

	// Output parsing clamps current_step_index [0, 12] and normalizes edit_mode/status/save_as.
	ctx := prompt_assist.resolve_prompt_assist_model_context_with_state(&prompt_assist.PromptAssistState{}, 'RealVisXL_V5.0_Lightning_EXL3-5bit.safetensors',
		'sdxl', false, [], [])
	plan_rules := prompt_assist.prompt_assist_plan_edit_rules(&ctx)
	rev_rules := prompt_assist.prompt_assist_review_edit_rules(&ctx, &prompt_assist.PromptAssistReviewCtx{
		pass_index: 1
		max_passes: 4
	})
	assert plan_rules.contains('full ordered "workflow_plan" upfront')
	assert rev_rules.contains('do NOT mark "satisfied":true while required planned steps remain "pending" or "active"')

	parsed_out := compose_format_prompt_assist_response_ex('review_edit',
		'{"satisfied":false,"prompt":"sunset","current_step_index":99,"workflow_plan":[{"step":1,"title":"Base","goal":"gen","edit_mode":"bogus","base_image":"orig!","save_as":"base_v1!","status":"weird"}]}',
		'base', '', ctx, prompt_assist.PromptAssistReviewCtx{
			pass_index: 1
			max_passes: 4
		})
	pm := (json2.decode[json2.Any](parsed_out) or { panic(err) }).as_map()
	assert (pm['current_step_index'] or { panic('missing') }).int() == 12
	w0 := (pm['workflow_plan'] or { panic('missing') }).as_array()[0].as_map()
	assert (w0['edit_mode'] or { panic('missing') }).str() == 'img2img'
	assert (w0['status'] or { panic('missing') }).str() == 'pending'
	assert (w0['save_as'] or { panic('missing') }).str() == 'base_v1'
	assert (w0['base_image'] or { panic('missing') }).str() == 'orig'

	// Non-edit action emits empty workflow_plan and current_step_index 0.
	enh_out := compose_format_prompt_assist_response_ex('enhance', '{"prompt":"nice","notes":"ok"}', 'x', '',
		ctx, prompt_assist.PromptAssistReviewCtx{})
	assert enh_out.contains('"workflow_plan":[],"current_step_index":0')

	// HTTP 400 on invalid workflow_plan and HTTP 200 round-trip forwarding Current workflow plan:.
	mock_resp := '{"choices":[{"finish_reason":"stop","message":{"content":"{\\"satisfied\\":false,\\"prompt\\":\\"next\\",\\"current_step_index\\":2,\\"workflow_plan\\":[{\\"step\\":1,\\"title\\":\\"Face\\",\\"goal\\":\\"ok\\",\\"edit_mode\\":\\"inpaint\\",\\"status\\":\\"done\\"},{\\"step\\":2,\\"title\\":\\"Bg\\",\\"goal\\":\\"sunset\\",\\"edit_mode\\":\\"composite\\",\\"status\\":\\"active\\"}]}"}}]}'
	cap_ch := chan string{cap: 1}
	port, t := compose_test_capture_server(mock_resp, cap_ch) or { panic(err) }
	_, mut h := compose_test_new_handler()
	prompt_assist.configure_prompt_assist_with_state(mut h.image_st.prompt_assist_st, 'http://127.0.0.1:${port}/v1/chat/completions',
		'workstation', '', '127.0.0.0/8') or { panic(err) }
	defer {
		prompt_assist.configure_prompt_assist_with_state(mut h.image_st.prompt_assist_st, '', '', '', '') or {}
	}
	r_bad := h.handle(http.Request{
		method: .post
		url:    '/v1/image/prompt-assist'
		data:   '{"action":"review_edit","prompt":"x","workflow_plan":"invalid"}'
	})
	assert r_bad.status_code == 400 && r_bad.body.contains('invalid_workflow_plan')

	r_ok := h.handle(http.Request{
		method: .post
		url:    '/v1/image/prompt-assist'
		data:   '{"action":"review_edit","prompt":"x","workflow_plan":[{"step":1,"title":"Face","goal":"fix","edit_mode":"inpaint","status":"active"}]}'
	})
	assert r_ok.status_code == 200
	got_wire := <-cap_ch
	t.wait()
	assert got_wire.contains('Current workflow plan:')
	assert got_wire.contains('Step 1 [active, mode=inpaint]: Face')
	assert r_ok.body.contains('"current_step_index":2')
	assert r_ok.body.contains('"workflow_plan":[{"step":1')
}

fn compose_test_two_shot_server(reply1 string, reply2 string, cap_ch chan string) !(u16, thread) {
	mut listener := net.listen_tcp(.ip, '127.0.0.1:0')!
	port := listener.addr()!.port()!
	t := spawn fn (mut l net.TcpListener, r1 string, r2 string, out chan string) {
		for idx, body in [r1, r2] {
			mut conn := l.accept() or { break }
			req_str := compose_test_read_http_request(mut conn)
			if idx == 1 {
				out <- req_str
			}
			resp := 'HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: ${body.len}\r\nConnection: close\r\n\r\n${body}'
			conn.write_string(resp) or {}
			conn.close() or {}
		}
		l.close() or {}
	}(mut listener, reply1, reply2, cap_ch)
	return port, t
}

fn test_compose_json_extraction_sanitizer_and_single_retry() {
	ctx := prompt_assist.resolve_prompt_assist_model_context_with_state(&prompt_assist.PromptAssistState{}, 'CyberRealisticXL-EXL3-5bit.safetensors', 'sdxl',
		false, [], [])
	rev := prompt_assist.PromptAssistReviewCtx{
		pass_index: 2
		max_passes: 8
	}

	// 1. Trailing prose with braces after '}' when input starts with '{'.
	r1 := compose_format_prompt_assist_response_ex('review_edit',
		'{"satisfied":false,"prompt":"emerald jacket"}\nNote: {extra text}', 'base', '', ctx, rev)
	m1 := (json2.decode[json2.Any](r1) or { panic(err) }).as_map()
	assert (m1['ok'] or { panic('missing') }).bool() == true
	assert (m1['prompt'] or { panic('missing') }).str() == 'emerald jacket'

	// 2. Leading prose + fenced json + trailing fence/prose.
	r2 := compose_format_prompt_assist_response_ex('plan_edit',
		'Sure, here is the plan:\n```json\n{"edit_mode":"inpaint","prompt":"red coat"}\n```\nHope this helps!',
		'base', '', ctx, rev)
	m2 := (json2.decode[json2.Any](r2) or { panic(err) }).as_map()
	assert (m2['ok'] or { panic('missing') }).bool() == true
	assert (m2['prompt'] or { panic('missing') }).str() == 'red coat'

	// 3. Trailing commas inside nested workflow_plan and regions.
	r3 := compose_format_prompt_assist_response_ex('review_edit',
		'{"satisfied":false,"prompt":"fixed","regions":[{"label":"coat","x1":0.2,"y1":0.2,"x2":0.8,"y2":0.8,},],"workflow_plan":[{"step":1,"title":"Fix","goal":"g","edit_mode":"inpaint","status":"active",},],}',
		'base', '', ctx, rev)
	m3 := (json2.decode[json2.Any](r3) or { panic(err) }).as_map()
	assert (m3['ok'] or { panic('missing') }).bool() == true
	assert (m3['regions'] or { panic('missing') }).as_array().len == 1
	assert (m3['workflow_plan'] or { panic('missing') }).as_array().len == 1

	// 4. Raw literal newline inside JSON string literal.
	r4 := compose_format_prompt_assist_response_ex('review_edit',
		'{"satisfied":false,"prompt":"green coat","notes":"line1\nline2"}', 'base', '', ctx, rev)
	m4 := (json2.decode[json2.Any](r4) or { panic(err) }).as_map()
	assert (m4['ok'] or { panic('missing') }).bool() == true
	assert (m4['notes'] or { panic('missing') }).str() == 'line1\nline2'

	// 5. Escaped quotes & braces inside string values + trailing prose.
	r5 := compose_format_prompt_assist_response_ex('plan_edit',
		'{"prompt":"clean","notes":"use {x} \\"quoted\\""} trailing notes', 'base', '', ctx, rev)
	m5 := (json2.decode[json2.Any](r5) or { panic(err) }).as_map()
	assert (m5['ok'] or { panic('missing') }).bool() == true
	assert (m5['notes'] or { panic('missing') }).str() == 'use {x} "quoted"'

	// 6. Genuinely truncated JSON still fails closed with exact notes + non-empty parse_error.
	r_trunc := compose_format_prompt_assist_response_ex('review_edit', '{"prompt":"cut off', 'base', '',
		ctx, rev)
	mt := (json2.decode[json2.Any](r_trunc) or { panic(err) }).as_map()
	assert (mt['ok'] or { panic('missing') }).bool() == false
	assert (mt['notes'] or { panic('missing') }).str() == 'assistant returned invalid or truncated JSON'
	assert (mt['parse_error'] or { panic('missing') }).str().len > 0

	// 7. End-to-end single corrective retry (temp 0.1) recovers from truncated call 1.
	bad_r := '{"choices":[{"finish_reason":"length","message":{"content":"{\\"prompt\\":\\"cut off"}}]}'
	good_r := '{"choices":[{"finish_reason":"stop","message":{"content":"{\\"satisfied\\":false,\\"prompt\\":\\"recovered coat\\"}"}}]}'
	cap_ch := chan string{cap: 1}
	port, t := compose_test_two_shot_server(bad_r, good_r, cap_ch) or { panic(err) }
	_, mut h := compose_test_new_handler()
	prompt_assist.configure_prompt_assist_with_state(mut h.image_st.prompt_assist_st, 'http://127.0.0.1:${port}/v1/chat/completions',
		'workstation', '', '127.0.0.0/8') or { panic(err) }
	defer {
		prompt_assist.configure_prompt_assist_with_state(mut h.image_st.prompt_assist_st, '', '', '', '') or {}
	}
	resp := h.handle(http.Request{
		method: .post
		url:    '/v1/image/prompt-assist'
		data:   '{"action":"review_edit","prompt":"coat"}'
	})
	assert resp.status_code == 200
	retry_wire := <-cap_ch
	t.wait()
	assert retry_wire.contains('"temperature":0.1')
	assert retry_wire.contains('MINIFIED single-line RFC 8259 JSON object')
	assert resp.body.contains('"ok":true')
	assert resp.body.contains('"prompt":"recovered coat"')
}

fn test_compose_template_inline_labels_dedup_mode_and_aliases() {
	ctx := prompt_assist.resolve_prompt_assist_model_context_with_state(&prompt_assist.PromptAssistState{}, 'CyberRealisticXL-EXL3-5bit.safetensors', 'sdxl',
		false, [], [])

	// 1. Final JSON template in both plan_edit and review_edit includes all 5 compositional keys.
	for rules in [
		prompt_assist.prompt_assist_plan_edit_rules(&ctx),
		prompt_assist.prompt_assist_review_edit_rules(&ctx, &prompt_assist.PromptAssistReviewCtx{
			pass_index: 1
			max_passes: 4
		}),
	] {
		idx := rules.index('OUTPUT FORMAT — Respond ONLY with ONE MINIFIED single-line JSON object') or {
			panic('missing OUTPUT FORMAT')
		}
		tmpl := rules[idx..]
		assert tmpl.contains('"base_image"')
		assert tmpl.contains('"save_references"')
		assert tmpl.contains('"composite_ops"')
		assert tmpl.contains('"workflow_plan"')
		assert tmpl.contains('"current_step_index"')
		assert tmpl.contains('"mask_shapes"')
		assert tmpl.contains('"layers"')
		assert tmpl.contains('"skip_diffusion"')
	}

	// 2. Inline labels + dedup across reference_images_b64 and named_references.
	png_hdr := [u8(0x89), 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]
	mut p1_bytes := png_hdr.clone()
	p1_bytes << [u8(1), 1]
	mut p2_bytes := png_hdr.clone()
	p2_bytes << [u8(2), 2]
	p1 := base64.encode(p1_bytes)
	p2 := base64.encode(p2_bytes)

	ref_raw := json2.decode[json2.Any]('["${p1}","${p1}","${p2}"]') or { panic(err) }
	rm, rb, rl := prompt_assist.parse_prompt_assist_ref_images_dedup(ref_raw) or { panic(err) }
	assert rb.len == 2
	assert rl == ['ref_1, ref_2', 'ref_3']

	nr_raw := json2.decode[json2.Any]('[{"name":"jacket_ref","image_b64":"${p2}"},{"name":"meta_only","note":"no img"}]') or {
		panic(err)
	}
	nr_sum, nr_m, nr_b, nr_l := prompt_assist.parse_prompt_assist_named_refs_ex(nr_raw, rm, rb, rl) or {
		panic(err)
	}
	assert nr_b.len == 2
	assert nr_l == ['ref_1, ref_2', 'ref_3, jacket_ref']
	assert nr_sum.contains('jacket_ref (ref slot #2)')
	assert nr_sum.contains('meta_only: no img')

	rev := prompt_assist.PromptAssistReviewCtx{
		mask_mime:  'image/png'
		mask_b64:   p1
		ref_mimes:  nr_m
		ref_b64s:   nr_b
		ref_labels: nr_l
	}
	plan_body := prompt_assist.build_prompt_assist_upstream_body_ex('workstation', 'plan_edit', &ctx, 'coat', '',
		'put jacket', '', 'image/png', p1, '', '', &rev)
	assert plan_body.contains('Image 1 (source/original):')
	assert plan_body.contains('Image 2 (active inpaint mask — white=edit, black=keep):')
	assert plan_body.contains('Image 3 (ref_1, ref_2):')
	assert plan_body.contains('Image 4 (ref_3, jacket_ref):')
	assert plan_body.count('"type":"image_url"') == 4
	assert plan_body.contains('- Image 1 (source/original)')
	assert plan_body.contains('- Image 4 (ref_3, jacket_ref)')

	rev_body := prompt_assist.build_prompt_assist_upstream_body_ex('workstation', 'review_edit', &ctx, 'coat',
		'', 'fix', '', 'image/png', p1, 'image/png', p2, &rev)
	assert rev_body.contains('Image 1 (latest edited / After):')
	assert rev_body.contains('Image 2 (original source / Before):')
	assert rev_body.contains('Image 3 (active inpaint mask — white=edit, black=keep):')
	assert rev_body.contains('Image 4 (ref_1, ref_2):')
	assert rev_body.contains('Image 5 (ref_3, jacket_ref):')
	assert rev_body.count('"type":"image_url"') == 5

	// 3. normalize_plan_edit preserves "composite" when comp_ops are present (and downgrades without them).
	comp_norm := prompt_assist.normalize_plan_edit(&prompt_assist.PlanEditRawInput{
		raw_edit_mode:     'composite'
		has_composite_ops: true
	}, &ctx)
	assert comp_norm.edit_mode == 'composite'
	downgrade_norm := prompt_assist.normalize_plan_edit(&prompt_assist.PlanEditRawInput{
		raw_edit_mode:     'composite'
		has_composite_ops: false
	}, &ctx)
	assert downgrade_norm.edit_mode == 'img2img'
	inpaint_norm := prompt_assist.normalize_plan_edit(&prompt_assist.PlanEditRawInput{
		raw_edit_mode:     'composite'
		has_composite_ops: true
		regions:           [prompt_assist.PromptAssistRegion{
			label: 'coat'
			x1:    0.1
			y1:    0.1
			x2:    0.5
			y2:    0.5
		}]
	}, &ctx)
	assert inpaint_norm.edit_mode == 'inpaint'

	// 4. parse_raw_composite_ops aliases, {x,y,w,h}, string bool "true", and pixel-coord (>1.0) rejection.
	ops_raw := json2.decode[json2.Any]('[{"source":"jacket_ref","source_region":{"x":0.1,"y":0.2,"w":0.4,"h":0.5},"target_region":{"x":0.2,"y":0.1,"width":0.5,"height":0.6},"protect":"true","feather":12,"opacity":0.8},{"ref_name":"face_ok","src_region":[100,100,500,500],"dst_region":[0.1,0.1,0.5,0.5],"protect":"false"},{"src":"bad_wh","src_region":{"x":0.8,"y":0.2,"w":0.5,"h":0.3}}]') or {
		panic(err)
	}
	ops := prompt_assist.parse_raw_composite_ops(ops_raw)
	assert ops.len == 3
	assert ops[0].ref_name == 'jacket_ref'
	assert ops[0].has_src_region && ops[0].src_region.x1 == 0.1 && ops[0].src_region.x2 == 0.5
	assert ops[0].has_dst_region && ops[0].dst_region.y1 == 0.1 && ops[0].dst_region.y2 == 0.7
	assert ops[0].protect == true
	assert ops[0].feather == 12 && ops[0].opacity == 0.8
	// Pixel coords [100,100,500,500] are rejected (not clamped to [1,1,1,1]).
	assert !ops[1].has_src_region && ops[1].has_dst_region && ops[1].protect == false
	// {x:0.8, w:0.5} => x2=1.3 > 1.0 rejected.
	assert !ops[2].has_src_region

	// Also prove HTTP format_prompt_assist_response_ex preserves "edit_mode":"composite".
	r_comp := compose_format_prompt_assist_response_ex('plan_edit',
		'{"edit_mode":"composite","prompt":"jacket transfer","base_image":"original","composite_ops":[{"source":"jacket_ref","source_region":{"x":0.1,"y":0.2,"w":0.4,"h":0.5},"protect":"true"}]}',
		'base', '', ctx, rev)
	mc := (json2.decode[json2.Any](r_comp) or { panic(err) }).as_map()
	assert (mc['edit_mode'] or { panic('missing') }).str() == 'composite'
	assert (mc['composite_ops'] or { panic('missing') }).as_array().len == 1
	assert r_comp.contains('"protect":true')
}

fn test_image_edit_resize_mode_parse_and_http_reject() {
	assert (image_routes.parse_json_edit_resize_mode(map[string]json2.Any{}) or { panic(err) }) == .pad
	assert (image_routes.parse_json_edit_resize_mode(infra.decode_json_object('{"resize_mode":"crop"}') or {
		panic(err)
	}) or { panic(err) }) == .crop
	assert (image_routes.parse_json_edit_resize_mode(infra.decode_json_object('{"resize_mode":"stretch"}') or {
		panic(err)
	}) or { panic(err) }) == .stretch
	if _ := image_routes.parse_json_edit_resize_mode(infra.decode_json_object('{"resize_mode":"invalid"}') or {
		panic(err)
	}) {
		assert false, 'expected invalid resize_mode error'
	}
	if _ := image_routes.parse_json_edit_resize_mode(infra.decode_json_object('{"resize_mode":123}') or {
		panic(err)
	}) {
		assert false, 'expected non-string resize_mode error'
	}
	_, mut rh := compose_test_new_handler()
	json_bad := rh.image_st.handle_image_edit_v1(http.Request{
		method: .post
		url:    '/v1/images/edits'
		data:   '{"model":"m","prompt":"x","image_b64":"aGVsbG8=","resize_mode":"bogus"}'
	})
	assert json_bad.status_code == 400 && json_bad.body.contains('invalid_edit_options')
	json_ok := rh.image_st.handle_image_edit_v1(http.Request{
		method: .post
		url:    '/v1/images/edits'
		data:   '{"model":"m","prompt":"x","image_b64":"aGVsbG8=","resize_mode":"crop"}'
	})
	assert json_ok.status_code == 503
	mp_ct := 'multipart/form-data; boundary=rmb'
	mp_bad := '--rmb\r\nContent-Disposition: form-data; name="prompt"\r\n\r\nx\r\n--rmb\r\nContent-Disposition: form-data; name="image"; filename="i.png"\r\nContent-Type: image/png\r\n\r\n\x89PNG\r\n\x1a\n\r\n--rmb\r\nContent-Disposition: form-data; name="resize_mode"\r\n\r\nbogus\r\n--rmb--\r\n'
	mp_resp := rh.image_st.handle_image_edit_v1(http.Request{
		method: .post
		url:    '/v1/images/edits'
		header: http.new_header(key: .content_type, value: mp_ct)
		data:   mp_bad
	})
	assert mp_resp.status_code == 400 && mp_resp.body.contains('unknown edit resize mode')
	mp_ok := '--rmb\r\nContent-Disposition: form-data; name="prompt"\r\n\r\nx\r\n--rmb\r\nContent-Disposition: form-data; name="image"; filename="i.png"\r\nContent-Type: image/png\r\n\r\n\x89PNG\r\n\x1a\n\r\n--rmb\r\nContent-Disposition: form-data; name="resize_mode"\r\n\r\nstretch\r\n--rmb--\r\n'
	mp_ok_resp := rh.image_st.handle_image_edit_v1(http.Request{
		method: .post
		url:    '/v1/images/edits'
		header: http.new_header(key: .content_type, value: mp_ct)
		data:   mp_ok
	})
	assert mp_ok_resp.status_code == 503
}

fn test_image_edit_reference_images_b64_parse_and_autoguide() {
	png_b64 := base64.encode([u8(0x89), 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0x00, 0x00])
	// Missing and null -> empty.
	assert (image_routes.parse_json_reference_images_b64(map[string]json2.Any{}) or { panic(err) }).len == 0
	assert (image_routes.parse_json_reference_images_b64(infra.decode_json_object('{"reference_images_b64":null}') or {
		panic(err)
	}) or { panic(err) }).len == 0

	// 4 valid PNG refs accepted.
	ok4 := image_routes.parse_json_reference_images_b64(infra.decode_json_object('{"reference_images_b64":["${png_b64}","${png_b64}","${png_b64}","${png_b64}"]}') or {
		panic(err)
	}) or { panic(err) }
	assert ok4.len == 4

	// Reject non-array, >4 images, non-string, and invalid base64.
	for bad in [
		'{"reference_images_b64":"nope"}',
		'{"reference_images_b64":["${png_b64}","${png_b64}","${png_b64}","${png_b64}","${png_b64}"]}',
		'{"reference_images_b64":[123]}',
		'{"reference_images_b64":["!!!not-base64!!!"]}',
	] {
		if _ := image_routes.parse_json_reference_images_b64(infra.decode_json_object(bad) or { panic(err) }) {
			assert false, 'expected parse_json_reference_images_b64 error for ${bad}'
		}
	}

	// Auto-enables reference_guide (0.35 / 0.50) when weight == 0; preserves explicit weight > 0.
	base0 := core.ImageGenRequest{}
	b_auto, r_auto := image_routes.attach_edit_reference_images(&base0, [png_b64])
	assert r_auto.len == 1 && b_auto.reference_images_b64.len == 1
	assert b_auto.reference_guide.weight == f32(0.35)
	assert b_auto.reference_guide.style_fidelity == f32(0.50)
	base_custom := core.ImageGenRequest{
		reference_guide: core.ReferenceGuideConfig{
			weight:         0.72
			style_fidelity: 0.80
		}
	}
	b_cust, _ := image_routes.attach_edit_reference_images(&base_custom, [png_b64])
	assert b_cust.reference_guide.weight == f32(0.72)
	assert b_cust.reference_guide.style_fidelity == f32(0.80)

	// HTTP JSON POST /v1/images/edits rejects >4 and non-string with 400 invalid_edit_options; accepts <=4 (503 without engine).
	_, mut rh := compose_test_new_handler()
	r_gt4 := rh.image_st.handle_image_edit_v1(http.Request{
		method: .post
		url:    '/v1/images/edits'
		data:   '{"model":"m","prompt":"x","image_b64":"${png_b64}","reference_images_b64":["${png_b64}","${png_b64}","${png_b64}","${png_b64}","${png_b64}"]}'
	})
	assert r_gt4.status_code == 400 && r_gt4.body.contains('invalid_edit_options')
	r_ns := rh.image_st.handle_image_edit_v1(http.Request{
		method: .post
		url:    '/v1/images/edits'
		data:   '{"model":"m","prompt":"x","image_b64":"${png_b64}","reference_images_b64":[42]}'
	})
	assert r_ns.status_code == 400 && r_ns.body.contains('invalid_edit_options')
	r_ok := rh.image_st.handle_image_edit_v1(http.Request{
		method: .post
		url:    '/v1/images/edits'
		data:   '{"model":"m","prompt":"x","image_b64":"${png_b64}","reference_images_b64":["${png_b64}"]}'
	})
	assert r_ok.status_code == 503
}
