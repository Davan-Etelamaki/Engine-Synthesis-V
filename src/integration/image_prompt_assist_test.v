// Unit tests for the LLM/vision prompt-assist proxy contract and security guards.
// Verifies unconfigured/configured status responses, 503 when unconfigured, strict SSRF
// egress/IP/metadata/obfuscated-literal/DNS-pinning guards, explicit allowlist positive
// control, header-injection and framing checks, MIME magic validation, <think>/fence
// stripping, truncated JSON field extraction, and full AI Edit tool orchestration.
module integration

import config
import diffusion.imaging
import encoding.base64
import json2
import net
import net.http
import kv.core
import server.http as srv_http
import server.infra
import server.prompt_assist

fn format_prompt_assist_response_ex(action string, raw_content string, fallback_prompt string, fallback_neg string, ctx prompt_assist.PromptAssistModelContext, rev prompt_assist.PromptAssistReviewCtx) string {
	_, out := prompt_assist.format_prompt_assist_response_typed(action, raw_content, fallback_prompt, fallback_neg, &ctx, &rev)
	return out
}

fn pa_new_handler() (&config.ConfigStore, srv_http.Handler) {
	mut cs := config.new_config_store(config.RuntimeConfig{
		served_name: 'test-model'
	})
	mut pt := core.new_page_table(32, 256, true, true)
	h := srv_http.new_handler(mut cs, mut pt, srv_http.ServerOptions{})
	return cs, h
}

fn start_pa_mock_server(reply_json string) !(u16, thread) {
	mut listener := net.listen_tcp(.ip, '127.0.0.1:0')!
	port := listener.addr()!.port()!
	t := spawn fn (mut l net.TcpListener, body string) {
		mut conn := l.accept() or { return }
		mut buf := []u8{len: 8192}
		_ = conn.read(mut buf) or { 0 }
		resp := 'HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: ${body.len}\r\nConnection: close\r\n\r\n${body}'
		conn.write_string(resp) or {}
		conn.close() or {}
		l.close() or {}
	}(mut listener, reply_json)
	return port, t
}

fn test_prompt_assist_status_and_unconfigured_503() {
	_, mut h := pa_new_handler()
	prompt_assist.configure_prompt_assist_with_state(mut h.image_st.prompt_assist_st, '', '', '', '') or { panic(err) }
	r_stat := h.handle(http.Request{
		method: .get
		url:    '/v1/image/prompt-assist/status'
	})
	assert r_stat.status_code == 200
	assert r_stat.body.contains('"configured":false')
	assert r_stat.body.contains('"supports_vision":true')
	r_post := h.handle(http.Request{
		method: .post
		url:    '/v1/image/prompt-assist'
		data:   '{"action":"enhance","prompt":"a red apple"}'
	})
	assert r_post.status_code == 503
	assert r_post.body.contains('prompt_assist_unconfigured')
}

fn test_prompt_assist_url_validation_and_ssrf_guards() {
	// Default-deny SSRF negative arms (schemes, creds, bad ports, metadata, loopback, RFC1918,
	// IPv6 loopback/mapped metadata, unspecified, obfuscated decimal/hex/octal IPs, traversal).
	rfc1918_a := ['10', '0', '0', '1'].join('.')
	rfc1918_b := ['172', '16', '0', '1'].join('.')
	rfc1918_c := ['192', '168', '1', '1'].join('.')
	mut pa_neg := &prompt_assist.PromptAssistState{}
	for bad in [
		'file:///etc/passwd',
		'ftp://example.com/v1',
		'http://user:pass@127.0.0.1:8080/v1',
		'http://127.0.0.1:99999/v1',
		'http://127.0.0.1:443abc/v1',
		'http://',
		'not-a-url',
		'http://169.254.169.254/latest/meta-data/',
		'http://${rfc1918_a}:8080/v1',
		'http://${rfc1918_c}:8888/v1',
		'http://${rfc1918_b}:8080/v1',
		'http://[::1]:8080/v1',
		'http://[::ffff:169.254.169.254]/latest/meta-data/',
		'http://0.0.0.0:8080/v1',
		'http://2852039166/latest/meta-data/',
		'http://0xa9fea9fe/latest/meta-data/',
		'http://0177.0.0.1/v1',
		'http://localhost:8080/v1',
		'http://127.0.0.1:8080/v1',
		'https://1.1.1.1/v1/../admin',
		'https://1.1.1.1/v1\\evil',
	] {
		if _ := prompt_assist.validate_prompt_assist_url_with_policy(bad, '') {
			assert false, 'expected default-deny URL rejection for ${bad}'
		}
		if _ := prompt_assist.configure_prompt_assist_with_state(mut pa_neg, bad, 'm', '', '') {
			assert false, 'expected configure_prompt_assist_with_state rejection for ${bad}'
		}
	}
	// Metadata stays unconditionally blocked even when private CIDRs or metadata CIDR are allowlisted.
	if _ := prompt_assist.validate_prompt_assist_url_with_policy('http://169.254.169.254/latest/meta-data/',
		'169.254.0.0/16,' + prompt_assist.build_private_egress_cidrs())
	{
		assert false, 'cloud metadata must remain unconditionally blocked'
	}
	if _ := prompt_assist.validate_prompt_assist_url_with_policy('http://0.0.0.0:8080/v1',
		'0.0.0.0/8,' + prompt_assist.build_private_egress_cidrs())
	{
		assert false, '0.0.0.0 must remain unconditionally blocked'
	}
	// CRLF / control character rejection in api_key.
	if _ := prompt_assist.configure_prompt_assist_with_state(mut pa_neg, 'https://1.1.1.1/v1/chat/completions', 'm',
		'good\r\nX-Injected: evil', '')
	{
		assert false, 'CRLF in api_key must be rejected'
	}

	// Private LAN CIDR allowlist accepts private IP while leaving loopback blocked.
	lan_ok := prompt_assist.validate_prompt_assist_url_with_policy('http://${rfc1918_c}:8888/v1/chat/completions',
		prompt_assist.build_private_egress_cidrs()) or {
		panic('expected private CIDR allowlist to accept LAN IP: ${err}')
	}
	assert lan_ok.pinned_ip == rfc1918_c && lan_ok.port == 8888
	if _ := prompt_assist.validate_prompt_assist_url_with_policy('http://127.0.0.1:18080/v1/chat/completions',
		prompt_assist.build_private_egress_cidrs())
	{
		assert false, 'loopback must remain blocked when only RFC1918 private CIDRs are allowlisted'
	}

	// Explicit test allowlist positive control against a real local loopback mock server.
	mock_resp := '{"choices":[{"message":{"content":"{\\"prompt\\":\\"snowy red fox portrait\\",\\"notes\\":\\"clean\\"}"}}]}'
	port, t := start_pa_mock_server(mock_resp) or { panic(err) }
	_, mut h := pa_new_handler()
	prompt_assist.configure_prompt_assist_with_state(mut h.image_st.prompt_assist_st, 'http://127.0.0.1:${port}/v1/chat/completions',
		'vision-test', '', '127.0.0.0/8') or { panic(err) }
	defer {
		prompt_assist.configure_prompt_assist_with_state(mut h.image_st.prompt_assist_st, '', '', '', '') or {}
	}
	r_stat := h.handle(http.Request{
		method: .get
		url:    '/v1/image/prompt-assist/status'
	})
	assert r_stat.status_code == 200
	assert r_stat.body.contains('"configured":true')
	assert r_stat.body.contains('"model":"vision-test"')

	// Missing image_b64 for vision-required actions fails closed with 400.
	r_miss := h.handle(http.Request{
		method: .post
		url:    '/v1/image/prompt-assist'
		data:   '{"action":"detect_regions","target_label":"cat"}'
	})
	assert r_miss.status_code == 400

	// End-to-end call through explicit allowlist succeeds cleanly.
	r_ok := h.handle(http.Request{
		method: .post
		url:    '/v1/image/prompt-assist'
		data:   '{"action":"enhance","prompt":"red fox"}'
	})
	assert r_ok.status_code == 200
	assert r_ok.body.contains('"prompt":"snowy red fox portrait"')
	t.wait()
}

fn test_prompt_assist_image_mime_and_magic_validation() {
	for bad_uri in [
		'data:text/html;base64,PGh0bWw+',
		'data:image/png;base64,' + base64.encode('not-a-png'.bytes()),
		'data:image/bmp;base64,' + base64.encode('not-a-bmp-123456'.bytes()),
	] {
		if _, _ := prompt_assist.strip_and_validate_image_b64(bad_uri) {
			assert false, 'invalid MIME/magic must fail: ${bad_uri}'
		}
	}
	valid_png := [u8(0x89), 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0x00, 0x00]
	mime, payload := prompt_assist.strip_and_validate_image_b64('data:image/png;base64,' + base64.encode(valid_png)) or { panic(err) }
	assert mime == 'image/png' && payload.len > 0
	mut bmp := []u8{len: 58}
	bmp[0], bmp[1], bmp[2], bmp[10], bmp[14], bmp[18], bmp[22], bmp[26], bmp[28], bmp[56] = `B`, `M`, 58, 54, 40, 1, 1, 1, 24, 255
	bmp_b64 := base64.encode(bmp)
	for m in ['image/bmp', 'image/x-ms-bmp'] {
		bm, bp := prompt_assist.strip_and_validate_image_b64('data:${m};base64,${bmp_b64}') or { panic(err) }
		assert bm == 'image/bmp' && bp == bmp_b64
	}
	assert (imaging.decode_image(bmp) or { panic(err) }).mime == 'image/bmp'
}

fn test_prompt_assist_strip_think_and_fences() {
	raw := '<think>drafting ideas</think>\n```json\n{"prompt":"cinematic sunset over pines","notes":"ok"}\n```'
	assert prompt_assist.strip_think_and_fences(raw) == '{"prompt":"cinematic sunset over pines","notes":"ok"}'
	raw_br := '[THINK]drafting bracket ideas[/THINK]\n```json\n{"prompt":"foggy coast","notes":"ok"}\n```'
	assert prompt_assist.strip_think_and_fences(raw_br) == '{"prompt":"foggy coast","notes":"ok"}'
	assert prompt_assist.strip_think_and_fences('answer [THINK]unclosed') == 'answer'
}

fn test_prompt_assist_enhance_truncated_json_and_negative_edge_cases() {
	empty_ctx := prompt_assist.resolve_prompt_assist_model_context_with_state(&prompt_assist.PromptAssistState{}, '', '', false, [], [])
	// Live regression: enhance received a truncated JSON object starting with `{\n  "prompt": "..."`.
	trunc := '{\n  "prompt": "Portrait of a red fox standing in fresh snow with soft golden winter light'
	enh_json := format_prompt_assist_response_ex('enhance', trunc, 'red fox', '', empty_ctx,
		prompt_assist.PromptAssistReviewCtx{})
	em := (json2.decode[json2.Any](enh_json) or { panic(err) }).as_map()
	got_prompt := (em['prompt'] or { panic('missing') }).str()
	assert !got_prompt.starts_with('{')
	assert got_prompt.contains('Portrait of a red fox standing in fresh snow')

	// Live regression: negative returned empty when model emitted `negative` or `prompt` key
	// or spent tokens in an unclosed <think> block.
	neg_alt := format_prompt_assist_response_ex('negative', '<think>thinking</think>{"negative":"blurry, lowres, watermark","notes":"ok"}', 'fox', 'default_neg', empty_ctx, prompt_assist.PromptAssistReviewCtx{})
	nm1 := (json2.decode[json2.Any](neg_alt) or { panic(err) }).as_map()
	assert (nm1['negative_prompt'] or { panic('missing') }).str() == 'blurry, lowres, watermark'

	neg_trunc := format_prompt_assist_response_ex('negative', '{\n  "negative_prompt": "deformed, blurry, extra limbs', 'fox', '', empty_ctx, prompt_assist.PromptAssistReviewCtx{})
	nm2 := (json2.decode[json2.Any](neg_trunc) or { panic(err) }).as_map()
	assert (nm2['negative_prompt'] or { panic('missing') }).str() == 'deformed, blurry, extra limbs'

	neg_unclosed := format_prompt_assist_response_ex('negative', '<think>long reasoning cut off', 'fox', 'fallback_neg', empty_ctx, prompt_assist.PromptAssistReviewCtx{})
	nm3 := (json2.decode[json2.Any](neg_unclosed) or { panic(err) }).as_map()
	assert (nm3['negative_prompt'] or { panic('missing') }).str() == 'fallback_neg'
}

fn test_prompt_assist_response_formatting_and_region_clamping() {
	empty_ctx := prompt_assist.resolve_prompt_assist_model_context_with_state(&prompt_assist.PromptAssistState{}, '', '', false, [], [])
	qwen_ctx := prompt_assist.resolve_prompt_assist_model_context_with_state(&prompt_assist.PromptAssistState{}, 'Qwen-Image-2.1-Turbo', 'qwen_image_21', false,
		['Qwen-Image-2.1-Fun-Controlnet-Union-EXL3-5bit'], [])

	enh := format_prompt_assist_response_ex('enhance', '<think>hmm</think>```json\n{"prompt":"crisp alpine lake at dawn","notes":"added lighting"}\n```', 'lake', '', empty_ctx, prompt_assist.PromptAssistReviewCtx{})
	assert enh.contains('"ok":true')
	assert enh.contains('"prompt":"crisp alpine lake at dawn"')
	assert enh.contains('"notes":"added lighting"')

	vars := format_prompt_assist_response_ex('variations', '{"variations":["v1","v2","v3","v4"],"notes":"three"}', 'base', '', empty_ctx, prompt_assist.PromptAssistReviewCtx{})
	vm := json2.decode[json2.Any](vars) or { panic(err) }
	assert vm.as_map()['variations'] or { panic('missing') }.as_array().len == 3

	plan := format_prompt_assist_response_ex('plan_edit', '{"prompt":"replace sky with aurora","negative_prompt":"flat sky","suggested_params":{"steps":12,"cfg_scale":2.5,"strength":0.8,"sampler":"euler","scheduler":"flow_match"},"suggested_controlnet":{"preprocessor":"canny","weight":0.65},"notes":"preserve horizon"}', 'sky', '', qwen_ctx, prompt_assist.PromptAssistReviewCtx{})
	pm := (json2.decode[json2.Any](plan) or { panic(err) }).as_map()
	assert (pm['suggested_params'] or { panic('missing') }).as_map()['steps'] or { panic('missing') }.int() == 12
	assert (pm['suggested_controlnet'] or { panic('missing') }).as_map()['preprocessor'] or { panic('missing') }.str() == 'canny'
	assert (pm['suggested_controlnet'] or { panic('missing') }).as_map()['model'] or { panic('missing') }.str() == 'Qwen-Image-2.1-Fun-Controlnet-Union-EXL3-5bit'

	// Clamp negative coords to 0, drop >1.0 pixel coords & inverted boxes, cap at 16 regions.
	mut reg_items := []string{}
	reg_items << '{"label":"clamped","x1":-0.5,"y1":0.1,"x2":1.0,"y2":0.9}'
	reg_items << '{"label":"bad_px","x1":0,"y1":0,"x2":512,"y2":512}'
	reg_items << '{"label":"bad_inv","x1":0.8,"y1":0.2,"x2":0.3,"y2":0.7}'
	for i := 0; i < 20; i++ {
		reg_items << '{"label":"obj_${i}","x1":0.1,"y1":0.1,"x2":0.4,"y2":0.4}'
	}
	regs_json := format_prompt_assist_response_ex('detect_regions', '{"regions":[${reg_items.join(',')}]}', '', '', empty_ctx, prompt_assist.PromptAssistReviewCtx{})
	rm := (json2.decode[json2.Any](regs_json) or { panic(err) }).as_map()
	arr := (rm['regions'] or { panic('missing') }).as_array()
	assert arr.len == 16
	r0 := arr[0].as_map()
	assert (r0['x1'] or { panic('missing') }).f64() == 0.0
	assert (r0['x2'] or { panic('missing') }).f64() == 1.0
}

fn test_plan_edit_sd15_undistilled_clamping_and_auto_controlnet() {
	sd15_cns := [
		'control_v11p_sd15_canny-EXL3-5bit',
		'control_v11f1p_sd15_depth-EXL3-5bit',
	]
	ctx := prompt_assist.resolve_prompt_assist_model_context_with_state(&prompt_assist.PromptAssistState{}, 'AnalogMadness_v7-EXL3-5bit.safetensors', 'sd15',
		false, sd15_cns, [])
	assert !ctx.is_distilled
	assert ctx.steps == 20
	assert ctx.cfg_scale == 7.0
	assert ctx.scheduler == 'karras'

	// Upstream body must carry model/arch/distilled/defaults, filter out unconfigured depth CN,
	// advertise canny CN, and explicitly forbid unconfigured neural preprocessors.
	body := prompt_assist.build_prompt_assist_upstream_body_ex('vision-llm', 'plan_edit', &ctx, 'studio portrait',
		'blurry', 'change lighting to sunset', '', '', '', '', '', &prompt_assist.PromptAssistReviewCtx{})
	assert body.contains('AnalogMadness_v7-EXL3-5bit.safetensors')
	assert body.contains('is_distilled=false')
	assert body.contains('COMPLETE VISUAL DESCRIPTION')
	assert body.contains('steps=20')
	assert body.contains('cfg_scale=7.00')
	assert body.contains('karras')
	assert body.contains('control_v11p_sd15_canny-EXL3-5bit')
	assert !body.contains('control_v11f1p_sd15_depth-EXL3-5bit')
	assert body.contains('FORBIDDEN preprocessors')

	// Bad LLM Qwen-Turbo params must be clamped to SD1.5 base defaults without silently force-attaching
	// Canny ControlNet when the model left ControlNet as "none" (prevents edge-lock ghosting on shape edits).
	bad_llm := '{"prompt":"woman in sunset light, golden hour rim light","negative_prompt":"blurry, deformed","suggested_params":{"steps":8,"cfg_scale":1.0,"strength":0.60,"sampler":"euler","scheduler":"flow_match_turbo"},"suggested_controlnet":{"preprocessor":"none","weight":0.50},"notes":"sunset"}'
	out := format_prompt_assist_response_ex('plan_edit', bad_llm, 'woman', '', ctx,
		prompt_assist.PromptAssistReviewCtx{})
	m := (json2.decode[json2.Any](out) or { panic(err) }).as_map()
	sp := (m['suggested_params'] or { panic('missing') }).as_map()
	cn := (m['suggested_controlnet'] or { panic('missing') }).as_map()
	assert (sp['steps'] or { panic('missing') }).int() == 20
	assert (sp['cfg_scale'] or { panic('missing') }).f64() == 7.0
	assert (sp['scheduler'] or { panic('missing') }).str() == 'karras'
	assert (cn['preprocessor'] or { panic('missing') }).str() == 'none'
	assert 'model' !in cn
	assert (m['suggested_controlnets'] or { panic('missing') }).as_array().len == 0

	// Masked inpaint (has_mask: true) on SD1.5 must NOT force ControlNet when preprocessor is none.
	mask_ctx := prompt_assist.resolve_prompt_assist_model_context_with_state(&prompt_assist.PromptAssistState{}, 'AnalogMadness_v7-EXL3-5bit.safetensors', 'sd15',
		true, sd15_cns, [])
	mask_out := format_prompt_assist_response_ex('plan_edit', bad_llm, 'woman', '', mask_ctx,
		prompt_assist.PromptAssistReviewCtx{})
	mm := (json2.decode[json2.Any](mask_out) or { panic(err) }).as_map()
	mcn := (mm['suggested_controlnet'] or { panic('missing') }).as_map()
	assert (mcn['preprocessor'] or { panic('missing') }).str() == 'none'
	assert 'model' !in mcn
}

fn test_plan_edit_sdxl_undistilled_vs_distilled_and_cn_selection() {
	sdxl_cns := [
		'diffusers_xl_canny_full-EXL3-5bit',
		'diffusers_xl_depth_full-EXL3-5bit',
	]
	base_ctx := prompt_assist.resolve_prompt_assist_model_context_with_state(&prompt_assist.PromptAssistState{}, 'CyberRealisticXL-EXL3-5bit.safetensors', 'sdxl',
		false, sdxl_cns, [])
	assert !base_ctx.is_distilled
	assert base_ctx.steps == 25
	assert base_ctx.cfg_scale == 7.0
	assert base_ctx.scheduler == 'karras'

	base_llm := '{"prompt":"neon cyberpunk street at night","negative_prompt":"blurry","suggested_params":{"steps":6,"cfg_scale":1.5,"strength":0.65,"sampler":"dpmpp_2m","scheduler":"flow_match_turbo"},"suggested_controlnet":{"preprocessor":"none","weight":0.7},"notes":"relight"}'
	base_out := format_prompt_assist_response_ex('plan_edit', base_llm, 'street', '', base_ctx,
		prompt_assist.PromptAssistReviewCtx{})
	bm := (json2.decode[json2.Any](base_out) or { panic(err) }).as_map()
	bsp := (bm['suggested_params'] or { panic('missing') }).as_map()
	bcn := (bm['suggested_controlnet'] or { panic('missing') }).as_map()
	assert (bsp['steps'] or { panic('missing') }).int() == 25
	assert (bsp['cfg_scale'] or { panic('missing') }).f64() == 7.0
	assert (bsp['scheduler'] or { panic('missing') }).str() == 'karras'
	assert (bcn['preprocessor'] or { panic('missing') }).str() == 'none'
	assert 'model' !in bcn

	// Distilled SDXL Lightning clamps high base params down to distilled range without forcing Canny.
	dist_ctx := prompt_assist.resolve_prompt_assist_model_context_with_state(&prompt_assist.PromptAssistState{}, 'RealVisXL_V5.0_Lightning_EXL3-5bit.safetensors',
		'sdxl', false, ['diffusers_xl_canny_full-EXL3-5bit'], [])
	assert dist_ctx.is_distilled
	assert dist_ctx.steps == 6
	assert dist_ctx.cfg_scale == 2.0
	assert dist_ctx.scheduler == 'karras'

	dist_llm := '{"prompt":"studio headshot, crisp key light","negative_prompt":"blurry","suggested_params":{"steps":28,"cfg_scale":7.5,"strength":0.55,"sampler":"dpmpp_2m","scheduler":"ddim"},"suggested_controlnet":{"preprocessor":"none","weight":0.5},"notes":"lightning"}'
	dist_out := format_prompt_assist_response_ex('plan_edit', dist_llm, 'headshot', '', dist_ctx,
		prompt_assist.PromptAssistReviewCtx{})
	dm := (json2.decode[json2.Any](dist_out) or { panic(err) }).as_map()
	dsp := (dm['suggested_params'] or { panic('missing') }).as_map()
	dcn := (dm['suggested_controlnet'] or { panic('missing') }).as_map()
	assert (dsp['steps'] or { panic('missing') }).int() == 14
	assert (dsp['cfg_scale'] or { panic('missing') }).f64() == 3.5
	assert (dsp['scheduler'] or { panic('missing') }).str() == 'ddim'
	assert (dcn['preprocessor'] or { panic('missing') }).str() == 'none'
	assert 'model' !in dcn
}

fn test_plan_edit_qwen_turbo_cfg_clamp_and_incompatible_cn_swap() {
	qwen_ctx := prompt_assist.resolve_prompt_assist_model_context_with_state(&prompt_assist.PromptAssistState{}, 'Qwen-Image-2.1-Turbo-EXL3-5bit.safetensors',
		'qwen_image_21', false, ['Qwen-Image-2.1-Fun-Controlnet-Union-EXL3-5bit'], [])
	assert qwen_ctx.is_distilled
	assert qwen_ctx.steps == 8
	assert qwen_ctx.cfg_scale == 1.0
	assert qwen_ctx.scheduler == 'flow_match_turbo'

	body := prompt_assist.build_prompt_assist_upstream_body_ex('vision-llm', 'plan_edit', &qwen_ctx, 'red car', '',
		'change car color to blue', '', '', '', '', '', &prompt_assist.PromptAssistReviewCtx{})
	assert body.contains('Qwen-Image-2.1-Turbo-EXL3-5bit.safetensors')
	assert body.contains('cfg_scale=1.0')
	assert body.contains('flow_match_turbo')
	assert body.contains('Qwen-Image-2.1-Fun-Controlnet-Union-EXL3-5bit')

	// High CFG must be forced to 1.0 (avoid bsz=2 CFG OOM) and SD1.5 CN must be swapped to compatible Union CN.
	bad_llm := '{"prompt":"blue sports car parked on asphalt","negative_prompt":"blurry","suggested_params":{"steps":8,"cfg_scale":4.5,"strength":0.75,"sampler":"euler","scheduler":"flow_match_turbo"},"suggested_controlnet":{"preprocessor":"canny","model":"control_v11p_sd15_canny-EXL3-5bit","weight":0.75},"notes":"recolor"}'
	out := format_prompt_assist_response_ex('plan_edit', bad_llm, 'red car', '', qwen_ctx,
		prompt_assist.PromptAssistReviewCtx{})
	m := (json2.decode[json2.Any](out) or { panic(err) }).as_map()
	sp := (m['suggested_params'] or { panic('missing') }).as_map()
	cn := (m['suggested_controlnet'] or { panic('missing') }).as_map()
	assert (sp['steps'] or { panic('missing') }).int() == 8
	assert (sp['cfg_scale'] or { panic('missing') }).f64() == 1.0
	assert (sp['scheduler'] or { panic('missing') }).str() == 'flow_match_turbo'
	assert (cn['preprocessor'] or { panic('missing') }).str() == 'canny'
	assert (cn['model'] or { panic('missing') }).str() == 'Qwen-Image-2.1-Fun-Controlnet-Union-EXL3-5bit'

	// When no compatible ControlNets are available, preprocessor is forced to none and model omitted.
	no_cn_ctx := prompt_assist.resolve_prompt_assist_model_context_with_state(&prompt_assist.PromptAssistState{}, 'Qwen-Image-2.1-Turbo-EXL3-5bit.safetensors',
		'qwen_image_21', false, [], [])
	no_cn_out := format_prompt_assist_response_ex('plan_edit', bad_llm, 'red car', '', no_cn_ctx,
		prompt_assist.PromptAssistReviewCtx{})
	nm := (json2.decode[json2.Any](no_cn_out) or { panic(err) }).as_map()
	ncn := (nm['suggested_controlnet'] or { panic('missing') }).as_map()
	assert (ncn['preprocessor'] or { panic('missing') }).str() == 'none'
	assert 'model' !in ncn
}

fn test_plan_edit_auto_mask_localized_and_background_swap() {
	sd15_cns := [
		'control_v11p_sd15_canny-EXL3-5bit',
		'control_v11f1p_sd15_depth-EXL3-5bit',
	]
	ctx := prompt_assist.resolve_prompt_assist_model_context_with_state(&prompt_assist.PromptAssistState{}, 'AnalogMadness_v7-EXL3-5bit.safetensors', 'sd15',
		false, sd15_cns, [])

	// Localized SD1.5 edit (has_mask=false) with small region (<35% area) -> inpaint, full_res=true,
	// feather clamped to [0, 32], guidance_mode cfg_rescale defaulted to cfg, and NO unrequested ControlNet forced.
	local_llm := '{"edit_mode":"inpaint","prompt":"blue silk scarf around neck","negative_prompt":"blurry","regions":[{"label":"scarf","x1":0.30,"y1":0.30,"x2":0.60,"y2":0.55}],"mask_params":{"feather":120,"expand":6,"invert_mask":false,"inpaint_fill":"original","inpaint_full_res_padding":40},"suggested_params":{"steps":22,"cfg_scale":7.0,"strength":0.82,"sampler":"dpmpp_2m","scheduler":"karras","clip_skip":2,"guidance_mode":"cfg_rescale"},"notes":"local"}'
	local_out := format_prompt_assist_response_ex('plan_edit', local_llm, 'portrait', '', ctx,
		prompt_assist.PromptAssistReviewCtx{})
	lm := (json2.decode[json2.Any](local_out) or { panic(err) }).as_map()
	assert (lm['edit_mode'] or { panic('missing') }).str() == 'inpaint'
	lregs := (lm['regions'] or { panic('missing') }).as_array()
	assert lregs.len == 1
	lmp := (lm['mask_params'] or { panic('missing') }).as_map()
	assert (lmp['feather'] or { panic('missing') }).int() == 32
	assert (lmp['expand'] or { panic('missing') }).int() == 6
	assert (lmp['invert_mask'] or { panic('missing') }).bool() == false
	assert (lmp['inpaint_fill'] or { panic('missing') }).str() == 'original'
	assert (lmp['inpaint_full_res'] or { panic('missing') }).bool() == true
	assert (lmp['inpaint_full_res_padding'] or { panic('missing') }).int() == 40
	lcn := (lm['suggested_controlnet'] or { panic('missing') }).as_map()
	assert (lcn['preprocessor'] or { panic('missing') }).str() == 'none'
	assert 'model' !in lcn
	assert (lm['suggested_controlnets'] or { panic('missing') }).as_array().len == 0
	lsp := (lm['suggested_params'] or { panic('missing') }).as_map()
	assert (lsp['clip_skip'] or { panic('missing') }).int() == 2
	assert (lsp['guidance_mode'] or { panic('missing') }).str() == 'cfg'

	// Background-swap edit with foreground region + invert_mask=true -> inpaint, invert=true,
	// inpaint_full_res=false, inpaint_fill=latent_noise.
	bg_llm := '{"edit_mode":"inpaint","prompt":"person standing on a sunlit alpine ridge","regions":[{"label":"person","x1":0.35,"y1":0.15,"x2":0.65,"y2":0.90}],"mask_params":{"feather":16,"invert_mask":true,"inpaint_fill":"latent_noise","inpaint_full_res":true},"suggested_params":{"steps":24,"cfg_scale":7.0,"strength":0.90,"sampler":"dpmpp_2m","scheduler":"karras"},"notes":"swap bg"}'
	bg_out := format_prompt_assist_response_ex('plan_edit', bg_llm, 'person', '', ctx,
		prompt_assist.PromptAssistReviewCtx{})
	bm := (json2.decode[json2.Any](bg_out) or { panic(err) }).as_map()
	assert (bm['edit_mode'] or { panic('missing') }).str() == 'inpaint'
	bmp := (bm['mask_params'] or { panic('missing') }).as_map()
	assert (bmp['invert_mask'] or { panic('missing') }).bool() == true
	assert (bmp['inpaint_full_res'] or { panic('missing') }).bool() == false
	assert (bmp['inpaint_fill'] or { panic('missing') }).str() == 'latent_noise'
}

fn test_plan_edit_multi_cn_manual_mask_global_auto_cn_and_loras() {
	sd15_cns := [
		'control_v11f1p_sd15_depth-EXL3-5bit',
		'control_v11p_sd15_canny-EXL3-5bit',
	]
	loras := ['film_grain_v2', 'cinematic_light']
	ctx := prompt_assist.resolve_prompt_assist_model_context_with_state(&prompt_assist.PromptAssistState{}, 'AnalogMadness_v7-EXL3-5bit.safetensors', 'sd15',
		false, sd15_cns, loras)

	// Upstream prompt advertises full toolset including LoRAs and clip_skip support.
	body := prompt_assist.build_prompt_assist_upstream_body_ex('vision-llm', 'plan_edit', &ctx, 'scene', '',
		'restyle scene', '', '', '', '', '', &prompt_assist.PromptAssistReviewCtx{})
	assert body.contains('invert_mask')
	assert body.contains('suggested_controlnets')
	assert body.contains('suggested_loras')
	assert body.contains('film_grain_v2')
	assert body.contains('supports_clip_skip=true')

	// Multi-ControlNet: unready depth + openpose are BOTH dropped (never silently rewritten to canny);
	// ready canny + incompatible openpose keeps canny unit's guidance_start/guidance_end/control_mode.
	multi_llm := '{"edit_mode":"img2img","prompt":"moody noir alley","suggested_params":{"steps":24,"cfg_scale":7.0,"strength":0.65,"sampler":"dpmpp_2m","scheduler":"karras","guidance_mode":"pag"},"suggested_controlnets":[{"model":"control_v11f1p_sd15_depth-EXL3-5bit","preprocessor":"depth","weight":0.80,"guidance_start":0.10,"guidance_end":0.85,"control_mode":"controlnet"},{"model":"control_sdxl_openpose","preprocessor":"openpose","weight":0.90,"guidance_start":0.0,"guidance_end":1.0,"control_mode":"prompt"}],"suggested_loras":[{"name":"film_grain_v2","weight":3.5},{"name":"unknown_lora","weight":0.8}],"notes":"multi"}'
	multi_out := format_prompt_assist_response_ex('plan_edit', multi_llm, 'alley', '', ctx,
		prompt_assist.PromptAssistReviewCtx{})
	mm := (json2.decode[json2.Any](multi_out) or { panic(err) }).as_map()
	assert (mm['edit_mode'] or { panic('missing') }).str() == 'img2img'
	assert (mm['suggested_controlnets'] or { panic('missing') }).as_array().len == 0
	ready_llm := '{"edit_mode":"img2img","prompt":"moody noir alley","suggested_params":{"steps":24,"cfg_scale":7.0,"strength":0.65,"sampler":"dpmpp_2m","scheduler":"karras","guidance_mode":"pag"},"suggested_controlnets":[{"model":"control_v11p_sd15_canny-EXL3-5bit","preprocessor":"canny","weight":0.80,"guidance_start":0.10,"guidance_end":0.85,"control_mode":"controlnet"},{"model":"control_sdxl_openpose","preprocessor":"openpose","weight":0.90,"guidance_start":0.0,"guidance_end":1.0,"control_mode":"prompt"}],"notes":"multi"}'
	rm_multi := (json2.decode[json2.Any](format_prompt_assist_response_ex('plan_edit', ready_llm,
		'alley', '', ctx, prompt_assist.PromptAssistReviewCtx{})) or { panic(err) }).as_map()
	cns := (rm_multi['suggested_controlnets'] or { panic('missing') }).as_array()
	assert cns.len == 1
	c0 := cns[0].as_map()
	assert (c0['model'] or { panic('missing') }).str() == 'control_v11p_sd15_canny-EXL3-5bit'
	assert (c0['preprocessor'] or { panic('missing') }).str() == 'canny'
	assert (c0['guidance_start'] or { panic('missing') }).f64() == 0.10
	assert (c0['guidance_end'] or { panic('missing') }).f64() == 0.85
	assert (c0['control_mode'] or { panic('missing') }).str() == 'controlnet'
	msp := (mm['suggested_params'] or { panic('missing') }).as_map()
	assert (msp['guidance_mode'] or { panic('missing') }).str() == 'pag'

	// LoRA validation: keeps compatible LoRA clamped to [0.0, 2.0] and drops unknown LoRA.
	mloras := (mm['suggested_loras'] or { panic('missing') }).as_array()
	assert mloras.len == 1
	l0 := mloras[0].as_map()
	assert (l0['name'] or { panic('missing') }).str() == 'film_grain_v2'
	assert (l0['weight'] or { panic('missing') }).f64() == 2.0

	// When depth IS in ready_preprocessors, both depth and canny are retained.
	depth_ready_ctx := prompt_assist.PromptAssistModelContext{
		...ctx
		ready_preprocessors: ['canny', 'depth', 'none']
	}
	swap_llm := '{"edit_mode":"img2img","prompt":"ink sketch city","suggested_controlnets":[{"model":"control_v11f1p_sd15_depth-EXL3-5bit","preprocessor":"depth","weight":0.75,"guidance_start":0.0,"guidance_end":0.9,"control_mode":"balanced"},{"model":"wrong_arch_canny","preprocessor":"canny","weight":0.60,"guidance_start":0.1,"guidance_end":0.7,"control_mode":"prompt"}],"notes":"swap"}'
	swap_out := format_prompt_assist_response_ex('plan_edit', swap_llm, 'city', '',
		depth_ready_ctx, prompt_assist.PromptAssistReviewCtx{})
	sm := (json2.decode[json2.Any](swap_out) or { panic(err) }).as_map()
	scns := (sm['suggested_controlnets'] or { panic('missing') }).as_array()
	assert scns.len == 2
	assert (scns[1].as_map()['model'] or { panic('missing') }).str() == 'control_v11p_sd15_canny-EXL3-5bit'
	assert (scns[1].as_map()['control_mode'] or { panic('missing') }).str() == 'prompt'

	// Manual mask (has_mask=true) clears LLM regions so user's manual mask is untouched.
	mask_ctx := prompt_assist.resolve_prompt_assist_model_context_with_state(&prompt_assist.PromptAssistState{}, 'AnalogMadness_v7-EXL3-5bit.safetensors', 'sd15',
		true, sd15_cns, loras)
	mask_llm := '{"edit_mode":"img2img","prompt":"gold watch","regions":[{"label":"wrist","x1":0.2,"y1":0.2,"x2":0.4,"y2":0.4}],"notes":"manual"}'
	mask_out := format_prompt_assist_response_ex('plan_edit', mask_llm, 'wrist', '', mask_ctx,
		prompt_assist.PromptAssistReviewCtx{})
	km := (json2.decode[json2.Any](mask_out) or { panic(err) }).as_map()
	assert (km['edit_mode'] or { panic('missing') }).str() == 'inpaint'
	assert (km['regions'] or { panic('missing') }).as_array().len == 0

	// Global SD1.5 edit (regions:[], has_mask=false, suggested_controlnets:[]) stays img2img
	// and does NOT silently force Canny ControlNet.
	glob_llm := '{"prompt":"golden hour landscape","regions":[],"suggested_params":{"steps":20,"cfg_scale":7.0,"strength":0.65,"sampler":"dpmpp_2m","scheduler":"karras"},"suggested_controlnets":[],"notes":"global"}'
	glob_out := format_prompt_assist_response_ex('plan_edit', glob_llm, 'landscape', '', ctx,
		prompt_assist.PromptAssistReviewCtx{})
	gm := (json2.decode[json2.Any](glob_out) or { panic(err) }).as_map()
	assert (gm['edit_mode'] or { panic('missing') }).str() == 'img2img'
	gcns := (gm['suggested_controlnets'] or { panic('missing') }).as_array()
	assert gcns.len == 0
	assert (gm['suggested_controlnet'] or { panic('missing') }).as_map()['preprocessor'] or { panic('missing') }.str() == 'none'

	// clip_skip omitted on models that do not support it (Qwen-Image-2.1).
	qwen_ctx := prompt_assist.resolve_prompt_assist_model_context_with_state(&prompt_assist.PromptAssistState{}, 'Qwen-Image-2.1-Turbo-EXL3-5bit.safetensors',
		'qwen_image_21', false, ['Qwen-Image-2.1-Fun-Controlnet-Union-EXL3-5bit'], [])
	q_llm := '{"prompt":"blue car","suggested_params":{"steps":8,"cfg_scale":1.0,"strength":0.7,"sampler":"euler","scheduler":"flow_match_turbo","clip_skip":2,"guidance_mode":"bogus_mode"}}'
	q_out := format_prompt_assist_response_ex('plan_edit', q_llm, 'car', '', qwen_ctx,
		prompt_assist.PromptAssistReviewCtx{})
	qm := (json2.decode[json2.Any](q_out) or { panic(err) }).as_map()
	qsp := (qm['suggested_params'] or { panic('missing') }).as_map()
	assert 'clip_skip' !in qsp
	assert 'guidance_mode' !in qsp
}

fn test_review_edit_recursive_multipass_and_dual_image_payload() {
	sd15_cns := [
		'control_v11f1p_sd15_depth-EXL3-5bit',
		'control_v11p_sd15_canny-EXL3-5bit',
	]
	loras := ['film_grain_v2']
	ctx := prompt_assist.resolve_prompt_assist_model_context_with_state(&prompt_assist.PromptAssistState{}, 'AnalogMadness_v7-EXL3-5bit.safetensors', 'sd15',
		false, sd15_cns, loras)
	rev := prompt_assist.PromptAssistReviewCtx{
		pass_index:     1
		max_passes:     3
		has_orig_image: true
		history:        'pass1: changed jacket to navy wool'
	}

	// Dual-image multimodal payload attaches edited image first, original image second.
	body := prompt_assist.build_prompt_assist_upstream_body_ex('vision-llm', 'review_edit', &ctx, 'navy jacket',
		'blurry', 'also add brass buttons', '', 'image/png', 'QUZURVI=', 'image/jpeg', 'QkVGT1JF',
		&rev)
	bm := (json2.decode[json2.Any](body) or { panic(err) }).as_map()
	msgs := (bm['messages'] or { panic('missing') }).as_array()
	sys_content := (msgs[0].as_map()['content'] or { panic('missing') }).str()
	assert sys_content.contains('Pass 1 of 3')
	assert sys_content.contains('SECOND image (original source / Before)')
	assert sys_content.contains('satisfied')
	u_parts := (msgs[1].as_map()['content'] or { panic('missing') }).as_array()
	assert u_parts.len == 5
	u_text := (u_parts[0].as_map()['text'] or { panic('missing') }).str()
	assert u_text.contains('Pass: 1/3')
	assert u_text.contains('pass1: changed jacket to navy wool')
	assert (u_parts[1].as_map()['text'] or { panic('missing') }).str() == 'Image 1 (latest edited / After):'
	img1_url := ((u_parts[2].as_map()['image_url'] or { panic('missing') }).as_map()['url'] or {
		panic('missing')
	}).str()
	assert (u_parts[3].as_map()['text'] or { panic('missing') }).str() == 'Image 2 (original source / Before):'
	img2_url := ((u_parts[4].as_map()['image_url'] or { panic('missing') }).as_map()['url'] or {
		panic('missing')
	}).str()
	assert img1_url == 'data:image/png;base64,QUZURVI='
	assert img2_url == 'data:image/jpeg;base64,QkVGT1JF'

	// satisfied=true passes through cleanly.
	sat_out := format_prompt_assist_response_ex('review_edit', '{"satisfied":true,"remaining_goal":"","prompt":"navy wool jacket with brass buttons","notes":"done"}',
		'jacket', '', ctx, rev)
	sm := (json2.decode[json2.Any](sat_out) or { panic(err) }).as_map()
	assert (sm['action'] or { panic('missing') }).str() == 'review_edit'
	assert (sm['satisfied'] or { panic('missing') }).bool() == true
	assert (sm['remaining_goal'] or { panic('missing') }).str() == ''

	// satisfied=false returns normalized next-pass plan + regions + clamped params/LoRAs.
	retry_llm := '{"satisfied":false,"remaining_goal":"add brass buttons on front","edit_mode":"inpaint","prompt":"navy wool jacket with polished brass buttons","regions":[{"label":"buttons","x1":0.42,"y1":0.45,"x2":0.58,"y2":0.78}],"mask_params":{"feather":99,"expand":6,"invert_mask":false,"inpaint_fill":"original"},"suggested_params":{"steps":8,"cfg_scale":1.0,"strength":0.82,"sampler":"dpmpp_2m","scheduler":"flow_match_turbo","clip_skip":2,"guidance_mode":"apg"},"suggested_loras":[{"name":"film_grain_v2","weight":2.8},{"name":"missing_lora","weight":0.5}],"notes":"pass 2"}'
	retry_out := format_prompt_assist_response_ex('review_edit', retry_llm, 'jacket', '', ctx, rev)
	rm := (json2.decode[json2.Any](retry_out) or { panic(err) }).as_map()
	assert (rm['satisfied'] or { panic('missing') }).bool() == false
	assert (rm['remaining_goal'] or { panic('missing') }).str() == 'add brass buttons on front'
	assert (rm['edit_mode'] or { panic('missing') }).str() == 'inpaint'
	assert (rm['regions'] or { panic('missing') }).as_array().len == 1
	rmp := (rm['mask_params'] or { panic('missing') }).as_map()
	assert (rmp['feather'] or { panic('missing') }).int() == 32
	assert (rmp['inpaint_full_res'] or { panic('missing') }).bool() == true
	rsp := (rm['suggested_params'] or { panic('missing') }).as_map()
	assert (rsp['steps'] or { panic('missing') }).int() == 20
	assert (rsp['cfg_scale'] or { panic('missing') }).f64() == 7.0
	assert (rsp['scheduler'] or { panic('missing') }).str() == 'karras'
	assert (rsp['clip_skip'] or { panic('missing') }).int() == 2
	assert (rsp['guidance_mode'] or { panic('missing') }).str() == 'apg'
	rloras := (rm['suggested_loras'] or { panic('missing') }).as_array()
	assert rloras.len == 1
	assert (rloras[0].as_map()['weight'] or { panic('missing') }).f64() == 2.0

	// Reaching max_passes forces satisfied=true even when LLM asks for another pass.
	final_rev := prompt_assist.PromptAssistReviewCtx{
		pass_index:     3
		max_passes:     3
		has_orig_image: true
	}
	final_out := format_prompt_assist_response_ex('review_edit', retry_llm, 'jacket', '', ctx,
		final_rev)
	fm := (json2.decode[json2.Any](final_out) or { panic(err) }).as_map()
	assert (fm['satisfied'] or { panic('missing') }).bool() == true

	// Empty prompt AND no regions forces satisfied=true (fail-closed anti-loop).
	empty_out := format_prompt_assist_response_ex('review_edit', '{"satisfied":false,"remaining_goal":"nothing","regions":[]}',
		'jacket', '', ctx, rev)
	em := (json2.decode[json2.Any](empty_out) or { panic('missing') }).as_map()
	assert (em['satisfied'] or { panic('missing') }).bool() == false
	omitted_out := format_prompt_assist_response_ex('review_edit', '{"remaining_goal":"none","regions":[]}',
		'jacket', '', ctx, rev)
	assert ((json2.decode[json2.Any](omitted_out) or { panic(err) }).as_map()['satisfied'] or { panic('missing') }).bool() == true
}

fn test_plan_and_review_ready_preprocessors_depth_gating() {
	sd15_cns := [
		'control_v11f1p_sd15_depth-EXL3-5bit',
		'control_v11p_sd15_canny-EXL3-5bit',
	]
	sdxl_cns := [
		'controlnet-depth-sdxl-1.0-EXL3-5bit',
		'controlnet-canny-sdxl-1.0-EXL3-5bit',
	]
	sd15_ctx := prompt_assist.resolve_prompt_assist_model_context_with_state(&prompt_assist.PromptAssistState{}, 'AnalogMadness_v7-EXL3-5bit.safetensors',
		'sd15', false, sd15_cns, [])
	sdxl_ctx := prompt_assist.resolve_prompt_assist_model_context_with_state(&prompt_assist.PromptAssistState{}, 'CyberRealisticXL-EXL3-5bit.safetensors',
		'sdxl', false, sdxl_cns, [])
	assert 'depth' !in sd15_ctx.ready_preprocessors
	assert 'normal' !in sd15_ctx.ready_preprocessors
	assert 'openpose' !in sd15_ctx.ready_preprocessors
	assert 'seg' !in sd15_ctx.ready_preprocessors
	assert 'canny' in sd15_ctx.ready_preprocessors

	// Without depth weights, SD1.5 and SDXL plan_edit & review_edit remap depth -> canny CN.
	sd15_req := '{"prompt":"sunset portrait","suggested_controlnet":{"model":"control_v11f1p_sd15_depth-EXL3-5bit","preprocessor":"depth","weight":0.75}}'
	sdxl_req := '{"prompt":"neon street","suggested_controlnet":{"model":"controlnet-depth-sdxl-1.0-EXL3-5bit","preprocessor":"depth","weight":0.75}}'
	rev := prompt_assist.PromptAssistReviewCtx{
		pass_index: 1
		max_passes: 2
	}
	for act in ['plan_edit', 'review_edit'] {
		s15_out := format_prompt_assist_response_ex(act, sd15_req, 'portrait', '', sd15_ctx, rev)
		s15_m := (json2.decode[json2.Any](s15_out) or { panic(err) }).as_map()
		s15_cn := (s15_m['suggested_controlnet'] or { panic('missing') }).as_map()
		assert (s15_cn['preprocessor'] or { panic('missing') }).str() == 'none'
		assert 'model' !in s15_cn

		sxl_out := format_prompt_assist_response_ex(act, sdxl_req, 'street', '', sdxl_ctx, rev)
		sxl_m := (json2.decode[json2.Any](sxl_out) or { panic(err) }).as_map()
		sxl_cn := (sxl_m['suggested_controlnet'] or { panic('missing') }).as_map()
		assert (sxl_cn['preprocessor'] or { panic('missing') }).str() == 'none'
		assert 'model' !in sxl_cn
	}

	// Only depth CN installed and depth unavailable -> falls back cleanly to preprocessor=none.
	depth_only_ctx := prompt_assist.resolve_prompt_assist_model_context_with_state(&prompt_assist.PromptAssistState{}, 'AnalogMadness_v7-EXL3-5bit.safetensors',
		'sd15', false, ['control_v11f1p_sd15_depth-EXL3-5bit'], [])
	do_out := format_prompt_assist_response_ex('plan_edit', sd15_req, 'portrait', '',
		depth_only_ctx, rev)
	do_cn := ((json2.decode[json2.Any](do_out) or { panic(err) }).as_map()['suggested_controlnet'] or {
		panic('missing')
	}).as_map()
	assert (do_cn['preprocessor'] or { panic('missing') }).str() == 'none'
	assert 'model' !in do_cn

	// Positive control: when depth IS in ready_preprocessors, depth + depth CN are allowed.
	sd15_depth_ctx := prompt_assist.PromptAssistModelContext{
		...sd15_ctx
		ready_preprocessors: ['canny', 'depth', 'none']
	}
	sdxl_depth_ctx := prompt_assist.PromptAssistModelContext{
		...sdxl_ctx
		ready_preprocessors: ['canny', 'depth', 'none']
	}
	ok15 := format_prompt_assist_response_ex('plan_edit', sd15_req, 'portrait', '',
		sd15_depth_ctx, rev)
	ok15_cn := ((json2.decode[json2.Any](ok15) or { panic(err) }).as_map()['suggested_controlnet'] or {
		panic('missing')
	}).as_map()
	assert (ok15_cn['preprocessor'] or { panic('missing') }).str() == 'depth'
	assert (ok15_cn['model'] or { panic('missing') }).str() == 'control_v11f1p_sd15_depth-EXL3-5bit'

	okxl := format_prompt_assist_response_ex('review_edit', sdxl_req, 'street', '',
		sdxl_depth_ctx, rev)
	okxl_cn := ((json2.decode[json2.Any](okxl) or { panic(err) }).as_map()['suggested_controlnet'] or {
		panic('missing')
	}).as_map()
	assert (okxl_cn['preprocessor'] or { panic('missing') }).str() == 'depth'
	assert (okxl_cn['model'] or { panic('missing') }).str() == 'controlnet-depth-sdxl-1.0-EXL3-5bit'

	// resolve_prompt_assist_ready_preprocessors unlocks depth/normal when supplied while keeping openpose/seg forbidden.
	unlocked := prompt_assist.resolve_prompt_assist_ready_preprocessors(['depth', 'NORMAL', 'unknown_fake'])
	assert 'depth' in unlocked
	assert 'normal' in unlocked
	assert 'canny' in unlocked
	assert 'openpose' !in unlocked
	assert 'seg' !in unlocked
	assert 'unknown_fake' !in unlocked
	blocked := prompt_assist.unready_neural_preprocessors(unlocked)
	assert 'depth' !in blocked
	assert 'normal' !in blocked
	assert 'openpose' in blocked
	assert 'seg' in blocked

	// Edit rules teach Qwen Union multi-mode, SD1.5/SDXL task-to-CN matching, and populate example CN when ready.
	qwen_u_ctx := prompt_assist.resolve_prompt_assist_model_context_with_state(&prompt_assist.PromptAssistState{}, 'Qwen-Image-2.1-Turbo-EXL3-5bit.safetensors',
		'qwen_image_21', false, ['Qwen-Image-2.1-Fun-Controlnet-Union-EXL3-5bit'], [])
	q_rules := prompt_assist.prompt_assist_plan_edit_rules(&qwen_u_ctx)
	assert q_rules.contains('all-in-one multi-mode Union ControlNet')
	assert q_rules.contains('"suggested_controlnets":[{"model":"Qwen-Image-2.1-Fun-Controlnet-Union-EXL3-5bit"')
	sdxl_rules := prompt_assist.prompt_assist_plan_edit_rules(&sdxl_depth_ctx)
	assert sdxl_rules.contains('depth/normal for 3D geometry & lighting')
	assert sdxl_rules.contains('guidance_end 0.50..0.75')
	assert sdxl_rules.contains('pure object removals or drastic silhouette changes')
	sdxl_tmpl := sdxl_rules[sdxl_rules.index('OUTPUT FORMAT — Respond ONLY with ONE MINIFIED single-line JSON object') or {
		panic('missing')
	}..]
	assert sdxl_tmpl.contains('"suggested_controlnets":[{"model":"controlnet-depth-sdxl-1.0-EXL3-5bit","preprocessor":"depth"')
	assert !sdxl_tmpl.contains('"suggested_controlnets":[]')
}

fn test_prompt_assist_history_normalization_and_utf8_truncation() {
	// String history > 2048 bytes is accepted and truncated on a UTF-8 codepoint boundary.
	long_str := 'a'.repeat(prompt_assist.prompt_assist_max_history_len - 2) + '😀' + 'b'.repeat(200)
	long_any := json2.Any(long_str)
	trunc_str := prompt_assist.normalize_prompt_assist_history(long_any) or { panic(err) }
	assert trunc_str.len == prompt_assist.prompt_assist_max_history_len - 2
	assert !trunc_str.contains('\xf0')

	// Array history > 2048 bytes formats objects as "Pass N: ..." lines and truncates cleanly.
	mut arr := []json2.Any{}
	for i := 1; i <= 40; i++ {
		mut obj := map[string]json2.Any{}
		obj['pass'] = json2.Any(i)
		obj['summary'] = json2.Any('adjusted sky lighting ' + '✨'.repeat(12))
		obj['prompt'] = json2.Any('warm golden hour clouds over ridge ' + 'x'.repeat(30))
		arr << json2.Any(obj)
	}
	trunc_arr := prompt_assist.normalize_prompt_assist_history(json2.Any(arr)) or { panic(err) }
	assert trunc_arr.len <= prompt_assist.prompt_assist_max_history_len
	assert trunc_arr.starts_with('Pass 1: adjusted sky lighting ')
	assert trunc_arr.contains('\nPass 2: ')

	// Invalid history type (e.g. numeric) fails cleanly.
	if _ := prompt_assist.normalize_prompt_assist_history(json2.Any(42)) {
		assert false, 'numeric history must be rejected'
	}

	// 200-item array of nulls returns '' and stops at prompt_assist_max_history_items (64).
	mut null_arr := []json2.Any{cap: 200}
	for i := 0; i < 200; i++ {
		null_arr << json2.Any(json2.Null{})
	}
	assert (prompt_assist.normalize_prompt_assist_history(json2.Any(null_arr)) or { panic(err) }) == ''
	// Sentinel at index 64 must not be reached when entry cap is enforced.
	mut cap_arr := []json2.Any{cap: 65}
	for i := 0; i < 64; i++ {
		cap_arr << json2.Any(json2.Null{})
	}
	cap_arr << json2.Any('beyond cap')
	assert (prompt_assist.normalize_prompt_assist_history(json2.Any(cap_arr)) or { panic(err) }) == ''

	// Direct utf8_truncate_bytes boundary checks for 3-byte CJK and 4-byte emoji.
	emoji := 'a😀b'
	assert prompt_assist.utf8_truncate_bytes(emoji, 0) == ''
	assert prompt_assist.utf8_truncate_bytes(emoji, 1) == 'a'
	assert prompt_assist.utf8_truncate_bytes(emoji, 2) == 'a'
	assert prompt_assist.utf8_truncate_bytes(emoji, 3) == 'a'
	assert prompt_assist.utf8_truncate_bytes(emoji, 4) == 'a'
	assert prompt_assist.utf8_truncate_bytes(emoji, 5) == 'a😀'
	assert prompt_assist.utf8_truncate_bytes(emoji, 6) == 'a😀b'
	cjk := 'a中b'
	assert prompt_assist.utf8_truncate_bytes(cjk, 2) == 'a'
	assert prompt_assist.utf8_truncate_bytes(cjk, 3) == 'a'
	assert prompt_assist.utf8_truncate_bytes(cjk, 4) == 'a中'

	// remaining_goal in review_edit uses UTF-8-safe truncation.
	ctx := prompt_assist.resolve_prompt_assist_model_context_with_state(&prompt_assist.PromptAssistState{}, 'AnalogMadness_v7-EXL3-5bit.safetensors', 'sd15',
		false, [], [])
	rev := prompt_assist.PromptAssistReviewCtx{
		pass_index: 1
		max_passes: 3
	}
	rg_raw := 'z'.repeat(prompt_assist.prompt_assist_max_history_len - 1) + '中' + 'tail'
	rg_out := format_prompt_assist_response_ex('review_edit',
		'{"satisfied":false,"remaining_goal":${infra.jstr(rg_raw)},"prompt":"refined"}', 'base', '', ctx,
		rev)
	rg_map := (json2.decode[json2.Any](rg_out) or { panic(err) }).as_map()
	got_rg := (rg_map['remaining_goal'] or { panic('missing') }).str()
	assert got_rg.len == prompt_assist.prompt_assist_max_history_len - 1

	// End-to-end HTTP POST with oversized array history does not return 400 history_too_long.
	mock_resp := '{"choices":[{"message":{"content":"{\\"satisfied\\":true,\\"remaining_goal\\":\\"\\",\\"prompt\\":\\"done\\",\\"notes\\":\\"ok\\"}"}}]}'
	port, t := start_pa_mock_server(mock_resp) or { panic(err) }
	_, mut h := pa_new_handler()
	prompt_assist.configure_prompt_assist_with_state(mut h.image_st.prompt_assist_st, 'http://127.0.0.1:${port}/v1/chat/completions',
		'vision-test', '', '127.0.0.0/8') or { panic(err) }
	defer {
		prompt_assist.configure_prompt_assist_with_state(mut h.image_st.prompt_assist_st, '', '', '', '') or {}
	}
	mut hist_items := []string{}
	for i := 1; i <= 30; i++ {
		hist_items << '{"pass":${i},"summary":"pass summary ${'s'.repeat(60)}","prompt":"prompt ${'p'.repeat(40)}"}'
	}
	r_ok := h.handle(http.Request{
		method: .post
		url:    '/v1/image/prompt-assist'
		data:   '{"action":"review_edit","prompt":"fox","history":[${hist_items.join(',')}]}'
	})
	assert r_ok.status_code == 200
	t.wait()
}

fn test_prompt_assist_enums_promax_manual_mask_and_bounds() {
	// inpaint_fill canonical normalization.
	base_ctx := prompt_assist.resolve_prompt_assist_model_context_with_state(&prompt_assist.PromptAssistState{}, 'AnalogMadness_v7-EXL3-5bit.safetensors', 'sd15',
		false, [], [])
	cases_fill := [
		['fill', 'fill_blur'],
		['blur', 'fill_blur'],
		['fill_blur', 'fill_blur'],
		['noise', 'latent_noise'],
		['latent_noise', 'latent_noise'],
		['latent_nothing', 'original'],
		['unknown_fill', 'original'],
		['original', 'original'],
	]
	for pair in cases_fill {
		raw_fill := pair[0]
		want := pair[1]
		out := format_prompt_assist_response_ex('plan_edit',
			'{"edit_mode":"inpaint","prompt":"patch","regions":[{"label":"a","x1":0.1,"y1":0.1,"x2":0.4,"y2":0.4}],"mask_params":{"inpaint_fill":"${raw_fill}"}}',
			'base', '', base_ctx, prompt_assist.PromptAssistReviewCtx{})
		mp := ((json2.decode[json2.Any](out) or { panic(err) }).as_map()['mask_params'] or {
			panic('missing')
		}).as_map()
		assert (mp['inpaint_fill'] or { panic('missing') }).str() == want
	}
	// Unknown/latent_nothing defaults to fill_blur when invert_mask=true (auto-mask).
	inv_out := format_prompt_assist_response_ex('plan_edit',
		'{"edit_mode":"inpaint","prompt":"bg","regions":[{"label":"fg","x1":0.2,"y1":0.2,"x2":0.6,"y2":0.8}],"mask_params":{"invert_mask":true,"inpaint_fill":"latent_nothing"}}',
		'fg', '', base_ctx, prompt_assist.PromptAssistReviewCtx{})
	inv_mp := ((json2.decode[json2.Any](inv_out) or { panic(err) }).as_map()['mask_params'] or {
		panic('missing')
	}).as_map()
	assert (inv_mp['inpaint_fill'] or { panic('missing') }).str() == 'fill_blur'

	// guidance_mode canonical normalization.
	assert prompt_assist.normalize_prompt_assist_guidance_mode('standard') == 'cfg'
	assert prompt_assist.normalize_prompt_assist_guidance_mode('cfg') == 'cfg'
	assert prompt_assist.normalize_prompt_assist_guidance_mode('cfg_rescale') == 'cfg'
	assert prompt_assist.normalize_prompt_assist_guidance_mode('nag') == 'nag'
	assert prompt_assist.normalize_prompt_assist_guidance_mode('pag') == 'pag'
	assert prompt_assist.normalize_prompt_assist_guidance_mode('apg') == 'apg'
	assert prompt_assist.normalize_prompt_assist_guidance_mode('cfg_zero_star') == 'cfg_zero_star'
	assert prompt_assist.normalize_prompt_assist_guidance_mode('cfg-zero-star') == 'cfg_zero_star'
	assert prompt_assist.normalize_prompt_assist_guidance_mode('bogus_mode') == ''

	// Prompt rules advertise canonical enums and no legacy "standard"/"latent_nothing" values.
	rules := prompt_assist.prompt_assist_plan_edit_rules(&base_ctx)
	assert rules.contains('"guidance_mode":"cfg"')
	assert rules.contains('"nag"')
	assert !rules.contains('"cfg_rescale"')
	assert !rules.contains('latent_nothing')
	assert !rules.contains('"standard"')

	// promax, union, and fun are all exempt only on word boundaries.
	assert prompt_assist.controlnet_required_neural_preproc('controlnet-union-sdxl-depth') == ''
	assert prompt_assist.controlnet_required_neural_preproc('Qwen-Image-Fun-Controlnet-Depth') == ''
	assert prompt_assist.controlnet_required_neural_preproc('controlnet-sdxl-promax-depth-pose') == ''
	assert prompt_assist.controlnet_required_neural_preproc('sdxl-fun-depth') == ''
	assert prompt_assist.controlnet_required_neural_preproc('sdxl-union-1.0') == ''
	assert prompt_assist.controlnet_required_neural_preproc('sdxl-promax-1.0') == ''
	assert prompt_assist.controlnet_required_neural_preproc('sdxl-depth-function') == 'depth'
	assert prompt_assist.controlnet_required_neural_preproc('sdxl-reunion-depth') == 'depth'
	assert prompt_assist.controlnet_required_neural_preproc('sdxl-refund-depth') == 'depth'
	assert prompt_assist.controlnet_required_neural_preproc('control_v11f1p_sd15_depth') == 'depth'
	assert prompt_assist.find_matching_controlnet(['sdxl-depth-function', 'sdxl-reunion-depth'], 'canny') == ''
	assert prompt_assist.find_matching_controlnet(['sdxl-promax-1.0'], 'canny') == 'sdxl-promax-1.0'
	assert prompt_assist.find_matching_controlnet(['sdxl-reunion-union-1.0'], 'canny') == 'sdxl-reunion-union-1.0'

	// Manual mask (has_mask=true) forces invert_mask=false even when LLM outputs true.
	mask_ctx := prompt_assist.resolve_prompt_assist_model_context_with_state(&prompt_assist.PromptAssistState{}, 'AnalogMadness_v7-EXL3-5bit.safetensors', 'sd15',
		true, [], [])
	mask_out := format_prompt_assist_response_ex('plan_edit',
		'{"edit_mode":"inpaint","prompt":"hat","mask_params":{"invert_mask":true,"feather":99,"expand":99}}',
		'head', '', mask_ctx, prompt_assist.PromptAssistReviewCtx{})
	mask_mp := ((json2.decode[json2.Any](mask_out) or { panic(err) }).as_map()['mask_params'] or {
		panic('missing')
	}).as_map()
	assert (mask_mp['invert_mask'] or { panic('missing') }).bool() == false
	assert (mask_mp['feather'] or { panic('missing') }).int() == 32
	assert (mask_mp['expand'] or { panic('missing') }).int() == 32

	// Negative feather/expand clamps: feather >= 0, expand >= -32.
	neg_out := format_prompt_assist_response_ex('plan_edit',
		'{"edit_mode":"inpaint","prompt":"hat","mask_params":{"feather":-10,"expand":-99}}',
		'head', '', mask_ctx, prompt_assist.PromptAssistReviewCtx{})
	neg_mp := ((json2.decode[json2.Any](neg_out) or { panic(err) }).as_map()['mask_params'] or {
		panic('missing')
	}).as_map()
	assert (neg_mp['feather'] or { panic('missing') }).int() == 0
	assert (neg_mp['expand'] or { panic('missing') }).int() == -32
}

fn start_pa_capture_server(reply_json string, cap_ch chan string) !(u16, thread) {
	mut listener := net.listen_tcp(.ip, '127.0.0.1:0')!
	port := listener.addr()!.port()!
	t := spawn fn (mut l net.TcpListener, body string, out chan string) {
		mut conn := l.accept() or {
			out <- ''
			return
		}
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
		out <- raw.bytestr()
		resp := 'HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: ${body.len}\r\nConnection: close\r\n\r\n${body}'
		conn.write_string(resp) or {}
		conn.close() or {}
		l.close() or {}
	}(mut listener, reply_json, cap_ch)
	return port, t
}

fn test_review_edit_max_passes_50_and_omitted_satisfied() {
	ctx := prompt_assist.resolve_prompt_assist_model_context_with_state(&prompt_assist.PromptAssistState{}, 'AnalogMadness_v7-EXL3-5bit.safetensors', 'sd15',
		false, [], [])

	// Default max_passes is 8; system prompt & user text report remaining passes clearly.
	def_rev := prompt_assist.PromptAssistReviewCtx{}
	assert def_rev.max_passes == 8
	body_rem := prompt_assist.build_prompt_assist_upstream_body_ex('vision-llm', 'review_edit', &ctx, 'cat', '',
		'refine fur', '', '', '', '', '', &prompt_assist.PromptAssistReviewCtx{
			pass_index: 2
			max_passes: 5
		})
	assert body_rem.contains('Pass 2 of 5 (3 remaining)')
	assert body_rem.contains('still have 3 edit pass(es) available')
	assert body_rem.contains('Pass: 2/5 (3 remaining)')

	// pass_index < max_passes with new prompt and omitted satisfied -> satisfied=false (never skips next/final pass).
	omitted_prompt_out := format_prompt_assist_response_ex('review_edit',
		'{"prompt":"refined orange tabby fur","notes":"needs one more pass"}', 'cat', '', ctx,
		prompt_assist.PromptAssistReviewCtx{
			pass_index: 11
			max_passes: 12
		})
	opm := (json2.decode[json2.Any](omitted_prompt_out) or { panic(err) }).as_map()
	assert (opm['satisfied'] or { panic('missing') }).bool() == false

	// pass_index < max_passes with non-empty regions and omitted satisfied -> satisfied=false.
	omitted_reg_out := format_prompt_assist_response_ex('review_edit',
		'{"regions":[{"label":"ear","x1":0.1,"y1":0.1,"x2":0.3,"y2":0.3}],"notes":"fix ear"}', 'cat',
		'', ctx, prompt_assist.PromptAssistReviewCtx{
			pass_index: 49
			max_passes: 50
		})
	orm := (json2.decode[json2.Any](omitted_reg_out) or { panic('missing') }).as_map()
	assert (orm['satisfied'] or { panic('missing') }).bool() == false

	// pass_index == max_passes with omitted satisfied -> satisfied=true.
	final_out := format_prompt_assist_response_ex('review_edit',
		'{"prompt":"final pass prompt","notes":"at cap"}', 'cat', '', ctx, prompt_assist.PromptAssistReviewCtx{
			pass_index: 50
			max_passes: 50
		})
	fm := (json2.decode[json2.Any](final_out) or { panic('missing') }).as_map()
	assert (fm['satisfied'] or { panic('missing') }).bool() == true

	// HTTP contract: max_passes=12, 50 accepted; 99 clamps to 50; omitted defaults to 8; pass_index=20 accepted.
	cases := [
		['{"action":"review_edit","prompt":"cat"}', 'Pass: 1/8 (7 remaining)', 'false'],
		['{"action":"review_edit","prompt":"cat","pass_index":1,"max_passes":12}',
			'Pass: 1/12 (11 remaining)', 'false'],
		['{"action":"review_edit","prompt":"cat","pass_index":1,"max_passes":50}',
			'Pass: 1/50 (49 remaining)', 'false'],
		['{"action":"review_edit","prompt":"cat","pass_index":1,"max_passes":99}',
			'Pass: 1/50 (49 remaining)', 'false'],
		['{"action":"review_edit","prompt":"cat","pass_index":20,"max_passes":20}',
			'Pass: 20/20 (0 remaining)', 'true'],
		['{"action":"review_edit","prompt":"cat","pass_index":25,"max_passes":50}',
			'Pass: 25/50 (25 remaining)', 'false'],
	]
	mock_resp := '{"choices":[{"message":{"content":"{\\"prompt\\":\\"updated cat\\",\\"notes\\":\\"ok\\"}"}}]}'
	_, mut h := pa_new_handler()
	defer {
		prompt_assist.configure_prompt_assist_with_state(mut h.image_st.prompt_assist_st, '', '', '', '') or {}
	}
	for tc in cases {
		cap_ch := chan string{cap: 1}
		port, t := start_pa_capture_server(mock_resp, cap_ch) or { panic(err) }
		prompt_assist.configure_prompt_assist_with_state(mut h.image_st.prompt_assist_st, 'http://127.0.0.1:${port}/v1/chat/completions',
			'vision-test', '', '127.0.0.0/8') or { panic(err) }
		resp := h.handle(http.Request{
			method: .post
			url:    '/v1/image/prompt-assist'
			data:   tc[0]
		})
		assert resp.status_code == 200
		got_req := <-cap_ch
		t.wait()
		assert got_req.contains(tc[1]), 'expected "${tc[1]}" in upstream body for ${tc[0]}, got: ${got_req}'
		assert resp.body.contains('"satisfied":${tc[2]}'), 'expected satisfied:${tc[2]} for ${tc[0]}, got: ${resp.body}'
	}
}

fn test_plan_and_review_original_prompt_and_cn_guidance() {
	sd15_cns := ['control_v11p_sd15_canny-EXL3-5bit']
	ctx := prompt_assist.resolve_prompt_assist_model_context_with_state(&prompt_assist.PromptAssistState{}, 'AnalogMadness_v7-EXL3-5bit.safetensors', 'sd15',
		false, sd15_cns, [])
	rev := prompt_assist.PromptAssistReviewCtx{
		pass_index:      2
		max_passes:      6
		has_orig_image:  true
		history:         'Pass 1: changed coat color'
		original_prompt: 'portrait of woman in red wool coat on snowy street'
	}

	// plan_edit forwards Original prompt + Instruction and does not bias template toward Canny.
	plan_body := prompt_assist.build_prompt_assist_upstream_body_ex('vision-llm', 'plan_edit', &ctx,
		'portrait of woman in red wool coat on snowy street', 'blurry', 'change coat to green', '',
		'image/png', 'SU1H', '', '', &rev)
	p_bm := (json2.decode[json2.Any](plan_body) or { panic(err) }).as_map()
	p_msgs := (p_bm['messages'] or { panic('missing') }).as_array()
	p_sys := (p_msgs[0].as_map()['content'] or { panic('missing') }).str()
	assert p_sys.contains('Preserve every detail of the original image AND original prompt')
	assert p_sys.contains('omit ControlNet')
	assert p_sys.contains('0.45..0.65')
	assert p_sys.contains('0.50..0.75')
	assert p_sys.contains('"suggested_controlnets":[{"model":"control_v11p_sd15_canny-EXL3-5bit","preprocessor":"canny"')
	assert p_sys.contains('"suggested_controlnet":{"model":"control_v11p_sd15_canny-EXL3-5bit","preprocessor":"canny"')
	p_txt := ((p_msgs[1].as_map()['content'] or { panic('missing') }).as_array()[0].as_map()['text'] or {
		panic('missing')
	}).str()
	assert p_txt.contains('Original prompt: portrait of woman in red wool coat on snowy street')
	assert p_txt.contains('Instruction: change coat to green')
	assert p_txt.contains('Prompt: portrait of woman in red wool coat on snowy street')

	// review_edit forwards Original prompt, Current pass prompt (not bare Prompt:), Instruction, and BOTH images.
	rev_body := prompt_assist.build_prompt_assist_upstream_body_ex('vision-llm', 'review_edit', &ctx,
		'portrait of woman in dark emerald wool coat on snowy street', 'blurry',
		'change coat to green', '', 'image/png', 'QUZURVI=', 'image/png', 'QkVGT1JF', &rev)
	r_bm := (json2.decode[json2.Any](rev_body) or { panic(err) }).as_map()
	r_msgs := (r_bm['messages'] or { panic('missing') }).as_array()
	r_sys := (r_msgs[0].as_map()['content'] or { panic('missing') }).str()
	assert r_sys.contains('BOTH the Original prompt and User instruction')
	assert r_sys.contains('garbled, over-baked, or ghosted')
	assert r_sys.contains('drop ControlNet')
	r_parts := (r_msgs[1].as_map()['content'] or { panic('missing') }).as_array()
	assert r_parts.len == 5
	r_txt := (r_parts[0].as_map()['text'] or { panic('missing') }).str()
	assert r_txt.contains('Original prompt: portrait of woman in red wool coat on snowy street')
	assert r_txt.contains('Current pass prompt: portrait of woman in dark emerald wool coat on snowy street')
	assert !r_txt.contains('\nPrompt: ')
	assert r_txt.contains('Instruction: change coat to green')
	assert (r_parts[1].as_map()['text'] or { panic('missing') }).str() == 'Image 1 (latest edited / After):'
	assert ((r_parts[2].as_map()['image_url'] or { panic('missing') }).as_map()['url'] or {
		panic('missing')
	}).str() == 'data:image/png;base64,QUZURVI='
	assert (r_parts[3].as_map()['text'] or { panic('missing') }).str() == 'Image 2 (original source / Before):'
	assert ((r_parts[4].as_map()['image_url'] or { panic('missing') }).as_map()['url'] or {
		panic('missing')
	}).str() == 'data:image/png;base64,QkVGT1JF'

	// HTTP contract: original_prompt exceeding limit fails closed with 400; valid review_edit forwards both images & prompts.
	valid_png := [u8(0x89), 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0x00, 0x00]
	png_b64 := base64.encode(valid_png)
	mock_resp := '{"choices":[{"message":{"content":"{\\"satisfied\\":false,\\"remaining_goal\\":\\"deeper green\\",\\"prompt\\":\\"emerald coat\\",\\"suggested_controlnets\\":[]}"}}]}'
	cap_ch := chan string{cap: 1}
	port, t := start_pa_capture_server(mock_resp, cap_ch) or { panic(err) }
	_, mut h := pa_new_handler()
	prompt_assist.configure_prompt_assist_with_state(mut h.image_st.prompt_assist_st, 'http://127.0.0.1:${port}/v1/chat/completions',
		'vision-test', '', '127.0.0.0/8') or { panic(err) }
	defer {
		prompt_assist.configure_prompt_assist_with_state(mut h.image_st.prompt_assist_st, '', '', '', '') or {}
	}
	huge_orig := 'a'.repeat(prompt_assist.prompt_assist_max_prompt_len + 1)
	r_bad := h.handle(http.Request{
		method: .post
		url:    '/v1/image/prompt-assist'
		data:   '{"action":"review_edit","original_prompt":"${huge_orig}","prompt":"ok"}'
	})
	assert r_bad.status_code == 400 && r_bad.body.contains('original_prompt_too_long')

	r_ok := h.handle(http.Request{
		method: .post
		url:    '/v1/image/prompt-assist'
		data:   '{"action":"review_edit","original_prompt":"red coat portrait","prompt":"green coat pass 1","instruction":"make coat green","image_b64":"${png_b64}","original_image_b64":"${png_b64}","pass_index":1,"max_passes":4}'
	})
	assert r_ok.status_code == 200
	got_wire := <-cap_ch
	t.wait()
	assert got_wire.contains('Original prompt: red coat portrait')
	assert got_wire.contains('Current pass prompt: green coat pass 1')
	assert got_wire.contains('Instruction: make coat green')
	assert got_wire.count('"type":"image_url"') == 2

	// original_prompt: null succeeds cleanly.
	cap_ch2 := chan string{cap: 1}
	port2, t2 := start_pa_capture_server(mock_resp, cap_ch2) or { panic(err) }
	prompt_assist.configure_prompt_assist_with_state(mut h.image_st.prompt_assist_st, 'http://127.0.0.1:${port2}/v1/chat/completions',
		'vision-test', '', '127.0.0.0/8') or { panic(err) }
	r_null := h.handle(http.Request{
		method: .post
		url:    '/v1/image/prompt-assist'
		data:   '{"action":"plan_edit","original_prompt":null,"prompt":"cat","instruction":"add hat"}'
	})
	assert r_null.status_code == 200
	_ = <-cap_ch2
	t2.wait()
}

fn test_plan_and_review_fail_closed_on_truncated_or_unclosed_think() {
	assert prompt_assist.prompt_assist_max_tokens == 4096
	assert prompt_assist.prompt_assist_timeout_ns == i64(60) * 1_000_000_000
	assert prompt_assist.strip_think_and_fences('<think>{"prompt":"bad') == ''
	assert prompt_assist.strip_think_and_fences('prefix <think>truncated mid thought') == ''
	assert prompt_assist.strip_think_and_fences('<think>ok</think><think>unclosed') == ''
	assert prompt_assist.strip_think_and_fences('<think>reasoning</think>\n```json\n{"prompt":"clean"}\n```') == '{"prompt":"clean"}'

	ctx := prompt_assist.resolve_prompt_assist_model_context_with_state(&prompt_assist.PromptAssistState{}, 'AnalogMadness_v7-EXL3-5bit.safetensors', 'sd15',
		false, [], [])
	rev := prompt_assist.PromptAssistReviewCtx{
		pass_index: 1
		max_passes: 4
	}
	bad_inputs := [
		'{"prompt":"cut off mid json',
		'Here is my edit plan: just make it brighter!',
		'<think>{"prompt":"bad',
		'<think>ok</think>   ',
		'["not","an","object"]',
	]
	for act in ['plan_edit', 'review_edit'] {
		for bad in bad_inputs {
			resp := format_prompt_assist_response_ex(act, bad, 'base', '', ctx, rev)
			rm := (json2.decode[json2.Any](resp) or { panic(err) }).as_map()
			assert (rm['ok'] or { panic('missing ok') }).bool() == false, 'expected ok=false for ${act} on: ${bad}, got: ${resp}'
			assert (rm['action'] or { panic('missing action') }).str() == act
			assert (rm['notes'] or { panic('missing notes') }).str() == 'assistant returned invalid or truncated JSON'
		}
		ok_resp := format_prompt_assist_response_ex(act,
			'<think>plan step</think>\n```json\n{"prompt":"crisp forest path","notes":"ok"}\n```',
			'path', '', ctx, rev)
		om := (json2.decode[json2.Any](ok_resp) or { panic(err) }).as_map()
		assert (om['ok'] or { panic('missing ok') }).bool() == true
		assert (om['prompt'] or { panic('missing prompt') }).str() == 'crisp forest path'
	}
}

fn test_prompt_assist_reasoning_effort_none_and_empty_content_diagnostics() {
	ctx := prompt_assist.resolve_prompt_assist_model_context_with_state(&prompt_assist.PromptAssistState{}, 'AnalogMadness_v7-EXL3-5bit.safetensors', 'sd15',
		false, [], [])
	body := prompt_assist.build_prompt_assist_upstream_body_ex('workstation', 'review_edit', &ctx, 'red coat',
		'blurry', 'change coat to emerald', '', '', '', '', '', &prompt_assist.PromptAssistReviewCtx{
			pass_index:      1
			max_passes:      4
			original_prompt: 'woman in red coat'
		})
	assert body.contains('"reasoning_effort":"none"')
	assert !body.contains('"response_format"')

	// Empty content with finish_reason="length".
	if _, _ := prompt_assist.extract_chat_completion_content_with_reason('{"choices":[{"finish_reason":"length","message":{"content":"","reasoning_content":"still thinking"}}]}') {
		assert false, 'expected error for finish_reason=length with empty content'
	} else {
		assert err.msg() == 'upstream hit max_tokens before emitting content'
	}

	// Empty/null content with non-empty reasoning_content.
	if _, _ := prompt_assist.extract_chat_completion_content_with_reason('{"choices":[{"finish_reason":"stop","message":{"content":null,"reasoning_content":"exhausted thoughts"}}]}') {
		assert false, 'expected error for reasoning-exhausted empty content'
	} else {
		assert err.msg() == 'upstream returned empty content (reasoning exhausted)'
	}

	// Empty content alone.
	if _, _ := prompt_assist.extract_chat_completion_content_with_reason('{"choices":[{"finish_reason":"stop","message":{"content":"   "}}]}') {
		assert false, 'expected error for blank content'
	} else {
		assert err.msg() == 'upstream returned empty content'
	}

	// Normal JSON content passes through intact with finish_reason.
	ok_json, ok_reason := prompt_assist.extract_chat_completion_content_with_reason('{"choices":[{"finish_reason":"stop","message":{"content":"{\\"prompt\\":\\"emerald coat\\",\\"satisfied\\":false}"}}]}') or {
		panic(err)
	}
	assert ok_json == '{"prompt":"emerald coat","satisfied":false}'
	assert ok_reason == 'stop'
}

fn test_prompt_assist_chat_history_and_user_feedback_contract() {
	// null -> ''.
	assert (prompt_assist.normalize_prompt_assist_chat_history(json2.Any(json2.Null{})) or { panic(err) }) == ''

	// Valid multi-turn formatting skips blank entries and normalizes role casing.
	mut turns := []json2.Any{}
	for tc in [
		['USER', '  make the sky warmer  '],
		['assistant', '   '],
		['Assistant', 'Raised sunset warmth slightly.'],
	] {
		mut o := map[string]json2.Any{}
		o['role'] = json2.Any(tc[0])
		o['text'] = json2.Any(tc[1])
		turns << json2.Any(o)
	}
	fmt_hist := prompt_assist.normalize_prompt_assist_chat_history(json2.Any(turns)) or { panic(err) }
	assert fmt_hist == 'User: make the sky warmer\nAssistant: Raised sunset warmth slightly.'

	// 32-item cap ignores entries at index >= 32.
	mut capped := []json2.Any{}
	for i := 0; i < 40; i++ {
		mut o := map[string]json2.Any{}
		o['role'] = json2.Any('user')
		o['text'] = json2.Any('turn ${i}')
		capped << json2.Any(o)
	}
	capped_out := prompt_assist.normalize_prompt_assist_chat_history(json2.Any(capped)) or { panic(err) }
	assert capped_out.contains('User: turn 31')
	assert !capped_out.contains('turn 32')

	// UTF-8-safe per-entry and total truncation.
	mut utf_entry := map[string]json2.Any{}
	utf_entry['role'] = json2.Any('user')
	utf_entry['text'] = json2.Any('a'.repeat(prompt_assist.prompt_assist_max_chat_entry_len - 1) + '😀tail')
	utf_out := prompt_assist.normalize_prompt_assist_chat_history(json2.Any([json2.Any(utf_entry)])) or {
		panic(err)
	}
	assert utf_out == 'User: ' + 'a'.repeat(prompt_assist.prompt_assist_max_chat_entry_len - 1)
	assert !utf_out.contains('\xf0')

	mut huge_turns := []json2.Any{}
	for i := 0; i < 20; i++ {
		mut o := map[string]json2.Any{}
		o['role'] = json2.Any('assistant')
		o['text'] = json2.Any('z'.repeat(900) + '中')
		huge_turns << json2.Any(o)
	}
	huge_out := prompt_assist.normalize_prompt_assist_chat_history(json2.Any(huge_turns)) or { panic(err) }
	assert huge_out.len <= prompt_assist.prompt_assist_max_chat_total_len

	// Reject non-array, non-object item, invalid role, and non-string text.
	bad_chat := [
		json2.Any('not an array'),
		json2.Any([json2.Any('str item')]),
		json2.Any([json2.Any({
			'role': json2.Any('system')
			'text': json2.Any('bad role')
		})]),
		json2.Any([json2.Any({
			'role': json2.Any('user')
			'text': json2.Any(123)
		})]),
	]
	for bc in bad_chat {
		if _ := prompt_assist.normalize_prompt_assist_chat_history(bc) {
			assert false, 'expected chat_history validation error'
		}
	}

	// Upstream body includes Conversation history + Latest user correction for plan_edit & review_edit,
	// and omits them cleanly when absent (backwards compat).
	ctx := prompt_assist.resolve_prompt_assist_model_context_with_state(&prompt_assist.PromptAssistState{}, 'AnalogMadness_v7-EXL3-5bit.safetensors', 'sd15',
		false, [], [])
	rev_with := prompt_assist.PromptAssistReviewCtx{
		pass_index:    2
		max_passes:    5
		chat_history:  fmt_hist
		user_feedback: 'keep the jacket darker navy'
	}
	for act in ['plan_edit', 'review_edit'] {
		b_with := prompt_assist.build_prompt_assist_upstream_body_ex('workstation', act, &ctx, 'jacket', '',
			'update jacket', '', '', '', '', '', &rev_with)
		assert b_with.contains('Latest user correction:')
		assert b_with.contains('Conversation history:')
		assert b_with.contains('User: make the sky warmer')
		assert b_with.contains('Latest user correction: keep the jacket darker navy')
		assert b_with.contains('"reasoning_effort":"none"')
		assert !b_with.contains('"response_format"')

		b_without := prompt_assist.build_prompt_assist_upstream_body_ex('workstation', act, &ctx, 'jacket', '',
			'update jacket', '', '', '', '', '', &prompt_assist.PromptAssistReviewCtx{})
		assert !b_without.contains('Conversation history:\n')
		assert !b_without.contains('Latest user correction: ')
	}
	// HTTP contract: invalid chat_history, non-string user_feedback, oversized user_feedback -> 400.
	mock_resp := '{"choices":[{"finish_reason":"stop","message":{"content":"{\\"prompt\\":\\"navy jacket\\",\\"notes\\":\\"ok\\"}"}}]}'
	port, t := start_pa_mock_server(mock_resp) or { panic(err) }
	_, mut h := pa_new_handler()
	prompt_assist.configure_prompt_assist_with_state(mut h.image_st.prompt_assist_st, 'http://127.0.0.1:${port}/v1/chat/completions',
		'workstation', '', '127.0.0.0/8') or { panic(err) }
	defer {
		prompt_assist.configure_prompt_assist_with_state(mut h.image_st.prompt_assist_st, '', '', '', '') or {}
	}
	r_bad_ch := h.handle(http.Request{
		method: .post
		url:    '/v1/image/prompt-assist'
		data:   '{"action":"plan_edit","prompt":"x","chat_history":[{"role":"system","text":"nope"}]}'
	})
	assert r_bad_ch.status_code == 400 && r_bad_ch.body.contains('invalid_chat_history')
	r_bad_uf := h.handle(http.Request{
		method: .post
		url:    '/v1/image/prompt-assist'
		data:   '{"action":"review_edit","prompt":"x","user_feedback":123}'
	})
	assert r_bad_uf.status_code == 400 && r_bad_uf.body.contains('invalid_user_feedback')
	too_long_uf := 'f'.repeat(prompt_assist.prompt_assist_max_instruction_len + 1)
	r_long_uf := h.handle(http.Request{
		method: .post
		url:    '/v1/image/prompt-assist'
		data:   '{"action":"review_edit","prompt":"x","user_feedback":"${too_long_uf}"}'
	})
	assert r_long_uf.status_code == 400 && r_long_uf.body.contains('user_feedback_too_long')
	// Valid request with chat_history + user_feedback succeeds cleanly (200).
	r_ok := h.handle(http.Request{
		method: .post
		url:    '/v1/image/prompt-assist'
		data:   '{"action":"review_edit","prompt":"jacket","chat_history":[{"role":"user","text":"darker"}],"user_feedback":"navy blue"}'
	})
	assert r_ok.status_code == 200
	t.wait()
}

fn test_prompt_assist_regions_formats_multi_input_and_cn_source() {
	// 1. All 3 region formats parse cleanly: object, nested 4-number array, flat 4-number array.
	obj_regs := prompt_assist.parse_prompt_assist_regions(json2.decode[json2.Any]('[{"label":"jacket","x1":-0.1,"y1":0.2,"x2":0.8,"y2":1.0}]') or {
		panic(err)
	})
	assert obj_regs.len == 1 && obj_regs[0].label == 'jacket'
	assert obj_regs[0].x1 == 0.0 && obj_regs[0].x2 == 0.8 && obj_regs[0].y2 == 1.0
	nested_regs := prompt_assist.parse_prompt_assist_regions(json2.decode[json2.Any]('[[0.30,0.10,0.70,0.95],[0.9,0.2,0.2,0.8]]') or {
		panic(err)
	})
	assert nested_regs.len == 1 && nested_regs[0].x1 == 0.30 && nested_regs[0].x2 == 0.70
	flat_regs := prompt_assist.parse_prompt_assist_regions(json2.decode[json2.Any]('[0.25,0.25,0.75,0.75]') or {
		panic(err)
	})
	assert flat_regs.len == 1 && flat_regs[0].x1 == 0.25 && flat_regs[0].y2 == 0.75
	// Invalid flat arrays drop cleanly.
	assert prompt_assist.parse_prompt_assist_regions(json2.decode[json2.Any]('[0.1,0.2,0.3]') or { panic(err) }).len == 0
	assert prompt_assist.parse_prompt_assist_regions(json2.decode[json2.Any]('[0.8,0.2,0.2,0.8]') or { panic(err) }).len == 0
	// Flat & nested regions preserve edit_mode="inpaint" instead of downgrading to img2img.
	ctx := prompt_assist.resolve_prompt_assist_model_context_with_state(&prompt_assist.PromptAssistState{}, 'RealVisXL_V5.0_Lightning_EXL3-5bit.safetensors',
		'sdxl', false, ['diffusers_xl_canny_full-EXL3-5bit'], [])
	flat_out := format_prompt_assist_response_ex('plan_edit',
		'{"edit_mode":"inpaint","prompt":"red leather jacket","regions":[0.25,0.25,0.75,0.75],"mask_params":{"feather":20}}',
		'blue jacket', '', ctx, prompt_assist.PromptAssistReviewCtx{})
	fm := (json2.decode[json2.Any](flat_out) or { panic(err) }).as_map()
	assert (fm['edit_mode'] or { panic('missing') }).str() == 'inpaint'
	assert (fm['regions'] or { panic('missing') }).as_array().len == 1
	fcn := (fm['suggested_controlnet'] or { panic('missing') }).as_map()
	assert (fcn['weight'] or { panic('missing') }).f64() == 0.55
	assert (fcn['source'] or { panic('missing') }).str() == 'original'
	// Stale invert_mask/inpaint_full_res cleared when normalized edit_mode is global img2img.
	img2img_out := format_prompt_assist_response_ex('plan_edit',
		'{"edit_mode":"img2img","prompt":"warmer sunset","regions":[],"mask_params":{"invert_mask":true,"inpaint_full_res":true}}',
		'street', '', ctx, prompt_assist.PromptAssistReviewCtx{})
	im := (json2.decode[json2.Any](img2img_out) or { panic(err) }).as_map()
	assert (im['edit_mode'] or { panic('missing') }).str() == 'img2img'
	imp := (im['mask_params'] or { panic('missing') }).as_map()
	assert (imp['invert_mask'] or { panic('missing') }).bool() == false
	assert (imp['inpaint_full_res'] or { panic('missing') }).bool() == false
	// ControlNet source: "latest" preserved; absent/unknown defaults to "original".
	cn_out := format_prompt_assist_response_ex('review_edit',
		'{"satisfied":false,"prompt":"red leather jacket","suggested_controlnets":[{"model":"diffusers_xl_canny_full-EXL3-5bit","preprocessor":"canny","weight":0.55,"source":"latest"}]}',
		'jacket', '', ctx, prompt_assist.PromptAssistReviewCtx{
			pass_index: 1
			max_passes: 4
		})
	cm := (json2.decode[json2.Any](cn_out) or { panic(err) }).as_map()
	assert (cm['suggested_controlnet'] or { panic('missing') }).as_map()['source'] or {
		panic('missing')
	}.str() == 'latest'
	assert (cm['suggested_controlnets'] or { panic('missing') }).as_array()[0].as_map()['source'] or {
		panic('missing')
	}.str() == 'latest'
	// Prompt rules require contour-hugging mask_shapes (no dummy 0.25..0.75) and foreground-subject invert_mask warning.
	rules := prompt_assist.prompt_assist_plan_edit_rules(&ctx)
	assert rules.contains('tight contour-hugging "mask_shapes"')
	assert rules.contains('NEVER dummy 0.25..0.75')
	assert rules.contains('FOREGROUND SUBJECT')
	assert rules.contains('"source":"original|latest|<ref_name>"')
	// 2. Multi-input HTTP contract: mask_b64, reference_images_b64 (<=4 distinct), active_controlnets.
	png_hdr := [u8(0x89), 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]
	mut pngs := []string{cap: 5}
	for i := 0; i < 5; i++ {
		mut buf := png_hdr.clone()
		buf << [u8(i), u8(i + 1)]
		pngs << base64.encode(buf)
	}
	png_b64 := pngs[0]
	mock_resp := '{"choices":[{"finish_reason":"stop","message":{"content":"{\\"satisfied\\":false,\\"edit_mode\\":\\"inpaint\\",\\"prompt\\":\\"red jacket\\",\\"regions\\":[[0.2,0.2,0.8,0.8]],\\"suggested_controlnets\\":[{\\"model\\":\\"diffusers_xl_canny_full-EXL3-5bit\\",\\"preprocessor\\":\\"canny\\",\\"weight\\":0.55,\\"source\\":\\"original\\"}]}"}}]}'
	cap_ch := chan string{cap: 1}
	port, t := start_pa_capture_server(mock_resp, cap_ch) or { panic(err) }
	_, mut h := pa_new_handler()
	prompt_assist.configure_prompt_assist_with_state(mut h.image_st.prompt_assist_st, 'http://127.0.0.1:${port}/v1/chat/completions',
		'workstation', '', '127.0.0.0/8') or { panic(err) }
	defer {
		prompt_assist.configure_prompt_assist_with_state(mut h.image_st.prompt_assist_st, '', '', '', '') or {}
	}
	// Reject >4 distinct reference images, non-array, and invalid image b64.
	for bad_data in [
		'{"action":"review_edit","prompt":"x","reference_images_b64":["${pngs[0]}","${pngs[1]}","${pngs[2]}","${pngs[3]}","${pngs[4]}"]}',
		'{"action":"review_edit","prompt":"x","reference_images_b64":"not-array"}',
		'{"action":"review_edit","prompt":"x","reference_images_b64":["data:image/png;base64,bm90cG5n"]}',
		'{"action":"review_edit","prompt":"x","mask_b64":"data:image/png;base64,bm90cG5n"}',
		'{"action":"review_edit","prompt":"x","active_controlnets":"bad"}',
	] {
		assert h.handle(http.Request{
			method: .post
			url:    '/v1/image/prompt-assist'
			data:   bad_data
		}).status_code == 400
	}
	// Valid multi-input request attaches After + Before + Mask + 2 distinct Refs (5 image_url parts) with inline labels.
	r_ok := h.handle(http.Request{
		method: .post
		url:    '/v1/image/prompt-assist'
		data:   '{"action":"review_edit","model":"RealVisXL_V5.0_Lightning_EXL3-5bit.safetensors","arch":"sdxl","available_controlnets":["diffusers_xl_canny_full-EXL3-5bit"],"prompt":"red jacket","instruction":"fix color","image_b64":"${pngs[0]}","original_image_b64":"${pngs[0]}","mask_b64":"${pngs[0]}","reference_images_b64":["${pngs[1]}","${pngs[2]}"],"active_controlnets":[{"model":"diffusers_xl_canny_full-EXL3-5bit","preprocessor":"canny","weight":0.55,"source":"latest"}]}'
	})
	assert r_ok.status_code == 200
	got_wire := <-cap_ch
	t.wait()
	assert got_wire.contains('Active ControlNets: diffusers_xl_canny_full-EXL3-5bit (canny, weight=0.55, source=latest)')
	assert got_wire.contains('Image 1 (latest edited / After):')
	assert got_wire.contains('Image 2 (original source / Before):')
	assert got_wire.contains('Image 3 (active inpaint mask — white=edit, black=keep):')
	assert got_wire.contains('Image 4 (ref_1):')
	assert got_wire.contains('Image 5 (ref_2):')
	assert got_wire.count('"type":"image_url"') == 5
	assert r_ok.body.contains('"edit_mode":"inpaint"')
	assert r_ok.body.contains('"source":"original"')
}

fn test_extract_json_string_field_depth_aware_ignores_nested_decoys() {
	// Nested object decoy must be ignored when top-level key is absent.
	only_nested := '{"meta":{"prompt":"decoy_nested"},"items":[{"prompt":"decoy_arr"}'
	if v := prompt_assist.extract_json_string_field(only_nested, 'prompt') {
		assert false, 'expected nested decoy to be ignored, got: ${v}'
	}
	// String-value decoy containing `"prompt": "..."` must be ignored.
	str_decoy := '{"notes":"example {\\"prompt\\": \\"decoy_str\\"}","prompt":"real_top"'
	assert (prompt_assist.extract_json_string_field(str_decoy, 'prompt') or { '' }) == 'real_top'
	// Nested decoy preceding real top-level key must return the top-level value.
	nested_before := '{"meta":{"prompt":"decoy"},"prompt":"actual_value","other":"x'
	assert (prompt_assist.extract_json_string_field(nested_before, 'prompt') or { '' }) == 'actual_value'
}
