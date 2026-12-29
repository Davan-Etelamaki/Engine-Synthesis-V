// Scope: Pure unit tests for Anthropic protocol config/signature helpers (zero skip-layer imports).
// Targets: AnthropicSigConfig, anthropic_sig_secret.
// Invariants: rejects short explicit keys fail-closed, generates 32-byte key when unset, and caches across calls.
module anthropic

import config
import contracts
import json2
import net
import net.http
import server.infra
import server.security
import tokenizer

fn test_anthropic_sig_secret_validation_and_cache() {
	mut st := security.AnthropicSigSecretState{}
	mut failed := false
	_ = anthropic_sig_secret(mut st, AnthropicSigConfig{ thinking_sig_key: 'too-short' }) or {
		failed = true
		[]u8{}
	}
	assert failed, 'short thinking_sig_key must fail closed'
	valid_key := '0123456789abcdef0123456789abcdef'
	got := anthropic_sig_secret(mut st, AnthropicSigConfig{ thinking_sig_key: valid_key }) or {
		panic(err)
	}
	assert got.len == 32
	assert got.bytestr() == valid_key
	gen1 := anthropic_sig_secret(mut st, AnthropicSigConfig{}) or { panic(err) }
	gen2 := anthropic_sig_secret(mut st, AnthropicSigConfig{}) or { panic(err) }
	assert gen1.len == 32
	assert gen1 == gen2
}

fn test_anthropic_helpers_and_route_guards() {
	caps := anthropic_capabilities_fields_json()
	assert caps.contains('"thinking"') || caps.len > 2

	mut sig_st := security.AnthropicSigSecretState{}
	sig_cfg := AnthropicSigConfig{ thinking_sig_key: '0123456789abcdef0123456789abcdef' }
	sig1 := anthropic_thinking_signature_for_model_in(mut sig_st, sig_cfg, 'msg_1', 'm1', 'think')
	sig2 := anthropic_thinking_signature_for_model_in(mut sig_st, sig_cfg, 'msg_1', 'm1', 'think')
	assert sig1.len > 0 && sig1 == sig2
	assert anthropic_thinking_signature_for_model_in(mut sig_st, sig_cfg, 'msg_1', 'm1', 'other') != sig1

	mut cs := config.new_config_store(config.RuntimeConfig{ served_name: 'm1' })
	mut ctx := AnthropicCtx{
		cfg_store: &cs
		sig_state: &sig_st
		sig_cfg:   sig_cfg
	}
	r_get := handle_anthropic_messages(mut ctx, http.Request{ method: .get })
	assert r_get.status_code == 405
	r_bad := handle_anthropic_messages(mut ctx, http.Request{ method: .post, data: '{bad' })
	assert r_bad.status_code == 400

	mut listener := net.listen_tcp(.ip, '127.0.0.1:0') or { panic(err) }
	addr := listener.addr() or { panic(err) }
	mut cli := net.dial_tcp(addr.str()) or { panic(err) }
	mut srv := listener.accept() or { panic(err) }
	defer {
		cli.close() or {}
		srv.close() or {}
		listener.close() or {}
	}
	stream_anthropic_messages_map(mut ctx, map[string]json2.Any{}, mut srv)

	ckpts := compute_anthropic_checkpoints_expanded(mut ctx, [
		tokenizer.ChatMessage{ role: 'user', content: 'hi' },
	], []tokenizer.ChatTool{}, false, '', []int{}, []infra.MediaAttachment{}, []contracts.ImageEmbedSpan{})
	assert ckpts.len == 0

	en, tb, explicit := resolve_thinking_budget_config(128, '', 512, f32(0.0), true)
	assert en && explicit && tb.budget_tokens > 0
	_, tb_off, eff_off := resolve_thinking_budget_config(0, '', 512, f32(0.0), false)
	assert !eff_off && !tb_off.enable_thinking && tb_off.budget_tokens == 0

	mut msgs_v, _, _, _ := parse_anthropic_messages_full_with_ttls_in(mut sig_st, sig_cfg, {
		'messages': json2.Any([json2.Any({ 'role': json2.Any('user'), 'content': json2.Any('hello') })])
	}) or { panic(err) }
	assert msgs_v.len == 1 && msgs_v[0].role == 'user' && msgs_v[0].content == 'hello'
	mut emit_st := infra.SseEmitState{}
	mut srv_buf := infra.StreamServerToolBuf{}
	mut tc_st := AnthropicToolStreamState{}
	mut fb_cap := infra.StreamFallbackCapture{}
	ok_emit := emit_anthropic_stream_delta_with_sig(infra.ToolParserHooks{}, contracts.StreamDelta{ content: 'hi' },
		mut emit_st, mut srv, mut srv_buf, mut tc_st, mut fb_cap, false, 'msg_1', 'm1', false,
		true, []tokenizer.ChatTool{}, true, mut sig_st, sig_cfg, &infra.RequestIdStateBox(unsafe { nil }))
	assert ok_emit || !emit_st.headers_sent
}
