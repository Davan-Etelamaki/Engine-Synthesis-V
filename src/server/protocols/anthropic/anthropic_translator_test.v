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

	// cache_control breakpoint cap: 4 allowed, 5 rejected.
	mut msgs4 := []json2.Any{}
	for i in 0 .. 4 {
		msgs4 << json2.Any({
			'role':          json2.Any('user')
			'cache_control': json2.Any({ 'type': json2.Any('ephemeral') })
			'content':       json2.Any('m${i}')
		})
	}
	_, _, ckpts4, _ := parse_anthropic_messages_full_with_ttls_in(mut sig_st, sig_cfg, {
		'messages': json2.Any(msgs4)
	}) or { panic(err) }
	assert ckpts4.len == 4
	mut msgs5 := msgs4.clone()
	msgs5 << json2.Any({
		'role':          json2.Any('user')
		'cache_control': json2.Any({ 'type': json2.Any('ephemeral') })
		'content':       json2.Any('m4')
	})
	if _, _, _, _ := parse_anthropic_messages_full_with_ttls_in(mut sig_st, sig_cfg, {
		'messages': json2.Any(msgs5)
	}) {
		assert false, '5th cache_control breakpoint must be rejected'
	}
}

fn test_anthropic_truncated_code_fence_returns_200_with_audit_header() {
	mut sig_st := security.AnthropicSigSecretState{}
	sig_cfg := AnthropicSigConfig{ thinking_sig_key: '0123456789abcdef0123456789abcdef' }
	mut cs := config.new_config_store(config.RuntimeConfig{ served_name: 'm1' })
	mut ctx := AnthropicCtx{
		cfg_store: &cs
		sig_state: &sig_st
		sig_cfg:   sig_cfg
	}
	ctx.canonicalize_tools_fn = fn (tools []tokenizer.ChatTool) []tokenizer.ChatTool {
		return tools
	}
	ctx.resolve_loop_decision_fn = fn (_ int, _ bool, _ bool, _ int, _ ?bool) contracts.LoopDecision {
		return contracts.LoopDecision{ passes: 1 }
	}
	ctx.parse_request_budget_extras_fn = fn (_ map[string]json2.Any, _ map[int]f32, _ bool, _ int) !infra.RequestForwardExtras {
		return infra.RequestForwardExtras{}
	}
	ctx.next_hex_id_fn = fn (pfx string) !string {
		return '${pfx}_test1'
	}
	ctx.run_scheduled_request_with_cache_fn = fn (_ string, _ &contracts.SamplerParams, _ contracts.LoopDecision, _ bool, _ string, _ string, _ &infra.RequestForwardExtras) ([]contracts.StreamDelta, int, int, int, int, string, int, string, int) {
		return [contracts.StreamDelta{ content: '```python\nprint(1)' }], 4, 5, 0, 0, 'length', -1, '', 0
	}
	ctx.cognition_ops = contracts.CognitionProtocolHooks{
		parse_wire_dialect: fn (_ string) contracts.WireDialect {
			return .qwen
		}
		detect_wire_dialect: fn (_ string) contracts.WireDialect {
			return .qwen
		}
		parse_with_wire_dialect: fn (txt string, _ contracts.WireDialect, _ bool) ([]contracts.StreamDelta, contracts.WireTranslationResult) {
			return [contracts.StreamDelta{ content: txt }], contracts.WireTranslationResult{}
		}
		audit_before_submit: fn (_ string, _ []contracts.ParsedToolCall, _ bool) contracts.PreSubmitAuditResult {
			return contracts.PreSubmitAuditResult{
				passed:   false
				failures: ['unclosed_code_fence']
			}
		}
	}
	req := http.Request{
		method: .post
		data:   '{"model":"m1","max_tokens":16,"messages":[{"role":"user","content":"code"}]}'
	}
	// Unwired security guard still fails closed with HTTP 503.
	r_unwired := handle_anthropic_messages(mut ctx, req)
	assert r_unwired.status_code == 503 && r_unwired.body.contains('Output security guard')

	// Wired security guard + heuristic unclosed_code_fence on finish_reason=length returns HTTP 200 + X-ESV-Audit-Passed: false.
	ctx.apply_output_security_guards_fn = fn (_ map[string]json2.Any, _ string, _ string, text string, _ []contracts.ParsedToolCall, _ string) (string, bool) {
		return text, true
	}
	r_trunc := handle_anthropic_messages(mut ctx, req)
	assert r_trunc.status_code == 200, 'truncated code fence must not 503: ${r_trunc.status_code} ${r_trunc.body}'
	assert (r_trunc.header.get_custom('X-ESV-Audit-Passed') or { '' }) == 'false'
}
