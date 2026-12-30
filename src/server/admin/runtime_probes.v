// Production handlers for /v1/runtime/cognition and /v1/runtime/cognition/parser-splade,
// executing real scheduler.* cognition/grammar/parser/SPLADE paths with captured
// immutable vocab_trie and injected CognitionProtocolHooks (zero stubs).
module admin

import contracts
import math
import net.http as nhttp
import scheduler
import server.infra
import tokenizer

pub fn run_runtime_cognition_probe(mut infra_st infra.ServerInfraState, vocab_trie &scheduler.TokenizerPrefixTree, req nhttp.Request) nhttp.Response {
	if req.method != .post && req.method != .get {
		return infra.err_resp(.method_not_allowed, 'GET or POST required', 'method_not_allowed')
	}
	mut prompt_text := 'Summarize in JSON'
	mut schema_json := '{"type":"object","properties":{"ok":{"type":"boolean"}},"required":["ok"]}'
	mut regex_pat := '^[a-z0-9_]+$'
	if req.method == .post && req.data.trim_space().len > 0 {
		m := infra.decode_json_object(req.data) or {
			return infra.err_resp(.bad_request, 'Invalid JSON body', 'invalid_json')
		}
		if pv := m['prompt'] {
			prompt_text = pv.str()
		}
		if sv := m['schema'] {
			schema_json = sv.str()
		}
		if rv := m['regex'] {
			regex_pat = rv.str()
		}
	}
	if infra_st.vocab_strs.len == 0 {
		return infra.err_resp(.service_unavailable, 'runtime cognition vocabulary is unavailable',
			'unsupported_operation')
	}
	if infra_st.cognition_ops.mbr_select_candidate == unsafe { nil }
		|| infra_st.cognition_ops.validate_regex_grammar == unsafe { nil }
		|| infra_st.cognition_ops.extract_structured_logprob_spans == unsafe { nil } {
		return infra.err_resp(.service_unavailable, 'cognition_ops callbacks are not wired',
			'callback_unwired')
	}
	vocab := infra_st.vocab_strs
	cjk_env := infra_st.cjk_head_block_enabled
	has_cjk := contracts.text_contains_cjk(prompt_text)
	cjk_block := contracts.build_cjk_head_block(vocab, contracts.CjkHeadBlockConfig{
		enabled: cjk_env
	})
	mut raw_logits := []f32{len: vocab.len, init: f32(1.0)}
	mut cjk_applied := false
	if raw_logits.len > 0 && cjk_block.should_apply(prompt_text) {
		for id in cjk_block.blocked_ids {
			if id >= 0 && id < raw_logits.len {
				raw_logits[id] = f32(-1e30)
			}
		}
		cjk_applied = true
	}

	mbr := infra_st.cognition_ops.mbr_select_candidate(['{"ok":true}', '{"ok": true}'], .f1)
	regex_res := infra_st.cognition_ops.validate_regex_grammar(regex_pat, contracts.GrammarLimits{})

	mut fsm := scheduler.new_json_grammar_fsm()
	mask_bm, mask_hits := vocab_trie.compile_json_mask_trie(fsm)
	mask_allowed := mask_bm.allowed_count()
	trie_root_toks := infra_st.vocab_trie.node_token_ids(0).len

	gbnf := scheduler.compile_json_schema_to_gbnf(schema_json) or {
		return infra.err_resp(.bad_request, 'Invalid JSON schema: ${err.msg()}', 'invalid_schema')
	}
	gbnf_st := gbnf.new_state()
	branch_acc := gbnf.preview_draft_branches(gbnf_st, [[0]], vocab)
	narrow_gbnf := gbnf.narrow_allowed_ids(gbnf_st, vocab, -1)
	narrow_bm := scheduler.extract_narrow_allowed_ids(mask_bm.as_u32_words(), vocab.len)
	narrow_tok, _ := scheduler.narrow_sample_softmax(raw_logits, narrow_bm, f32(0.7),
		f32(0.95), 0, f32(0.0), 0.5)
	mut pda := scheduler.new_json_schema_pda(schema_json, false) or {
		return infra.err_resp(.bad_request, 'Invalid JSON schema: ${err.msg()}', 'invalid_schema')
	}
	pda_fed := pda.feed_text('{}')
	pda_complete := pda.validate_complete_json()
	mut forced_count := 0
	mut draft_acc := 0
	if la := scheduler.new_json_schema_lookahead(schema_json, false) {
		forced := la.next_forced_tokens(vocab, 4)
		forced_count = forced.len
		draft_acc = la.preview_draft([0], vocab)
	}
	repaired_schema := contracts.repair_latex_json_escapes(schema_json)
	lp_spans := infra_st.cognition_ops.extract_structured_logprob_spans(repaired_schema)

	mut guard := scheduler.new_loop_guard()
	guard.tools.reset()
	loop_tok := guard.check_token(u32(0), '{')
	loop_tc := guard.check_tool_call(contracts.ParsedToolCall{
		name: 'inspect'
		args: {
			'target': 'status'
		}
	})
	tb_cfg := scheduler.parse_thinking_budget_request(req.data, 128, 4096)
	mut tb_ctrl := scheduler.new_thinking_budget_controller_from_config(tb_cfg, true)
	tb_act := tb_ctrl.observe_token_with_signals('{', true, f32(0.0), false, f32(0.0), false)
	ans_limit := contracts.effective_answer_token_limit(4096, tb_ctrl.think_tokens)
	loop_cfg := contracts.LoopLatentConfig{}
	reuse_kv := loop_cfg.should_reuse_base_kv(1)
	dry_hits := scheduler.apply_dry_penalty(mut raw_logits, [0, 1, 0], contracts.DrySamplerConfig{
		multiplier: f32(0.8)
	})
	win_hits := scheduler.apply_windowed_penalties(mut raw_logits, [0, 1], 16, f32(1.1),
		f32(0.0), f32(0.0))
	resolved_bias := scheduler.resolve_text_logit_bias({
		'{': f32(0.5)
	}, vocab, f32(2.0))
	scheduler.apply_resolved_logit_bias(mut raw_logits, resolved_bias)
	eff_samp := contracts.resolve_effective_sampling(contracts.SamplerParams{},
		false, false, false, false, 'qwen3', false, contracts.SamplerParams{})
	eos_res := contracts.resolve_eos_tokens_3tier([], [], vocab, vocab.len)
	rej_off := contracts.verify_rejected_optimizations_off(f32(0.7), '')

	mut stuck_st := scheduler.StuckEscapeState{}
	stuck_verdict := scheduler.check_stuck_escape(mut stuck_st, 'inspect:status')
	eagle_mix := contracts.new_eagle3_feature_mix(2, 12, 24)
	eagle_fused := eagle_mix.fuse_hidden_f32([f32(1.0)], [f32(2.0)], [f32(3.0)])
	canon_msgs, _ := scheduler.canonicalize_chat_history([
		tokenizer.ChatMessage{
			role:    'user'
			content: prompt_text
		},
	], '')
	rendered_chat := scheduler.render_chat_template_with_spans('{{ messages[0].content }}',
		canon_msgs, scheduler.JinjaChatRenderOptions{}) or { contracts.JinjaRenderResult{} }

	mut trig_len := 0
	if mut tfsm := scheduler.new_trigger_grammar_fsm([1, 2]) {
		_ = tfsm.accept_batch([1])
		trig_len = tfsm.current_match_len()
	}

	param_close_idx, _ := scheduler.find_valid_param_close_with_len('value</parameter>', false, false)
	mut tmpl_ctrl := scheduler.new_dynamic_template_controller(map[string]contracts.ResponseTemplate{})
	fs_rules := scheduler.compile_factorspec_from_schema(schema_json)
	tmpl_ctrl.attach_relational_constraints(fs_rules)
	ff_chunk := scheduler.try_fast_forward_template(mut tmpl_ctrl, mut fsm)
	closed_param := tmpl_ctrl.close_current_xml_parameter()

	return infra.json_resp(.ok, '{"cjk_env":${cjk_env},"has_cjk":${has_cjk},"cjk_applied":${cjk_applied},"mbr_idx":${mbr.selected_index},"regex_valid":${regex_res.ok},"mask_allowed":${mask_allowed},"mask_hits":${mask_hits},"trie_root_toks":${trie_root_toks},"gbnf_rules":${gbnf.rules.len},"branch_acc":${branch_acc.len},"narrow_gbnf":${narrow_gbnf.allowed_ids.len},"narrow_tok":${narrow_tok},"pda_fed":${pda_fed},"pda_complete":${pda_complete},"forced_count":${forced_count},"draft_acc":${draft_acc},"lp_spans":${lp_spans.len},"loop_tok":${loop_tok},"loop_tc":${loop_tc},"tb_act":${int(tb_act)},"ans_limit":${ans_limit},"reuse_kv":${reuse_kv},"dry_hits":${dry_hits},"win_hits":${win_hits},"eff_max_tokens":${eff_samp.max_tokens},"eos_tier":${eos_res.tier},"rejected_off":${rej_off},"stuck_reps":${stuck_verdict.repeat_count},"eagle_len":${eagle_fused.len},"canon_msgs":${canon_msgs.len},"rendered_len":${rendered_chat.text.len},"trig_len":${trig_len},"param_close_idx":${param_close_idx},"ff_len":${ff_chunk.len},"closed_param":${infra.jstr(closed_param)}}')
}

pub fn run_runtime_parser_splade_probe(mut infra_st infra.ServerInfraState, req nhttp.Request) nhttp.Response {
	if req.method != .post && req.method != .get {
		return infra.err_resp(.method_not_allowed, 'GET or POST required', 'method_not_allowed')
	}
	mut sample_text := '  hello <tool> world  '
	if req.method == .post && req.data.trim_space().len > 0 {
		m := infra.decode_json_object(req.data) or {
			return infra.err_resp(.bad_request, 'Invalid JSON body', 'invalid_json')
		}
		if tv := m['text'] {
			sample_text = tv.str()
		}
	}
	if infra_st.cognition_ops.pool_splade_max_then_log1p == unsafe { nil }
		|| infra_st.cognition_ops.pool_splade_log1p_then_max_ref == unsafe { nil }
		|| infra_st.cognition_ops.apply_text_prep == unsafe { nil } {
		return infra.err_resp(.service_unavailable, 'cognition_ops callbacks are not wired',
			'callback_unwired')
	}

	mut dg := scheduler.new_json_degeneration_guard(contracts.JsonDegenerationGuardConfig{})
	for b in sample_text.bytes() {
		dg.advance_byte(b)
	}
	filtered := dg.filter_allowed_bytes([u64(0xffffffffffffffff), 0xffffffffffffffff, 0, 0]!)
	dg.enter_array(8, 0)
	dg.record_array_item() or {
		eprintln('[runtime_integrations] record_array_item failed: ${err}')
	}
	dg.exit_array() or {
		eprintln('[runtime_integrations] exit_array failed: ${err}')
	}

	mut arena := scheduler.new_prefix_parser_arena(0, filtered, 'root')
	mut tip_id := 0
	if sample_text.len > 0 {
		tip_id = arena.step(0, int(sample_text[0]), fn (st u64, tok int) (u64, [4]u64, string) {
			return st ^ u64(tok), [u64(0xffffffffffffffff), 0xffffffffffffffff, 0, 0]!, 'b_${tok}'
		}) or {
			eprintln('[runtime_integrations] arena.step failed: ${err}')
			0
		}
	}
	rb_id := arena.rollback_to_depth(tip_id, 0) or {
		eprintln('[runtime_integrations] rollback_to_depth failed: ${err}')
		0
	}
	st_at := arena.state_at(rb_id) or { scheduler.ImmutableParserState{} }
	union_key := scheduler.compose_union_cache_key(['a', 'b'])
	seq_key := scheduler.compose_sequence_cache_key(['a', 'b'])

	mut ac_matches := 0
	if matcher := scheduler.new_aho_corasick_matcher([
		contracts.AddedTokenPattern{
			text:     '<tool>'
			token_id: u32(1)
		},
	]) {
		ac_matches = matcher.find_all_leftmost_longest(sample_text).len
	}

	budget := scheduler.derive_generational_cache_budget(u64(64 * 1024), u64(256)) or {
		contracts.GenerationalCacheBudget{}
	}
	mut gcache := scheduler.new_generational_token_cache(budget)
	seeded := gcache.seed(seq_key, [u32(1), u32(2)])
	put_wiped := gcache.put(union_key, [u32(3), u32(4)])
	cached_len := (gcache.get(union_key) or { []u32{} }).len

	logits := [f32(0.5), 1.2, 0.0, 2.0]
	splade_fast := infra_st.cognition_ops.pool_splade_max_then_log1p(logits, 2, 2) or {
		[]contracts.SparseTermWeight{}
	}
	splade_ref := infra_st.cognition_ops.pool_splade_log1p_then_max_ref(logits, 2, 2) or {
		[]contracts.SparseTermWeight{}
	}
	mut splade_parity := splade_fast.len == splade_ref.len
	if splade_parity {
		for i in 0 .. splade_fast.len {
			if splade_fast[i].token_id != splade_ref[i].token_id
				|| math.f32_bits(splade_fast[i].weight) != math.f32_bits(splade_ref[i].weight) {
				splade_parity = false
				break
			}
		}
	}

	mut mv_batch := scheduler.new_packed_f16_multivector_batch()
	mv_desc := mv_batch.append_item_f32([f32(1.0), 0.5, 0.25, 0.125], 2, 2) or {
		eprintln('[server] WARN: runtime_integrations multivector append failed: ${err}')
		contracts.MultivectorSliceDesc{}
	}
	unpacked := if mv_desc.num_tokens > 0 {
		mv_batch.unpack_item_f32(0) or {
			eprintln('[server] WARN: runtime_integrations multivector unpack failed: ${err}')
			[]f32{}
		}
	} else {
		[]f32{}
	}
	prepped := infra_st.cognition_ops.apply_text_prep(contracts.TextPrepConfig{
		query_template:      '{text}'
		doc_template:        '{text}'
		trim_whitespace:     true
		collapse_whitespace: true
	}, true, sample_text, '') or { sample_text }

	return infra.json_resp(.ok, '{"state_depth":${st_at.depth},"union_key":${infra.jstr(union_key)},"seq_key":${infra.jstr(seq_key)},"ac_matches":${ac_matches},"seeded":${seeded},"put_wiped":${put_wiped},"cached_len":${cached_len},"splade_fast":${splade_fast.len},"splade_ref":${splade_ref.len},"splade_parity":${splade_parity},"unpacked_len":${unpacked.len},"prepped":${infra.jstr(prepped)}}')
}
