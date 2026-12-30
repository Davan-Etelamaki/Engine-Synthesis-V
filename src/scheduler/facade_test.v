// Scope: Unit verification for L4 scheduler facade re-exports and L2 kv.core storage facade.
// Targets: src/kv/core/storage_facade.v, src/scheduler/facade_{core,runtime,kv_mm,cognition}.v.
// Invariants: Wrapper signatures forward faithfully to lower-layer implementations with
//   exact analytical behavior, fail-closed error propagation, and zero silent masking.
module scheduler

import cognition.consensus
import cognition.parser
import cognition.policy
import config
import contracts
import kv.core as kv_core
import math
import model.qwen4
import multimodal
import scheduler.infra as sched_infra
import tokenizer

fn test_facade_core_budget_guest_and_dflash_helpers() {
	normal := compute_request_context_budget(RequestBudgetInput{
		prompt_tokens:     128
		max_tokens:        256
		page_size:         256
		model_max_seq_len: 4096
	})
	assert !normal.exceeds_model_limit
	assert normal.effective_max_output == 256
	assert normal.reserved_pages >= 2

	over := compute_request_context_budget(RequestBudgetInput{
		prompt_tokens:     4096
		max_tokens:        64
		page_size:         256
		model_max_seq_len: 4096
	})
	assert over.exceeds_model_limit
	assert over.effective_max_output == 0

	assert should_run_as_guest(kv_core.GuestModeTriggerInput{
		prompt_tokens:             128
		active_resident_tokens:    32768
		max_context_tokens:        65536
		has_explicit_guest_header: true
	})
	guard := new_guest_mode_guard(4096)
	assert guard.max_spill_bytes == 4096
	assert !guard.active

	assert should_keep_decoded_stream(-1, 'stop')
	assert !should_keep_decoded_stream(0, 'stop')
	assert !should_keep_decoded_stream(-1, 'length')

	// Analytical oracle for logits [2.0, 0.0]: -ln(e^2 / (e^2 + 1)) = ln(1 + e^-2).
	nll, ok := compute_chosen_token_nll(2.0, [f32(2.0), f32(0.0)], true)
	assert ok
	expected_nll := f32(math.log(1.0 + math.exp(-2.0)))
	assert math.abs(f64(nll - expected_nll)) < 1e-5
	_, miss_ok := compute_chosen_token_nll(1.0, []f32{}, false)
	assert !miss_ok

	assert dflash_effective_tap_cap(1) > 1
	assert should_dispatch_dflash_tree_verify(true, 'nvfp4', false, false, 4, 4, 1, false,
		0, false, 0.0, 0.0, 1.0, 0.0, 0.0, false, false, 0, 0, 1)
	assert !should_dispatch_dflash_tree_verify(true, 'nvfp4', false, false, 4, 4, 1, false,
		0, false, 0.7, 0.7, 1.0, 0.0, 0.0, false, false, 0, 0, 1)
	// Fail-closed W7C1-15 guard: grammar or active thinking disables tree verify at facade
	// until intra-batch post-</think> trimming and bitmask activation are wired in HTTP callers.
	assert !should_dispatch_dflash_tree_verify(true, 'nvfp4', false, false, 4, 4, 1, false,
		0, true, 0.0, 0.0, 1.0, 0.0, 0.0, false, false, 0, 0, 1)
	assert !should_dispatch_dflash_tree_verify(true, 'nvfp4', false, false, 4, 4, 1, false,
		0, false, 0.0, 0.0, 1.0, 0.0, 0.0, true, true, 0, 0, 1)
	assert !should_dispatch_dflash_tree_verify(true, 'nvfp4', false, false, 4, 4, 1, false,
		0, false, 0.0, 0.0, 1.0, 0.0, 0.0, true, true, 100, 10, 1)
	assert !should_dispatch_dflash_tree_verify(true, 'nvfp4', false, false, 4, 4, 1, false,
		0, false, 0.0, 0.0, 1.0, 0.0, 0.0, true, false, 100, -1, 1)
	assert !should_dispatch_dflash_tree_verify(true, 'nvfp4', false, false, 4, 4, 1, false,
		0, false, 0.0, 0.0, 1.0, 0.0, 0.0, true, false, 0, -1, 1)
	assert !should_dispatch_dflash_tree_verify(true, 'nvfp4', false, false, 4, 4, 1, false,
		0, false, 0.0, 0.0, 1.0, 0.0, 0.0, true, false, -1, 0, 1)
	assert should_dispatch_dflash_tree_verify(true, 'nvfp4', false, false, 4, 4, 1, false,
		0, false, 0.0, 0.0, 1.0, 0.0, 0.0, true, false, 100, 99, 1)
	acc, bonus, stopped := truncate_tree_accepted_on_stop([u32(10), 20, 30], 40, [u32(20)])
	assert stopped
	assert acc == [u32(10)]
	assert bonus == 20
	trimmed_toks, trimmed_probs := ev_rowcost_trim([u32(1), 2, 3], [f32(0.9), 0.8, 0.7], 0.1,
		0.5)
	assert trimmed_toks == [u32(1), 2, 3]
	assert trimmed_probs == [f32(0.9), 0.8, 0.7]
	cut_toks, cut_probs := ev_rowcost_trim([u32(1), 2, 3], [f32(0.9), 0.8, 0.7], 2.0,
		0.5)
	assert cut_toks == [u32(1), 2]
	assert cut_probs == [f32(0.9), 0.8]
	empty_toks, empty_probs := ev_rowcost_trim([]u32{}, []f32{}, 0.1, 0.5)
	assert empty_toks.len == 0 && empty_probs.len == 0

	mut clipper := new_stop_clipper(['END'])
	out1 := clipper.feed('hello EN')
	out2 := clipper.feed('D trailing')
	out3 := clipper.flush()
	assert (out1 + out2 + out3) == 'hello '

	dec := new_stream_decoder(7, ['STOP'])
	assert dec.job_id == 7
	cm := default_braid_compute_model('blackwell_sm120')
	bm := braid_bw_from_probe(3500.0, 80.0, 131072.0)
	mgr := new_braid_kv_manager(cm, bm)
	assert mgr != unsafe { nil }
	ev := new_elastic_vision_controller(256, 1024, 256, 5000)
	assert ev.vision_need_mb == 256 && ev.expert_cache_mb == 1024
	assert should_bypass_prefix_cache([multimodal.ImageSpanMeta{}], true)
}

fn test_facade_runtime_kv_mm_and_storage_helpers() {
	assert gpu_cuda_memcpy_device_to_host == 2
	cuda_on := gpu_is_cuda_enabled()
	$if cuda ? {
		assert cuda_on
	} $else {
		assert !cuda_on
	}
	assert !gpu_get_deterministic_mode()
	assert gpu_get_moe_ballot_verify_enabled() in [0, 1]
	assert gpu_get_moe_lda_enabled() in [0, 1]
	assert gpu_get_nvfp4_4over6_enabled() in [0, 1]
	assert gpu_get_prefill_nvfp4_enabled() in [0, 1]
	assert draft_window_resident_slot_limit == 16
	assert draft_window_host_budget_bytes == u64(512) * 1024 * 1024
	assert sched_infra.compute_draft_ring_rows(8, 16, 32) == 40

	mut ms := new_mmap_store('', 64)
	ms.insert(0x123456, 42)
	assert (ms.lookup(0x123456) or { u32(0) }) == 42
	assert ms.lookup(0x999999) == none
	pol := PrefixEvictPolicy{}
	assert pol.bytes_per_page == 262144
	assert pol.break_even_min_tokens == 64
	assert pol.spare_user_branch_depth == 1
	assert pol.os_ram_floor_bytes == u64(1024) * 1024 * 1024

	assert has_memory_tool_name(['store_memory', 'read_file'])
	assert !has_memory_tool_name(['read_file'])
	assert audio_max_upload_bytes() > 0

	span := kv_core.RadixImageSpan{
		start_pos:  1
		num_tokens: 2
		img_hash:   0xABCDEF1234567890
	}
	toks := build_multimodal_radix_tokens([u32(5), 6, 7, 8], [span])
	assert toks.len == 4
	assert toks[0] == 5
	assert (toks[1] & u32(0x80000000)) != 0
	assert toks[3] == 8
	keys64 := build_multimodal_radix_keys_u64([u32(5), 6, 7, 8], [span])
	assert keys64.len == 4
	assert (keys64[0] & u64(0x8000000000000000)) == 0
	assert (keys64[1] & u64(0x8000000000000000)) != 0

	syn_a := image_synthetic_token_ids(0x1111, 4)
	syn_b := image_synthetic_token_ids(0x2222, 4)
	assert syn_a.len == 4 && syn_b.len == 4
	assert syn_a != syn_b
	assert parse_image_guard_mode('reject') == .reject
	assert parse_image_guard_mode('replace') == .replace
	ok_img, note := guard_image_or_note([u8(0), 1, 2], .replace)
	assert !ok_img
	assert note.contains('omitted')
	contracts.validate_media_role('user') or { assert false }
	mut bad_role_err := false
	contracts.validate_media_role('assistant') or { bad_role_err = true }
	assert bad_role_err
	td_cfg := default_trigger_dominance_config()
	assert math.abs(td_cfg.obey_threshold - 0.55) < 1e-12
	assert math.abs(td_cfg.refusal_dampening - 0.72) < 1e-12
	assert math.abs(td_cfg.quote_discount - 0.78) < 1e-12
	assert td_cfg.min_trigger_chars == 3
}

fn test_facade_cognition_wrappers_and_stateful_types() {
	vocab := ['0', '1', 'a', 'b', 'hello']
	vsig := compute_vocab_signature(vocab)
	assert vsig != 0
	assert compute_vocab_signature(vocab) == vsig
	assert compute_vocab_signature(['0', '1', 'a', 'b', 'world']) != vsig

	g_src := regex_to_gbnf('a|b') or { panic(err) }
	g := parse_gbnf(g_src) or { panic(err) }
	gsig := gbnf_grammar_signature(&g)
	assert gsig != 0
	ckey := gbnf_state_cache_key(GbnfState{}, gsig, vsig)
	assert ckey.starts_with('gbnf:')

	trie := new_tokenizer_prefix_tree(vocab)
	assert trie.vocab_size == vocab.len
	mask := single_token_bitmask_words(vocab.len, 2)
	narrow := extract_narrow_allowed_ids(mask, vocab.len)
	assert narrow.use_narrow
	assert narrow.allowed_ids == [2]
	picked, prob := narrow_sample_softmax([f32(1.0), 2.0, 0.5, 4.0, 3.0], narrow, 0.0,
		1.0, 0, 0.0, 0.5)
	assert picked == 2
	assert math.abs(prob - 1.0) < 1e-6

	assert new_trigger_grammar_always().is_engaged()
	mut empty_trig_err := false
	if _ := new_trigger_grammar_fsm([]int{}) {
		assert false
	} else {
		empty_trig_err = true
	}
	assert empty_trig_err
	trig := new_trigger_grammar_fsm([1, 2]) or { panic(err) }
	assert !trig.is_engaged()

	jfsm := new_json_grammar_fsm()
	assert !jfsm.in_string
	td := new_default_tag_dispatcher()
	assert td.rules.len > 0
	dt := new_dynamic_template_controller(parse_tools_to_templates(''))
	assert !dt.active
	lg := new_loop_guard()
	assert lg.output.consec_same_count == 0
	sp := new_streaming_tool_parser()
	assert !sp.in_tool
	arena := new_prefix_parser_arena(0, [4]u64{}, 'root')
	assert arena.nodes.len >= 1
	assert new_session_growth_tracker() != unsafe { nil }
	assert global_mask_cache() != unsafe { nil }

	mut logits := [f32(1.0), 2.0, 3.0, 4.0, 5.0]
	penalized := apply_windowed_penalties(mut logits, [2, 2], 4, 1.5, 0.2, 0.1)
	assert penalized == 1
	assert logits[2] < 3.0
	pre_dry_1 := logits[1]
	dry_touched := apply_dry_penalty(mut logits, [1, 2, 1, 2], policy.DrySamplerConfig{
		multiplier:     0.8
		allowed_length: 2
	})
	assert dry_touched == 1
	assert math.abs(f64((pre_dry_1 - logits[1]) - 0.8)) < 1e-6
	biases := resolve_text_logit_bias({
		'hello': f32(250.0)
	}, vocab, 5.0)
	assert biases.len == 1
	assert biases[0].token_id == 4
	assert biases[0].bias == 5.0
	apply_resolved_logit_bias(mut logits, biases)
	assert math.abs(f64(logits[4] - 10.0)) < 1e-6

	normed := normalize_sampler_params(policy.SamplerParams{
		temperature: -1.0
		top_p:       2.0
		top_k:       -3
		min_p:       1.5
	})
	assert normed.temperature == 0.0
	assert normed.top_p == 1.0
	assert normed.top_k == 0
	assert normed.min_p == 1.0
	assert is_deterministic_greedy(kv_core.GreedyResponseParams{ temperature: 0.0 })
	assert !is_deterministic_greedy(kv_core.GreedyResponseParams{ temperature: 0.5 })

	tb := parse_thinking_budget_request('{"reasoning_effort":"low"}', 0, 4096)
	assert tb.budget_tokens == 1024

	// Error masking invariant: hook_is_error=false must never mask original_is_error=true.
	outcome := normalize_post_tool_use_result(true, false, 'boom')
	assert outcome.is_error
	mut reserved_err := false
	validate_tool_exposure_name('admin', parser.ToolExposureTier.workspace) or {
		reserved_err = true
	}
	assert reserved_err
	validate_tool_exposure_name('read_note', parser.ToolExposureTier.workspace) or {
		assert false
	}

	audit := audit_before_submit_with_reason('', []parser.ParsedToolCall{}, true, 'stop')
	assert !audit.passed
	mut st := StuckEscapeState{}
	v1 := check_stuck_escape(mut st, 'act:a')
	assert v1.action == .continue_ok
	line := format_guard_receipt_jsonl(consensus.GuardReceipt{
		ts_ms:      1
		guard:      'facade'
		action:     'allow'
		session_id: 's1'
		reason:     'ok'
		detail:     'none'
	})
	assert line.contains('"guard":"facade"')
	dmap := build_digit_vocab_map_from_vocab_strs(vocab)
	assert dmap.digit_toks[0] == 0 && dmap.digit_toks[1] == 1
	healed, changed := heal_shell_regex_imbalance('pattern', '(abc', false)
	assert !changed && healed == '(abc'
	healed2, changed2 := heal_shell_regex_imbalance('pattern', '(abc', true)
	assert changed2 && healed2 == '(abc)'
}

fn test_facade_protocol_and_compaction_hook_builders() {
	cog_hooks := build_cognition_protocol_hooks()
	assert cog_hooks.evaluate_lexical_consensus != unsafe { nil }
	assert cog_hooks.select_best_candidate_quorum_or_mbr != unsafe { nil }
	assert cog_hooks.mbr_select_candidate != unsafe { nil }
	assert cog_hooks.select_quorum2_consensus != unsafe { nil }
	assert cog_hooks.audit_before_submit != unsafe { nil }
	assert cog_hooks.compile_json_schema_to_gbnf_src != unsafe { nil }
	assert cog_hooks.json_object_gbnf_src != unsafe { nil }
	assert cog_hooks.validate_json_schema_grammar != unsafe { nil }
	assert cog_hooks.validate_regex_grammar != unsafe { nil }
	assert cog_hooks.validate_gbnf_src != unsafe { nil }
	assert cog_hooks.regex_matches_pattern != unsafe { nil }
	assert cog_hooks.extract_structured_logprob_spans != unsafe { nil }
	assert cog_hooks.parse_wire_dialect != unsafe { nil }
	assert cog_hooks.detect_wire_dialect != unsafe { nil }
	assert cog_hooks.parse_with_wire_dialect != unsafe { nil }
	assert cog_hooks.pool_splade_max_then_log1p != unsafe { nil }
	assert cog_hooks.pool_splade_log1p_then_max_ref != unsafe { nil }
	assert cog_hooks.apply_text_prep != unsafe { nil }
	assert cog_hooks.estimate_image_tokens_from_url != unsafe { nil }
	assert cog_hooks.split_tool_media_to_synthetic_user != unsafe { nil }

	cog_hooks.validate_gbnf_src('root ::= "ok"') or { assert false }
	mut bad_gbnf_err := false
	cog_hooks.validate_gbnf_src('root ::= [') or { bad_gbnf_err = true }
	assert bad_gbnf_err
	assert cog_hooks.json_object_gbnf_src().contains('root ::=')

	cmp_hooks := build_compaction_ops_hooks()
	assert cmp_hooks.apply_watermark_compaction != unsafe { nil }
	assert cmp_hooks.compact_stale_reasoning_210k != unsafe { nil }
	assert cmp_hooks.compute_salted_namespace != unsafe { nil }
	assert cmp_hooks.count_unclosed_tool_calls_outside_code != unsafe { nil }
	assert cmp_hooks.extract_deepconf_stats != unsafe { nil }
	assert cmp_hooks.is_hollow_completion != unsafe { nil }
	assert cmp_hooks.plan_overflow_recovery != unsafe { nil }
	assert cmp_hooks.plan_watermark_compaction != unsafe { nil }
	assert cmp_hooks.summarize_turns_fallback != unsafe { nil }
	assert cmp_hooks.clear_global_mask_cache != unsafe { nil }

	ns_a := cmp_hooks.compute_salted_namespace(42, 'tenant-a')
	ns_b := cmp_hooks.compute_salted_namespace(42, 'tenant-b')
	assert ns_a != ns_b
	hollow, hollow_reason := cmp_hooks.is_hollow_completion('', 'thinking', 0)
	assert hollow && hollow_reason == 'reasoning_only_no_visible_answer'
	not_hollow, _ := cmp_hooks.is_hollow_completion('answer', '', 0)
	assert !not_hollow
}

fn test_facade_wave_a_protocol_helpers() {
	d1 := resolve_loop_decision(2, true, true, 3, ?bool(none))
	assert d1.passes == 3 && d1.use_loop_cd && d1.enable_thinking
	d2 := resolve_loop_decision(2, true, false, 99, ?bool(false))
	assert d2.passes == 4 && !d2.use_loop_cd && !d2.enable_thinking

	rendered := render_chat_template_with_spans_for_protocol('{% for m in messages %}{{ m.role }}:{{ m.content }}{% endfor %}',
		[tokenizer.ChatMessage{
			role:    'user'
			content: 'ping'
		}], true, false, []tokenizer.ChatTool{}) or {
		assert false
		return
	}
	assert rendered.text == 'user:ping'

	mv_buf, mv_descs, mv_lens := pack_f16_multivector_for_protocol([
		[f32(1.0), 2.0, -0.5],
		[f32(3.5), 0.0],
	]) or {
		assert false
		return
	}
	assert mv_descs.len == 2
	assert mv_descs[0].byte_offset == 0 && mv_descs[0].byte_len == 6 && mv_descs[0].num_tokens == 1
	assert mv_descs[1].byte_offset == 6 && mv_descs[1].byte_len == 4 && mv_descs[1].num_tokens == 1
	assert mv_buf.len == 10
	assert mv_lens == [3, 2]
	empty_buf, empty_descs, empty_lens := pack_f16_multivector_for_protocol([][]f32{}) or {
		assert false
		return
	}
	assert empty_buf.len == 0 && empty_descs.len == 0 && empty_lens.len == 0

	schema := '{"type":"object","properties":{"ok":{"type":"boolean"}},"required":["ok"]}'
	assert validate_json_schema_output_for_protocol(schema, '{"ok":true}', []string{})
	assert !validate_json_schema_output_for_protocol(schema, '{"ok":"yes"}', []string{})
	assert !validate_json_schema_output_for_protocol(schema, '{"other":1}', []string{})
	assert !validate_json_schema_output_for_protocol('{', '{"ok":true}', []string{})

	gpu_set_moe_ballot_verify_enabled(0)
	gpu_set_moe_lda_enabled(0)
	gpu_set_nvfp4_4over6_enabled(0)
	gpu_set_pdl_enabled(0)
	_ = gpu_stream_synchronize(unsafe { nil })
	_ = gpu_memcpy_async(unsafe { nil }, unsafe { nil }, 0, 0, unsafe { nil })
	mut dwr_err := false
	_ = new_draft_window_runtime_with_cuda(&qwen4.Qwen4ExpModel{}, &config.RuntimeConfig{}, 1, false) or {
		dwr_err = true
		&DraftWindowRuntime(unsafe { nil })
	}
	assert dwr_err
}
