module server

import cognition
import kv
import math
import net.http
import storage
import tokenizer

// Runtime integration route dispatcher wired from Handler.try_handle_p3_route.
fn (mut h Handler) try_handle_runtime_integration_route(req http.Request, path string, query map[string]string) ?http.Response {
	match path {
		'/v1/runtime/multimodal' {
			return h.handle_runtime_multimodal(req)
		}
		'/v1/runtime/tokenizer' {
			return h.handle_runtime_tokenizer(req)
		}
		'/v1/runtime/cognition' {
			return h.handle_runtime_cognition(req)
		}
		'/v1/runtime/cognition/parser-splade' {
			return h.handle_runtime_parser_splade(req)
		}
		'/v1/runtime/kv' {
			return h.handle_runtime_kv(req)
		}
		'/v1/runtime/storage' {
			return h.handle_runtime_storage(req)
		}
		'/v1/runtime/observability' {
			return h.handle_runtime_observability(req, query)
		}
		'/v1/runtime/stream-draft' {
			return h.handle_runtime_stream_draft(req)
		}
		'/v1/runtime/scheduler' {
			return h.handle_runtime_scheduler(req)
		}
		else {
			return none
		}
	}
}

fn (mut h Handler) handle_runtime_multimodal(req http.Request) http.Response {
	if req.method != .post && req.method != .get {
		return err_resp(.method_not_allowed, 'GET or POST required', 'method_not_allowed')
	}
	if req.method == .post && req.data.trim_space().len > 0 {
		_ = decode_json_object(req.data) or {
			return err_resp(.bad_request, 'Invalid JSON body', 'invalid_json')
		}
	}
	model_attached := h.opts.model != unsafe { nil }
	vision_attached := model_attached && h.opts.model.vision_enc != unsafe { nil }
	if !vision_attached {
		return err_resp(.service_unavailable, 'runtime multimodal state is unavailable',
			'unsupported_operation')
	}
	mut ve := h.opts.model.vision_enc
	ve.cache.mu.@lock()
	cached_images := ve.cache.cached_hashes.len
	cached_embeds := ve.cache.cached_embeds.len
	cached_videos := ve.cache.cached_videos.len
	mm_used_bytes := ve.cache.used_bytes
	mm_cache_mb := ve.cache.cfg.sysmem_cache_mb
	mm_enabled := ve.cache.cfg.enabled
	ve.cache.mu.unlock()

	ve_entries := ve.encoder_cache.len()
	ve.encoder_cache.mu.@lock()
	ve_max_entries := ve.encoder_cache.max_entries
	ve_used_bytes := ve.encoder_cache.used_bytes
	ve_max_bytes := ve.encoder_cache.max_bytes
	ve_hits := ve.encoder_cache.hits
	ve_misses := ve.encoder_cache.misses
	ve_evictions := ve.encoder_cache.evictions
	ve.encoder_cache.mu.unlock()

	vc := ve.vcfg
	return json_resp(.ok, '{"model_attached":${model_attached},"vision_attached":${vision_attached},"mm_enabled":${mm_enabled},"mm_cache_mb":${mm_cache_mb},"mm_used_bytes":${mm_used_bytes},"cached_images":${cached_images},"cached_embeds":${cached_embeds},"cached_videos":${cached_videos},"ve_entries":${ve_entries},"ve_max_entries":${ve_max_entries},"ve_used_bytes":${ve_used_bytes},"ve_max_bytes":${ve_max_bytes},"ve_hits":${ve_hits},"ve_misses":${ve_misses},"ve_evictions":${ve_evictions},"is_pixtral":${vc.is_pixtral},"patch_size":${vc.patch_size},"max_pixels":${vc.max_pixels},"max_tokens":${vc.max_tokens}}')
}

fn (mut h Handler) handle_runtime_tokenizer(req http.Request) http.Response {
	if req.method != .post && req.method != .get {
		return err_resp(.method_not_allowed, 'GET or POST required', 'method_not_allowed')
	}
	mut text := ''
	if req.method == .post && req.data.trim_space().len > 0 {
		m := decode_json_object(req.data) or {
			return err_resp(.bad_request, 'Invalid JSON body', 'invalid_json')
		}
		if tv := m['text'] {
			text = tv.str()
		}
	}
	tok_attached := h.tok != none
	vocab_size := h.vocab_strs.len
	if !tok_attached && vocab_size == 0 {
		return err_resp(.service_unavailable, 'runtime tokenizer state is unavailable',
			'unsupported_operation')
	}
	mut seg_ids := []u32{}
	mut decoded := ''
	if tok := h.tok {
		if text.len > 0 {
			segs := [
				tokenizer.EncodeSegment{
					text:          text
					allow_special: false
				},
			]
			seg_ids = tok.encode_segments(segs)
			if seg_ids.len > 0 {
				decoded = tok.decode(seg_ids)
			}
		}
	}
	return json_resp(.ok, '{"tok_attached":${tok_attached},"vocab_size":${vocab_size},"vocab_sig":${h.vocab_sig},"stop_ids_count":${h.stop_ids.len},"segment_tokens":${seg_ids.len},"decoded":${jstr(decoded)}}')
}

fn (mut h Handler) handle_runtime_cognition(req http.Request) http.Response {
	if req.method != .post && req.method != .get {
		return err_resp(.method_not_allowed, 'GET or POST required', 'method_not_allowed')
	}
	mut prompt_text := 'Summarize in JSON'
	mut schema_json := '{"type":"object","properties":{"ok":{"type":"boolean"}},"required":["ok"]}'
	mut regex_pat := '^[a-z0-9_]+$'
	if req.method == .post && req.data.trim_space().len > 0 {
		m := decode_json_object(req.data) or {
			return err_resp(.bad_request, 'Invalid JSON body', 'invalid_json')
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
	vocab := if h.vocab_strs.len > 0 {
		h.vocab_strs
	} else {
		['{', '"ok"', ':', 'true', '}', 'hello']
	}
	cjk_env := cognition.cjk_head_block_enabled_from_env()
	has_cjk := cognition.text_contains_cjk(prompt_text)
	cjk_block := cognition.build_cjk_head_block(vocab, cognition.CjkHeadBlockConfig{})
	mut raw_logits := []f32{len: vocab.len, init: f32(1.0)}
	cjk_applied := if raw_logits.len > 0 {
		cjk_block.apply_cjk_mask_raw(raw_logits.data, raw_logits.len, prompt_text)
	} else {
		false
	}

	mbr := cognition.mbr_select_candidate(['{"ok":true}', '{"ok": true}'], .f1)
	regex_res := cognition.validate_regex_grammar(regex_pat, cognition.GrammarLimits{})

	mut fsm := cognition.new_json_grammar_fsm()
	mask_bm, mask_hits := h.vocab_trie.compile_json_mask_trie(fsm)
	mask_allowed := mask_bm.allowed_count()

	gbnf := cognition.compile_json_schema_to_gbnf(schema_json) or {
		return err_resp(.bad_request, 'Invalid JSON schema: ${err.msg()}', 'invalid_schema')
	}
	gbnf_st := gbnf.new_state()
	branch_acc := gbnf.preview_draft_branches(gbnf_st, [[0]], vocab)
	narrow_gbnf := gbnf.narrow_allowed_ids(gbnf_st, vocab, -1)
	narrow_bm := cognition.extract_narrow_allowed_ids(mask_bm.as_u32_words(), vocab.len)
	narrow_tok, _ := cognition.narrow_sample_softmax(raw_logits, narrow_bm, f32(0.7),
		f32(0.95), 0, f32(0.0), 0.5)
	mut pda := cognition.new_json_schema_pda(schema_json, false) or {
		return err_resp(.bad_request, 'Invalid JSON schema: ${err.msg()}', 'invalid_schema')
	}
	pda_fed := pda.feed_text('{}')
	pda_complete := pda.validate_complete_json()
	mut forced_count := 0
	mut draft_acc := 0
	if la := cognition.new_json_schema_lookahead(schema_json, false) {
		forced := la.next_forced_tokens(vocab, 4)
		forced_count = forced.len
		draft_acc = la.preview_draft([0], vocab)
	}
	repaired_schema := cognition.repair_latex_json_escapes(schema_json)
	lp_spans := cognition.extract_structured_logprob_spans(repaired_schema)

	mut guard := cognition.new_loop_guard()
	guard.tools.reset()
	loop_tok := guard.check_token(u32(0), '{')
	loop_tc := guard.check_tool_call(cognition.ParsedToolCall{
		name: 'inspect'
		args: {
			'target': 'status'
		}
	})
	tb_cfg := cognition.parse_thinking_budget_request(req.data, 128, 4096)
	mut tb_ctrl := cognition.new_thinking_budget_controller_from_config(tb_cfg, true)
	tb_act := tb_ctrl.observe_token_with_signals('{', true, f32(0.0), false, f32(0.0), false)
	ans_limit := cognition.effective_answer_token_limit(4096, tb_ctrl.think_tokens)
	loop_cfg := cognition.LoopLatentConfig{}
	reuse_kv := loop_cfg.should_reuse_base_kv(1)
	dry_hits := cognition.apply_dry_penalty(mut raw_logits, [0, 1, 0], cognition.DrySamplerConfig{
		multiplier: f32(0.8)
	})
	win_hits := cognition.apply_windowed_penalties(mut raw_logits, [0, 1], 16, f32(1.1),
		f32(0.0), f32(0.0))
	resolved_bias := cognition.resolve_text_logit_bias({
		'{': f32(0.5)
	}, vocab, f32(2.0))
	cognition.apply_resolved_logit_bias(mut raw_logits, resolved_bias)
	eff_samp := cognition.resolve_effective_sampling(cognition.SamplerParams{},
		false, false, false, false, 'qwen3', false, cognition.SamplerParams{})
	eos_res := cognition.resolve_eos_tokens_3tier([], [], vocab, vocab.len)
	rej_off := cognition.verify_rejected_optimizations_off(f32(0.7), '')

	mut stuck_st := cognition.StuckEscapeState{}
	stuck_verdict := cognition.check_stuck_escape(mut stuck_st, 'inspect:status')
	eagle_mix := cognition.new_eagle3_feature_mix(2, 12, 24)
	eagle_fused := eagle_mix.fuse_hidden_f32([f32(1.0)], [f32(2.0)], [f32(3.0)])
	canon_msgs, _ := cognition.canonicalize_chat_history([
		tokenizer.ChatMessage{
			role:    'user'
			content: prompt_text
		},
	], '')
	rendered_chat := cognition.render_chat_template_with_spans('{{ messages[0].content }}',
		canon_msgs, cognition.JinjaChatRenderOptions{}) or { cognition.JinjaRenderResult{} }

	mut trig_len := 0
	if mut tfsm := cognition.new_trigger_grammar_fsm([1, 2]) {
		_ = tfsm.accept_batch([1])
		trig_len = tfsm.current_match_len()
	}

	param_close_idx, _ := cognition.find_valid_param_close_with_len('value</parameter>', false, false)
	mut tmpl_ctrl := cognition.new_dynamic_template_controller(map[string]cognition.ResponseTemplate{})
	fs_rules := cognition.compile_factorspec_from_schema(schema_json)
	tmpl_ctrl.attach_relational_constraints(fs_rules)
	ff_chunk := cognition.try_fast_forward_template(mut tmpl_ctrl, mut fsm)
	closed_param := tmpl_ctrl.close_current_xml_parameter()

	return json_resp(.ok, '{"cjk_env":${cjk_env},"has_cjk":${has_cjk},"cjk_applied":${cjk_applied},"mbr_idx":${mbr.selected_index},"regex_valid":${regex_res.ok},"mask_allowed":${mask_allowed},"mask_hits":${mask_hits},"gbnf_rules":${gbnf.rules.len},"branch_acc":${branch_acc.len},"narrow_gbnf":${narrow_gbnf.allowed_ids.len},"narrow_tok":${narrow_tok},"pda_fed":${pda_fed},"pda_complete":${pda_complete},"forced_count":${forced_count},"draft_acc":${draft_acc},"lp_spans":${lp_spans.len},"loop_tok":${loop_tok},"loop_tc":${loop_tc},"tb_act":${int(tb_act)},"ans_limit":${ans_limit},"reuse_kv":${reuse_kv},"dry_hits":${dry_hits},"win_hits":${win_hits},"eff_max_tokens":${eff_samp.max_tokens},"eos_tier":${eos_res.tier},"rejected_off":${rej_off},"stuck_reps":${stuck_verdict.repeat_count},"eagle_len":${eagle_fused.len},"canon_msgs":${canon_msgs.len},"rendered_len":${rendered_chat.text.len},"trig_len":${trig_len},"param_close_idx":${param_close_idx},"ff_len":${ff_chunk.len},"closed_param":${jstr(closed_param)}}')
}

fn (mut h Handler) handle_runtime_parser_splade(req http.Request) http.Response {
	if req.method != .post && req.method != .get {
		return err_resp(.method_not_allowed, 'GET or POST required', 'method_not_allowed')
	}
	mut sample_text := '  hello <tool> world  '
	if req.method == .post && req.data.trim_space().len > 0 {
		m := decode_json_object(req.data) or {
			return err_resp(.bad_request, 'Invalid JSON body', 'invalid_json')
		}
		if tv := m['text'] {
			sample_text = tv.str()
		}
	}

	mut dg := cognition.new_json_degeneration_guard(cognition.JsonDegenerationGuardConfig{})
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

	mut arena := cognition.new_prefix_parser_arena(0, filtered, 'root')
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
	st_at := arena.state_at(rb_id) or { cognition.ImmutableParserState{} }
	union_key := cognition.compose_union_cache_key(['a', 'b'])
	seq_key := cognition.compose_sequence_cache_key(['a', 'b'])

	mut ac_matches := 0
	if matcher := cognition.new_aho_corasick_matcher([
		cognition.AddedTokenPattern{
			text:     '<tool>'
			token_id: u32(1)
		},
	])
	{
		ac_matches = matcher.find_all_leftmost_longest(sample_text).len
	}

	budget := cognition.derive_generational_cache_budget(u64(64 * 1024), u64(256)) or {
		cognition.GenerationalCacheBudget{}
	}
	mut gcache := cognition.new_generational_token_cache(budget)
	seeded := gcache.seed(seq_key, [u32(1), u32(2)])
	put_wiped := gcache.put(union_key, [u32(3), u32(4)])
	cached_len := (gcache.get(union_key) or { []u32{} }).len

	logits := [f32(0.5), 1.2, 0.0, 2.0]
	splade_fast := cognition.pool_splade_max_then_log1p(logits, 2, 2) or {
		[]cognition.SparseTermWeight{}
	}
	splade_ref := cognition.pool_splade_log1p_then_max_ref(logits, 2, 2) or {
		[]cognition.SparseTermWeight{}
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

	mut mv_batch := cognition.new_packed_f16_multivector_batch()
	mv_desc := mv_batch.append_item_f32([f32(1.0), 0.5, 0.25, 0.125], 2, 2) or {
		eprintln('[server] WARN: runtime_integrations multivector append failed: ${err}')
		cognition.MultivectorSliceDesc{}
	}
	unpacked := if mv_desc.num_tokens > 0 {
		mv_batch.unpack_item_f32(0) or {
			eprintln('[server] WARN: runtime_integrations multivector unpack failed: ${err}')
			[]f32{}
		}
	} else {
		[]f32{}
	}
	prepped := cognition.apply_text_prep(cognition.TextPrepConfig{
		query_template:      '{text}'
		doc_template:        '{text}'
		trim_whitespace:     true
		collapse_whitespace: true
	}, true, sample_text, '') or { sample_text }

	return json_resp(.ok, '{"state_depth":${st_at.depth},"union_key":${jstr(union_key)},"seq_key":${jstr(seq_key)},"ac_matches":${ac_matches},"seeded":${seeded},"put_wiped":${put_wiped},"cached_len":${cached_len},"splade_fast":${splade_fast.len},"splade_ref":${splade_ref.len},"splade_parity":${splade_parity},"unpacked_len":${unpacked.len},"prepped":${jstr(prepped)}}')
}

fn (mut h Handler) handle_runtime_kv(req http.Request) http.Response {
	if req.method != .post && req.method != .get {
		return err_resp(.method_not_allowed, 'GET or POST required', 'method_not_allowed')
	}
	mut session_id := ''
	if req.method == .post && req.data.trim_space().len > 0 {
		m := decode_json_object(req.data) or {
			return err_resp(.bad_request, 'Invalid JSON body', 'invalid_json')
		}
		if sv := m['session_id'] {
			session_id = sv.str()
		}
	}

	pt_attached := h.pt != unsafe { nil }
	sched_attached := h.sched != unsafe { nil }
	guest_guard_attached := h.guest_guard != unsafe { nil }
	if !pt_attached && !sched_attached && !guest_guard_attached {
		return err_resp(.service_unavailable, 'runtime kv state is unavailable',
			'unsupported_operation')
	}

	mut total_pages := 0
	mut free_pages := 0
	mut page_size := 0
	mut ram_prefix_pages := 0
	mut disk_prefix_pages := 0
	mut host_stats := kv.HostKvPoolStats{}
	mut photon_eff := 0
	mut photon_save := f32(0.0)
	mut pinned_ok := false
	mut radix_cached_pages := 0
	mut radix_prefix_tokens := u64(0)
	mut active_in_flight_prefixes := 0
	if pt_attached || sched_attached {
		mut pt_ref := h.pt
		mut sched_ref := h.sched
		mut tp_ptr := &total_pages
		mut fp_ptr := &free_pages
		mut ps_ptr := &page_size
		mut rpp_ptr := &ram_prefix_pages
		mut dpp_ptr := &disk_prefix_pages
		mut hs_ptr := &host_stats
		mut pe_ptr := &photon_eff
		mut psave_ptr := &photon_save
		mut po_ptr := &pinned_ok
		mut rcp_ptr := &radix_cached_pages
		mut rpt_ptr := &radix_prefix_tokens
		mut afp_ptr := &active_in_flight_prefixes
		h.run_serialized(fn [mut pt_ref, sched_ref, pt_attached, sched_attached, session_id, mut tp_ptr, mut fp_ptr, mut ps_ptr, mut rpp_ptr, mut dpp_ptr, mut hs_ptr, mut pe_ptr, mut psave_ptr, mut po_ptr, mut rcp_ptr, mut rpt_ptr, mut afp_ptr] () {
			if pt_attached {
				hstats := pt_ref.host_kv_pool_stats()
				has_pin := if session_id.len > 0 {
					if _ := pt_ref.get_pinned_sys('sys:${session_id}') { true } else { false }
				} else {
					false
				}
				unsafe {
					*tp_ptr = pt_ref.pages.len
					*fp_ptr = pt_ref.free_list.len
					*ps_ptr = pt_ref.page_size
					*rpp_ptr = pt_ref.ram_prefix_pages_count()
					*dpp_ptr = pt_ref.disk_prefix_pages_count()
					*hs_ptr = hstats
					*pe_ptr = pt_ref.photon_effective_tokens()
					*psave_ptr = pt_ref.photon_bandwidth_savings()
					*po_ptr = has_pin
				}
			}
			if sched_attached {
				sm := sched_ref.metrics()
				rt := sched_ref.radix_prefix_tokens_atomic()
				af := sched_ref.active_in_flight_prefixes()
				unsafe {
					*rcp_ptr = sm.radix_cached_pages
					*rpt_ptr = rt
					*afp_ptr = af
				}
			}
		})
	}

	return json_resp(.ok, '{"pt_attached":${pt_attached},"sched_attached":${sched_attached},"guest_guard_attached":${guest_guard_attached},"total_pages":${total_pages},"free_pages":${free_pages},"page_size":${page_size},"ram_prefix_pages":${ram_prefix_pages},"disk_prefix_pages":${disk_prefix_pages},"host_kv_resident_pages":${host_stats.resident_pages},"host_kv_stored_pages":${host_stats.stored_pages},"host_kv_used_bytes":${host_stats.used_host_bytes},"host_kv_max_bytes":${host_stats.max_host_bytes},"host_kv_hits":${host_stats.hits},"host_kv_misses":${host_stats.misses},"photon_effective_tokens":${photon_eff},"photon_bandwidth_savings":${photon_save:.4f},"pinned_ok":${pinned_ok},"radix_cached_pages":${radix_cached_pages},"radix_prefix_tokens":${radix_prefix_tokens},"active_in_flight_prefixes":${active_in_flight_prefixes}}')
}

fn (mut h Handler) handle_runtime_storage(req http.Request) http.Response {
	if req.method != .post && req.method != .get {
		return err_resp(.method_not_allowed, 'GET or POST required', 'method_not_allowed')
	}
	if req.method == .post && req.data.trim_space().len > 0 {
		_ = decode_json_object(req.data) or {
			return err_resp(.bad_request, 'Invalid JSON body', 'invalid_json')
		}
	}
	pt_attached := h.pt != unsafe { nil }
	disk_attached := h.disk != unsafe { nil }
	sched_attached := h.sched != unsafe { nil }
	if !pt_attached && !disk_attached && !sched_attached {
		return err_resp(.service_unavailable, 'runtime storage state is unavailable',
			'unsupported_operation')
	}

	mut ram_prefix_pages := 0
	mut disk_prefix_pages := 0
	mut host_stats := kv.HostKvPoolStats{}
	if pt_attached {
		mut pt_ref := h.pt
		mut rpp_ptr := &ram_prefix_pages
		mut dpp_ptr := &disk_prefix_pages
		mut hs_ptr := &host_stats
		h.run_serialized(fn [mut pt_ref, mut rpp_ptr, mut dpp_ptr, mut hs_ptr] () {
			unsafe {
				*rpp_ptr = pt_ref.ram_prefix_pages_count()
				*dpp_ptr = pt_ref.disk_prefix_pages_count()
				*hs_ptr = pt_ref.host_kv_pool_stats()
			}
		})
	}

	mut disk_stats := storage.DiskTierStats{}
	if disk_attached {
		disk_stats = h.disk.stats()
	}

	mut radix_prefix_tokens := u64(0)
	if sched_attached {
		radix_prefix_tokens = h.sched.radix_prefix_tokens_atomic()
	}

	return json_resp(.ok, '{"pt_attached":${pt_attached},"disk_attached":${disk_attached},"sched_attached":${sched_attached},"ram_prefix_pages":${ram_prefix_pages},"disk_prefix_pages":${disk_prefix_pages},"host_kv_resident_pages":${host_stats.resident_pages},"host_kv_stored_pages":${host_stats.stored_pages},"host_kv_used_bytes":${host_stats.used_host_bytes},"host_kv_max_bytes":${host_stats.max_host_bytes},"host_kv_puts":${host_stats.puts},"host_kv_hits":${host_stats.hits},"host_kv_misses":${host_stats.misses},"host_kv_restores":${host_stats.restores},"host_kv_gdsf_evictions":${host_stats.gdsf_evictions},"disk_total_pages":${disk_stats.total_pages},"disk_used_bytes":${disk_stats.used_bytes},"disk_max_bytes":${disk_stats.max_bytes},"disk_segments":${disk_stats.segment_count},"disk_hits":${disk_stats.hits},"disk_misses":${disk_stats.misses},"disk_writes":${disk_stats.writes},"disk_evictions":${disk_stats.evictions},"disk_flushes":${disk_stats.flushes},"disk_admit_after":${disk_stats.admit_after},"disk_admission_admitted":${disk_stats.admission_admitted},"disk_admission_rejected":${disk_stats.admission_rejected},"disk_branch_anchor_admits":${disk_stats.branch_anchor_admits},"disk_io_uring_reads":${disk_stats.io_uring_reads},"disk_io_uring_fallbacks":${disk_stats.io_uring_fallbacks},"radix_prefix_tokens":${radix_prefix_tokens}}')
}
