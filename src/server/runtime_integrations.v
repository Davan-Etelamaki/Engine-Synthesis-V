module server

import cognition
import config
import kv
import loader
import multimodal
import net.http
import os
import storage
import time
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
	mut raw_text := '<|vision_start|><|image_pad|><|vision_end|>describe image'
	mut req_id := u64(1)
	mut run_gpu_pack := false
	if req.method == .post && req.data.trim_space().len > 0 {
		m := decode_json_object(req.data) or {
			return err_resp(.bad_request, 'Invalid JSON body', 'invalid_json')
		}
		if tv := m['text'] {
			raw_text = tv.str()
		}
		if rv := m['request_id'] {
			v := rv.int()
			if v > 0 {
				req_id = u64(v)
			}
		}
		if gv := m['encode_gpu_packed'] {
			run_gpu_pack = gv.bool()
		}
	}
	sanitized := multimodal.sanitize_media_placeholders(raw_text)
	img_hash := multimodal.fnv1a_hash_bytes(sanitized.bytes())

	mut mm_cache := multimodal.new_multimodal_cache(multimodal.ImagePatchConfig{})
	mut dummy_buf := [u8(1), 2, 3, 4]
	mm_cache.insert_image(img_hash, 4, voidptr(dummy_buf.data), u64(dummy_buf.len))
	cached_tokens := mm_cache.get_image_tokens(img_hash) or { 0 }
	has_ptr := if _ := mm_cache.get_image_ptr(img_hash) { true } else { false }

	mut ve_cache := multimodal.new_vision_encoder_cache(16, u64(16 * 1024 * 1024))
	ve_cache.put(img_hash, multimodal.EncodedImageTokens{
		num_tokens:  4
		hidden_size: 16
		embeds_f16:  []u16{len: 64}
	})
	_ = ve_cache.pin_rows(img_hash, req_id, 4)
	pinned_before := ve_cache.is_pinned(img_hash)
	remaining := ve_cache.consume_rows(img_hash, req_id, 2)
	ve_cache.release_request(req_id)
	pinned_after := ve_cache.is_pinned(img_hash)

	mut gpu_packed_count := 0
	if run_gpu_pack {
		mut ve := multimodal.new_vision_encoder('', loader.ModelManifest{}, multimodal.VisionTensorIndex{},
			2048, 16)
		packed := ve.encode_images_packed_gpu([]multimodal.DecodedImage{}, .bf16) or {
			[]multimodal.EncodedImageTokens{}
		}
		gpu_packed_count = packed.len
	}
	audio_pcm := []f32{len: 256, init: f32(0.0)}
	audio_wav := multimodal.encode_riff_wav_pcm16(audio_pcm, 16000)
	mut audio_dmel_frames := 0
	if parsed_wav := multimodal.parse_riff_wav(audio_wav) {
		if dmel := multimodal.compute_slaney_log_mel_dmel(parsed_wav, 80, 256, 128) {
			audio_dmel_frames = dmel.num_frames
		}
	}
	return json_resp(.ok, '{"sanitized":${jstr(sanitized)},"cached_tokens":${cached_tokens},"has_ptr":${has_ptr},"pinned_before":${pinned_before},"remaining_rows":${remaining},"pinned_after":${pinned_after},"gpu_packed_count":${gpu_packed_count},"audio_wav_bytes":${audio_wav.len},"audio_dmel_frames":${audio_dmel_frames}}')
}

fn (mut h Handler) handle_runtime_tokenizer(req http.Request) http.Response {
	if req.method != .post && req.method != .get {
		return err_resp(.method_not_allowed, 'GET or POST required', 'method_not_allowed')
	}
	mut text := 'hello world'
	if req.method == .post && req.data.trim_space().len > 0 {
		m := decode_json_object(req.data) or {
			return err_resp(.bad_request, 'Invalid JSON body', 'invalid_json')
		}
		if tv := m['text'] {
			text = tv.str()
		}
	}
	mut seg_ids := []u32{}
	if tok := h.tok {
		segs := [
			tokenizer.EncodeSegment{
				text:          text
				allow_special: false
			},
		]
		seg_ids = tok.encode_segments(segs)
	}
	vocab := if h.vocab_strs.len > 0 { h.vocab_strs } else { ['hello', ' world', '"', '}'] }
	ft_cache := tokenizer.new_json_freetext_token_cache(vocab)
	mask := ft_cache.shortcut_mask(0, 1, 64)
	allows_zero := tokenizer.json_freetext_mask_contains(mask, 0)

	mut detok := tokenizer.new_incremental_word_detokenizer(vocab, false)
	sample_ids := if seg_ids.len > 0 { seg_ids } else { [u32(0), u32(1)] }
	mut streamed := ''
	for tid in sample_ids {
		streamed += detok.step_token(tid)
	}
	detok.reset()
	ref_decoded := detok.decode_sequence_reference(sample_ids)
	return json_resp(.ok, '{"segment_tokens":${seg_ids.len},"shortcut_mask_words":${mask.len},"allows_zero":${allows_zero},"streamed":${jstr(streamed)},"reference":${jstr(ref_decoded)}}')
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
	fsm_allows_brace := fsm.allows_token_bytes('{'.bytes())
	mask_bm, mask_hits := h.vocab_trie.compile_json_mask_trie(fsm)
	mask_allowed := mask_bm.allowed_count()

	gbnf := cognition.compile_json_schema_to_gbnf(schema_json) or { cognition.GbnfGrammar{} }
	gbnf_st := gbnf.new_state()
	branch_acc := gbnf.preview_draft_branches(gbnf_st, [[0]], vocab)
	narrow_gbnf := gbnf.narrow_allowed_ids(gbnf_st, vocab, -1)
	narrow_bm := cognition.extract_narrow_allowed_ids(mask_bm.as_u32_words(), vocab.len)
	narrow_tok, _ := cognition.narrow_sample_softmax(raw_logits, narrow_bm, f32(0.7),
		f32(0.95), 0, f32(0.0), 0.5)
	mut pda := cognition.new_json_schema_pda(schema_json, false) or { cognition.JsonSchemaPda{} }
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
	tb_act := tb_ctrl.observe_token_with_id(u32(0), '{', true)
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
	sandbox_verdict := cognition.verify_python_sandbox_policy('x = 1 + 2')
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

	mut dispatcher := cognition.new_default_tag_dispatcher()
	dispatcher.add_rule(cognition.TagDispatchRule{
		open_tag:  '<tool_call>'
		close_tag: '</tool_call>'
	})
	close_think_tag := if prompt_text.contains('[THINK]') || prompt_text.contains('[/THINK]') {
		'[/THINK]'
	} else {
		'</think>'
	}
	dispatcher.set_suppressed(false, close_think_tag)
	dispatcher.reset_buffer()

	param_close_idx := cognition.find_valid_param_close('value</parameter>', false)
	mut tmpl_ctrl := cognition.new_dynamic_template_controller(map[string]cognition.ResponseTemplate{})
	fs_rules := cognition.compile_factorspec_from_schema(schema_json)
	tmpl_ctrl.attach_relational_constraints(fs_rules)
	ff_chunk := cognition.try_fast_forward_template(mut tmpl_ctrl, mut fsm)
	closed_param := tmpl_ctrl.close_current_xml_parameter()

	return json_resp(.ok, '{"cjk_env":${cjk_env},"has_cjk":${has_cjk},"cjk_applied":${cjk_applied},"mbr_idx":${mbr.selected_index},"regex_valid":${regex_res.ok},"fsm_allows_brace":${fsm_allows_brace},"mask_allowed":${mask_allowed},"mask_hits":${mask_hits},"gbnf_rules":${gbnf.rules.len},"branch_acc":${branch_acc.len},"narrow_gbnf":${narrow_gbnf.allowed_ids.len},"narrow_tok":${narrow_tok},"pda_fed":${pda_fed},"pda_complete":${pda_complete},"forced_count":${forced_count},"draft_acc":${draft_acc},"lp_spans":${lp_spans.len},"loop_tok":${loop_tok},"loop_tc":${loop_tc},"tb_act":${int(tb_act)},"ans_limit":${ans_limit},"reuse_kv":${reuse_kv},"dry_hits":${dry_hits},"win_hits":${win_hits},"eff_max_tokens":${eff_samp.max_tokens},"eos_tier":${eos_res.tier},"rejected_off":${rej_off},"stuck_reps":${stuck_verdict.repeat_count},"sandbox_ok":${sandbox_verdict.allowed},"eagle_len":${eagle_fused.len},"canon_msgs":${canon_msgs.len},"rendered_len":${rendered_chat.text.len},"trig_len":${trig_len},"param_close_idx":${param_close_idx},"ff_len":${ff_chunk.len},"closed_param":${jstr(closed_param)}}')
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
	filtered := dg.filter_allowed_bytes([u64(0xffffffffffffffff), 0xffffffffffffffff, 0, 0]!)
	dg.enter_array(8, 0)
	dg.record_array_item() or {}
	dg.exit_array() or {}

	arena := cognition.new_prefix_parser_arena(0, filtered, 'root')
	rb_id := arena.rollback_to_depth(0, 0) or { 0 }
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

	logits := [f32(0.5), 1.2, 0.0, 2.0]
	splade_fast := cognition.pool_splade_max_then_log1p(logits, 2, 2) or {
		[]cognition.SparseTermWeight{}
	}
	splade_ref := cognition.pool_splade_log1p_then_max_ref(logits, 2, 2) or {
		[]cognition.SparseTermWeight{}
	}

	mut mv_batch := cognition.new_packed_f16_multivector_batch()
	_ = mv_batch.append_item_f32([f32(1.0), 0.5, 0.25, 0.125], 2, 2) or {
		cognition.MultivectorSliceDesc{}
	}
	unpacked := mv_batch.unpack_item_f32(0) or { []f32{} }
	prepped := cognition.apply_text_prep(cognition.TextPrepConfig{
		query_template:      '{text}'
		doc_template:        '{text}'
		trim_whitespace:     true
		collapse_whitespace: true
	}, true, sample_text, '') or { sample_text }

	return json_resp(.ok, '{"state_depth":${st_at.depth},"union_key":${jstr(union_key)},"seq_key":${jstr(seq_key)},"ac_matches":${ac_matches},"seeded":${seeded},"splade_fast":${splade_fast.len},"splade_ref":${splade_ref.len},"unpacked_len":${unpacked.len},"prepped":${jstr(prepped)}}')
}

fn (mut h Handler) handle_runtime_kv(req http.Request) http.Response {
	if req.method != .post && req.method != .get {
		return err_resp(.method_not_allowed, 'GET or POST required', 'method_not_allowed')
	}
	mut session_id := 'default-session'
	if req.method == .post && req.data.trim_space().len > 0 {
		m := decode_json_object(req.data) or {
			return err_resp(.bad_request, 'Invalid JSON body', 'invalid_json')
		}
		if sv := m['session_id'] {
			session_id = sv.str()
		}
	}

	mut icc := kv.new_idle_compact_continuation()
	has_prep := icc.has_prepared(session_id)
	icc.invalidate(session_id)

	mut cal := kv.new_bounded_token_calibration_tracker(32)
	est_toks := cal.estimate_tokens(session_id, 400)
	_ = kv.new_bounded_watermark_tracker(32)

	mut eph := kv.new_ephemeral_run_cache(u64(4 * 1024 * 1024), 60)
	swept := eph.sweep_expired_at(time.now().unix_nano())

	guest_mode := kv.should_run_as_guest(kv.GuestModeTriggerInput{
		prompt_tokens:          128
		active_resident_tokens: 1024
		max_context_tokens:     8192
		is_utility_route:       true
	})

	mut host_hits := u64(0)
	mut photon_eff := 0
	mut photon_save := f32(0.0)
	mut reclaimed := 0
	mut pinned_ok := false
	if h.pt != unsafe { nil } {
		mut pt_ref := h.pt
		mut hh_ptr := &host_hits
		mut pe_ptr := &photon_eff
		mut ps_ptr := &photon_save
		mut po_ptr := &pinned_ok
		h.run_serialized(fn [mut pt_ref, session_id, mut hh_ptr, mut pe_ptr, mut ps_ptr, mut po_ptr] () {
			hstats := pt_ref.host_kv_pool_stats()
			has_pin := if _ := pt_ref.get_pinned_sys('sys:${session_id}') { true } else { false }
			unsafe {
				*hh_ptr = hstats.hits
				*pe_ptr = pt_ref.photon_effective_tokens()
				*ps_ptr = pt_ref.photon_bandwidth_savings()
				*po_ptr = has_pin
			}
		})
	}

	mut rt := kv.new_radix_tree()
	spans := [
		kv.RadixImageSpan{
			start_pos:  0
			num_tokens: 2
			img_hash:   u64(0x1234)
		},
	]
	inserted_pages, _ := rt.insert_prefix_multimodal([u32(10), u32(11), u32(12)], spans,
		[]int{}, 16, -1, 0)
	mm_match := rt.match_prefix_multimodal([u32(10), u32(11), u32(12)], spans, 16)

	return json_resp(.ok, '{"has_prepared":${has_prep},"estimated_tokens":${est_toks},"ephemeral_swept":${swept},"guest_mode":${guest_mode},"host_kv_hits":${host_hits},"photon_effective_tokens":${photon_eff},"photon_bandwidth_savings":${photon_save:.4f},"pinned_ok":${pinned_ok},"ram_reclaimed":${reclaimed},"mm_inserted_pages":${inserted_pages},"mm_matched_tokens":${mm_match.matched_tokens}}')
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
	tmp_root := config.create_private_temp_dir('esv_runtime_storage') or {
		return err_resp(.internal_server_error, 'failed to create private temp dir: ${err}', 'runtime_dir_error')
	}
	defer {
		os.rmdir_all(tmp_root) or {}
	}

	// CSR proximity graph serialize -> deserialize -> savings -> LDG partition relayout
	nodes := [
		storage.CsrGraphNodeSpec{
			id:     0
			levels: [[1]]
		},
		storage.CsrGraphNodeSpec{
			id:     1
			levels: [[0]]
		},
	]
	mut savings := f64(0.0)
	mut relayout_ok := false
	if g := storage.build_pruned_csr_graph(nodes, 0, 16) {
		raw_csr := g.serialize_pruned_bytes()
		if dg := storage.deserialize_pruned_csr_graph(raw_csr) {
			savings = dg.storage_savings_ratio(4)
			if _, _ := storage.ldg_partition_and_relayout(&dg, storage.LdgPartitionConfig{}) {
				relayout_ok = true
			}
		}
	}

	// Session spill vault drain + restore
	vault_dir := os.join_path(tmp_root, 'spill_vault')
	mut vault := storage.new_session_spill_vault(vault_dir)
	drained := vault.drain_on_sigterm([
		storage.SessionSpillInput{
			session_id:        'rt-sess-1'
			model_fingerprint: 'fp-v1'
			token_ids:         [u32(1), u32(2)]
			blocks:            [[u8(1), 2, 3, 4]]
		},
	]) or { 0 }
	restored := vault.auto_restore_on_boot('fp-v1') or { []storage.SessionSpillRecord{} }

	// Q4 state vault + O_DIRECT snapshot round-trip
	q4_path := os.join_path(tmp_root, 'q4state.bin')
	storage.write_q4state_vault(q4_path, 'fp-v1', 'tool-v1', 'rel-1', [u32(1), u32(2)],
		[u8(9), 8, 7, 6]) or {}
	q4_toks, _ := storage.read_q4state_vault_checked(q4_path, 'fp-v1', 'tool-v1', 'rel-1') or {
		[]u32{}, []u8{}
	}

	snap_path := os.join_path(tmp_root, 'odirect.snap')
	_ = storage.write_o_direct_snapshot_checked(snap_path, [u8(4), 3, 2, 1]) or { u32(0) }
	snap_bytes := storage.read_o_direct_snapshot_checked(snap_path) or { []u8{} }

	// DiskTier admission, branch-anchor detection, replay, and delete
	tier_dir := os.join_path(tmp_root, 'disk_tier')
	mut dt := storage.new_disk_tier(tier_dir, 16)
	dt.set_admit_after(1)
	phash := u64(0xCAFEBABE0001)
	hits := dt.record_prefix_access(phash)
	anchors := storage.detect_branch_point_anchors([u32(10), u32(10), u32(2), u32(2)], 0.5)
	admitted_raw := dt.put_page_admitted(phash, [u8(1), 2, 3, 4], true) or { false }
	admitted_tok := dt.put_page_admitted_with_tokens(phash + 1, [u8(5), 6, 7, 8], [u32(1)],
		true) or { false }
	is_anchor := dt.is_branch_anchor(phash)
	replayed := dt.replay_harness_prefixes_on_boot([phash])
	deleted := dt.delete_page(phash)
	dt.close_all()
	os.rmdir_all(tmp_root) or {}

	return json_resp(.ok, '{"csr_savings":${savings:.4f},"relayout_ok":${relayout_ok},"drained":${drained},"restored":${restored.len},"q4_tokens":${q4_toks.len},"snap_bytes":${snap_bytes.len},"prefix_hits":${hits},"anchors":${anchors.len},"admitted_raw":${admitted_raw},"admitted_tok":${admitted_tok},"is_anchor":${is_anchor},"replayed":${replayed},"deleted":${deleted}}')
}
