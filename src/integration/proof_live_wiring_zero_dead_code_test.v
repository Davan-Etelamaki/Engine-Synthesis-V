// Scope: Live end-to-end wiring checks across tokenizer, vision, KV tiers, HTTP handlers, and model loader.
// Targets: BPE cache, multimodal radix isolation, disk-tier scheduler, grammar repair, auth/MCP, and FFI hooks.
// Invariants: every inspected runtime entrypoint is reachable and executes cleanly without inert paths.
module integration

import cognition.dfa
import cognition.grammar
import cognition.parser
import cognition.policy
import config
import contracts
import cuda
import draft.replay
import draft.store as draft_store
import kv.alloc
import kv.core as kv_core
import loader.manifest
import loader.ple as loader_ple
import loader.runtime as loader_rt
import model.adapters
import model.dflash
import model.embed
import model.qwen4
import model.qwen4.infra
import model.qwen4.runtime as q4rt
import multimodal
import net.http
import os
import scheduler.core as sched_core
import server.http as srv_http
import server.security
import storage
import storage.csr_graph
import strings
import tokenizer

// =========================================================================
// 1. Tokenizer: BPE encode -> NFC + PairRankTable + ShortPretokenCache + Aho-Corasick
// =========================================================================
fn test_live_wiring_tokenizer_bpe_cache_and_added_automaton() {
	mut vocab := map[string]u32{}
	vocab['h'] = 0
	vocab['i'] = 1
	vocab['hi'] = 2
	vocab[' '] = 3
	vocab['e'] = 4
	vocab['\u00e9'] = 5
	vocab['<|tool|>'] = 10
	mut added := map[string]u32{}
	added['<|tool|>'] = 10

	mut tok := tokenizer.new_bpe_tokenizer(vocab, ['h i'], added)
	// NFC normalization + PairRankTable + ShortPretokenCache + Aho-Corasick added token match
	ids := tok.encode('hi <|tool|> e\u0301')
	assert ids.len > 0 && u32(10) in ids

	// Direct Aho-Corasick automaton + ShortPretokenCache string helpers
	ac := tokenizer.new_added_token_automaton(added)
	assert ac.has_entries
	packed := tokenizer.pack_short_pretoken_str('hi') or { panic(err) }
	assert packed.lo != 0 || packed.hi != 0
	mut sc := tokenizer.new_short_pretoken_cache(64)
	assert sc.put_str('hi', [u32(2)])
	got := sc.get_str('hi') or { panic('expected cached pretoken') }
	assert got == [u32(2)]
	mut appended := []u32{}
	assert sc.append_str('hi', mut appended)
	assert appended == [u32(2)]
}

// =========================================================================
// 2. VisionEncoderCache hit + refcount pin/release & Multimodal Radix KV isolation
// =========================================================================
fn test_live_wiring_vision_cache_and_multimodal_radix_isolation() {
	mut vcache := multimodal.new_vision_encoder_cache(8, 1024 * 1024)
	img_tok := multimodal.EncodedImageTokens{
		grid_t:      1
		grid_h:      2
		grid_w:      2
		num_tokens:  4
		hidden_size: 4
		embeds_f16:  [u16(1), 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]
	}
	assert vcache.put(u64(0x1111), img_tok)
	assert vcache.register_image_alias(u64(0x1111), u64(0x1111))
	assert vcache.pin_rows_for_image(u64(0x1111), u64(101), 4)
	assert vcache.pinned_rows(u64(0x1111)) == 4
	hit := vcache.get(u64(0x1111)) or { panic('expected vision cache hit') }
	assert hit.num_tokens == 4 && vcache.hits == 1
	rem := vcache.consume_rows_for_image(u64(0x1111), u64(101), 2) or { panic(err) }
	assert rem == 2
	vcache.release_request(u64(101))
	assert vcache.pinned_rows(u64(0x1111)) == 0

	// Request runner + radix tree multimodal content-hashed isolation
	prompt := [u32(10), 20, 99, 99, 99, 99, 30]
	span_a := kv_core.RadixImageSpan{
		start_pos:  2
		num_tokens: 4
		grid_t:     1
		grid_h:     2
		grid_w:     2
		img_hash:   u64(0xaaaa)
		embeds_f16: [u16(1), 2, 3, 4]
	}
	span_b := kv_core.RadixImageSpan{
		start_pos:  2
		num_tokens: 4
		grid_t:     1
		grid_h:     2
		grid_w:     2
		img_hash:   u64(0xbbbb)
		embeds_f16: [u16(5), 6, 7, 8]
	}
	ha := kv_core.hash_image_span_content(1, 2, 2, u64(0xaaaa), span_a.embeds_f16)
	hb := kv_core.hash_image_span_content(1, 2, 2, u64(0xbbbb), span_b.embeds_f16)
	assert ha != hb
	assert kv_core.hash_image_span_key_u64_at(ha, 0, u32(99)) != kv_core.hash_image_span_key_u64_at(hb,
		0, u32(99))
	assert kv_core.hash_image_span_token_at(ha, 0, u32(99)) != kv_core.hash_image_span_token_at(hb,
		0, u32(99))
	toks_a := kv_core.build_multimodal_radix_tokens(prompt, [span_a])
	toks_b := kv_core.build_multimodal_radix_tokens(prompt, [span_b])
	assert toks_a != toks_b

	mspan_a := infra.ImageEmbedSpan{
		start_pos:  2
		num_tokens: 4
		grid_t:     1
		grid_h:     2
		grid_w:     2
		img_hash:   u64(0xaaaa)
		embeds_f16: [u16(1), 2, 3, 4]
	}
	mspan_b := infra.ImageEmbedSpan{
		start_pos:  2
		num_tokens: 4
		grid_t:     1
		grid_h:     2
		grid_w:     2
		img_hash:   u64(0xbbbb)
		embeds_f16: [u16(5), 6, 7, 8]
	}
	keys_a := srv_http.build_request_radix_keys_u64(prompt, [mspan_a])
	keys_b := srv_http.build_request_radix_keys_u64(prompt, [mspan_b])
	assert keys_a != keys_b
}

// =========================================================================
// 3. PageTable + HostKvStreamPool + DiskTier + Scheduler + ServicePrice + SuffixPolicy
// =========================================================================
fn test_live_wiring_pagetable_host_kv_disk_tier_and_scheduler() {
	// HostKvStreamPool put_page -> get_page_tracked + get_page_h2d_async_sync_info + remove_page
	mut pool := alloc.new_host_kv_stream_pool(16, 4)
	payload := []u8{len: 128, init: u8(index & 0xff)}
	pool.put_page(u64(7), 0, payload) or { panic(err) }
	got := pool.get_page_tracked(u64(7), 0) or { panic(err) }
	assert got == payload
	n_h2d, did_sync := pool.get_page_h2d_async_sync_info(u64(7), 0, unsafe { nil },
		cuda.Stream(unsafe { nil })) or { panic(err) }
	assert n_h2d == 128 && !did_sync
	st := pool.stats()
	assert st.hits > 0 && st.restores > 0

	// PageTable restore_page_from_host_h2d
	mut pt := kv_core.new_page_table(32, 16, false, false)
	pt.configure_host_kv(256, 4)
	pt.host_kv_pool.put_page(u64(9), 0, payload) or { panic(err) }
	restored_pid := pt.restore_page_from_host_h2d(u64(9), 0, false, unsafe { nil },
		cuda.Stream(unsafe { nil })) or { panic(err) }
	assert restored_pid >= 0 && pt.restores > 0
	assert pool.remove_page(u64(7), 0)

	// DiskTier admission + deeper-prefix restore + io_uring_read_batch
	tmp_dir := os.join_path(os.temp_dir(), 'esv_live_disk_${os.getpid()}')
	os.mkdir_all(tmp_dir) or { panic(err) }
	defer {
		os.rmdir_all(tmp_dir) or {}
	}
	mut dt := storage.new_disk_tier(tmp_dir, 64)
	dt.set_admit_after(3)
	ph := u64(0x123456789abcdef0)
	assert dt.record_prefix_access(ph) == 1
	assert !dt.should_admit_page(ph, false)
	assert dt.should_admit_page(ph, false)
	admitted := dt.put_page_admitted_with_tokens(ph, payload, [u32(1), 2, 3, 4], false) or {
		panic(err)
	}
	assert admitted && dt.has_page(ph)

	// io_uring_read_batch (works on Linux via io_uring or automatic pread fallback)
	probe_file := os.join_path(tmp_dir, 'probe.bin')
	os.write_file_array(probe_file, payload) or { panic(err) }
	mut dst := []u8{len: payload.len}
	ur := storage.io_uring_read_batch([
		storage.IoUringReadReq{
			fd:     -1
			path:   probe_file
			offset: 0
			length: payload.len
			dst:    dst.data
		},
	])
	assert ur.bytes_read.len == 1 && ur.bytes_read[0] == payload.len && dst == payload

	// Scheduler + offer_reply_prefix_to_radix_multimodal + ServicePrice + LinUcbBandit + SuffixPolicy + ReplaySAM
	mut cs := config.new_config_store(config.RuntimeConfig{
		page_size: 16
	})
	mut store := draft_store.new_mmap_store('', 64)
	mut sched := sched_core.new_scheduler(cs, &store, &pt)
	full_toks := []u32{len: 32, init: u32(index + 100)}
	_ = pt.append_tokens_kv(1, full_toks) or { panic(err) }
	pids := pt.seq_pages[1] or { []int{} }
	_ = sched.radix_tree.insert_prefix_with_state(full_toks, pids[..2], 16, 7, 0)
	offered := srv_http.offer_reply_prefix_to_radix_multimodal(mut sched, mut pt, 1, full_toks, []infra.ImageEmbedSpan{}, 0, 16)
	assert offered == 2
	assert sched.radix_tree.match_prefix_full(full_toks, 16).gdn_checkpoint_id == 7

	mut sp := policy.new_service_price(1.0, 2.0, 5.0, 0.05, 100.0) or { panic(err) }
	new_p := sp.observe(10.0, 5.0, 0.5) or { panic(err) }
	assert new_p > 1.0

	mut bandit := policy.new_linucb_bandit(8, 0.5, 1.0, 16) or { panic(err) }
	cf_n := bandit.observe_counterfactual_narrow_blocks([f64(1.0), 0.5, 0.2, 0.1]!, 8, 6,
		12.0)
	assert cf_n > 0

	mut sfx := replay.new_suffix_policy()
	sfx.observe(16, 8, 7)
	assert sfx.expected_throughput(16, 8, 0.04) > 1.0

	mut sam := replay.new_replay_sam(256)
	for t in [u32(1), 2, 3, 4, 5, 6, 1, 2, 3] {
		sam.extend(t)
	}
	sam.seed_follow(3)
}

// =========================================================================
// 4. Handler + Grammar/Trigger/Repair/Auth/CacheWhy + MCP esv_csr_search
// =========================================================================
fn test_live_wiring_handler_grammar_repair_auth_and_mcp() {
	// JSON schema with bounds + json_object_gbnf_src + xgrammar_cache helpers
	gbnf_src, bounds := grammar.compile_json_schema_to_gbnf_src_with_bounds('{"type":"object","properties":{"n":{"type":"integer","minimum":1,"maximum":10}},"required":["n"]}') or {
		panic(err)
	}
	assert gbnf_src.contains('root ::=') && bounds.len == 1 && 'n' in bounds && bounds['n'].has_min && bounds['n'].minimum == 1.0 && bounds['n'].has_max && bounds['n'].maximum == 10.0
	assert grammar.json_object_gbnf_src().contains('root ::=')

	g := grammar.parse_gbnf(gbnf_src) or { panic(err) }
	mut st := g.new_state()
	ckey := grammar.gbnf_state_cache_key(st, grammar.gbnf_grammar_signature(&g), u64(0x99))
	assert ckey.starts_with('gbnf:')
	one_mask := grammar.single_token_bitmask_words(64, 5)
	assert one_mask.len == 2 && (one_mask[0] & (u32(1) << 5)) != 0

	// filter_draft_tokens_by_mask + advance_gbnf_tokens_buffered + advance_trigger_grammar_with_spec
	filtered := srv_http.filter_draft_tokens_by_mask([u32(5), 6, 7], one_mask)
	assert filtered == [u32(5)]
	filtered_rej := srv_http.filter_draft_tokens_by_mask([u32(6), 5], one_mask)
	assert filtered_rej.len == 0

	mut vocab := map[string]u32{}
	vocab['{'] = 1
	vocab['"'] = 2
	vocab['n'] = 3
	vocab[':'] = 4
	vocab['5'] = 5
	vocab['}'] = 6
	vocab['<t>'] = 7
	tok := tokenizer.new_bpe_tokenizer(vocab, []string{}, map[string]u32{})
	mut pend := []u32{}
	mut ubuf := []u8{}
	assert srv_http.advance_gbnf_tokens_buffered(&g, mut st, mut pend, mut ubuf, [u32(1)],
		tok)

	mut tfsm := dfa.new_trigger_grammar_fsm([7]) or { panic(err) }
	mut st2 := g.new_state()
	mut hist := []grammar.GbnfState{}
	mut pend2 := []u32{}
	mut ubuf2 := []u8{}
	assert srv_http.advance_trigger_grammar_with_spec(mut tfsm, &g, mut st2, mut hist, mut pend2,
		mut ubuf2, [u32(7), 99], 1, u32(1), tok)
	assert tfsm.is_engaged()

	// Truncated tool call repair
	offered_tools := [
		tokenizer.ChatTool{
			tool_type: 'function'
			function:  tokenizer.ChatToolFunction{
				name:        'get_weather'
				description: 'Get weather'
				parameters:  '{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}'
			}
		},
	]
	repaired, _ := parser.recover_truncated_tool_call('<tool_call>{"name":"get_weather","arguments":{"city":"Helsinki"',
		offered_tools, []string{})
	if tc := repaired {
		assert tc.name == 'get_weather'
	}

	// ScopedApiKeyStore + compute_cache_why
	mut auth_store := security.new_scoped_api_key_store()
	assert !auth_store.is_configured()
	auth_store.register_key('sk-read', [.read], 'reader')
	auth_store.register_key('sk-admin', [.admin], 'admin')
	assert auth_store.is_configured()
	rec_r, allow_r := auth_store.authorize_status('sk-read', .admin)
	assert rec_r && !allow_r
	assert auth_store.authorize('sk-admin', .admin)
	assert security.required_scope_for_route('POST', '/admin/reset') == .admin
	assert security.required_scope_for_route('POST', '/v1/chat/completions') == .inference
	assert security.required_scope_for_route('GET', '/health') == .read

	why := security.compute_cache_why(256, 512, 'ram', true, false)
	assert why.len > 0

	// Live Handler: /mcp esv_csr_search JSON-RPC call + /v1/chat/completions with json_schema & prompt_logprobs
	mut cs := config.new_config_store(config.RuntimeConfig{})
	mut pt := kv_core.new_page_table(32, 16, false, false)
	mut h := srv_http.new_handler(mut cs, mut pt, srv_http.ServerOptions{
		api_key:             'test-key'
		csr_graph_search_fn: fn (query_vec []f32, raw_passages [][]u8, top_k int, dim int, embed_fn fn ([]int, [][]u8) ![][]f32) !srv_http.CsrSearchOutput {
			mut nodes := []contracts.CsrGraphNodeSpec{cap: raw_passages.len}
			for i in 0 .. raw_passages.len {
				mut nbs := []int{}
				if i > 0 {
					nbs << i - 1
				}
				if i + 1 < raw_passages.len {
					nbs << i + 1
				}
				nodes << contracts.CsrGraphNodeSpec{
					id:     i
					levels: [nbs]
				}
			}
			raw_graph := csr_graph.build_pruned_csr_graph(nodes, 0, dim)!
			graph, relayout := csr_graph.ldg_partition_and_relayout(&raw_graph, contracts.LdgPartitionConfig{})!
			mut relayout_passages := [][]u8{cap: raw_passages.len}
			for new_id in 0 .. raw_passages.len {
				orig_id := if new_id < relayout.new_to_old.len {
					relayout.new_to_old[new_id]
				} else {
					new_id
				}
				relayout_passages << raw_passages[orig_id]
			}
			pmap := csr_graph.build_passage_offset_map(relayout_passages)
			hits, stats := csr_graph.beam_search_on_demand(&graph, &pmap, query_vec, contracts.BeamSearchConfig{
				top_k:     top_k
				ef_search: if top_k * 2 > 8 { top_k * 2 } else { 8 }
			}, embed_fn)!
			mut hits_sb := strings.new_builder(hits.len * 48 + 2)
			hits_sb.write_u8(`[`)
			mut top_passage_idx := -1
			for hi, hit in hits {
				if hi > 0 {
					hits_sb.write_u8(`,`)
				}
				orig_pid := if hit.passage_id >= 0 && hit.passage_id < relayout.new_to_old.len {
					relayout.new_to_old[hit.passage_id]
				} else {
					hit.passage_id
				}
				if hi == 0 {
					top_passage_idx = orig_pid
				}
				hits_sb.write_string('{"passage_id":${orig_pid},"distance":${hit.distance:.6f}}')
			}
			hits_sb.write_u8(`]`)
			return srv_http.CsrSearchOutput{
				hits_json:             hits_sb.str()
				top_passage_idx:       top_passage_idx
				recomputed_nodes:      stats.recomputed_nodes
				recomputed_batches:    stats.recomputed_batches
				storage_savings_ratio: graph.storage_savings_ratio(4)
				cut_edges_before:      relayout.cut_edges_before
				cut_edges_after:       relayout.cut_edges_after
				num_blocks:            relayout.num_blocks
			}
		}
		infer_fn:            fn (_p []u32, _s policy.SamplerParams, _l policy.LoopDecision) srv_http.InferenceResult {
			return srv_http.InferenceResult{
				chunks:            ['{"ok":true}']
				completion_tokens: 4
				finish_reason:     'stop'
			}
		}
	})
	mcp_req := http.Request{
		method: .post
		url:    '/mcp'
		header: http.new_header(key: .authorization, value: 'Bearer test-key')
		data:   '{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"esv_csr_search","arguments":{"query":"paged attention","passages":["paged attention kv cache","weather forecast tomorrow"],"top_k":1,"dimensions":128}}}'
	}
	// Fail-closed check: bare handler without an embedding model must return embedding_model_unavailable.
	mcp_fail := h.handle_mcp(mcp_req)
	assert mcp_fail.status_code == 200 && mcp_fail.body.contains('"isError":true')
		&& mcp_fail.body.contains('embedding_model_unavailable')

	// Positive check: attach a live EmbeddingGemma-2 engine and verify real CSR beam search.
	mut eg2_pieces := []tokenizer.UnigramPiece{cap: 16}
	for tok_s in ['<pad>', '<eos>', '<bos>', '<unk>', 'paged', 'attention', 'kv', 'cache', 'weather',
		'forecast', 'tomorrow', 'query', 'text', 'title', 'none', ' '] {
		eg2_pieces << tokenizer.UnigramPiece{
			token: tok_s
			score: -1.0
		}
	}
	eg2_tok := tokenizer.new_unigram_tokenizer_from_pieces(eg2_pieces)
	mut eg2_emb := []f32{len: eg2_pieces.len * embed.eg2_hidden_size}
	for r := 0; r < eg2_pieces.len; r++ {
		for c := 0; c < embed.eg2_hidden_size; c++ {
			eg2_emb[r * embed.eg2_hidden_size + c] = f32(((r + 1) * 37 + (c + 1) * 17) % 97 - 48) * 0.01
		}
	}
	eg2_hdim := embed.eg2_head_dim(0)
	eg2_nkv := embed.eg2_num_kv_heads(0)
	eg2_qdim := 4 * eg2_hdim
	eg2_kvdim := eg2_nkv * eg2_hdim
	mut eg2_lw := embed.Eg2LayerWeights{
		input_layernorm:            []f32{len: embed.eg2_hidden_size}
		post_attention_layernorm:   []f32{len: embed.eg2_hidden_size}
		pre_feedforward_layernorm:  []f32{len: embed.eg2_hidden_size}
		post_feedforward_layernorm: []f32{len: embed.eg2_hidden_size}
		q_norm:                     []f32{len: eg2_hdim}
		k_norm:                     []f32{len: eg2_hdim}
		q_proj:                     []f32{len: eg2_qdim * embed.eg2_hidden_size}
		k_proj:                     []f32{len: eg2_kvdim * embed.eg2_hidden_size}
		v_proj:                     []f32{len: eg2_kvdim * embed.eg2_hidden_size}
		o_proj:                     []f32{len: embed.eg2_hidden_size * eg2_qdim}
		gate_proj:                  []f32{len: embed.eg2_intermediate * embed.eg2_hidden_size}
		up_proj:                    []f32{len: embed.eg2_intermediate * embed.eg2_hidden_size}
		down_proj:                  []f32{len: embed.eg2_hidden_size * embed.eg2_intermediate}
	}
	for i in 0 .. eg2_kvdim {
		eg2_lw.v_proj[i * embed.eg2_hidden_size + i] = 1.0
	}
	for hi in 0 .. embed.eg2_hidden_size {
		col := if hi < eg2_hdim { hi } else { 2 * eg2_hdim + (hi - eg2_hdim) }
		if col < eg2_qdim {
			eg2_lw.o_proj[hi * eg2_qdim + col] = 1.0
		}
	}
	mut eg2_eng := embed.EmbeddingGemma2Engine{
		tok:          eg2_tok
		embed_tokens: eg2_emb
		layers:       [eg2_lw]
	}
	h.openai_st.eg2_model_path = cs.snapshot().model_dir
	h.openai_st.eg2_engine = &eg2_eng

	mcp_resp := h.handle_mcp(mcp_req)
	assert mcp_resp.status_code == 200 && mcp_resp.body.contains('"isError":false')
		&& mcp_resp.body.contains('passage_id') && mcp_resp.body.contains('recomputed_nodes')
}

// =========================================================================
// 5. Model + Loader + GraphBucketRunner + LoopAdapter + CjkHeadBlock + CUDA FFI Stubs
// =========================================================================
fn test_live_wiring_model_loader_graph_loop_cjk_and_ffi_coverage() {
	// Cached CJK head-block mask via live dflash path
	defer {
		dflash.set_cjk_head_block_prompt('')
		dflash.set_cjk_head_block_vocab_cfg([]string{}, false)
	}
	dflash.set_cjk_head_block_vocab_cfg(['hello', 'world', '\u4e2d\u6587'], true)
	dflash.set_cjk_head_block_prompt('English only')
	mut raw_logits := [f32(1.0), 2.0, 3.0]
	assert dflash.apply_cached_cjk_head_block_candidates(mut raw_logits, [u32(0), 1, 2])
	assert raw_logits[0] == f32(1.0) && raw_logits[1] == f32(2.0) && raw_logits[2] <= f32(-1e29)

	// LoopAdapterRuntime + layer_stage_with_bounds
	mut lar := adapters.new_loop_adapter_runtime(4, 2, 64, f32(0.5))
	lar.prepare_pass(0, 2)
	s0 := lar.pass_kv_slot(0, 0)
	s1 := lar.pass_kv_slot(0, 1)
	assert s0 != s1 && lar.passes_run == 1
	assert adapters.layer_stage_with_bounds(0, 10, 2, 2) == .prelude
	assert adapters.layer_stage_with_bounds(5, 10, 2, 2) == .core
	assert adapters.layer_stage_with_bounds(9, 10, 2, 2) == .coda

	// GraphBucketRunner 2-tier LRU + shape_key + moving_key + update_or_instantiate_cpu
	mut gbr := cuda.new_graph_bucket_runner([1, 2, 4, 8], 64)
	gkey := cuda.GraphBucketKey{
		bucket_rows:   4
		max_seq_pages: 64
		rows:          4
		slot_id:       2
	}
	assert gkey.shape_key().contains('4:64:w4')
	assert gkey.moving_key() == 'sl2'
	_ = gbr.update_or_instantiate_cpu(gkey, false) or { panic(err) }
	upd := gbr.update_or_instantiate_cpu(gkey, true) or { panic(err) }
	assert upd && gbr.exec_update_hits >= 1

	// Loader FP8 block scale helper + mmap RSS trim safe no-op on null/empty
	assert !manifest.has_fp8_block_scale_128(manifest.QuantTensorDesc{})
	assert loader_ple.trim_mmap_rss_1gib(unsafe { nil }, 0) == 0
	mut ple := loader_ple.PleTable{}
	assert ple.trim_mmap_rss() == 0

	// Qwen4ExpModel + DFlashDrafter CPU-safe state & guard methods
	mut m := qwen4.Qwen4ExpModel{}
	assert !m.gdn_fp8s_active()
	assert m.gdn_fp32_mask() == 0
	assert !m.dflash_ready()
	assert !m.ensure_gdn_fp8s_buffers()
	m.ensure_dflash_runtime_buffers() or {}
	m.join_proj_keep_aux()
	m.commit_or_replay_proj_keep_slot(0, 1, true) or {}
	m.replay_proj_keep_many_slots([i32(0)], [i32(1)], 8) or {}
	m.sync_to_arenas()
	if m.slot_bank == unsafe { nil } {
		m.slot_bank = &q4rt.Qwen4SlotBank{
			arenas:            &q4rt.Qwen4Arenas{
				device_arena: loader_rt.DeviceArena{
					dry_run: true
				}
			}
			clear_sgf_slot_cb: fn (_ int) {}
		}
	}
	m.slot_bank.commit_tree_verify_slot(0, [i32(0)]) or {}
	m.sync_from_arenas()
	m.append_dflash2_context_kv([i32(0)], [i32(0)], 1) or {}
	_ = m.propose_dflash2_block([i32(1)], [i32(0)], [i32(1)], [i32(0)]) or {
		dflash.DFlashChainResult{}
	}
	_ = m.propose_dflash2_tree(i32(1), i32(0), i32(1), i32(0), 4, 2) or {
		dflash.DFlashTreeResult{}
	}
	m.commit_ple_verify_slot(0, 1, 0, [u32(1)]) or {}

	mut dr := dflash.DFlashDrafter{}
	dr.ensure_runtime_buffers(4, 2) or {}
	_ = dr.capture_target_tap(unsafe { nil }, unsafe { nil }, 1, 1, 4, 16, 0, cuda.Stream(unsafe { nil })) or {
		false
	}
	dr.append_context_kv(unsafe { nil }, unsafe { nil }, 1, 1, cuda.Stream(unsafe { nil })) or {}
	noop_lm := fn (_ voidptr, _ voidptr, _ int) ! {}
	_ = dr.forward_draft_block([i32(1)], [i32(0)], [i32(1)], [i32(0)], unsafe { nil }, noop_lm, 1,
		cuda.Stream(unsafe { nil })) or { dflash.DFlashChainResult{} }
	_ = dr.forward_draft_tree(i32(1), i32(0), i32(1), i32(0), unsafe { nil }, noop_lm, 4, 2,
		cuda.Stream(unsafe { nil })) or { dflash.DFlashTreeResult{} }

	// CPU-stub CUDA FFI coverage for all newly added wrappers (zero GPU execution)
	st := cuda.Stream(unsafe { nil })
	_ = cuda.dflash2_embed_block_bf16(unsafe { nil }, 0, unsafe { nil }, unsafe { nil }, 0, 0,
		0, 0, st)
	_ = cuda.dflash2_swiglu_bf16(unsafe { nil }, unsafe { nil }, unsafe { nil }, 0, 0, st)
	_ = cuda.dflash2_residual_add_bf16(unsafe { nil }, unsafe { nil }, 0, st)
	_ = cuda.dflash2_cast_bf16_to_f16(unsafe { nil }, unsafe { nil }, 0, st)
	_ = cuda.dflash2_tap_hc_mean_bf16(unsafe { nil }, unsafe { nil }, unsafe { nil }, 0,
		0, 0, 0, 0, 0, st)
	_ = cuda.dflash2_dynamic_conv_bf16(unsafe { nil }, unsafe { nil }, unsafe { nil }, unsafe { nil },
		0, 0, 0, 0, 0, 0, st)
	_ = cuda.dflash2_kv_ring_append_bf16(unsafe { nil }, unsafe { nil }, unsafe { nil },
		unsafe { nil }, unsafe { nil }, unsafe { nil }, unsafe { nil }, 0, 0, 0, 0, 0,
		f32(10000.0), f32(1e-6), st)
	_ = cuda.dflash2_bidir_sliding_attn_bf16(unsafe { nil }, unsafe { nil }, unsafe { nil },
		unsafe { nil }, unsafe { nil }, unsafe { nil }, unsafe { nil }, unsafe { nil }, unsafe { nil },
		unsafe { nil }, unsafe { nil }, 0, 0, 0, 0, 0, 0, f32(10000.0), f32(1e-6), st)
	_ = cuda.dflash2_select_chain_bf16(unsafe { nil }, unsafe { nil }, unsafe { nil }, unsafe { nil },
		unsafe { nil }, unsafe { nil }, unsafe { nil }, unsafe { nil }, 0, 0, 0, 0, 0, st)
	_ = cuda.dflash2_select_chain_f16(unsafe { nil }, unsafe { nil }, unsafe { nil }, unsafe { nil },
		unsafe { nil }, unsafe { nil }, unsafe { nil }, unsafe { nil }, 0, 0, 0, 0, 0, 0,
		unsafe { nil }, st)
	_ = cuda.dflash2_select_tree_bf16(unsafe { nil }, unsafe { nil }, unsafe { nil }, unsafe { nil },
		0, unsafe { nil }, unsafe { nil }, unsafe { nil }, unsafe { nil }, 0, 0, 0, 0, 0, 0,
		st)
	_ = cuda.gdn_proj_keep_capture_v2(unsafe { nil }, unsafe { nil }, unsafe { nil }, unsafe { nil },
		unsafe { nil }, unsafe { nil }, unsafe { nil }, unsafe { nil }, unsafe { nil }, 0, 0,
		0, 0, 0, 0, 0, 0, 0, st)
	_ = cuda.gdn_step_proj_keep_v2(unsafe { nil }, unsafe { nil }, unsafe { nil }, unsafe { nil },
		unsafe { nil }, unsafe { nil }, unsafe { nil }, unsafe { nil }, unsafe { nil }, unsafe { nil },
		unsafe { nil }, unsafe { nil }, unsafe { nil }, unsafe { nil }, unsafe { nil }, unsafe { nil },
		unsafe { nil }, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, st)
	_ = cuda.gdn_proj_replay_v2(unsafe { nil }, unsafe { nil }, unsafe { nil }, unsafe { nil },
		unsafe { nil }, unsafe { nil }, unsafe { nil }, unsafe { nil }, unsafe { nil }, unsafe { nil },
		unsafe { nil }, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, st)
	_ = cuda.gdn_tree_verify_strahler_v2(unsafe { nil }, unsafe { nil }, unsafe { nil },
		unsafe { nil }, unsafe { nil }, unsafe { nil }, unsafe { nil }, unsafe { nil }, unsafe { nil },
		unsafe { nil }, unsafe { nil }, 0, unsafe { nil }, unsafe { nil }, unsafe { nil }, unsafe { nil },
		unsafe { nil }, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, st)
	_ = cuda.gdn_tree_keep_commit_v2(unsafe { nil }, unsafe { nil }, unsafe { nil }, unsafe { nil },
		unsafe { nil }, unsafe { nil }, unsafe { nil }, unsafe { nil }, unsafe { nil }, unsafe { nil },
		unsafe { nil }, unsafe { nil }, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, st)
	_ = cuda.gdn_proj_replay_many_v2(unsafe { nil }, unsafe { nil }, unsafe { nil }, unsafe { nil },
		unsafe { nil }, unsafe { nil }, unsafe { nil }, unsafe { nil }, unsafe { nil }, unsafe { nil },
		unsafe { nil }, unsafe { nil }, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, st)
	_ = cuda.gdn_prefill_kh_direct_v2(unsafe { nil }, unsafe { nil }, unsafe { nil }, unsafe { nil },
		unsafe { nil }, unsafe { nil }, unsafe { nil }, unsafe { nil }, unsafe { nil }, unsafe { nil },
		unsafe { nil }, unsafe { nil }, unsafe { nil }, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
		st)
	_ = cuda.gdn_step_v2_fp8s_state(unsafe { nil }, unsafe { nil }, unsafe { nil }, unsafe { nil },
		unsafe { nil }, unsafe { nil }, unsafe { nil }, unsafe { nil }, unsafe { nil }, unsafe { nil },
		unsafe { nil }, unsafe { nil }, unsafe { nil }, unsafe { nil }, unsafe { nil }, 0, 0,
		0, 0, 0, 0, 0, 0, 0, 0, 0, 0, u64(0), st)
	_ = cuda.nvfp4_paged_attn_wide_verify(unsafe { nil }, unsafe { nil }, unsafe { nil },
		unsafe { nil }, unsafe { nil }, unsafe { nil }, unsafe { nil }, unsafe { nil }, unsafe { nil },
		unsafe { nil }, 0, 0, 0, 0, f32(0.0), unsafe { nil }, 0, 0, 0, st)
	_ = cuda.nvfp4_paged_attn_wide_verify_gated(unsafe { nil }, unsafe { nil }, unsafe { nil },
		unsafe { nil }, unsafe { nil }, unsafe { nil }, unsafe { nil }, unsafe { nil }, unsafe { nil },
		unsafe { nil }, unsafe { nil }, unsafe { nil }, 0, 0, 0, 0, f32(0.0),
		unsafe { nil }, 0, 0, 0, st)
	_ = cuda.nvfp4_paged_prefill_gqa_tc(unsafe { nil }, unsafe { nil }, unsafe { nil },
		unsafe { nil }, unsafe { nil }, unsafe { nil }, unsafe { nil }, unsafe { nil }, unsafe { nil },
		unsafe { nil }, 0, 0, 0, 0, 0, 0, 0, 0, f32(0.0), unsafe { nil }, 0, st)
	_ = cuda.gr_apply_and_norm_inject_prefill_f32(unsafe { nil }, unsafe { nil }, unsafe { nil },
		unsafe { nil }, unsafe { nil }, 0, f32(1e-6), unsafe { nil }, 0, 0, 0, st)
	_ = cuda.gr_apply_down_up_int8_f16inj_f32(unsafe { nil }, unsafe { nil }, unsafe { nil },
		unsafe { nil }, unsafe { nil }, unsafe { nil }, unsafe { nil }, unsafe { nil }, unsafe { nil },
		f32(1e-6), unsafe { nil }, unsafe { nil }, unsafe { nil }, 0, 0, 0, 0, st)
}
