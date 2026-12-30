// Scope: Server numeric primitives, response storage, embeddings parity, batch-spec lanes, and SSE coalescing.
// Targets: softmax/LSE edge cases, f32/f64 sanitization, ResponseStore chains, bsz2/bsz4 verify, and Pixtral spans.
// Invariants: finite outputs under extreme logits, exact cosine/L2 bounds, and clean EOF closure.
module integration

import cognition.parser
import config
import contracts
import json2
import kv.core
import math
import model.embed
import multimodal
import net.http
import server.http as srv_http
import server.infra
import server.protocols.anthropic
import server.protocols.openai
import server.protocols.shared
import time
import tokenizer

fn si_tool_parser_hooks() infra.ToolParserHooks {
	return infra.ToolParserHooks{
		repair_tool_call_fn:            fn (tc contracts.ParsedToolCall, offered_tools []tokenizer.ChatTool, recent_history []string) infra.ToolCallRepairResult {
			rep := parser.repair_tool_call(parser.ParsedToolCall{
				id:   tc.id
				name: tc.name
				args: tc.args.clone()
			}, offered_tools, recent_history)
			return infra.ToolCallRepairResult{
				name:     rep.name
				args:     rep.args.clone()
				call_id:  rep.call_id
				repaired: rep.repaired
				reason:   rep.reason
			}
		}
		normalize_tool_args_json_fn:    parser.normalize_tool_args_json
		recover_truncated_tool_call_fn: fn (raw string, offered []tokenizer.ChatTool, hist []string) infra.ToolCallRecovery {
			rec, pos := parser.recover_truncated_tool_call(raw, offered, hist)
			return infra.ToolCallRecovery{
				call:    rec
				tag_pos: pos
			}
		}
	}
}

fn si_approx_eq(a f64, b f64, eps f64) bool {
	return math.abs(a - b) <= eps
}

const si_eg2_expected_query_hello = 'task: search result | query: hello'
const si_eg2_expected_doc_hello = 'title: none | text: hello'
const si_eg2_expected_doc_titled = 'title: Doc Title | text: hello'
const si_eg2_expected_doc_prefixed = 'title: none | text: task: search result | query: hello'

fn si_add_eg2_added_token(mut tok tokenizer.UnigramTokenizer, text string, id u32) {
	tok.added_tokens[text] = id
	mut bucket := tok.added_by_first[u8(text[0])] or { []string{} }
	bucket << text
	tok.added_by_first[u8(text[0])] = bucket
}

fn si_eg2_mixing_layer() embed.Eg2LayerWeights {
	hdim := embed.eg2_head_dim(0)
	n_kv := embed.eg2_num_kv_heads(0)
	q_dim := 4 * hdim
	kv_dim := n_kv * hdim
	mut lw := embed.Eg2LayerWeights{}
	lw.input_layernorm = []f32{len: embed.eg2_hidden_size}
	lw.post_attention_layernorm = []f32{len: embed.eg2_hidden_size}
	lw.pre_feedforward_layernorm = []f32{len: embed.eg2_hidden_size}
	lw.post_feedforward_layernorm = []f32{len: embed.eg2_hidden_size}
	lw.q_norm = []f32{len: hdim}
	lw.k_norm = []f32{len: hdim}
	lw.q_proj = []f32{len: q_dim * embed.eg2_hidden_size}
	lw.k_proj = []f32{len: kv_dim * embed.eg2_hidden_size}
	lw.v_proj = []f32{len: kv_dim * embed.eg2_hidden_size}
	lw.o_proj = []f32{len: embed.eg2_hidden_size * q_dim}
	lw.gate_proj = []f32{len: embed.eg2_intermediate * embed.eg2_hidden_size}
	lw.up_proj = []f32{len: embed.eg2_intermediate * embed.eg2_hidden_size}
	lw.down_proj = []f32{len: embed.eg2_hidden_size * embed.eg2_intermediate}
	for i in 0 .. kv_dim {
		lw.v_proj[i * embed.eg2_hidden_size + i] = 1.0
	}
	for h in 0 .. embed.eg2_hidden_size {
		col := if h < hdim { h } else { 2 * hdim + (h - hdim) }
		if col < q_dim {
			lw.o_proj[h * q_dim + col] = 1.0
		}
	}
	return lw
}

fn si_eg2_test_engine() embed.EmbeddingGemma2Engine {
	mut pieces := []tokenizer.UnigramPiece{cap: 48}
	pieces << tokenizer.UnigramPiece{
		token: '<pad>'
		score: 0.0
	}
	pieces << tokenizer.UnigramPiece{
		token: '<eos>'
		score: 0.0
	}
	pieces << tokenizer.UnigramPiece{
		token: '<bos>'
		score: 0.0
	}
	pieces << tokenizer.UnigramPiece{
		token: '<unk>'
		score: 0.0
	}
	for i := 4; i < 48; i++ {
		pieces << tokenizer.UnigramPiece{
			token: 'p${i}'
			score: -1.0
		}
	}
	mut tok := tokenizer.new_unigram_tokenizer_from_pieces(pieces)
	si_add_eg2_added_token(mut tok, si_eg2_expected_query_hello, u32(40))
	si_add_eg2_added_token(mut tok, si_eg2_expected_doc_hello, u32(41))
	si_add_eg2_added_token(mut tok, si_eg2_expected_doc_titled, u32(42))
	si_add_eg2_added_token(mut tok, si_eg2_expected_doc_prefixed, u32(43))
	mut emb := []f32{len: 48 * embed.eg2_hidden_size}
	for r := 0; r < 48; r++ {
		for c := 0; c < embed.eg2_hidden_size; c++ {
			emb[r * embed.eg2_hidden_size + c] = f32((r * 37 + c * 17 + r * c * 13) % 101 - 50) * 0.01
		}
	}
	return embed.EmbeddingGemma2Engine{
		tok:          tok
		embed_tokens: emb
		layers:       [si_eg2_mixing_layer()]
	}
}

fn si_embedding_from_body(body string) []f32 {
	root := (json2.decode[json2.Any](body) or { panic(err) }).as_map()
	data := (root['data'] or { panic('missing data') }).as_array()
	em := data[0].as_map()
	arr := (em['embedding'] or { panic('missing embedding') }).as_array()
	mut out := []f32{cap: arr.len}
	for v in arr {
		out << f32(v.f64())
	}
	return out
}

fn si_vectors_close(a []f32, b []f32) bool {
	if a.len != b.len {
		return false
	}
	for i in 0 .. a.len {
		if math.abs(f64(a[i] - b[i])) > 1e-5 {
			return false
		}
	}
	return true
}

fn si_new_handler() (&config.ConfigStore, srv_http.Handler) {
	mut cs := config.new_config_store(config.RuntimeConfig{})
	mut pt := core.new_page_table(16, 256, true, true)
	h := srv_http.new_handler(mut cs, mut pt, srv_http.ServerOptions{})
	return cs, h
}

fn si_assert_valid_distribution(probs []f64) {
	assert probs.len > 0
	mut sum := 0.0
	for p in probs {
		assert !math.is_nan(p)
		assert !math.is_inf(p, 0)
		assert p >= 0.0 && p <= 1.0
		sum += p
	}
	assert si_approx_eq(sum, 1.0, 1e-9)
}

// ===== s1_softmax_and_confidence & s1_log_sum_exp =====

fn test_s1_softmax_non_finite_and_edge_cases() {
	// Empty input
	probs_empty, idx_empty, conf_empty := openai.s1_softmax_and_confidence([]f32{})
	assert probs_empty.len == 0
	assert idx_empty == 0
	assert conf_empty == 0.0

	// Single-element input
	probs_one, idx_one, conf_one := openai.s1_softmax_and_confidence([f32(-5.25)])
	si_assert_valid_distribution(probs_one)
	assert probs_one.len == 1
	assert si_approx_eq(probs_one[0], 1.0, 1e-12)
	assert idx_one == 0
	assert si_approx_eq(conf_one, 1.0, 1e-12)

	// Mixed NaN, +Inf, -Inf, and a single finite value
	mixed := [f32(math.nan()), f32(math.inf(1)), f32(math.inf(-1)), f32(1.0)]
	probs_mix, idx_mix, conf_mix := openai.s1_softmax_and_confidence(mixed)
	si_assert_valid_distribution(probs_mix)
	assert probs_mix.len == 4
	assert probs_mix[0] == 0.0
	assert probs_mix[1] == 0.0
	assert probs_mix[2] == 0.0
	assert si_approx_eq(probs_mix[3], 1.0, 1e-12)
	assert idx_mix == 3
	assert !math.is_nan(conf_mix) && !math.is_inf(conf_mix, 0)
	assert si_approx_eq(conf_mix, 1.0, 1e-12)

	// All non-finite -> safe uniform fallback
	all_bad := [f32(math.nan()), f32(math.inf(1)), f32(math.inf(-1))]
	probs_bad, idx_bad, conf_bad := openai.s1_softmax_and_confidence(all_bad)
	si_assert_valid_distribution(probs_bad)
	assert probs_bad.len == 3
	for p in probs_bad {
		assert si_approx_eq(p, 1.0 / 3.0, 1e-12)
	}
	assert idx_bad == 0
	assert conf_bad == 0.0
}

fn test_s1_softmax_extreme_uniform_and_ordering() {
	// Extreme positive logits: [1e30, 1e30 - 1.0] (must not overflow exp to +Inf)
	probs_hi, idx_hi, conf_hi := openai.s1_softmax_and_confidence([f32(1e30), f32(1e30 - 1.0)])
	si_assert_valid_distribution(probs_hi)
	assert idx_hi == 0
	assert !math.is_nan(conf_hi) && !math.is_inf(conf_hi, 0)
	assert conf_hi >= 0.0 && conf_hi <= 1.0

	// Extreme negative logits: [-1e30, -1e30] (must not underflow to 0/0 NaN)
	probs_lo, idx_lo, conf_lo := openai.s1_softmax_and_confidence([f32(-1e30), f32(-1e30)])
	si_assert_valid_distribution(probs_lo)
	assert si_approx_eq(probs_lo[0], 0.5, 1e-12)
	assert si_approx_eq(probs_lo[1], 0.5, 1e-12)
	assert idx_lo == 0
	assert si_approx_eq(conf_lo, 0.0, 1e-12)

	// Uniform logits -> exact uniform distribution and 0 confidence
	probs_u, idx_u, conf_u := openai.s1_softmax_and_confidence([f32(2.5), f32(2.5), f32(2.5), f32(2.5)])
	si_assert_valid_distribution(probs_u)
	for p in probs_u {
		assert si_approx_eq(p, 0.25, 1e-12)
	}
	assert idx_u == 0
	assert si_approx_eq(conf_u, 0.0, 1e-12)

	// Argmax and confidence ordering: larger gap -> strictly higher confidence
	probs_mild, idx_mild, conf_mild := openai.s1_softmax_and_confidence([f32(1.0), f32(3.0), f32(2.0)])
	si_assert_valid_distribution(probs_mild)
	assert idx_mild == 1
	assert probs_mild[1] > probs_mild[2]
	assert probs_mild[2] > probs_mild[0]
	assert si_approx_eq(conf_mild, probs_mild[1] - probs_mild[2], 1e-12)

	probs_sharp, idx_sharp, conf_sharp := openai.s1_softmax_and_confidence([f32(1.0), f32(6.0), f32(2.0)])
	si_assert_valid_distribution(probs_sharp)
	assert idx_sharp == 1
	assert conf_sharp > conf_mild
	assert conf_sharp <= 1.0
}

fn test_s1_log_sum_exp_invariants() {
	// Empty input -> finite floor
	empty_lse := openai.s1_log_sum_exp([]f64{})
	assert !math.is_nan(empty_lse) && !math.is_inf(empty_lse, 0)
	assert empty_lse == -1e30

	// Mixed NaN, +Inf, -Inf, and finite 1.0 -> exact 1.0
	mix_lse := openai.s1_log_sum_exp([math.nan(), math.inf(1), math.inf(-1), 1.0])
	assert !math.is_nan(mix_lse) && !math.is_inf(mix_lse, 0)
	assert si_approx_eq(mix_lse, 1.0, 1e-12)

	// All non-finite -> finite floor
	bad_lse := openai.s1_log_sum_exp([math.nan(), math.inf(1), math.inf(-1)])
	assert !math.is_nan(bad_lse) && !math.is_inf(bad_lse, 0)
	assert bad_lse == -1e30

	// Extreme positive & negative inputs -> zero overflow/underflow
	hi_lse := openai.s1_log_sum_exp([1e30, 1e30 - 1.0])
	assert !math.is_nan(hi_lse) && !math.is_inf(hi_lse, 0)
	assert hi_lse >= 1e30

	lo_lse := openai.s1_log_sum_exp([-1e30, -1e30])
	assert !math.is_nan(lo_lse) && !math.is_inf(lo_lse, 0)
	assert lo_lse <= -1e30 + 1.0

	// Single element -> identity
	one_lse := openai.s1_log_sum_exp([4.25])
	assert si_approx_eq(one_lse, 4.25, 1e-12)

	// Uniform -> v + ln(n)
	unif_lse := openai.s1_log_sum_exp([2.0, 2.0, 2.0, 2.0])
	assert si_approx_eq(unif_lse, 2.0 + math.log(4.0), 1e-12)

	// Exact two-element value
	pair_lse := openai.s1_log_sum_exp([1.0, 2.0])
	assert si_approx_eq(pair_lse, 2.0 + math.log(1.0 + math.exp(-1.0)), 1e-12)
	assert pair_lse > 2.0
}

// ===== sanitize_f64 & sanitize_f32 =====

fn test_sanitize_f64_and_f32() {
	// Non-finite f64 -> 0.0
	for v in [math.nan(), math.inf(1), math.inf(-1)] {
		s := infra.sanitize_f64(v)
		assert !math.is_nan(s)
		assert !math.is_inf(s, 0)
		assert s == 0.0
	}
	// Finite f64 preserved
	for v in [0.0, 1.25, -42.5, 1e300, -1e-300] {
		assert infra.sanitize_f64(v) == v
	}

	// Non-finite f32 -> 0.0
	for v in [f32(math.nan()), f32(math.inf(1)), f32(math.inf(-1))] {
		s := infra.sanitize_f32(v)
		assert !math.is_nan(f64(s))
		assert !math.is_inf(f64(s), 0)
		assert s == f32(0.0)
	}
	// Finite f32 preserved
	for v in [f32(0.0), f32(3.5), f32(-99.25), f32(1e30)] {
		assert infra.sanitize_f32(v) == v
	}
}

// ===== response_store.v =====

fn test_response_store_put_get_delete_and_eviction() {
	mut st := infra.new_response_state_store()
	st.max_entries = 3
	now := time.now().unix()

	// Empty ID ignored / missing returns none
	st.put(&infra.StoredResponse{
		id:         ''
		created_at: now
	})
	assert st.entries.len == 0
	assert st.get('') == none
	assert st.get('resp_missing') == none
	assert !st.delete('')
	assert !st.delete('resp_missing')

	// Put and get basic records
	for i in 1 .. 4 {
		st.put(&infra.StoredResponse{
			id:          'resp_${i}'
			created_at:  now
			model:       'test-model'
			status:      'completed'
			output_text: 'answer ${i}'
			stored:      true
		})
	}
	assert st.entries.len == 3
	r2 := st.get('resp_2') or { panic('expected resp_2') }
	assert r2.output_text == 'answer 2'

	// Overwriting resp_1 updates payload and refreshes its order to newest
	st.put(&infra.StoredResponse{
		id:          'resp_1'
		created_at:  now
		model:       'test-model'
		status:      'completed'
		output_text: 'answer 1 updated'
		stored:      true
	})
	assert st.entries.len == 3
	r1 := st.get('resp_1') or { panic('expected updated resp_1') }
	assert r1.output_text == 'answer 1 updated'

	// Put 4th item at capacity=3 -> oldest (resp_2) evicted, resp_1 kept because it was refreshed
	st.put(&infra.StoredResponse{
		id:          'resp_4'
		created_at:  now
		model:       'test-model'
		status:      'completed'
		output_text: 'answer 4'
		stored:      true
	})
	assert st.entries.len == 3
	assert st.get('resp_2') == none
	assert st.get('resp_3') != none
	assert st.get('resp_1') != none
	assert st.get('resp_4') != none

	// Delete existing
	assert st.delete('resp_3')
	assert st.get('resp_3') == none
	assert st.entries.len == 2

	// TTL eviction on get
	st.ttl_sec = 60
	st.put(&infra.StoredResponse{
		id:          'resp_expired'
		created_at:  now - 120
		model:       'test-model'
		status:      'completed'
		output_text: 'stale'
		stored:      true
	})
	assert st.get('resp_expired') == none

	// Byte-budget eviction keeps newest item when max_bytes is exceeded
	mut bst := infra.new_response_state_store()
	bst.max_entries = 10
	bst.max_bytes = 600
	bst.put(&infra.StoredResponse{
		id:          'b1'
		created_at:  now
		output_text: 'x'.repeat(200)
	})
	bst.put(&infra.StoredResponse{
		id:          'b2'
		created_at:  now
		output_text: 'y'.repeat(200)
	})
	assert bst.get('b1') == none
	assert bst.get('b2') != none
}

fn test_response_store_previous_response_id_chain() {
	mut cs := config.new_config_store(config.RuntimeConfig{
		api_key: 'si-test-key'
	})
	mut pt := core.new_page_table(16, 256, true, true)
	mut h := srv_http.new_handler(mut cs, mut pt, srv_http.ServerOptions{
		api_key: 'si-test-key'
	})
	defer { h.close_resources() }
	req_owner := http.Request{
		method: .post
		url:    '/v1/responses'
		header: http.new_header(key: .authorization, value: 'Bearer si-test-key')
	}
	owner_hash := openai.request_owner_principal_hash(mut h.openai_st, req_owner)
	now := time.now().unix()

	// Seed turn 1 in store
	h.infra_st.resp_store.put(&infra.StoredResponse{
		id:             'resp_turn_1'
		created_at:     now
		model:          'test-model'
		status:         'completed'
		messages:       [
			tokenizer.ChatMessage{
				role:    'user'
				content: 'hello turn 1'
			},
			tokenizer.ChatMessage{
				role:    'assistant'
				content: 'reply turn 1'
			},
		]
		output_text:    'reply turn 1'
		owner_key_hash: owner_hash
		stored:         true
	})

	// Turn 2 references resp_turn_1
	req2_map := infra.decode_json_object('{"input":"follow up turn 2","previous_response_id":"resp_turn_1"}') or {
		panic(err)
	}
	prep2 := openai.prepare_responses_prompt_for_req(mut h.openai_st, req_owner, req2_map, none, true) or { panic(err) }
	assert prep2.previous_response_id == 'resp_turn_1'
	assert prep2.msgs.len == 3
	assert prep2.msgs[0].role == 'user' && prep2.msgs[0].content == 'hello turn 1'
	assert prep2.msgs[1].role == 'assistant' && prep2.msgs[1].content == 'reply turn 1'
	assert prep2.msgs[2].role == 'user' && prep2.msgs[2].content == 'follow up turn 2'

	// Store turn 2 and chain turn 3
	mut turn2_msgs := prep2.msgs.clone()
	turn2_msgs << tokenizer.ChatMessage{
		role:    'assistant'
		content: 'reply turn 2'
	}
	h.infra_st.resp_store.put(&infra.StoredResponse{
		id:                   'resp_turn_2'
		created_at:           now
		model:                'test-model'
		status:               'completed'
		messages:             turn2_msgs
		output_text:          'reply turn 2'
		previous_response_id: 'resp_turn_1'
		owner_key_hash:       owner_hash
		stored:               true
	})

	req3_map := infra.decode_json_object('{"input":"turn 3 question","previous_response_id":"resp_turn_2"}') or {
		panic(err)
	}
	prep3 := openai.prepare_responses_prompt_for_req(mut h.openai_st, req_owner, req3_map, none, true) or { panic(err) }
	assert prep3.previous_response_id == 'resp_turn_2'
	assert prep3.msgs.len == 5
	assert prep3.msgs[4].content == 'turn 3 question'

	// Missing previous_response_id must fail with previous_response_not_found
	bad_req := infra.decode_json_object('{"input":"hi","previous_response_id":"resp_does_not_exist"}') or {
		panic(err)
	}
	mut got_missing_err := false
	_ = h.infra_st.prepare_responses_prompt_for_req(req_owner, bad_req, none, true) or {
		got_missing_err = '${err}'.contains('previous_response_not_found')
		infra.InfraPreparedResponsesRequest{}
	}
	assert got_missing_err
}

// ===== token_counting.v =====

fn test_token_counting_and_compaction_format() {
	// format_messages_for_compaction edge cases
	assert infra.format_messages_for_compaction([]tokenizer.ChatMessage{}) == ''
	formatted := infra.format_messages_for_compaction([
		tokenizer.ChatMessage{
			role:    'user'
			content: 'check weather'
		},
		tokenizer.ChatMessage{
			role:       'assistant'
			content:    'calling tool'
			tool_calls: [
				tokenizer.ChatToolCall{
					name:      'get_weather'
					arguments: '{"city":"NYC"}'
				},
			]
		},
	])
	assert formatted.contains('[user]: check weather')
	assert formatted.contains('[assistant]: calling tool (tool_call get_weather({"city":"NYC"}))')

	_, mut h := si_new_handler()
	defer { h.close_resources() }

	// /v1/responses/input_tokens: method check, invalid JSON, and exact token count
	resp_get := h.handle_responses_input_tokens(http.Request{
		method: .get
	})
	assert resp_get.status_code == 405

	resp_bad := h.handle_responses_input_tokens(http.Request{
		method: .post
		data:   '{not json'
	})
	assert resp_bad.status_code == 400

	req_body := '{"input":"hello world"}'
	resp_ok := h.handle_responses_input_tokens(http.Request{
		method: .post
		data:   req_body
	})
	assert resp_ok.status_code == 200
	parsed := infra.decode_json_object(resp_ok.body) or { panic(err) }
	assert (parsed['object'] or { json2.Any('') }).str() == 'response.input_tokens'
	req_m := infra.decode_json_object(req_body) or { panic(err) }
	prep := h.infra_st.prepare_responses_prompt_for_req(http.Request{}, req_m, none, true) or { panic(err) }
	expected_toks := h.infra_st.encode_prompt_tokens(prep.prompt).len
	assert (parsed['input_tokens'] or { json2.Any(0) }).int() == expected_toks
	assert expected_toks > 0
	assert (resp_ok.header.get_custom('X-ESV-Max-Context-Tokens') or { '' }).int() > 0

	// Longer input strictly increases token count
	resp_long := h.handle_responses_input_tokens(http.Request{
		method: .post
		data:   '{"input":"hello world with extra tokens appended here"}'
	})
	assert resp_long.status_code == 200
	parsed_long := infra.decode_json_object(resp_long.body) or { panic(err) }
	assert (parsed_long['input_tokens'] or { json2.Any(0) }).int() > expected_toks

	// /v1/messages/count_tokens: method check, empty messages error, valid count
	anth_get := h.handle_anthropic_count_tokens(http.Request{
		method: .get
	})
	assert anth_get.status_code == 405

	anth_empty := h.handle_anthropic_count_tokens(http.Request{
		method: .post
		data:   '{"messages":[]}'
	})
	assert anth_empty.status_code == 400

	anth_ok := h.handle_anthropic_count_tokens(http.Request{
		method: .post
		data:   '{"messages":[{"role":"user","content":"count me"}]}'
	})
	assert anth_ok.status_code == 200
	anth_parsed := infra.decode_json_object(anth_ok.body) or { panic(err) }
	assert (anth_parsed['input_tokens'] or { json2.Any(0) }).int() > 0
}

// ===== embeddings_parity.v =====

fn test_cosine_similarity_and_l2_normalization_invariants() {
	// Identical vectors -> 1.0
	assert si_approx_eq(openai.cosine_similarity([f32(1.0), 0.0, 0.0], [f32(1.0), 0.0, 0.0]), 1.0,
		1e-9)
	// Orthogonal vectors -> 0.0
	assert si_approx_eq(openai.cosine_similarity([f32(1.0), 0.0], [f32(0.0), 1.0]), 0.0, 1e-9)
	// Opposite vectors -> -1.0
	assert si_approx_eq(openai.cosine_similarity([f32(3.0), -4.0], [f32(-3.0), 4.0]), -1.0, 1e-9)

	// Scale / L2 normalization invariance: cos(a, b) == cos(k1*a, k2*b) for k1,k2 > 0
	a := [f32(1.0), 2.0, 3.0]
	b := [f32(4.0), -1.0, 2.0]
	a_scaled := [f32(10.0), 20.0, 30.0]
	b_scaled := [f32(2.0), -0.5, 1.0]
	sim_ab := openai.cosine_similarity(a, b)
	sim_scaled := openai.cosine_similarity(a_scaled, b_scaled)
	assert si_approx_eq(sim_ab, sim_scaled, 1e-6)
	assert sim_ab >= -1.0 && sim_ab <= 1.0

	// Empty and zero vectors -> 0.0 (no NaN)
	assert openai.cosine_similarity([]f32{}, []f32{}) == 0.0
	assert openai.cosine_similarity([f32(0.0), 0.0], [f32(1.0), 2.0]) == 0.0

	// Mismatched length uses min(a.len, b.len)
	assert si_approx_eq(openai.cosine_similarity([f32(1.0), 0.0, 99.0], [f32(1.0), 0.0]), 1.0, 1e-9)

	// Non-finite elements -> sanitized 0.0, never NaN/Inf
	nan_sim := openai.cosine_similarity([f32(math.nan()), 1.0], [f32(1.0), 1.0])
	assert !math.is_nan(nan_sim) && !math.is_inf(nan_sim, 0)
	assert nan_sim == 0.0
}

fn test_embeddings_parity_token_id_decode_and_batch_validation() {
	_, mut h := si_new_handler()
	defer { h.close_resources() }

	// decode_token_id_array in byte-ID fallback mode (id = byte + 1)
	decoded := openai.decode_token_id_array(mut h.openai_st, [json2.Any(int(`A`) + 1), json2.Any(i64(`B`) + 1),
		json2.Any(f64(`C`) + 1.0)]) or { panic('expected decode') }
	assert decoded == 'ABC'

	// Negative, fractional, or non-numeric elements must return none
	assert openai.decode_token_id_array(mut h.openai_st, [json2.Any(-1)]) == none
	assert openai.decode_token_id_array(mut h.openai_st, [json2.Any(1.5)]) == none
	assert openai.decode_token_id_array(mut h.openai_st, [json2.Any('abc')]) == none

	// /tokenize parity: empty string, text/prompt/content aliases
	tok_empty := h.handle_tokenize(http.Request{
		method: .post
		data:   '{"text":""}'
	})
	assert tok_empty.status_code == 200
	te_map := infra.decode_json_object(tok_empty.body) or { panic(err) }
	assert (te_map['length'] or { json2.Any(-1) }).int() == 0

	tok_hi := h.handle_tokenize(http.Request{
		method: .post
		data:   '{"prompt":"hello"}'
	})
	assert tok_hi.status_code == 200
	th_map := infra.decode_json_object(tok_hi.body) or { panic(err) }
	assert (th_map['length'] or { json2.Any(0) }).int() == 5

	// /v1/embeddings validation: method, empty input, invalid dimensions
	assert h.handle_embeddings(http.Request{ method: .get }).status_code == 405
	assert h.handle_embeddings(http.Request{
		method: .post
		data:   '{"input":[]}'
	}).status_code == 400
	bad_dim := h.handle_embeddings(http.Request{
		method: .post
		data:   '{"input":["a","b"],"dimensions":300}'
	})
	assert bad_dim.status_code == 400
	assert bad_dim.body.contains('invalid_dimension')
	bad_task := h.handle_embeddings(http.Request{
		method: .post
		data:   '{"input":["a"],"task":"passage"}'
	})
	assert bad_task.status_code == 400
	assert bad_task.body.contains('invalid_task')

	// /v1/rerank validation: method, empty query/docs, invalid dimensions
	assert h.handle_rerank(http.Request{ method: .get }).status_code == 405
	assert h.handle_rerank(http.Request{
		method: .post
		data:   '{"query":"","documents":["d1"]}'
	}).status_code == 400
	assert h.handle_rerank(http.Request{
		method: .post
		data:   '{"query":"q","documents":[]}'
	}).status_code == 400
	bad_rerank_dim := h.handle_rerank(http.Request{
		method: .post
		data:   '{"query":"q","documents":["d1"],"dimensions":999}'
	})
	assert bad_rerank_dim.status_code == 400
	assert bad_rerank_dim.body.contains('invalid_dimension')
}

fn test_eg2_embeddings_endpoint_task_templates_and_rerank() {
	_, mut h := si_new_handler()
	defer { h.close_resources() }
	mut eng := si_eg2_test_engine()
	cfg := h.cfg_store.snapshot()
	h.openai_st.eg2_model_path = cfg.model_dir
	h.openai_st.eg2_engine = &eng

	q_resp := h.handle_embeddings(http.Request{
		method: .post
		data:   '{"input":["hello"],"task":"query"}'
	})
	assert q_resp.status_code == 200
	d_resp := h.handle_embeddings(http.Request{
		method: .post
		data:   '{"input":["hello"],"task":"document"}'
	})
	assert d_resp.status_code == 200
	default_resp := h.handle_embeddings(http.Request{
		method: .post
		data:   '{"input":["hello"]}'
	})
	assert default_resp.status_code == 200
	assert default_resp.body == d_resp.body
	prefixed_resp := h.handle_embeddings(http.Request{
		method: .post
		data:   '{"input":["task: search result | query: hello"],"task":"document"}'
	})
	assert prefixed_resp.status_code == 200

	q_expected := eng.encode_embeddings([si_eg2_expected_query_hello], 768) or { panic(err) }
	d_expected := eng.encode_embeddings([si_eg2_expected_doc_hello], 768) or { panic(err) }
	pref_expected := eng.encode_embeddings([si_eg2_expected_doc_prefixed], 768) or { panic(err) }
	q_body := si_embedding_from_body(q_resp.body)
	d_body := si_embedding_from_body(d_resp.body)
	pref_body := si_embedding_from_body(prefixed_resp.body)
	assert si_vectors_close(q_body, q_expected[0])
	assert si_vectors_close(d_body, d_expected[0])
	assert si_vectors_close(pref_body, pref_expected[0])
	assert !si_vectors_close(q_body, d_body)
	assert !si_vectors_close(pref_body, q_body)

	r_resp := h.handle_rerank(http.Request{
		method: .post
		data:   '{"query":"hello","documents":[{"title":"Doc Title","text":"hello"}]}'
	})
	assert r_resp.status_code == 200
	rm := (json2.decode[json2.Any](r_resp.body) or { panic(err) }).as_map()
	results := (rm['results'] or { panic('missing results') }).as_array()
	assert results.len == 1
	score := (results[0].as_map()['relevance_score'] or { panic('missing relevance_score') }).f64()
	dq := eng.encode_embeddings([si_eg2_expected_query_hello], 768) or { panic(err) }
	dd := eng.encode_embeddings([si_eg2_expected_doc_titled], 768) or { panic(err) }
	expected_score := openai.cosine_similarity(dq[0], dd[0])
	assert si_approx_eq(score, expected_score, 1e-5)
	assert dq[0] != dd[0]
}

// ===== Batched speculative verify (c=2..8) =====

fn test_batch_spec_draft_width_sizing_and_trimming() {
	assert srv_http.compute_batch_spec_draft_width([]int{}, 64) == 0
	assert srv_http.compute_batch_spec_draft_width([7], 64) == 0
	assert srv_http.compute_batch_spec_draft_width([7, 7, 7, 7, 7, 7, 7, 7, 7], 64) == 0
	assert srv_http.compute_batch_spec_draft_width([7, 0], 64) == 0
	assert srv_http.compute_batch_spec_draft_width([5, 6, 0, 4], 64) == 0

	// bsz=2: min trimming and moe_cap=3
	assert srv_http.compute_batch_spec_draft_width([7, 2], 64) == 2
	assert srv_http.compute_batch_spec_draft_width([7, 5], 64) == 3
	assert srv_http.compute_batch_spec_draft_width([12, 9], 64) == 3

	// bsz=4: min across lanes + moe_cap=3 + logit-row cap trimming
	assert srv_http.compute_batch_spec_draft_width([7, 6, 7, 1], 64) == 1
	assert srv_http.compute_batch_spec_draft_width([7, 6, 7, 4], 64) == 3
	assert srv_http.compute_batch_spec_draft_width([7, 7, 7, 7], 64) == 3
	assert srv_http.compute_batch_spec_draft_width([7, 7, 7, 7], 20) == 3
	assert srv_http.compute_batch_spec_draft_width([7, 7, 7, 7], 8) == 1

	// bsz=8: moe_cap=3, logit-row cap trimming (16/8-1=1), and below-minimum cap (12/8=1 -> 0)
	assert srv_http.compute_batch_spec_draft_width([7, 7, 7, 7, 7, 7, 7, 7], 64) == 3
	assert srv_http.compute_batch_spec_draft_width([7, 7, 7, 7, 7, 7, 7, 7], 55) == 3
	assert srv_http.compute_batch_spec_draft_width([7, 7, 7, 7, 7, 7, 7, 7], 16) == 1
	assert srv_http.compute_batch_spec_draft_width([7, 7, 7, 7, 7, 7, 7, 7], 12) == 0
}

fn test_batch_spec_lane_verify_bsz2_and_bsz4() {
	stop_ids := [u32(2)]

	// bsz=2, min_draft=3, stride=4
	res2 := [i32(10), 20, 99, 100, 50, 60, 70, 80]
	acc0, nt0, sh0, kc0 := srv_http.verify_batch_spec_lane(res2, 0, 4, [u32(10), 20, 30], 3, stop_ids)
	assert acc0 == 2
	assert nt0 == u32(99)
	assert !sh0
	assert kc0 == i32(3)

	acc1, nt1, sh1, kc1 := srv_http.verify_batch_spec_lane(res2, 1, 4, [u32(50), 60, 70, 71], 3, stop_ids)
	assert acc1 == 3
	assert nt1 == u32(80)
	assert !sh1
	assert kc1 == i32(4)

	// bsz=4, min_draft=2, stride=3 (reject, stop on bonus, stop in draft, full accept with trimmed draft)
	res4 := [i32(9), 10, 11, 20, 2, 99, 2, 31, 32, 40, 41, 42]
	drafts4 := [
		[u32(10), 11],
		[u32(20), 21],
		[u32(2), 31],
		[u32(40), 41, 43],
	]
	mut keep_counts := []i32{len: 4}
	mut accs := []int{len: 4}
	mut nexts := []u32{len: 4}
	mut stops := []bool{len: 4}
	for b in 0 .. 4 {
		a, n, s, k := srv_http.verify_batch_spec_lane(res4, b, 3, drafts4[b], 2, stop_ids)
		accs[b], nexts[b], stops[b], keep_counts[b] = a, n, s, k
	}
	assert accs == [0, 1, 1, 2]
	assert nexts == [u32(9), u32(2), u32(31), u32(42)]
	assert stops == [false, true, true, false]
	assert keep_counts == [i32(1), i32(2), i32(2), i32(3)]

	// Fast path min_draft=0, stride=1
	res_dec := [i32(77), 2]
	da0, dn0, ds0, dk0 := srv_http.verify_batch_spec_lane(res_dec, 0, 1, []u32{}, 0, stop_ids)
	assert da0 == 0 && dn0 == u32(77) && !ds0 && dk0 == i32(1)
	da1, dn1, ds1, dk1 := srv_http.verify_batch_spec_lane(res_dec, 1, 1, []u32{}, 0, stop_ids)
	assert da1 == 0 && dn1 == u32(2) && ds1 && dk1 == i32(1)
}

fn test_r8_w1_numeric_parsing_extra_body_and_thinking_budget() {
	// parse_finite_f32_any: numeric strings trimmed, NaN/Inf/invalid rejected.
	assert (infra.parse_finite_f32_any(json2.Any(' 0.75 ')) or { -1.0 }) == f32(0.75)
	assert infra.parse_finite_f32_any(json2.Any('nan')) == none
	assert infra.parse_finite_f32_any(json2.Any('inf')) == none
	assert infra.parse_finite_f32_any(json2.Any('-inf')) == none
	assert infra.parse_finite_f32_any(json2.Any('not_a_num')) == none
	assert infra.parse_finite_f32_any(json2.Any(math.nan())) == none
	assert infra.parse_finite_f32_any(json2.Any(math.inf(1))) == none

	// parse_strict_int_any: exact int strings accepted, floats/invalid rejected.
	assert (infra.parse_strict_int_any(json2.Any(' 128 ')) or { -1 }) == 128
	assert infra.parse_strict_int_any(json2.Any('12.5')) == none
	assert infra.parse_strict_int_any(json2.Any('abc')) == none
	assert infra.parse_strict_int_any(json2.Any(12.5)) == none

	// parse_sampler_params: invalid strings don't zero out defaults; max_new_tokens works.
	pm := infra.decode_json_object('{"temperature":"bad","top_p":" 0.9 ","max_new_tokens":"256"}') or {
		panic(err)
	}
	sp := infra.parse_sampler_params(pm)
	assert sp.temperature == f32(0.8) // preserved default instead of zeroing
	assert sp.top_p == f32(0.9)
	assert sp.max_tokens == 256

	// unpack_extra_body + chat_template_kwargs.{enable_thinking,preserve_thinking}.
	raw_eb := infra.decode_json_object('{"model":"m","extra_body":{"chat_template_kwargs":{"enable_thinking":false,"preserve_thinking":true},"max_new_tokens":"64"}}') or {
		panic(err)
	}
	unpacked := infra.unpack_extra_body(raw_eb)
	en, en_exp, pres := infra.resolve_thinking_template_flags(unpacked, true)
	assert !en && en_exp && pres
	assert infra.parse_sampler_params(unpacked).max_tokens == 64

	// resolve_thinking_budget_controller: effort -> budget_tokens + max_tokens clamp + off/disabled.
	has_high, ctrl_high := srv_http.resolve_thinking_budget_controller(0, 'high', 32768, -1.0, true)
	assert has_high && ctrl_high.budget_tokens == 12288
	has_clamped, ctrl_clamped := srv_http.resolve_thinking_budget_controller(0, 'high', 512, -1.0, true)
	assert has_clamped && ctrl_clamped.budget_tokens == 326 // 512 - 170 (max_tokens/3) - 16 close-tag headroom
	has_min, ctrl_min := srv_http.resolve_thinking_budget_controller(0, 'minimal', 4096, -1.0, true)
	assert has_min && ctrl_min.budget_tokens == 256
	has_off, ctrl_off := srv_http.resolve_thinking_budget_controller(0, 'off', 4096, -1.0, true)
	assert has_off && ctrl_off.budget_tokens == 0
	has_dis, ctrl_dis := srv_http.resolve_thinking_budget_controller(0, 'disabled', 4096, -1.0, true)
	assert has_dis && ctrl_dis.budget_tokens == 0
}

fn test_r8_w1_responses_gbnf_numeric_strings_and_eof_fc_closure() {
	_, mut h := si_new_handler()
	defer { h.close_resources() }

	// Numeric strings on /v1/responses & GBNF compiled from text.format.
	rm := infra.decode_json_object('{"input":"hi","temperature":"0.5","top_p":"0.9","max_output_tokens":"64","text":{"format":{"type":"json_schema","schema":{"type":"object","properties":{"ok":{"type":"boolean"}},"required":["ok"]}}}}') or {
		panic(err)
	}
	prep := h.infra_st.prepare_responses_prompt_for_req(http.Request{}, rm, none, false) or { panic(err) }
	assert prep.params.temperature == f32(0.5)
	assert prep.params.top_p == f32(0.9)
	assert prep.params.max_tokens == 64
	assert prep.fwd_extras.grammar_src.contains('root ::=')
	assert prep.fwd_extras.grammar_src.contains('"\\"ok\\""')
	assert prep.fwd_extras.grammar_src.contains('json_bool')

	// Numeric string on /v1/completions max_tokens accepted.
	cm := infra.decode_json_object('{"prompt":"hi","max_tokens":"0"}') or { panic(err) }
	zmt := openai.parse_completions_zero_max_tokens(cm) or { panic(err) }
	assert zmt

	// Streaming /v1/responses closes active function_call item on EOF.
	mut st := openai.ResponsesStreamState{
		tc_streaming:      true
		tc_id:             'fc_1'
		tc_call_id:        'call_1'
		tc_name:           'lookup'
		tool_parser_hooks: si_tool_parser_hooks()
		tc_arg_st:         infra.StreamedToolArgState{
			cur_key:  'q'
			cur_val:  '\x00STREAM'
			cur_args: 'abc'
		}
	}
	st.tc_args_sb.write_string('{"q":"abc')
	mut ev_box := &infra.SseEmitState{}
	ok := st.close_active_item(fn [mut ev_box] (ev_type string, payload string) bool {
		ev_box.text_sb.write_string('${ev_type}|${payload}\n')
		return true
	}, 'incomplete')
	assert ok
	assert !st.tc_streaming
	ev_out := ev_box.text_sb.str()
	assert ev_out.contains('response.function_call_arguments.delta|')
	assert ev_out.contains('"delta":"\\"}"')
	assert ev_out.contains('response.function_call_arguments.done|')
	assert ev_out.contains('"arguments":"{\\"q\\":\\"abc\\"}"')
	assert ev_out.contains('response.output_item.done|')
	assert st.tool_calls.len == 1 && st.tool_calls[0].arguments == '{"q":"abc"}'
	assert st.completed_items.len == 1 && st.completed_items[0].contains('"status":"incomplete"')
	assert st.completed_items[0].contains('"arguments":"{\\"q\\":\\"abc\\"}"')

	// Streamed chat tool arg pair applies normalize_tool_args_json schema coercion.
	schema := '{"type":"object","properties":{"limit":{"type":"integer"},"exact":{"type":"boolean"}}}'
	assert infra.format_streamed_tool_arg_pair_with_hooks(si_tool_parser_hooks(), 'limit', '10', schema, false) == '"limit":10'
	assert infra.format_streamed_tool_arg_pair_with_hooks(si_tool_parser_hooks(), 'exact', 'true', schema, true) == ',"exact":true'
}

fn test_r8_w1_input_utf8_leave_out_images_and_truncation_auto() {
	// Input-side UTF-8 sanitization in parse_messages_with_media_validated.
	bad_str := [u8(`o`), `k`, 0xFF, 0xFE].bytestr()
	mut req_m := map[string]json2.Any{}
	mut msg_m := map[string]json2.Any{}
	msg_m['role'] = json2.Any('user')
	msg_m['content'] = json2.Any(bad_str)
	req_m['messages'] = json2.Any([json2.Any(msg_m)])
	msgs, _ := infra.parse_messages_with_media_validated(req_m) or { panic(err) }
	assert msgs.len == 1
	assert msgs[0].content.starts_with('ok')
	assert !msgs[0].content.bytes().contains(u8(0xFF))

	// apply_leave_out_image_eviction_with_start drops oldest image span and shifts surviving start_pos.
	// Layout: [1, 2, v_start(100), img0(101,102,103), v_end(104), 3, v_start(100), img1(201,202,203), v_end(104), 4]
	toks := [u32(1), 2, 100, 101, 102, 103, 104, 3, 100, 201, 202, 203, 104, 4]
	spans := [
		contracts.ImageEmbedSpan{ start_pos: 3, num_tokens: 3, img_hash: 11 },
		contracts.ImageEmbedSpan{ start_pos: 9, num_tokens: 3, img_hash: 22 },
	]
	new_toks, new_spans := anthropic.apply_leave_out_image_eviction_with_start(toks, spans, 0, 10, true)
	assert new_spans.len == 1
	assert new_spans[0].img_hash == 22
	assert new_spans[0].start_pos == 4 // shifted down by 5 tokens of evicted span 0
	assert new_toks.len == 9

	// prune_oversized_tool_outputs_for_budget trims head+tail of oversized tool outputs.
	big_tool := 'HEAD_MARKER_' + 'x'.repeat(2000) + '_TAIL_MARKER'
	in_msgs := [
		tokenizer.ChatMessage{ role: 'user', content: 'analyze' },
		tokenizer.ChatMessage{ role: 'tool', content: big_tool, tool_call_id: 'c1' },
	]
	pruned, changed := shared.prune_oversized_tool_outputs_for_budget(in_msgs, 600, fn (s string) []u32 {
		return []u32{len: s.len}
	})
	assert changed
	assert pruned[1].content.len < big_tool.len
	assert pruned[1].content.starts_with('HEAD_MARKER_')
	assert pruned[1].content.ends_with('_TAIL_MARKER')
	assert pruned[1].content.contains('...[truncated ')
}

fn test_r19_w1_responses_sse_delta_coalescing() {
	mut st := openai.ResponsesStreamState{}
	mut ev_box := &infra.SseEmitState{}
	send_ev := fn [mut ev_box] (ev_type string, payload string) bool {
		ev_box.text_sb.write_string('${ev_type}|${payload}\n')
		return true
	}
	drain := fn [mut ev_box] () []string {
		s := ev_box.text_sb.str().trim_space()
		return if s.len == 0 { []string{} } else { s.split('\n') }
	}

	// 1. First 3 reasoning tokens flush immediately (paired summary + raw reasoning_text SSE events).
	assert st.emit_delta(send_ev, 'reasoning', 'rs_1', 0, 'think0')
	assert st.emit_delta(send_ev, 'reasoning', 'rs_1', 0, 'think1')
	assert st.emit_delta(send_ev, 'reasoning', 'rs_1', 0, 'think2')
	mut evs := drain()
	assert evs.len == 6
	assert evs[0].starts_with('response.reasoning_summary_text.delta|')
	assert evs[0].contains('"delta":"think0"')
	assert evs[1].starts_with('response.reasoning_text.delta|')
	assert evs[1].contains('"delta":"think0"')
	assert evs[2].starts_with('response.reasoning_summary_text.delta|')
	assert evs[2].contains('"delta":"think1"')
	assert evs[3].starts_with('response.reasoning_text.delta|')
	assert evs[3].contains('"delta":"think1"')
	assert evs[4].starts_with('response.reasoning_summary_text.delta|')
	assert evs[4].contains('"delta":"think2"')
	assert evs[5].starts_with('response.reasoning_text.delta|')
	assert evs[5].contains('"delta":"think2"')

	// 2. Rapid subsequent reasoning deltas coalesce (<33ms, <256B).
	assert st.emit_delta(send_ev, 'reasoning', 'rs_1', 0, ' a')
	assert st.emit_delta(send_ev, 'reasoning', 'rs_1', 0, ' b')
	assert st.emit_delta(send_ev, 'reasoning', 'rs_1', 0, ' c')
	assert drain().len == 0 // still buffered

	// 3. 33ms timer expiry flushes coalesced reasoning chunk (paired summary + reasoning_text).
	st.coal_last_ns -= 35_000_000
	assert st.emit_delta(send_ev, 'reasoning', 'rs_1', 0, ' d')
	evs = drain()
	assert evs.len == 2
	assert evs[0].starts_with('response.reasoning_summary_text.delta|')
	assert evs[0].contains('"delta":" a b c d"')
	assert evs[1].starts_with('response.reasoning_text.delta|')
	assert evs[1].contains('"delta":" a b c d"')

	// 4. Phase transition (reasoning -> content) flushes buffered reasoning before emitting first content token immediately.
	assert st.emit_delta(send_ev, 'reasoning', 'rs_1', 0, ' tail')
	assert drain().len == 0 // buffered
	assert st.emit_delta(send_ev, 'content', 'msg_1', 1, 'Hi')
	evs = drain()
	assert evs.len == 3 // +2 paired reasoning flush events, +1 immediate content first token
	assert evs[0].starts_with('response.reasoning_summary_text.delta|')
	assert evs[0].contains('"delta":" tail"')
	assert evs[1].starts_with('response.reasoning_text.delta|')
	assert evs[1].contains('"delta":" tail"')
	assert evs[2].starts_with('response.output_text.delta|')
	assert evs[2].contains('"delta":"Hi"')

	// Finish 3-delta content warmup, then verify 256-byte threshold flushes rapid content deltas.
	assert st.emit_delta(send_ev, 'content', 'msg_1', 1, '!')
	assert st.emit_delta(send_ev, 'content', 'msg_1', 1, ' ')
	assert drain().len == 2
	for _ in 0 .. 10 {
		assert st.emit_delta(send_ev, 'content', 'msg_1', 1, '0123456789abcdef0123456789') // 26B each -> 260B at 10th
	}
	evs = drain()
	assert evs.len == 1
	assert evs[0].starts_with('response.output_text.delta|')

	// 6. Tool call arg deltas: first 3 immediate, rapid deltas coalesced, non-delta emit flushes before .done.
	assert st.emit_delta(send_ev, 'fc_args', 'fc_1', 2, '{')
	assert st.emit_delta(send_ev, 'fc_args', 'fc_1', 2, '"a":1,')
	assert st.emit_delta(send_ev, 'fc_args', 'fc_1', 2, '"b":')
	evs = drain()
	assert evs.len == 3
	assert evs[0].starts_with('response.function_call_arguments.delta|')
	assert st.emit_delta(send_ev, 'fc_args', 'fc_1', 2, '"v1"')
	assert st.emit_delta(send_ev, 'fc_args', 'fc_1', 2, '}')
	assert drain().len == 0 // buffered
	assert st.emit(send_ev, 'response.function_call_arguments.done', '"item_id":"fc_1","output_index":2,"arguments":"{\\"a\\":1,\\"b\\":\\"v1\\"}"')
	evs = drain()
	assert evs.len == 2
	assert evs[0].starts_with('response.function_call_arguments.delta|')
	assert evs[0].contains('v1')
	assert evs[1].starts_with('response.function_call_arguments.done|')
}

fn test_build_image_tokens_and_spans_pixtral_breaks() {
	// 3x4 merged image grid (raw 6x8, merge=2, num_tokens=12, hidden=2).
	mut embeds := []u16{len: 12 * 2}
	for i := 0; i < embeds.len; i++ {
		embeds[i] = u16(100 + i)
	}
	enc := multimodal.EncodedImageTokens{
		embeds_f16:  embeds
		num_tokens:  12
		hidden_size: 2
		grid_t:      1
		grid_h:      6
		grid_w:      8
		img_hash:    u64(0x123456789ABCDEF0)
	}
	all_syn := multimodal.image_synthetic_token_ids(enc.img_hash, enc.num_tokens)

	// 1. Pixtral multi-row: no v_start (0), 3 row spans separated by 2x IMG_BREAK(12), ending with IMG_END(13).
	base_pos := 7
	ids, spans := srv_http.build_image_tokens_and_spans(&enc, 0, 13, 2, true, 12, base_pos)
	assert ids.len == 15 // 12 image tokens + 2 row breaks + 1 image end
	assert ids[0] == all_syn[0]
	assert ids[4] == 12
	assert ids[9] == 12
	assert ids[14] == 13
	assert spans.len == 3
	for r := 0; r < 3; r++ {
		assert spans[r].start_pos == base_pos + r * 5
		assert spans[r].num_tokens == 4
		assert spans[r].grid_t == 1
		assert spans[r].grid_h == 1
		assert spans[r].grid_w == 4
		assert spans[r].embeds_f16 == embeds[r * 8..(r + 1) * 8]
		assert ids[r * 5..r * 5 + 4] == all_syn[r * 4..(r + 1) * 4]
	}

	// 2. Pixtral single-row (raw 2x8, merge=2 -> 1x4): 0 row breaks, 1 span, ending with IMG_END(13).
	enc_1r := multimodal.EncodedImageTokens{
		embeds_f16:  embeds[..8].clone()
		num_tokens:  4
		hidden_size: 2
		grid_t:      1
		grid_h:      2
		grid_w:      8
		img_hash:    u64(0xCAFEBABE)
	}
	ids1, spans1 := srv_http.build_image_tokens_and_spans(&enc_1r, 0, 13, 2, true, 12, 3)
	assert ids1.len == 5 // 4 image tokens + 1 image end
	assert ids1[4] == 13
	assert !ids1.contains(u32(12))
	assert spans1.len == 1
	assert spans1[0].start_pos == 3
	assert spans1[0].grid_h == 1
	assert spans1[0].grid_w == 4

	// 3. Qwen3-VL (is_pixtral=false): leading v_start, single full-grid span, 0 breaks, trailing v_end.
	qids, qspans := srv_http.build_image_tokens_and_spans(&enc, 248053, 248054, 2, false, 0, 5)
	assert qids.len == 14 // v_start + 12 + v_end
	assert qids[0] == 248053
	assert qids[13] == 248054
	assert qspans.len == 1
	assert qspans[0].start_pos == 6
	assert qspans[0].num_tokens == 12
	assert qspans[0].grid_h == 3
	assert qspans[0].grid_w == 4
}
