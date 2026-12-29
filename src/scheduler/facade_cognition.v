// Thin L4 scheduler cognition facade re-exporting stateful cognition types,
// helper functions, and L0 server hook builders with zero storage/server imports.
module scheduler

import cognition.consensus
import cognition.dfa
import cognition.grammar
import cognition.jinja
import cognition.parser
import cognition.policy
import contracts
import draft.template
import kv.codecs as kv_codecs
import kv.core as kv_core
import multimodal
import tokenizer

pub type GbnfGrammar = grammar.GbnfGrammar
pub type GbnfState = grammar.GbnfState
pub type StreamParser = parser.StreamParser
pub type ThinkingBudgetController = policy.ThinkingBudgetController
pub type DynamicTemplateController = grammar.DynamicTemplateController
pub type OutputLoopGuard = policy.OutputLoopGuard
pub type LoopGuard = policy.LoopGuard
pub type TagDispatcher = grammar.TagDispatcher
pub type TriggerGrammarFsm = dfa.TriggerGrammarFsm
pub type JsonGrammarFsm = dfa.JsonGrammarFsm
pub type TokenizerPrefixTree = grammar.TokenizerPrefixTree
pub type LoopBreakerTable = consensus.LoopBreakerTable
pub type SessionGrowthTracker = consensus.SessionGrowthTracker
pub type StuckEscapeState = consensus.StuckEscapeState
pub type ToolLoopDetector = parser.ToolLoopDetector
pub type ImmutableParserState = parser.ImmutableParserState
pub type PrefixParserArena = parser.PrefixParserArena
pub type JinjaChatRenderOptions = jinja.JinjaChatRenderOptions

pub fn new_json_grammar_fsm() JsonGrammarFsm {
	return dfa.new_json_grammar_fsm()
}

pub fn new_trigger_grammar_fsm(trigger_sequence []int) !TriggerGrammarFsm {
	return dfa.new_trigger_grammar_fsm(trigger_sequence)!
}

pub fn new_trigger_grammar_always() TriggerGrammarFsm {
	return dfa.new_trigger_grammar_always()
}

pub fn new_default_tag_dispatcher() TagDispatcher {
	return grammar.new_default_tag_dispatcher()
}

pub fn new_dynamic_template_controller(templates map[string]grammar.ResponseTemplate) DynamicTemplateController {
	return grammar.new_dynamic_template_controller(templates)
}

pub fn new_tokenizer_prefix_tree(vocab []string) TokenizerPrefixTree {
	return grammar.new_tokenizer_prefix_tree(vocab)
}

pub fn parse_gbnf(src string) !GbnfGrammar {
	return grammar.parse_gbnf(src)!
}

pub fn regex_to_gbnf(pattern string) !string {
	return grammar.regex_to_gbnf(pattern)!
}

pub fn compile_active_mask_words(ctrl &DynamicTemplateController, vocab []string) []u32 {
	return grammar.compile_active_mask_words(ctrl, vocab)
}

pub fn compile_active_mask_words_cached_sig(ctrl &DynamicTemplateController, vocab_strs []string, vocab_sig u64) []u32 {
	return grammar.compile_active_mask_words_cached_sig(ctrl, vocab_strs, vocab_sig)
}

pub fn compile_gbnf_mask_words_cached(g &GbnfGrammar, st GbnfState, trie &TokenizerPrefixTree, vocab_strs []string, grammar_sig u64, vocab_sig u64) []u32 {
	return grammar.compile_gbnf_mask_words_cached(g, st, trie, vocab_strs, grammar_sig,
		vocab_sig)
}

pub fn gbnf_grammar_signature(g &GbnfGrammar) u64 {
	return grammar.gbnf_grammar_signature(g)
}

pub fn gbnf_state_cache_key(st GbnfState, grammar_sig u64, vocab_sig u64) string {
	return grammar.gbnf_state_cache_key(st, grammar_sig, vocab_sig)
}

pub fn global_mask_cache() &grammar.CrossGrammarMaskCache {
	return grammar.global_mask_cache()
}

pub fn single_token_bitmask_words(vocab_size int, token_id int) []u32 {
	return grammar.single_token_bitmask_words(vocab_size, token_id)
}

pub fn extract_narrow_allowed_ids(mask_words []u32, vocab_size int) grammar.NarrowGrammarState {
	return grammar.extract_narrow_allowed_ids(mask_words, vocab_size)
}

pub fn narrow_sample_softmax(full_logits []f32, ns grammar.NarrowGrammarState, temperature f32, top_p f32, top_k int, min_p f32, u01 f64) (int, f64) {
	return grammar.narrow_sample_softmax(full_logits, ns, temperature, top_p, top_k, min_p,
		u01)
}

pub fn try_fast_forward_template(mut ctrl DynamicTemplateController, mut fsm JsonGrammarFsm) string {
	return grammar.try_fast_forward_template(mut ctrl, mut fsm)
}

pub fn parse_tools_to_templates(tools_json string) map[string]grammar.ResponseTemplate {
	return grammar.parse_tools_to_templates(tools_json)
}

pub fn compute_vocab_signature(vocab_strs []string) u64 {
	return grammar.compute_vocab_signature(vocab_strs)
}

pub fn new_loop_guard() LoopGuard {
	return policy.new_loop_guard()
}

pub fn apply_dry_penalty(mut logits []f32, history []int, cfg policy.DrySamplerConfig) int {
	return policy.apply_dry_penalty(mut logits, history, cfg)
}

pub fn apply_resolved_logit_bias(mut logits []f32, biases []policy.ResolvedLogitBias) {
	policy.apply_resolved_logit_bias(mut logits, biases)
}

pub fn apply_windowed_penalties(mut logits []f32, history []int, penalty_last_n int, rep_penalty f32, freq_penalty f32, pres_penalty f32) int {
	return policy.apply_windowed_penalties(mut logits, history, penalty_last_n, rep_penalty,
		freq_penalty, pres_penalty)
}

pub fn resolve_text_logit_bias(raw_bias map[string]f32, vocab_strs []string, max_abs_bias f32) []policy.ResolvedLogitBias {
	return policy.resolve_text_logit_bias(raw_bias, vocab_strs, max_abs_bias)
}

pub fn normalize_sampler_params(p policy.SamplerParams) policy.SamplerParams {
	return policy.normalize_sampler_params(p)
}

pub fn parse_thinking_budget_request(req_json string, default_budget int, max_tokens int) policy.ThinkingBudgetConfig {
	return policy.parse_thinking_budget_request(req_json, default_budget, max_tokens)
}

pub fn is_deterministic_greedy(params kv_core.GreedyResponseParams) bool {
	return kv_core.is_deterministic_greedy(params)
}

pub fn canonicalize_tools(tools []tokenizer.ChatTool) []tokenizer.ChatTool {
	return parser.canonicalize_tools(tools)
}

pub fn heal_shell_regex_imbalance(arg_key string, val string, repeated bool) (string, bool) {
	return parser.heal_shell_regex_imbalance(arg_key, val, repeated)
}

pub fn new_prefix_parser_arena(root_fsm_state u64, root_mask [4]u64, root_cache_key string) PrefixParserArena {
	return parser.new_prefix_parser_arena(root_fsm_state, root_mask, root_cache_key)
}

pub fn new_streaming_tool_parser() StreamParser {
	return parser.new_streaming_tool_parser()
}

pub fn normalize_post_tool_use_result(original_is_error bool, hook_is_error bool, hook_payload string) parser.PostToolUseOutcome {
	return parser.normalize_post_tool_use_result(original_is_error, hook_is_error, hook_payload)
}

pub fn validate_tool_exposure_name(name string, tier parser.ToolExposureTier) ! {
	parser.validate_tool_exposure_name(name, tier)!
}

pub fn audit_before_submit_with_reason(response_text string, tools []parser.ParsedToolCall, require_non_empty bool, finish_reason string) consensus.PreSubmitAuditResult {
	return consensus.audit_before_submit_with_reason(response_text, tools, require_non_empty,
		finish_reason)
}

pub fn check_stuck_escape(mut st StuckEscapeState, action_sig string) consensus.StuckEscapeVerdict {
	return consensus.check_stuck_escape(mut st, action_sig)
}

pub fn format_guard_receipt_jsonl(r consensus.GuardReceipt) string {
	return consensus.format_guard_receipt_jsonl(r)
}

pub fn new_session_growth_tracker() &SessionGrowthTracker {
	return consensus.new_session_growth_tracker()
}

pub fn build_digit_vocab_map_from_vocab_strs(vocab_strs []string) template.DigitVocabMap {
	return template.build_digit_vocab_map_from_vocab_strs(vocab_strs)
}

pub fn new_json_schema_pda(schema_json string, after_think bool) !grammar.JsonSchemaPda {
	return grammar.new_json_schema_pda(schema_json, after_think)!
}

pub fn new_json_schema_lookahead(schema_json string, after_think bool) !grammar.JsonSchemaLookahead {
	return grammar.new_json_schema_lookahead(schema_json, after_think)!
}

pub fn compile_json_schema_to_gbnf(schema_json string) !GbnfGrammar {
	return grammar.compile_json_schema_to_gbnf(schema_json)!
}

pub fn compile_factorspec_from_schema(schema_json string) []grammar.RelationalConstraint {
	return grammar.compile_factorspec_from_schema(schema_json)
}

pub fn new_thinking_budget_controller_from_config(cfg policy.ThinkingBudgetConfig, start_in_thinking bool) ThinkingBudgetController {
	return policy.new_thinking_budget_controller_from_config(cfg, start_in_thinking)
}

pub fn canonicalize_chat_history(msgs []tokenizer.ChatMessage, pinned_billing_stamp string) ([]tokenizer.ChatMessage, string) {
	return policy.canonicalize_chat_history(msgs, pinned_billing_stamp)
}

pub fn render_chat_template_with_spans(template_src string, messages []tokenizer.ChatMessage, opts JinjaChatRenderOptions) !contracts.JinjaRenderResult {
	return jinja.render_chat_template_with_spans(template_src, messages, opts)!
}

pub fn find_valid_param_close_with_len(s string, allow_unclosed_quote bool, allow_eof bool) (int, int) {
	return parser.find_valid_param_close_with_len(s, allow_unclosed_quote, allow_eof)
}

pub fn new_json_degeneration_guard(cfg parser.JsonDegenerationGuardConfig) parser.JsonDegenerationGuard {
	return parser.new_json_degeneration_guard(cfg)
}

pub fn compose_union_cache_key(child_keys []string) string {
	return parser.compose_union_cache_key(child_keys)
}

pub fn compose_sequence_cache_key(child_keys []string) string {
	return parser.compose_sequence_cache_key(child_keys)
}

pub fn new_aho_corasick_matcher(patterns []parser.AddedTokenPattern) !parser.AhoCorasickMatcher {
	return parser.new_aho_corasick_matcher(patterns)!
}

pub fn derive_generational_cache_budget(total_bytes u64, entry_bytes u64) !parser.GenerationalCacheBudget {
	return parser.derive_generational_cache_budget(total_bytes, entry_bytes)!
}

pub fn new_generational_token_cache(budget parser.GenerationalCacheBudget) parser.GenerationalTokenCache {
	return parser.new_generational_token_cache(budget)
}

pub fn new_packed_f16_multivector_batch() parser.PackedF16MultivectorBatch {
	return parser.new_packed_f16_multivector_batch()
}

pub fn resolve_loop_decision(gp int, enabled bool, en_think bool, req_loops int, req_cd ?bool) contracts.LoopDecision {
	lr := policy.new_loop_router(gp, enabled)
	return lr.resolve(en_think, req_loops, req_cd)
}

pub fn render_chat_template_with_spans_for_protocol(tpl string, msgs []tokenizer.ChatMessage, enable_think bool, pure_content bool, tools []tokenizer.ChatTool) !contracts.JinjaRenderResult {
	return jinja.render_chat_template_with_spans(tpl, msgs, jinja.JinjaChatRenderOptions{
		add_generation_prompt: true
		enable_thinking:       enable_think
		pure_content:          pure_content
		tools:                 tools
	})!
}

pub fn pack_f16_multivector_for_protocol(vecs [][]f32) !([]u8, []contracts.MultivectorSliceDesc, []int) {
	mut mv_batch := parser.new_packed_f16_multivector_batch()
	mut token_dims_list := []int{cap: vecs.len}
	for i, v in vecs {
		mv_batch.append_item_f32(v, 1, v.len)!
		unpacked := mv_batch.unpack_item_f32(i)!
		if unpacked.len != v.len {
			return error('multivector_f16 unpack length mismatch at item ${i}: got ${unpacked.len}, want ${v.len}')
		}
		token_dims_list << unpacked.len
	}
	return mv_batch.buffer, mv_batch.descriptors, token_dims_list
}

pub fn validate_json_schema_output_for_protocol(schema_json string, trimmed_output string, vocab_strs []string) bool {
	mut pda := grammar.new_json_schema_pda(schema_json, false) or {
		eprintln('[engine-synthesis] warn=json_schema_lookahead_init_failed err=${err}')
		return false
	}
	if !pda.feed_text(trimmed_output) || !pda.is_complete() || !pda.validate_complete_json() {
		if vocab_strs.len > 0 {
			if la := grammar.new_json_schema_lookahead(schema_json, false) {
				forced := la.next_forced_tokens(vocab_strs, 4)
				preview_acc := la.preview_draft([]int{}, vocab_strs)
				eprintln('[engine-synthesis] warn=json_schema_validation_failed forced_next=${forced.len} preview_acc=${preview_acc}')
			}
		}
		return false
	}
	return true
}

pub fn build_cognition_protocol_hooks() contracts.CognitionProtocolHooks {
	return contracts.CognitionProtocolHooks{
		evaluate_lexical_consensus:          consensus.evaluate_lexical_consensus
		select_best_candidate_quorum_or_mbr: consensus.select_best_candidate_quorum_or_mbr
		mbr_select_candidate:                consensus.mbr_select_candidate
		select_quorum2_consensus:            consensus.select_quorum2_consensus
		audit_before_submit:                 consensus.audit_before_submit
		compile_json_schema_to_gbnf_src:     grammar.compile_json_schema_to_gbnf_src
		json_object_gbnf_src:                grammar.json_object_gbnf_src
		validate_json_schema_grammar:        grammar.validate_json_schema_grammar
		validate_regex_grammar:              grammar.validate_regex_grammar
		validate_gbnf_src:                   fn (src string) ! {
			grammar.parse_gbnf(src)!
		}
		regex_matches_pattern:               grammar.regex_matches_pattern
		extract_structured_logprob_spans:    grammar.extract_structured_logprob_spans
		parse_wire_dialect:                  parser.parse_wire_dialect
		detect_wire_dialect:                 parser.detect_wire_dialect
		parse_with_wire_dialect:             parser.parse_with_wire_dialect
		pool_splade_max_then_log1p:          parser.pool_splade_max_then_log1p
		pool_splade_log1p_then_max_ref:      parser.pool_splade_log1p_then_max_ref
		apply_text_prep:                     parser.apply_text_prep
		estimate_image_tokens_from_url:      multimodal.estimate_image_tokens_from_url
		split_tool_media_to_synthetic_user:  multimodal.split_tool_media_to_synthetic_user
	}
}

pub fn build_compaction_ops_hooks() contracts.CompactionOpsHooks {
	return contracts.CompactionOpsHooks{
		apply_watermark_compaction:             kv_codecs.apply_watermark_compaction
		compact_stale_reasoning_210k:           kv_codecs.compact_stale_reasoning_210k
		compute_salted_namespace:               kv_codecs.compute_salted_namespace
		count_unclosed_tool_calls_outside_code: kv_codecs.count_unclosed_tool_calls_outside_code
		extract_deepconf_stats:                 kv_codecs.extract_deepconf_stats
		is_hollow_completion:                   kv_codecs.is_hollow_completion
		plan_overflow_recovery:                 kv_codecs.plan_overflow_recovery
		plan_watermark_compaction:              kv_codecs.plan_watermark_compaction
		summarize_turns_fallback:               kv_codecs.summarize_turns_fallback
		clear_global_mask_cache:                fn () {
			mut mc := unsafe { grammar.global_mask_cache() }
			hits, misses := mc.stats()
			if hits + misses > 0 {
				eprintln('[grammar] info: clearing xgrammar mask cache hits=${hits} misses=${misses}')
			}
			mc.clear()
		}
	}
}
