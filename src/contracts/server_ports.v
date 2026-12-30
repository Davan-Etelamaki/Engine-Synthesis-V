// Pure L0 server port interfaces, cross-layer snapshot DTOs, scrubber constants,
// and optional hook tables decoupling L5 server packages from L1/L2/L3 concrete types.
// Zero C/FFI declarations, #flag directives, OS/network/GPU imports, or upward deps.
module contracts

pub const default_scrubber_max_secrets = 500
pub const default_scrubber_min_secret_len = 6

// CsrSearchBackendFn executes embedding-pruned CSR beam search over passages.
pub type CsrSearchBackendFn = fn (query string, passages []string, top_k int, dim int) (string, bool)

// SafePolicyFileReaderFn reads a regular file at rel_path under base_dir without following symlinks.
pub type SafePolicyFileReaderFn = fn (base_dir string, rel_path string, max_bytes u64, label string) ![]u8

// DFlashMetricsSnapshot carries DFlash drafter counters read by ServerMetrics.
pub struct DFlashMetricsSnapshot {
pub:
	total_drafts        u64
	trimmed_tokens      u64
	ctx_kv_appends      u64
	draft_short_vocab   int
	total_block2_chains u64
	total_draft_us      f64
}

// EphemeralRunCachePort is implemented by &kv.codecs.EphemeralRunCache.
pub interface EphemeralRunCachePort {
mut:
	put_at(run_id string, client_secret []u8, tenant_salt string, plaintext []u8, ttl_sec int, zdr_no_store bool, now_ns i64) !bool
	get_at(run_id string, client_secret []u8, tenant_salt string, now_ns i64) ![]u8
	sweep_expired_at(now_ns i64) int
	fence_delete_run(run_id string) bool
	fence_delete_run_at(run_id string, now_ns i64) bool
	is_run_fenced(run_id string) bool
	clear_all() int
	close()
	stats() EphemeralCacheStats
}

// IdleCompactContinuationPort is implemented by &kv.codecs.IdleCompactContinuation.
pub interface IdleCompactContinuationPort {
mut:
	prepare_idle_summary(session_id string, watermark_tokens int, summary string, summary_tokens int)
	has_prepared(session_id string) bool
	consume_for_continuation(session_id string) ?PreparedCompactSummary
	invalidate(session_id string)
	invalidate_all() int
}

// TokenCalibrationPort is implemented by &kv.codecs.BoundedTokenCalibrationTracker.
pub interface TokenCalibrationPort {
mut:
	observe(conv_id string, prompt_chars int, prompt_tokens int) f64
	get_chars_per_token(conv_id string) f64
	estimate_tokens(conv_id string, text_chars int) int
	len() int
	contains(conv_id string) bool
}

// WatermarkTrackerPort is implemented by &kv.codecs.BoundedWatermarkTracker.
pub interface WatermarkTrackerPort {
mut:
	get(conv_id string) int
	advance(conv_id string, wm int) int
	len() int
	contains(conv_id string) bool
}

// VocabPrefixTreePort exposes pure L0 trie navigation implemented by &cognition.grammar.TokenizerPrefixTree.
pub interface VocabPrefixTreePort {
	child_for_byte(node_idx int, b u8) int
	node_token_ids(node_idx int) []u32
	intersect_byte_mask(node_idx int, allowed [4]u64) [4]u64
	forced_tokens_from_bytes(forced []u8, max_tokens int) []int
}

// LoopBreakerPort is implemented by &cognition.consensus.LoopBreakerTable.
pub interface LoopBreakerPort {
mut:
	evaluate_request(msgs []LoopTurnMsg) LoopBreakerDecision
	check_with_session(session_hash string, msgs []LoopTurnMsg) LoopBreakerDecision
}

// SecretScrubberPort is implemented by &server.security.SecretScrubber.
pub interface SecretScrubberPort {
	scrub(text string) string
mut:
	remember_secret(secret string)
}

// CognitionProtocolHooks carries pure-L0-typed callbacks for non-lifted L2 cognition
// and L3 multimodal functions invoked by leaf L5 server packages.
pub struct CognitionProtocolHooks {
pub:
	evaluate_lexical_consensus        fn (samples []string, alpha f64, threshold f64) !LexicalConsensusResult                  = unsafe { nil }
	select_best_candidate_quorum_or_mbr fn (samples []CandidateSample, cfg UnifiedConsensusConfig) UnifiedConsensusResult        = unsafe { nil }
	mbr_select_candidate              fn (candidates []string, metric MbrMetric) MbrSelectionResult                            = unsafe { nil }
	select_quorum2_consensus          fn (samples []QuorumSample) QuorumConsensusResult                                        = unsafe { nil }
	audit_before_submit               fn (response_text string, tools []ParsedToolCall, require_non_empty bool) PreSubmitAuditResult = unsafe { nil }
	compile_json_schema_to_gbnf_src   fn (schema_json string) !string                                                          = unsafe { nil }
	json_object_gbnf_src              fn () string                                                                             = unsafe { nil }
	validate_json_schema_grammar      fn (schema_json string, limits GrammarLimits) GrammarValidationResult                    = unsafe { nil }
	validate_regex_grammar            fn (pattern string, limits GrammarLimits) GrammarValidationResult                        = unsafe { nil }
	validate_gbnf_src                 fn (src string) !                                                                        = unsafe { nil }
	regex_matches_pattern             fn (pattern string, input string) !bool                                                  = unsafe { nil }
	extract_structured_logprob_spans  fn (json_str string) []LogprobSpan                                                       = unsafe { nil }
	parse_wire_dialect                fn (name string) WireDialect                                                             = unsafe { nil }
	detect_wire_dialect               fn (raw string) WireDialect                                                              = unsafe { nil }
	parse_with_wire_dialect           fn (raw string, dialect WireDialect, has_tools bool) ([]StreamDelta, WireTranslationResult) = unsafe { nil }
	pool_splade_max_then_log1p        fn (logits []f32, seq_len int, vocab_size int) ![]SparseTermWeight                       = unsafe { nil }
	pool_splade_log1p_then_max_ref    fn (logits []f32, seq_len int, vocab_size int) ![]SparseTermWeight                       = unsafe { nil }
	apply_text_prep                   fn (cfg TextPrepConfig, is_query bool, raw_text string, instruction string) !string      = unsafe { nil }
	estimate_image_tokens_from_url    fn (url string, vcfg VisionModelConfig) !int                                             = unsafe { nil }
	split_tool_media_to_synthetic_user fn (role string, text string, remote_urls []string, max_remote_bytes int) !SyntheticMediaSplit = unsafe { nil }
}

// CompactionOpsHooks carries callbacks for concrete L2 kv/codecs compaction/cache functions
// plus cognition/grammar mask-cache clear (`clear_global_mask_cache`) invoked by
// server/security/cache_identity_routes.v without L5 -> L2 direct imports.
pub struct CompactionOpsHooks {
pub:
	apply_watermark_compaction              fn (turns []CompactionTurn, plan CompactionPlan, summary string, summary_tokens int) []CompactionTurn = unsafe { nil }
	compact_stale_reasoning_210k            fn (msgs []CompactionMessage210k, cfg Compaction210kConfig) Compaction210kResult                      = unsafe { nil }
	compute_salted_namespace                fn (base_ns u64, cache_salt string) u64                                                               = unsafe { nil }
	count_unclosed_tool_calls_outside_code  fn (text string) (int, int)                                                                           = unsafe { nil }
	extract_deepconf_stats                  fn (token_logprobs []f32, think_end_idx int, window int) DeepConfStats                                = unsafe { nil }
	is_hollow_completion                    fn (content string, reasoning string, tool_calls int) (bool, string)                                  = unsafe { nil }
	plan_overflow_recovery                  fn (prompt_tokens int, requested_max_tokens int, model_max_seq_len int, min_reply_tokens int, auto_compact bool) OverflowRecoveryPlan = unsafe { nil }
	plan_watermark_compaction               fn (turns []CompactionTurn, model_max_seq_len int, page_size int, cfg WatermarkCompactionConfig) CompactionPlan = unsafe { nil }
	summarize_turns_fallback                fn (turns []CompactionTurn, start_idx int, end_idx int, max_chars int) string                         = unsafe { nil }
	clear_global_mask_cache                 fn ()                                                                                                 = unsafe { nil }
}
