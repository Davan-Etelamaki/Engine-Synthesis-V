// Pure L0 domain DTOs, enums, constants, and stateless stdlib-only helpers shared
// across KV, model, multimodal, storage, cognition, and server layers.
// Zero C/FFI declarations, #flag directives, OS/network/GPU imports, or upward deps.
module contracts

import math
import strings

// ============================================================================
// KV DTOs & Constants
// ============================================================================

pub struct HostKvPoolStats {
pub:
	resident_pages   int
	stored_pages     int
	used_host_bytes  u64
	max_host_bytes   u64
	puts             u64
	hits             u64
	misses           u64
	restores         u64
	h2d_bytes_copied u64
	gdsf_evictions   u64
}

pub const guest_mode_max_spill_bytes = u64(90) * 1024 * 1024
pub const guest_mode_side_request_max_tokens = 4096

pub struct WatermarkCompactionConfig {
pub mut:
	mode                  string = 'auto' // 'off', 'auto', 'manual'
	watermark_step_tokens int    = 2048
	trigger_ratio         f64    = 0.80
	target_ratio          f64    = 0.50
	keep_recent_turns     int    = 4
	keep_system_prefix    bool   = true
	min_tokens_to_compact int    = 4096
}

pub struct CompactionTurn {
pub:
	role    string
	content string
	tokens  int
	pinned  bool
}

pub struct CompactionPlan {
pub:
	should_compact            bool
	watermark_tokens          int
	drop_start_idx            int
	drop_end_idx              int
	kept_prefix_tokens        int
	kept_tail_tokens          int
	compacted_tokens          int
	kv_preserved_prefix_pages int
	reason                    string
}

pub struct PreparedCompactSummary {
pub:
	session_id       string
	watermark_tokens int
	summary          string
	summary_tokens   int
	prepared_at_ns   i64
	consumed         bool
}

pub enum OverflowRecoveryAction {
	ok
	clamped_max_tokens
	needs_compaction
	context_length_exceeded
}

pub struct OverflowRecoveryPlan {
pub:
	action               OverflowRecoveryAction
	effective_max_tokens int
	clamped_from         int
	remaining_room       int
	error_code           string
	error_message        string
	anthropic_hint       string
	llama_hint           string
}

pub struct CompactionMessage210k {
pub:
	role              string
	content           string
	reasoning_content string
	tool_calls        int
	tokens            int
	pinned            bool
}

pub struct Compaction210kConfig {
pub:
	max_context_tokens     int = 210000
	trigger_tokens         int = 168000
	target_tokens          int = 126000
	watermark_step_msgs    int = 8
	keep_recent_msgs       int = 4
	tool_output_max_chars  int = 3000
	tool_output_head_chars int = 1000
	tool_output_tail_chars int = 800
	chars_per_token        f64 = 3.5
	prior_watermark        int
}

pub struct Compaction210kResult {
pub:
	compacted               bool
	applied_watermark       int
	first_user_idx          int
	preserved_prefix_msgs   int
	compacted_reasoning_cnt int
	truncated_tool_cnt      int
	saved_chars             int
	estimated_tokens_before int
	estimated_tokens_after  int
	kv_prefix_retention_pct f64
	messages                []CompactionMessage210k
	reason                  string
}

pub struct DeepConfStats {
pub:
	pre_think_count     int
	pre_think_mean_lp   f64
	pre_think_mean_conf f64
	bottom10_window_lp  f64
	bottom10_conf       f64
	window_size         int
	window_count        int
}

pub struct EphemeralCacheStats {
pub:
	entries         int
	used_bytes      u64
	max_bytes       u64
	hits            u64
	misses          u64
	expired_erased  u64
	fenced_rejects  u64
	zdr_skips       u64
	crypto_erasures u64
	fenced_runs     int
}

pub struct SgfConfig {
pub mut:
	anchor_len              int = 4
	gist_cap                int = 16
	recalled_cap            int = 8
	bridge_len              int = 4
	window_len              int = 16
	rope_dim                int = 64
	rotary_dim              int // 0 => fallback to rope_dim (partial RoPE for Qwen3.8/Qwen4)
	rope_theta              f64  = 10000.0
	yarn_factor             f32  = 1.0
	is_full_attention_layer bool = true
	num_kv_groups           int  = 1
	min_gap                 f64  = 1.0
	heavy_mass_alpha        f64  = 0.5
	active_protect_beta     f64  = 1.0
	cross_topic_penalty     f64  = 2.0
	sharpness_mass_ratio    f64  = 4.0
	sharpness_age_gap       f64  = 16.0
	sharpness_blend         f64  = 0.35
	read_ema_decay          f64  = 0.25
	monopoly_share_limit    f32  = 0.65
	monopoly_steps          int  = 3
	surprisal_threshold     f64  = 1.5
	idf_weight              f64  = 0.5
	attn_weight             f64  = 0.35
	recency_weight          f64  = 0.15
}

pub struct GuestModeTriggerInput {
pub:
	prompt_tokens             int
	active_resident_tokens    int
	max_context_tokens        int
	side_request_max_tokens   int = guest_mode_side_request_max_tokens
	is_utility_route          bool
	has_explicit_guest_header bool
}

pub struct PinnedSysEntry {
pub:
	key       string
	page_ids  []int
	tokens    []u32
	gdn_slot  int
	phash     u64
	pinned_at u64
}

pub struct GreedyResponseParams {
pub:
	temperature     f32
	top_p           f32 = 1.0
	top_k           int
	min_p           f32
	rep_penalty     f32 = 1.0
	freq_penalty    f32
	pres_penalty    f32
	max_tokens      int
	seed            i64
	grammar_hash    u64
	model_fp_hash   u64
	stop_words_hash u64
	enable_thinking bool = true
	loop_passes     int  = 1
}

pub struct ResponseCacheEntry {
pub:
	key_hi        u64
	key_lo        u64
	prompt_tokens []u32
	output_tokens []u32
	finish_reason string
	inserted_tick u64
}

pub struct RadixImageSpan {
pub:
	start_pos  int
	num_tokens int
	grid_t     int
	grid_h     int
	grid_w     int
	img_hash   u64
	embeds_f16 []u16
	span_hash  u64
}

pub enum RecurrentTapeKind {
	conv_window
	delta_tape
	ssm_tape
}

pub struct RecurrentTapeFrame {
pub:
	kind    RecurrentTapeKind
	seq_pos int
	state   []f32
}

// ============================================================================
// Model DTOs, Enums & Constants
// ============================================================================

pub enum ArchFamily {
	qwen4_exp
	deepseek_v41
	hy4_flash
	nemotron_h
	lfm2_moe
	lfm3_omni
	gemma4
	glm53
	looped_attnres
	minicpm5
	flint
	sensenova_loop
	raon
	gigachat4
	kolibri
	gliner_decide
	laya
	mistral_large4
	mimo_vl
	embedding_gemma2
	kronecker_lstm
	nemochonk
	custom_plugin
}

pub struct RowSamplerSpec {
pub:
	temperature        f32
	top_k              int
	top_p              f32 = 1.0
	min_p              f32
	rep_penalty        f32 = 1.0
	freq_penalty       f32
	pres_penalty       f32
	history_tokens     []u32
	gen_history_tokens []u32
	rng_seed           u64
}

pub struct ForwardBatch {
pub:
	token_ids           []u32
	positions           []i32
	rope_positions      []i32
	seq_lens            []i32
	block_table         []i32
	slot_ids            []i32
	page_fp16_slots     []i32
	extra_tokens        int = 1
	sample_last_n       int
	is_prefill          bool
	staged_gdn          bool
	loop_passes         int
	temperature         f32 = 0.7
	top_k               int = 20
	top_p               f32 = 0.9
	min_p               f32
	rep_penalty         f32 = 1.05
	freq_penalty        f32
	pres_penalty        f32
	rng_seed            u64 = 1
	row_samplers        []RowSamplerSpec
	token_bitmask       []u32
	history_tokens      []u32
	gen_history_tokens  []u32
	logit_bias          map[int]f32
	want_logprobs       bool
	top_logprobs        int
	candidate_token_ids []u32
	row_prompt_has_cjk  []bool
	dry_run             bool
	use_cuda_graph      bool = true
	tree_parent_idx     []i32
	tree_mask           []u16
	image_spans         []ImageEmbedSpan
	verify_draft_tokens []i32
	dflash_active       bool = true
}

pub struct ModelTopLogprob {
pub:
	token_id u32
	logprob  f32
}

pub const dflash_max_batch = 8
pub const eg2_mrl_dims = [128, 256, 512, 768]

pub struct DFlashChainResult {
pub:
	tokens [][]u32
	probs  [][]f32
	sum_sq [][]f32
}

pub struct EphemeralUnitEdit {
pub:
	layer          int
	unit           int
	class_name     string
	scale_gate     f32 = 1.0
	mix_up_to_gate f32
	scale_down     f32 = 1.0
}

// ============================================================================
// Multimodal DTOs, Enums, Constants & Pure Helpers
// ============================================================================

pub const max_http_image_bytes = 32 * 1024 * 1024
pub const max_vision_pixels_cap = 1024 * 1024

pub enum VisionAttentionMode {
	causal
	bidirectional
}

pub enum AlphaCompositeMode {
	checkerboard_8x8
	solid_white
}

pub enum ImageGuardMode {
	upscale
	replace
	reject
}

pub struct EncodedImageTokens {
pub:
	embeds_f16         []u16 // [num_tokens * hidden_size] FP16
	num_tokens         int
	hidden_size        int
	grid_t             int = 1
	grid_h             int
	grid_w             int
	img_hash           u64
	embeddings         []f32   // optional legacy FP32 view
	deepstack_layers   []int   // ViT block indices tapped for DeepStack injection
	deepstack_features [][]u16 // per-tap [num_tokens * hidden_size] FP16 features
}

pub struct VisionModelConfig {
pub mut:
	depth                           int                 = 27
	hidden_size                     int                 = 1152
	num_heads                       int                 = 16
	head_dim                        int                 = 72
	intermediate_size               int                 = 4304
	patch_size                      int                 = 16
	temporal_patch_size             int                 = 2
	spatial_merge_size              int                 = 2
	num_position_embeddings         int                 = 2304
	out_hidden_size                 int                 = 2048
	rope_theta                      f32                 = 10000.0
	layernorm_eps                   f32                 = 1e-6
	vision_start_token_id           int                 = 248053
	vision_end_token_id             int                 = 248054
	image_token_id                  int                 = 248056
	image_break_token_id            int
	video_token_id                  int                 = 248057
	is_pixtral                      bool
	add_pre_mm_projector_layer_norm bool
	projector_gelu_tanh             bool
	min_pixels                      int                 = 65536
	max_pixels                      int                 = max_vision_pixels_cap
	max_tokens                      int                 // 0 = derive from max_pixels; >0 caps merged visual tokens per image
	attention_mode                  VisionAttentionMode = .bidirectional
	bypass_prefix_cache             bool
	image_mean                      [3]f32              = [f32(0.5), f32(0.5), f32(0.5)]!
	image_std                       [3]f32              = [f32(0.5), f32(0.5), f32(0.5)]!
	key_prefix                      string              = 'model.visual'
	deepstack_visual_indexes        []int
	alpha_mode                      AlphaCompositeMode  = .solid_white
}

pub struct ImageSpanMeta {
pub:
	start_pos       int
	num_tokens      int
	grid_t          int = 1
	grid_h          int
	grid_w          int
	img_hash        u64
	attn_mode       VisionAttentionMode = .bidirectional
	allow_split     bool
	bypass_kv_cache bool
}

pub struct DocExtractLimits {
pub:
	max_input_bytes        int = 16 * 1024 * 1024
	max_uncompressed_bytes int = 32 * 1024 * 1024
	max_zip_ratio          f64 = 100.0
	max_zip_entries        int = 1024
	max_pages              int = 200
}

pub struct ImageEvictionEntry {
pub:
	index      int
	img_hash   u64
	num_tokens int
	pinned     bool
}

pub struct LeaveOutPlan {
pub:
	kept_indices    []int
	evicted_indices []int
	kept_tokens     int
	evicted_tokens  int
}

pub struct SyntheticMediaSplit {
pub:
	tool_text                string
	user_attachment_role     string
	attachment_urls          []string
	attachment_bytes_charged int
	synthetic_user_split     bool
}

// Deterministic `leave_out` eviction: drops oldest images first (unpinned before pinned)
// until both `max_images` and `max_total_tokens` budgets are satisfied.
pub fn plan_leave_out_oldest_images(entries []ImageEvictionEntry, max_images int, max_total_tokens int) LeaveOutPlan {
	if entries.len == 0 {
		return LeaveOutPlan{}
	}
	mut kept := []bool{len: entries.len, init: true}
	mut kept_count := entries.len
	mut total_toks := 0
	for e in entries {
		if e.num_tokens > 0 {
			total_toks += e.num_tokens
		}
	}
	for {
		over_imgs := max_images > 0 && kept_count > max_images
		over_toks := max_total_tokens > 0 && total_toks > max_total_tokens
		if !over_imgs && !over_toks {
			break
		}
		if kept_count == 0 {
			break
		}
		mut victim := -1
		for i, e in entries {
			if kept[i] && !e.pinned {
				victim = i
				break
			}
		}
		if victim < 0 {
			for i := 0; i < entries.len; i++ {
				if kept[i] {
					victim = i
					break
				}
			}
		}
		if victim < 0 {
			break
		}
		kept[victim] = false
		kept_count--
		if entries[victim].num_tokens > 0 {
			total_toks -= entries[victim].num_tokens
		}
	}
	mut kept_indices := []int{cap: kept_count}
	mut evicted_indices := []int{cap: entries.len - kept_count}
	mut kept_toks := 0
	mut evicted_toks := 0
	for i, e in entries {
		if kept[i] {
			kept_indices << e.index
			if e.num_tokens > 0 {
				kept_toks += e.num_tokens
			}
		} else {
			evicted_indices << e.index
			if e.num_tokens > 0 {
				evicted_toks += e.num_tokens
			}
		}
	}
	return LeaveOutPlan{
		kept_indices:    kept_indices
		evicted_indices: evicted_indices
		kept_tokens:     kept_toks
		evicted_tokens:  evicted_toks
	}
}

// Visual attachments (images/video) are permitted only in `user` role messages.
pub fn validate_media_role(role string) ! {
	if role.trim_space().to_lower() != 'user' {
		return error('visual attachments are only permitted in user role, got: ${role}')
	}
}

// ============================================================================
// Storage DTOs & Enums
// ============================================================================

pub struct CsrGraphNodeSpec {
pub:
	id     int
	levels [][]int
}

pub struct LdgPartitionConfig {
pub:
	block_size_bytes  int = 4096
	node_record_bytes int = 64
	passes            int = 10
	balance_penalty   f64 = 1.0
}

pub struct BeamSearchConfig {
pub:
	top_k                 int = 5
	ef_search             int = 16
	batch_size            int = 8
	timeout_fallback_dist f64 = 1e9
	enforce_l2_norm       bool = true
}

pub enum SpillFormat {
	q4state
	bf16_kv
	cold_ckpt
	odirect_ephemeral
	cdc_archive
}

pub struct SessionSpillRecord {
pub:
	session_id        string
	model_fingerprint string
	token_ids         []u32
	block_hashes      []u64
	reconstructed     [][]u8
	dedup_hits        int
	format            SpillFormat = .q4state
}

// ============================================================================
// Cognition Consensus DTOs, Enums & Constants
// ============================================================================

pub const default_consensus_alpha = 0.5

pub struct ConsensusCluster {
pub:
	hash           u64
	normalized     string
	representative string
	count          int
	weight         f64
}

pub struct LexicalConsensusResult {
pub:
	sample_count       int
	cluster_count      int
	winning_text       string
	winning_count      int
	modal_dominance    f64
	normalized_entropy f64
	risk_score         f64
	uncertain          bool
	bandit_arm         int
	bandit_score       i32
	clusters           []ConsensusCluster
}

pub enum MbrMetric {
	f1
	rouge_l
}

pub struct MbrSelectionResult {
pub:
	selected_index    int
	selected_text     string
	metric            MbrMetric
	similarity_matrix [][]f64
	utility_scores    []f64
	best_utility      f64
	runner_up_utility f64
	consensus_gap     f64
}

pub struct CandidateSample {
pub:
	index          int
	text           string
	reasoning      string
	tool_calls     []ParsedToolCall
	finish_reason  string = 'stop'
	logprob_sum    f64
	deepconf_score f64
}

pub struct UnifiedConsensusConfig {
pub:
	metric               MbrMetric = .f1
	disable_stuck_quorum bool
	reject_hollow        bool = true
	min_quorum_agreement int  = 2
}

pub struct UnifiedConsensusResult {
pub:
	selected_index        int
	selected_text         string
	selected_tools        []ParsedToolCall
	resolution_path       string
	quorum_reached        bool
	quorum_bypassed       bool
	agreement_count       int
	rejected_hollow_count int
	mbr_utility           f64
	mbr_consensus_gap     f64
	canonical_fingerprint string
}

pub struct QuorumSample {
pub:
	index         int
	text          string
	tool_calls    []ParsedToolCall
	finish_reason string = 'stop'
	logprob_sum   f64
}

pub struct QuorumConsensusResult {
pub:
	selected_index        int
	selected_text         string
	selected_tools        []ParsedToolCall
	quorum_reached        bool
	agreement_count       int
	total_samples         int
	canonical_fingerprint string
}

pub struct PreSubmitAuditResult {
pub:
	passed   bool
	failures []string
}

pub struct GuardReceipt {
pub:
	ts_ms      i64
	guard      string
	action     string
	session_id string
	reason     string
	detail     string
}

pub struct LoopToolCall {
pub:
	name      string
	arguments string
}

pub struct LoopTurnMsg {
pub:
	role       string
	content    string
	tool_calls []LoopToolCall
}

pub struct LoopBreakerDecision {
pub:
	action      string // 'pass' | 'defer' | 'hardstop'
	sig         string
	reason      string
	nudge_count int
	jev_verdict string
	jev_score   f64
}

// ============================================================================
// Cognition Grammar, Jinja, Parser & Policy DTOs, Enums & Constants
// ============================================================================

pub const max_grammar_bytes = 65536
pub const max_schema_depth = 16
pub const max_schema_traversal_depth = 128
pub const max_schema_nodes = 16384
pub const max_regex_len = 4096
pub const max_ebnf_len = 8192

pub enum GrammarLimitErrorKind {
	none
	grammar_bytes_exceeded
	schema_depth_exceeded
	schema_traversal_depth_exceeded
	schema_nodes_exceeded
	regex_len_exceeded
	ebnf_len_exceeded
	unsupported_keyword
	external_ref_rejected
	cyclic_ref_rejected
	invalid_json_schema
}

pub struct GrammarLimits {
pub:
	max_bytes           int = max_grammar_bytes
	max_depth           int = max_schema_depth
	max_traversal_depth int = max_schema_traversal_depth
	max_nodes           int = max_schema_nodes
	max_regex           int = max_regex_len
	max_ebnf            int = max_ebnf_len
}

pub struct GrammarValidationError {
pub:
	kind    GrammarLimitErrorKind = .none
	code    string
	param   string
	message string
	limit   int
	actual  int
}

fn escape_envelope_str(s string) string {
	mut sb := strings.new_builder(s.len)
	for ch in s.bytes() {
		match ch {
			`"` { sb.write_string('\\"') }
			`\\` { sb.write_string('\\\\') }
			`\n` { sb.write_string('\\n') }
			`\r` { sb.write_string('\\r') }
			`\t` { sb.write_string('\\t') }
			else { sb.write_u8(ch) }
		}
	}
	return sb.str()
}

pub fn (e GrammarValidationError) format_error_envelope() string {
	code := escape_envelope_str(e.code)
	param := escape_envelope_str(e.param)
	msg := escape_envelope_str(e.message)
	return '{"error":{"type":"invalid_request_error","code":"${code}","param":"${param}","message":"${msg}"}}'
}

pub struct GrammarValidationResult {
pub:
	ok                  bool
	err                 GrammarValidationError
	nodes_visited       int
	max_semantic_depth  int
	max_traversal_depth int
}

pub struct LogprobSpan {
pub:
	field_path string
	start_byte int
	end_byte   int
	raw_value  string
}

pub enum TemplateSyntax {
	json
	qwen_xml
}

pub struct TemplateField {
pub:
	name        string
	field_type  string = 'string'
	const_value string
	required    bool
	nullable    bool
	enum_values []string
	min_length  int
	max_length  int = -1
	pattern     string
}

pub fn (f &TemplateField) is_const() bool {
	return f.field_type == 'const' || f.const_value.len > 0
}

pub struct ResponseTemplate {
pub:
	name           string
	prefix_literal string
	suffix_literal string
	fields         []TemplateField
	syntax         TemplateSyntax = .json
}

pub enum TagDispatchAction {
	none
	suppress_until_close
	activate_xml_tool
	activate_template
	activate_json_tool
	activate_gbnf
}

pub struct TagDispatchRule {
pub:
	open_tag           string
	close_tag          string
	action             TagDispatchAction
	requires_tool_call bool
}

pub struct JinjaRenderResult {
pub:
	text             string
	generation_spans [][]int
}

pub enum WireDialect {
	auto_detect
	qwen
	dsml
	ernie
	hy4
	atem_gemma
	pipe_tool
	ling32
	xtml
	muse
	mimo
	mistral
	xml_attr
	argkey
	channel_json
	pythonic
}

pub struct WireTranslationResult {
pub:
	dialect          WireDialect
	canonical_text   string
	sideband         []string
	translated_calls int
}

pub const default_max_consecutive_whitespaces = u16(12)
pub const default_max_json_array_length = u32(128)

pub struct JsonDegenerationGuardConfig {
pub:
	max_consecutive_whitespaces u16 = default_max_consecutive_whitespaces
	max_json_array_length       u32 = default_max_json_array_length
}

pub struct AddedTokenPattern {
pub:
	text     string
	token_id u32
	lstrip   bool
	rstrip   bool
}

pub struct GenerationalCacheBudget {
pub:
	total_bytes      u64
	entry_bytes      u64
	capacity         int
	max_load_entries int
	max_seed_entries int
}

pub struct SparseTermWeight {
pub:
	token_id int
	weight   f32
}

pub struct MultivectorSliceDesc {
pub:
	byte_offset int
	byte_len    int
	num_tokens  int
	token_dims  int
}

pub struct TextPrepConfig {
pub:
	query_template      string
	doc_template        string
	trim_whitespace     bool = true
	collapse_whitespace bool
}

pub struct DrySamplerConfig {
pub mut:
	multiplier        f32
	base              f32 = 1.75
	allowed_length    int = 2
	penalty_last_n    int = 256
	sequence_breakers []int
}

pub struct ResolvedLogitBias {
pub:
	token_id int
	bias     f32
}

pub struct LoopLatentConfig {
pub:
	share_base_kv     bool = true
	stage_window      int  = 256
	early_exit_margin f32  = 0.85
}

pub fn (cfg &LoopLatentConfig) should_reuse_base_kv(pass int) bool {
	return cfg.share_base_kv && pass > 0
}

pub struct LoopDecision {
pub:
	passes          int
	use_loop_cd     bool
	enable_thinking bool
}

pub enum ThinkingAction {
	continue_gen
	inject_soft_warn
	force_close_think
	loop_abort
}

pub struct ThinkingBudgetConfig {
pub:
	enable_thinking       bool = true
	budget_tokens         int
	effort                string
	think_temperature     f32 = -1.0
	answer_temperature    f32 = -1.0
	auto_think_landing    bool
	answer_reserve_tokens int
}

pub struct SamplerParams {
pub mut:
	temperature        f32 = 0.8
	top_p              f32 = 0.8
	top_k              int = 40
	min_p              f32 = 0.05
	repetition_penalty f32 = 1.0
	presence_penalty   f32
	frequency_penalty  f32
	seed               i64 = -1
	max_tokens         int = 32768
	stop               []string
}

pub struct ModelCardSamplingProfile {
pub:
	family         string
	params         SamplerParams
	dry            DrySamplerConfig
	penalty_last_n int = 64
}

// ============================================================================
// Pure Stateless Cognition Helpers (Stdlib-Only)
// ============================================================================

pub fn normalize_sampler_params(p SamplerParams) SamplerParams {
	mut out := p
	if math.is_nan(f64(out.temperature)) || math.is_inf(f64(out.temperature), 0) {
		out.temperature = 0.8
	} else if out.temperature < 0.0 {
		out.temperature = 0.0
	}
	if math.is_nan(f64(out.top_p)) || math.is_inf(f64(out.top_p), 0) || out.top_p <= 0.0
		|| out.top_p > 1.0 {
		out.top_p = 1.0
	}
	if out.top_k < 0 {
		out.top_k = 0
	}
	if math.is_nan(f64(out.min_p)) || math.is_inf(f64(out.min_p), 0) || out.min_p < 0.0 {
		out.min_p = 0.0
	}
	if out.min_p > 1.0 {
		out.min_p = 1.0
	}
	if math.is_nan(f64(out.repetition_penalty)) || math.is_inf(f64(out.repetition_penalty), 0)
		|| out.repetition_penalty <= 0.0 {
		out.repetition_penalty = 1.0
	}
	if math.is_nan(f64(out.presence_penalty)) || math.is_inf(f64(out.presence_penalty), 0) {
		out.presence_penalty = 0.0
	}
	if math.is_nan(f64(out.frequency_penalty)) || math.is_inf(f64(out.frequency_penalty), 0) {
		out.frequency_penalty = 0.0
	}
	if out.max_tokens <= 0 {
		out.max_tokens = 1
	}
	return out
}

pub fn effective_answer_token_limit(max_tokens int, think_tokens_used int) int {
	if max_tokens <= 0 {
		return 0
	}
	used := if think_tokens_used > 0 { think_tokens_used } else { 0 }
	rem := max_tokens - used
	return if rem > 0 { rem } else { 0 }
}

pub fn verify_rejected_optimizations_off(answer_temp f32, draft_confidence_env string) bool {
	temp_ok := answer_temp < f32(0.0) || math.abs(f64(answer_temp) - 1.0) < 1e-6
	draft_conf_off := draft_confidence_env.trim_space().len == 0
	return temp_ok && draft_conf_off
}

pub fn effort_to_budget_tokens(effort string) (int, bool) {
	match effort.trim_space().to_lower() {
		'none', 'off', 'disabled' { return 0, true }
		'minimal' { return 256, true }
		'low' { return 1024, true }
		'medium', 'med' { return 4096, true }
		'high' { return 12288, true }
		'xhigh', 'max', 'maximum' { return 32768, true }
		'auto', 'adaptive' { return 2048, true }
		else { return -1, false }
	}
}

pub fn model_card_default_sampling(model_name string) ModelCardSamplingProfile {
	low := model_name.to_lower()
	if low.contains('qwen4') || low.contains('qwen3') || low.contains('qwen') {
		return ModelCardSamplingProfile{
			family:         'qwen'
			params:         SamplerParams{
				temperature:        0.6
				top_p:              0.95
				top_k:              20
				min_p:              0.0
				repetition_penalty: 1.0
				presence_penalty:   0.0
				frequency_penalty:  0.0
				max_tokens:         4096
			}
			dry:            DrySamplerConfig{
				multiplier:     0.0
				base:           1.75
				allowed_length: 2
				penalty_last_n: 256
			}
			penalty_last_n: 64
		}
	}
	if low.contains('deepseek') || low.contains('dsv4') {
		return ModelCardSamplingProfile{
			family:         'deepseek'
			params:         SamplerParams{
				temperature:        0.6
				top_p:              0.95
				top_k:              0
				min_p:              0.0
				repetition_penalty: 1.0
				max_tokens:         4096
			}
			dry:            DrySamplerConfig{
				multiplier:     0.0
				base:           1.75
				allowed_length: 2
				penalty_last_n: 256
			}
			penalty_last_n: 64
		}
	}
	if low.contains('gemma') {
		return ModelCardSamplingProfile{
			family:         'gemma'
			params:         SamplerParams{
				temperature:        1.0
				top_p:              0.95
				top_k:              64
				min_p:              0.0
				repetition_penalty: 1.0
				max_tokens:         4096
			}
			dry:            DrySamplerConfig{
				multiplier:     0.0
				base:           1.75
				allowed_length: 2
				penalty_last_n: 256
			}
			penalty_last_n: 64
		}
	}
	if low.contains('mistral') {
		return ModelCardSamplingProfile{
			family:         'mistral'
			params:         SamplerParams{
				temperature:        0.7
				top_p:              0.9
				top_k:              0
				min_p:              0.05
				repetition_penalty: 1.0
				max_tokens:         4096
			}
			dry:            DrySamplerConfig{
				multiplier:     0.0
				base:           1.75
				allowed_length: 2
				penalty_last_n: 256
			}
			penalty_last_n: 64
		}
	}
	return ModelCardSamplingProfile{
		family:         'default'
		params:         SamplerParams{}
		dry:            DrySamplerConfig{
			multiplier:     0.0
			base:           1.75
			allowed_length: 2
			penalty_last_n: 256
		}
		penalty_last_n: 64
	}
}

pub fn resolve_effective_sampling(req SamplerParams, req_has_temp bool, req_has_top_p bool, req_has_top_k bool, req_has_min_p bool, model_name string, force_sampling bool, forced SamplerParams) SamplerParams {
	if force_sampling {
		return normalize_sampler_params(forced)
	}
	prof := model_card_default_sampling(model_name)
	mut out := prof.params
	if req_has_temp {
		out.temperature = req.temperature
	}
	if req_has_top_p {
		out.top_p = req.top_p
	}
	if req_has_top_k {
		out.top_k = req.top_k
	}
	if req_has_min_p {
		out.min_p = req.min_p
	}
	out.repetition_penalty = req.repetition_penalty
	out.presence_penalty = req.presence_penalty
	out.frequency_penalty = req.frequency_penalty
	out.seed = req.seed
	if req.max_tokens > 0 {
		out.max_tokens = req.max_tokens
	}
	out.stop = req.stop.clone()
	return normalize_sampler_params(out)
}

fn is_ascii_digit_dto(b u8) bool {
	return b >= `0` && b <= `9`
}

fn is_ascii_lower_dto(b u8) bool {
	return b >= `a` && b <= `z`
}

fn is_ascii_letter_dto(ch u8) bool {
	return (ch >= `a` && ch <= `z`) || (ch >= `A` && ch <= `Z`)
}

fn is_json_hex_digit_dto(ch u8) bool {
	return (ch >= `0` && ch <= `9`) || (ch >= `a` && ch <= `f`) || (ch >= `A` && ch <= `F`)
}

fn is_valid_call_id_tail_dto(tail string, min_digits int) bool {
	if tail.len == 0 {
		return false
	}
	mut digits := 0
	for i := 0; i < tail.len; i++ {
		ch := tail[i]
		if is_ascii_digit_dto(ch) {
			digits++
		} else if !((ch >= `a` && ch <= `z`) || (ch >= `A` && ch <= `Z`) || ch == `_` || ch == `-`) {
			return false
		}
	}
	return digits >= min_digits
}

fn find_bled_call_id_marker_dto(name string) int {
	if idx := name.index('call_chatcmpl-') {
		if is_valid_call_id_tail_dto(name[idx + 14..], 1) {
			return idx
		}
	}
	for i := 0; i + 7 <= name.len; i++ {
		if name[i] != `c` {
			continue
		}
		mut j := i + 1
		for j < name.len && is_ascii_digit_dto(name[j]) {
			j++
		}
		if j - (i + 1) >= 6 {
			if j == name.len {
				return i
			}
			if name[j] == `_` && j + 1 < name.len {
				mut k := j + 1
				for k < name.len && is_ascii_digit_dto(name[k]) {
					k++
				}
				if k == name.len {
					return i
				}
			}
		}
	}
	if idx := name.index('call_') {
		tail := name[idx + 5..]
		if tail.len >= 3 && is_valid_call_id_tail_dto(tail, 1) {
			return idx
		}
	}
	return -1
}

fn is_valid_generic_call_id_token_dto(tok string, has_sep bool) bool {
	if tok.len < 4 || tok.len > 24 {
		return false
	}
	mut digits := 0
	mut first_digit := -1
	for i := 0; i < tok.len; i++ {
		ch := tok[i]
		if is_ascii_digit_dto(ch) {
			if first_digit < 0 {
				first_digit = i
			}
			digits++
		} else if !((ch >= `a` && ch <= `z`) || (ch >= `A` && ch <= `Z`) || ch == `_` || ch == `-`) {
			return false
		}
	}
	if digits < 1 {
		return false
	}
	if !has_sep && first_digit > 4 {
		return false
	}
	return true
}

// Split a canonical tool name and generated call-ID suffix when a model drops `[CALL_ID]`.
pub fn split_bled_call_id_suffix(raw_name string, known_names []string) (string, string) {
	name := raw_name.trim_space()
	if name.len == 0 || known_names.len == 0 {
		return name, ''
	}
	for known in known_names {
		if known == name {
			return name, ''
		}
	}
	marker_idx := find_bled_call_id_marker_dto(name)
	if marker_idx > 0 {
		prefix := name[..marker_idx]
		mut best := ''
		for known in known_names {
			if known.len == 0 || !prefix.starts_with(known) || known.len <= best.len {
				continue
			}
			glue := prefix[known.len..]
			if glue.len == 0 {
				best = known
				continue
			}
			if glue.len <= 12 && glue[0] in [`_`, `-`, `.`, ` `] {
				best = known
				continue
			}
			if glue.len <= 4 {
				mut all_lower := true
				for gi := 0; gi < glue.len; gi++ {
					if !is_ascii_lower_dto(glue[gi]) {
						all_lower = false
						break
					}
				}
				if all_lower {
					best = known
				}
			}
		}
		if best.len > 0 {
			return best, name[marker_idx..]
		}
	}
	mut best_tool := ''
	for known in known_names {
		if known.len == 0 || !name.starts_with(known) || known.len <= best_tool.len {
			continue
		}
		rem := name[known.len..]
		if rem.len == 0 {
			continue
		}
		has_sep := rem[0] in [`_`, `-`, `:`, `/`]
		tok := if has_sep { rem[1..] } else { rem }
		if is_valid_generic_call_id_token_dto(tok, has_sep) {
			best_tool = known
		}
	}
	if best_tool.len > 0 {
		rem := name[best_tool.len..]
		tok := if rem[0] in [`_`, `-`, `:`, `/`] { rem[1..] } else { rem }
		return best_tool, tok
	}
	return name, ''
}

fn looks_like_latex_cmd_dto(s string, slash_idx int) bool {
	if slash_idx + 1 >= s.len {
		return false
	}
	ch := s[slash_idx + 1]
	if ch == `f` || ch == `t` || ch == `b` || ch == `r` || ch == `n` {
		rest := s[slash_idx + 1..]
		for cmd in ['frac', 'forall', 'text', 'times', 'theta', 'tau', 'to', 'triangle', 'beta',
			'begin', 'bar', 'binom', 'boxed', 'big', 'right', 'rightarrow', 'Rightarrow', 'rho',
			'neq', 'nabla', 'nu', 'not', 'natural'] {
			if rest.starts_with(cmd) {
				after := slash_idx + 1 + cmd.len
				if after >= s.len || !is_ascii_letter_dto(s[after]) {
					return true
				}
			}
		}
		return false
	}
	if ch == `"` || ch == `\\` || ch == `/` {
		return false
	}
	if ch == `u` {
		if slash_idx + 5 < s.len && is_json_hex_digit_dto(s[slash_idx + 2])
			&& is_json_hex_digit_dto(s[slash_idx + 3]) && is_json_hex_digit_dto(s[slash_idx + 4])
			&& is_json_hex_digit_dto(s[slash_idx + 5]) {
			return false
		}
		return true
	}
	return true
}

// Repair unescaped LaTeX backslashes inside JSON string literals so math responses parse as valid RFC 8259 JSON.
pub fn repair_latex_json_escapes(raw string) string {
	mut sb := strings.new_builder(raw.len + 16)
	mut in_str := false
	mut i := 0
	for i < raw.len {
		ch := raw[i]
		if !in_str {
			sb.write_u8(ch)
			if ch == `"` {
				in_str = true
			}
			i++
			continue
		}
		if ch == `"` {
			in_str = false
			sb.write_u8(ch)
			i++
			continue
		}
		if ch == `\\` {
			if i + 1 < raw.len && raw[i + 1] == `\\` {
				sb.write_string('\\\\')
				i += 2
				continue
			}
			if looks_like_latex_cmd_dto(raw, i) {
				sb.write_string('\\\\')
				i++
				continue
			}
			sb.write_u8(`\\`)
			if i + 1 < raw.len {
				sb.write_u8(raw[i + 1])
				i += 2
			} else {
				i++
			}
			continue
		}
		sb.write_u8(ch)
		i++
	}
	return sb.str()
}
