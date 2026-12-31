// Shared pure DTOs, runtime state descriptors, observer interface, explicit
// env-free config structs, and bounded async pinned rings for Qwen4/NemoChonk.
module infra

import contracts
import cuda
import kv.core

pub enum LayerKind {
	gated_delta_net
	qsa_full_attention
}

pub struct LayerSpec {
pub:
	idx         int
	kind        LayerKind
	has_qsa     bool
	has_moe     bool
	has_hc_mix  bool
	has_ple     bool
	post_slot_b bool
}

pub struct LinearTensor {
pub:
	w                 voidptr
	sc                voidptr
	suh               voidptr
	svh               voidptr
	is_exl3           bool
	bpw               int = 4
	cb                int
	global_sc         f32 = 1.0
	out_dim           int
	exlr8_layout      int
	exlr8_mixed_ids   voidptr
	exlr8_mixed_units int
	exlr8_mixed_axis  int
}

pub struct LayerRuntimeWeights {
pub:
	idx                  int
	kind                 LayerKind
	in_norm_w            voidptr
	post_norm_w          voidptr
	q_proj               voidptr
	q_scales             voidptr
	q_suh                voidptr
	q_svh                voidptr
	q_out_dim            int
	k_proj               voidptr
	k_scales             voidptr
	k_suh                voidptr
	k_svh                voidptr
	v_proj               voidptr
	v_scales             voidptr
	v_suh                voidptr
	v_svh                voidptr
	o_proj               voidptr
	o_scales             voidptr
	o_suh                voidptr
	o_svh                voidptr
	q_norm_w             voidptr
	k_norm_w             voidptr
	idx_q_proj           voidptr
	idx_k_proj           voidptr
	idx_qk_lin           LinearTensor
	idx_q_norm_w         voidptr
	idx_k_norm_w         voidptr
	gdn_qkvz             voidptr
	gdn_scales           voidptr
	gdn_suh              voidptr
	gdn_svh              voidptr
	gdn_conv_w           voidptr
	gdn_conv_b           voidptr
	gdn_dt_bias          voidptr
	gdn_a_log            voidptr
	gdn_norm_w           voidptr
	gdn_out              voidptr
	gdn_out_scales       voidptr
	gdn_out_suh          voidptr
	gdn_out_svh          voidptr
	moe_router           voidptr
	moe_experts          voidptr
	shared_gate          voidptr
	shared_up            voidptr
	shared_down          voidptr
	shared_expert_gate_w voidptr
	sg_suh               voidptr
	sg_svh               voidptr
	su_suh               voidptr
	su_svh               voidptr
	sd_suh               voidptr
	sd_svh               voidptr
	hc_proj_h            voidptr
	hc_upx_h             voidptr
	hc_w_h               voidptr
	attn_hc_norm_w       voidptr
	attn_hc_down_w       voidptr
	attn_hc_up_w         voidptr
	attn_hc_inject_w     voidptr
	mlp_hc_norm_w        voidptr
	mlp_hc_down_w        voidptr
	mlp_hc_up_w          voidptr
	mlp_hc_inject_w      voidptr
	ple_key_proj_w       voidptr
	ple_value_proj_w     voidptr
	ple_norm_key_w       voidptr
	ple_norm_query_w     voidptr
	ple_norm_conv_w      voidptr
	ple_conv1d_w         voidptr
	q_lin                LinearTensor
	k_lin                LinearTensor
	v_lin                LinearTensor
	o_lin                LinearTensor
	sg_lin               LinearTensor
	su_lin               LinearTensor
	sd_lin               LinearTensor
	gdn_lin              LinearTensor
	gdn_z_lin            LinearTensor
	gdn_a_lin            LinearTensor
	gdn_b_lin            LinearTensor
	gdn_out_lin          LinearTensor
	d_gate_trellis       &voidptr = unsafe { nil }
	d_gate_suh           &voidptr = unsafe { nil }
	d_gate_svh           &voidptr = unsafe { nil }
	d_up_trellis         &voidptr = unsafe { nil }
	d_up_suh             &voidptr = unsafe { nil }
	d_up_svh             &voidptr = unsafe { nil }
	d_down_trellis       &voidptr = unsafe { nil }
	d_down_suh           &voidptr = unsafe { nil }
	d_down_svh           &voidptr = unsafe { nil }
	d_gate_bpw           &u8      = unsafe { nil }
	d_up_bpw             &u8      = unsafe { nil }
	d_down_bpw           &u8      = unsafe { nil }
	expert_bpw           int      = 4
	expert_gate_up_bpw   int      = 4
	expert_down_bpw      int      = 4
	routed_gate_up_bpw   int      = 4
	routed_down_bpw      int      = 4
	gu_bpw_234           bool
	dn_bpw_234           bool
	routed_gu_bpw_234    bool
	routed_dn_bpw_234    bool
	expert_cb            int = 2
	shared_expert_folded bool
	use_exl3             bool
	bpw                  int = 4
	codebook_id          int = 1
	global_sc            f32 = 1.0
pub mut:
	attn_hc_down_i8    &i8 = unsafe { nil }
	attn_hc_down_sc    voidptr
	attn_hc_up_i8      &i8 = unsafe { nil }
	attn_hc_up_sc      voidptr
	attn_hc_inject_i8  &i8 = unsafe { nil }
	attn_hc_inject_sc  voidptr
	attn_hc_down_i4    &u8 = unsafe { nil }
	attn_hc_down_i4_sc voidptr
	attn_hc_up_i4      &u8 = unsafe { nil }
	attn_hc_up_i4_sc   voidptr
	mlp_hc_down_i8     &i8 = unsafe { nil }
	mlp_hc_down_sc     voidptr
	mlp_hc_up_i8       &i8 = unsafe { nil }
	mlp_hc_up_sc       voidptr
	mlp_hc_inject_i8   &i8 = unsafe { nil }
	mlp_hc_inject_sc   voidptr
	mlp_hc_down_i4     &u8 = unsafe { nil }
	mlp_hc_down_i4_sc  voidptr
	mlp_hc_up_i4       &u8 = unsafe { nil }
	mlp_hc_up_i4_sc    voidptr
}

pub struct HyperConnectionSlots {
pub mut:
	post_a      voidptr
	post_b      voidptr
	dots        voidptr
	post_a_f32  &f32 = unsafe { nil }
	post_b_f32  &f32 = unsafe { nil }
	dots_f32    &f32 = unsafe { nil }
	streams_f32 &f32 = unsafe { nil }
	last_offset int
	proj_m      int = 4
}

pub const gdn_max_verify_steps = 8
pub const gdn_proj_keep_max_rows = 1024

pub struct GdnRuntimeBuffers {
pub mut:
	base_conv_state        voidptr
	base_ssm_state         voidptr
	base_ssm_bytes         u64
	stage_conv_state       voidptr
	stage_ssm_state        voidptr
	verify_conv_ring       voidptr
	verify_ssm_ring        voidptr
	verify_ring_base       voidptr
	verify_ring_bytes      u64
	verify_ckpt_active     bool
	proj_keep_base         voidptr
	proj_keep_bytes        u64
	proj_keep_cap_rows     int
	proj_keep_qkv          voidptr
	proj_keep_a            voidptr
	proj_keep_b            voidptr
	proj_keep_conv_hist    voidptr
	proj_keep_qkv_stride   u64
	proj_keep_ab_stride    u64
	proj_keep_conv_stride  u64
	proj_keep_active       bool
	proj_keep_aux_pending  bool
	deltalog_base          voidptr
	deltalog_bytes         u64
	deltalog_slots         int
	deltalog_window        int
	deltalog_k             voidptr
	deltalog_delta         voidptr
	deltalog_g             voidptr
	deltalog_conv_ring     voidptr
	d_log_len              &i32 = unsafe { nil }
	host_log_len           []int
	deltalog_verify_active bool
	d_parent_idx           &i32 = unsafe { nil }
	d_tree_mask            &u16 = unsafe { nil }
	d_accept_path          &i32 = unsafe { nil }
	ssm_i8_base            voidptr
	ssm_i8_bytes           u64
	ssm_i8_slots           int
	base_ssm_i8            &i8  = unsafe { nil }
	base_ssm_scales        &f32 = unsafe { nil }
	base_ssm_err_i4        &u8  = unsafe { nil }
	stage_ssm_i8           &i8  = unsafe { nil }
	stage_ssm_scales       &f32 = unsafe { nil }
	stage_ssm_err_i4       &u8  = unsafe { nil }
	slot_gdn_is_i8         []bool
	slot_gdn_is_ef         []bool
	ssm_fp8s_base          voidptr
	ssm_fp8s_bytes         u64
	ssm_fp8s_slots         int
	base_ssm_fp8s          voidptr
	base_ssm_fp8s_scales   voidptr
	stage_ssm_fp8s         voidptr
	stage_ssm_fp8s_scales  voidptr
	slot_gdn_is_fp8s       []bool
	a_log_f32              voidptr
	dt_bias_f32            voidptr
	d_sr_k                 voidptr
	d_sr_v                 voidptr
	d_sr_alpha             voidptr
	d_sr_beta              voidptr
	sr_cap_anchors         int
	sr_layers              int
	sr_slots               int
	sr_kh                  int
	sr_vh                  int
	sr_dk                  int
	sr_dv                  int
	sr_slot_anchors        []int
	sr_layer_anchors       []int
}

pub struct KvRuntimeBuffers {
pub mut:
	k_nvfp4                       voidptr
	k_scales_e4m3                 voidptr
	k_mean_fp16                   voidptr
	v_nvfp4                       voidptr
	v_scales_e4m3                 voidptr
	sealkv_fp16                   voidptr
	qsa_k_pooled                  voidptr
	qsa_topk_indices              &i32 = unsafe { nil }
	page_fp16_slot                &i32 = unsafe { nil }
	fp16_ring                     []i32
	hydragen_active               bool
	hydragen_shared_pages         int
	hydragen_shared_len           int
	hydragen_seq_lens             []int
	hydragen_scratch              voidptr
	hydragen_scratch_cap          u64
	fp16_slab                     []i32
	fp16_slab_pos                 int
	d_seal_ids                    &i32 = unsafe { nil }
	mirror_pending                bool
	mirror_page                   int = -1
	mirror_phys                   int = -1
	mirror_slot                   int = -1
	mirror_pending_pages          []int
	mirror_pending_phys           []int
	mirror_pending_slots          []int
	d_positions                   &i32 = unsafe { nil }
	d_rope_positions              &i32 = unsafe { nil }
	d_seqlens                     &i32 = unsafe { nil }
	d_block_table                 &i32 = unsafe { nil }
	d_slots                       &i32 = unsafe { nil }
	last_md_bsz                   int
	last_bt_hash                  u64
	last_slot_hash                u64
	last_bt_dst_ptr               u64
	max_blocks                    int = 4096
	qsa_cr                        int = 16
	qsa_topk                      int = 64
	kv_num_layers                 int = 1
	layer_k_stride                u64
	layer_ks_stride               u64
	layer_km_stride               u64
	layer_v_stride                u64
	layer_vs_stride               u64
	layer_qsa_stride              u64
	layer_sk_stride               u64
	photon_k_coarse               voidptr
	photon_v_coarse               voidptr
	photon_coarse_cap             u64
	photon_coarse_stride          u64
	photon_coarse_len             []int
	photon_owner_slot             int = -1
	flat_kv_k_buf                 voidptr
	flat_kv_v_buf                 voidptr
	flat_kv_cap                   u64
	d_uniprefill_scores           &f32 = unsafe { nil }
	uniprefill_scores_cap         u64
	mrope_pos_t                   &i32 = unsafe { nil }
	mrope_pos_h                   &i32 = unsafe { nil }
	mrope_pos_w                   &i32 = unsafe { nil }
	mrope_cap                     u64
	mrope_active                  bool
	rope_pos_active               bool
	qsa_pooled_valid              []bool
	qsa_batch_valid               bool = true
	qsa_idx_k_blocks              voidptr
	qsa_idx_scores                &f32 = unsafe { nil }
	qsa_idx_recency               &i32 = unsafe { nil }
	qsa_idx_cap                   u64
	qsa_idx_max_blocks            int
	specache_codes_2bit           &u8 = unsafe { nil }
	specache_scale_zero           voidptr
	specache_scores               &f32 = unsafe { nil }
	specache_cap_pages            int
	photon_fine_k_ring            voidptr
	photon_fine_v_ring            voidptr
	photon_fine_cap               u64
	photon_fine_layer_stride      u64
	photon_tail_cap               int
	photon_lse_total              &f32 = unsafe { nil }
	photon_lse_cap                u64
	photon_lse_layer_stride       u64
	photon_log_m_eff              &f32 = unsafe { nil }
	photon_log_m_eff_cap          u64
	photon_log_m_eff_stride       u64
	photon_log_m_eff_valid_chunks []int
	pillar_ema_scores             &f32 = unsafe { nil }
	pillar_topk_pages             &i32 = unsafe { nil }
	pillar_cap_pages              int
	srh_head_scores               &f32 = unsafe { nil }
	srh_cap                       int
}

pub struct AsyncAttnState {
pub mut:
	buf_base      voidptr
	buf_bytes     u64
	max_slots     int
	num_qsa       int
	hidden_dim    int
	ev            []cuda.Event
	ev_armed      []bool
	parity        []int
	valid         []bool
	aux_in_flight bool
}

pub struct ActivationScratch {
pub mut:
	hidden               voidptr
	residual             voidptr
	normed               voidptr
	q_buf                voidptr
	k_buf                voidptr
	v_buf                voidptr
	attn_out             voidptr
	gate_buf             voidptr
	up_buf               voidptr
	moe_out              voidptr
	router_logits        voidptr
	work_x               voidptr
	logits_f16           voidptr
	logits               &f32 = unsafe { nil }
	d_out_tokens         &i32 = unsafe { nil }
	d_token_ids          &i32 = unsafe { nil }
	d_out_logprob        &f32 = unsafe { nil }
	embed_w              voidptr
	lm_head_w            voidptr
	lm_head_sc           voidptr
	lm_head_suh          voidptr
	lm_head_svh          voidptr
	lm_head_exl3         bool
	lm_head_bpw          int = 6
	lm_head_cb           int
	lm_head_gsc          f32 = 1.0
	lm_head_screen_hi    &u8 = unsafe { nil }
	lm_head_screen_sc    voidptr
	lm_head_screen_w     voidptr
	lm_head_screen_tried bool
	final_norm_w         voidptr
	final_hc_norm_w      voidptr
	final_hc_down_w      voidptr
	final_hc_up_w        voidptr
	final_hc_down_i8     &i8 = unsafe { nil }
	final_hc_down_sc     voidptr
	final_hc_up_i8       &i8 = unsafe { nil }
	final_hc_up_sc       voidptr
	moe_scratch          voidptr
	d_expert_ids         &i32 = unsafe { nil }
	d_expert_weights     &f32 = unsafe { nil }
	d_shared_gate        &f32 = unsafe { nil }
	shared_inter_buf     voidptr
	shared_out_buf       voidptr
	gdn_a_buf            voidptr
	gdn_b_buf            voidptr
	last_prefill_rows    int
}

pub struct LoraPassOverlay {
pub:
	pass_idx int
	active   bool
	rank     int
	alpha    f32 = 1.0
pub mut:
	a_ptrs map[string]voidptr
	b_ptrs map[string]voidptr
}

pub struct LoopPassState {
pub mut:
	configured_passes int = 1
	current_pass      int
	force_coda_only   bool
	overlays          []LoraPassOverlay
}

pub struct MtpHeadDesc {
pub mut:
	active                 bool
	num_heads              int = 1
	proj_w                 voidptr
	norm_w                 voidptr
	lm_head_w              voidptr
	next_hidden            voidptr
	logits_buf             &f32 = unsafe { nil }
	draft_tok_buf          &i32 = unsafe { nil }
	pre_fc_norm_hidden_w   voidptr
	pre_fc_norm_hidden_len int
	normed_streams_f16     voidptr
	pre_fc_norm_embed_w    voidptr
	fc_hidden_lin          LinearTensor
	fc_embed_lin           LinearTensor
	mixer_hc_norm_w        voidptr
	mixer_hc_down_w        voidptr
	mixer_hc_up_w          voidptr
	mixer_hc_down_i8       &i8 = unsafe { nil }
	mixer_hc_down_sc       voidptr
	mixer_hc_up_i8         &i8 = unsafe { nil }
	mixer_hc_up_sc         voidptr
	layer0                 LayerRuntimeWeights
	streams_f32            &f32 = unsafe { nil }
	tok_emb_buf            voidptr
	ones_f32               &f32 = unsafe { nil }
	d_tok_buf              &i32 = unsafe { nil }
	kv_layer_idx           int
	kv_len                 []int
	last_draft_steps       []int
	prev_trunk_streams     []voidptr
	max_kv_slots           int
	max_kv_slots_per_slot  []int
	step_graph             cuda.Graph
	step_exec              cuda.GraphExec
	step_graph_captured    bool
	step_graph_draft32k    bool
	step_graph_key         string
	step_graph_pin_held    bool
	step_graph_pin_stream  cuda.Stream
	draft_lm32k_w_i8       &i8 = unsafe { nil }
	draft_lm32k_sc_f16     voidptr
	draft_lm32k_ids        &i32 = unsafe { nil }
	draft_lm32k_n          int
	draft_lm32k_lm_w       voidptr
	draft_lm32k_tried      bool
	supp_ids_host          [][]i32
	supp_ids_set           []map[i32]bool
	d_supp_ids             []&i32
	supp_dirty             []bool
	d_supp_blocks_active   &i32 = unsafe { nil }
	d_num_supp_blocks      &i32 = unsafe { nil }
	supp_active_slot       int  = -1
	supp_active_count      int  = -1
}

pub struct PleRuntimeState {
pub mut:
	loaded                   bool
	gpu_ready                bool
	layer_idx                int = -1
	key_proj_f16             []u16
	val_proj_f16             []u16
	norm_key_f16             []u16
	norm_qry_f16             []u16
	norm_cnv_f16             []u16
	conv1d_f16               []u16
	slot_id_hist             map[int][]i64
	slot_conv_st             map[int][]f32
	conv_state_dev           &f32 = unsafe { nil }
	conv_state_slots         int
	stage_conv_state_dev     []voidptr
	stage_conv_bytes         []u64
	saved_slot_hist          [][]i64
	saved_slot_has_hist      []bool
	saved_slot_conv_st       [][]f32
	saved_slot_has_conv      []bool
	saved_slot_conv_valid    []bool
	emb_f16_dev              voidptr
	emb_f16_cap              u64
	emb_bf16_dev             voidptr
	emb_bf16_cap             u64
	table_bf16_dev           voidptr
	d_head_offsets           &i64 = unsafe { nil }
	d_head_vocab_sizes       &i64 = unsafe { nil }
	d_layer_multipliers      &i64 = unsafe { nil }
	d_slot_tok_hist          &i32 = unsafe { nil }
	gpu_table_ready          bool
	ple_host_pinned          voidptr
	ple_host_cap             u64
	ple_dma_in_flight        bool
	ple_dma_slot_ev          [2]cuda.Event
	ple_dma_slot_in_flight   [2]bool
	ple_dma_next_slot        int
	cast_done_ev             cuda.Event
	cast_done_armed          bool
	pending_prefill_active   bool
	pending_prefill_raw_bf16 bool
	pending_prefill_host     voidptr
	pending_prefill_dma_slot int
	pending_prefill_bytes    u64
	pending_prefill_elems    i64
	pending_prefill_rids     []i64
	pending_prefill_threads  []thread
	last_tree_toks           []u32
	scratch_hist             []i64
	scratch_row_ids          []i64
}

pub type ImageEmbedSpan = contracts.ImageEmbedSpan

pub type RowSamplerSpec = contracts.RowSamplerSpec

pub type ForwardBatch = contracts.ForwardBatch

pub type ModelTopLogprob = contracts.ModelTopLogprob

pub struct ForwardResult {
pub:
	next_tokens             []i32
	logprobs                []f32
	top_logprobs            [][]ModelTopLogprob
	candidate_logits        []f32
	batch_candidate_logits  [][]f32
	leviathan_used          bool
	leviathan_accepted      int
	leviathan_bonus         i32
	layers_executed         int
	gdn_steps               int
	qsa_steps               int
	moe_steps               int
	gr_mix_steps            int
	loop_passes_run         int
	graph_bucket            int
	graph_replayed          bool
	ple_hits                u64
	ple_reads               u64
	routed_experts_by_layer [][]int
	trace_ops               []string
}

pub struct MtpDraftResult {
pub:
	draft_tokens []i32
	steps_run    int
	trace_ops    []string
}

pub struct StageBreakdown {
pub:
	enabled           bool
	ple_ms            f64
	gr_mix_ms         f64
	gdn_proj_ms       f64
	gdn_recur_ms      f64
	qsa_proj_ms       f64
	qsa_attn_ms       f64
	moe_route_ms      f64
	moe_experts_ms    f64
	shared_expert_ms  f64
	lm_head_sample_ms f64
}

pub struct StageProfiler {
pub mut:
	checked               bool
	enabled               bool
	active                bool
	decode_steps          int
	ple_us                i64
	gr_mix_us             i64
	gdn_proj_us           i64
	gdn_recur_us          i64
	qsa_proj_us           i64
	qsa_attn_us           i64
	moe_route_us          i64
	moe_experts_us        i64
	shared_expert_us      i64
	lm_head_us            i64
	last_breakdown        StageBreakdown
	last_prof_was_prefill bool
	last_prof_rows        int
}

pub enum StepProfBucket {
	ple
	gr_mix
	gdn_proj
	gdn_recur
	qsa_proj
	qsa_attn
	moe_route
	moe_experts
	shared_expert
	lm_head
}

// StepObserver decouples optional diagnostic taps and stage profiling from
// hot forward loops (DEBT-XCUT-001). Callers pass `none` in production for a
// single branch-predicted skip before any allocation or lock.
pub interface StepObserver {
	is_active() bool
	stage_breakdown() StageBreakdown
mut:
	step_begin()
	on_stage(stage string, src voidptr, rows int, dim int, is_f32 bool) !
	mark() i64
	add_bucket(bucket StepProfBucket, dt_us i64)
}

pub struct ModelDims {
pub:
	hidden_dim   int
	num_q_heads  int
	num_kv_heads int
	head_dim     int
	rotary_dim   int
	inter_dim    int
	vocab_size   int
	num_experts  int
	top_k        int
	hc_mult      int
	hc_lowrank   int
	gdn_k_heads  int
	gdn_v_heads  int
	gdn_k_dim    int
	gdn_v_dim    int
	page_size    int
	rms_eps      f32
	rope_theta   f32
	orig_max     int
}

pub fn kv_bytes_per_token_for(n_attn int, kv_heads int, head_dim int) u64 {
	per_tok_k_bytes := u64(n_attn) * u64(kv_heads) * u64(head_dim / 2)
	needed_bpt := (per_tok_k_bytes * 100) / 35
	return if needed_bpt > u64(12480) { needed_bpt } else { u64(12480) }
}

pub struct MainSinkRingConfig {
pub mut:
	enabled           bool
	sink_slots        int
	window_slots      int
	rollback_slack    int
	recalled_cap      int
	model_swa_window  int
	max_verify_stride int
}

pub struct MainSinkRingState {
pub mut:
	logical_cursor  int
	allocated_bytes u64
	active_cap      int
	sink_slots      int
	ring_slots      int
}

// validate_main_sink_ring_config validates S + W + delta bounds, 4-token page alignment,
// verify-stride slack (max_verify_stride < delta), and native SWA ceiling fail-closed.
pub fn validate_main_sink_ring_config(cfg MainSinkRingConfig) !int {
	if !cfg.enabled {
		return 0
	}
	if cfg.model_swa_window < 0 || cfg.max_verify_stride < 0 {
		return error('main_sink_ring: negative swa/verify_stride (${cfg.model_swa_window}, ${cfg.max_verify_stride})')
	}
	if cfg.recalled_cap < 0 || cfg.recalled_cap > cfg.window_slots {
		return error('main_sink_ring: recalled_cap (${cfg.recalled_cap}) must be in [0, window_slots=${cfg.window_slots}]')
	}
	if cfg.max_verify_stride >= cfg.rollback_slack {
		return error('main_sink_ring: max_verify_stride (${cfg.max_verify_stride}) must be < rollback_slack (${cfg.rollback_slack})')
	}
	slot0 := core.kv_sink_ring_phys_slot(0, cfg.sink_slots, cfg.window_slots, cfg.rollback_slack)!
	if slot0 != 0 {
		return error('main_sink_ring: logical position 0 must map to physical slot 0, got ${slot0}')
	}
	ring_i64 := i64(cfg.window_slots) + i64(cfg.rollback_slack)
	cap_i64 := i64(cfg.sink_slots) + ring_i64
	if cap_i64 > i64(max_int) {
		return error('main_sink_ring: capacity overflow')
	}
	if cfg.model_swa_window > 0 && cap_i64 > i64(cfg.model_swa_window) {
		return error('main_sink_ring: S+W+delta (${cap_i64}) exceeds model_swa_window (${cfg.model_swa_window})')
	}
	return int(cap_i64)
}

// Explicit env-free config structs wired from src/main_cli_env.v / src/main_bootstrap.v.
pub struct Qwen4EnvConfig {
pub:
	mhc_sinkhorn_iters     int
	depth_attnres          bool
	depth_attnres_temp     f32 = 1.0
	moe_offload            bool
	moe_reorder            bool
	moe_reorder_hot_prefix int = 8
	moe_reorder_min_steps  int = 1
	aqua_kv                bool
	sgf_rerope             bool
	aqua_predictor_path    string
	ple_clock_cache        bool
	gdn_milestone_slots    int
	host_embed_uva         bool
	debug_bands            bool
	mtp_hot_blocks         int
	debug_taps_dir         string
	debug_tap_stages       string = 'all'
	profile_stages         bool
}

pub struct NemoChonkEnvConfig {
pub:
	mtp_fp8                bool = true
	mtp_shortlist_disabled bool
	mtp_subvocab_disabled  bool
	mtp_subvocab_cap       int  = 3072
	mtp_ring_enabled       bool = true
	mtp_coprune_enabled    bool = true
	mtp_coprune_k_min      int  = 4
	lmhead_pruned_disabled bool
	treewy_enabled         bool = true
	unwrite_enabled        bool = true
	prof_enabled           bool
}

@[heap]
pub struct AuxH2dRing {
pub mut:
	pinned       [8]voidptr
	cap          [8]u64
	ev           [8]cuda.Event
	armed        [8]bool
	armed_stream [8]voidptr
	ring_idx     int
}

@[heap]
pub struct LogitBiasState {
pub mut:
	ids_pinned    voidptr
	deltas_pinned voidptr
	d_ids         &i32 = unsafe { nil }
	d_deltas      &f32 = unsafe { nil }
	cap           int
}

pub const moe_heat_ring_slots = 16

// MoeHeatRing holds bounded stream-ordered pinned D2H staging slots so routed
// top-k expert IDs are copied off d_expert_ids without overwriting in-flight
// transfers or issuing per-layer hot-path stream syncs (Rule 22).
// Slot reclamation polls cuda.event_query() non-blockingly on enqueue to drain
// completed slots early, waiting via event_synchronize only when the 16-slot
// ring wraps around (or when explicitly flushed on teardown/readout).
@[heap]
pub struct MoeHeatRing {
pub mut:
	pinned      [16]voidptr
	cap_elems   [16]int
	ev          [16]cuda.Event
	armed       [16]bool
	layer_idx   [16]int
	rows        [16]int
	ids_per_row [16]int
	num_experts [16]int
	cursor      int
}

// Callback bridges preventing model/qwen4/runtime from importing model/nemochonk.
pub struct NcArenaHooks {
pub mut:
	is_loaded         fn () bool   = unsafe { nil }
	max_slots         fn () int    = unsafe { nil }
	set_max_slots     fn (n int)   = unsafe { nil }
	dsa_kv_cap        fn () int    = unsafe { nil }
	dsa_kv_lens       fn () []int  = unsafe { nil }
	set_dsa_kv_cap    fn (cap int) = unsafe { nil }
	invalidate_graphs fn ()        = unsafe { nil }
	invalidate_mtp    fn ()        = unsafe { nil }
}

pub struct NcSlotHooks {
pub mut:
	is_loaded          fn () bool                               = unsafe { nil }
	max_slots          fn () int                                = unsafe { nil }
	stage_valid_lens   fn () (int, int)                         = unsafe { nil }
	is_slot_staged     fn (sid int) bool                        = unsafe { nil }
	is_slot_strided    fn (sid int) bool                        = unsafe { nil }
	saved_dsa_kv_len   fn (sid int) int                         = unsafe { nil }
	commit_verify_slot fn (sid int, keep_n int, base_pos int) ! = unsafe { nil }
}

pub const act_mib = u64(1024 * 1024)
pub const act_q_buf_len = u64(84) * act_mib
pub const act_attn_out_len = u64(56) * act_mib
pub const act_gate_buf_len = u64(104) * act_mib
pub const act_up_buf_len = u64(56) * act_mib
pub const act_moe_out_len = u64(32) * act_mib
pub const act_work_x_len = u64(56) * act_mib
pub const streams_band_off = u64(520) * act_mib
pub const streams_band_len = u64(176) * act_mib
pub const act_moe_scratch_len = u64(64) * act_mib
pub const act_shared_inter_len = u64(24) * act_mib
pub const act_shared_out_len = u64(24) * act_mib
pub const act_gdn_a_off = u64(984) * act_mib
pub const act_gdn_b_off = u64(1000) * act_mib
pub const act_gdn_alog_off = u64(1016) * act_mib
pub const act_gdn_dtbias_off = u64(1020) * act_mib
pub const act_region_len = u64(1024) * act_mib
pub const act_region_large_len = u64(2560) * act_mib

pub struct ActArenaLayout {
pub:
	region_len       u64
	hidden_off       u64
	residual_off     u64
	normed_off       u64
	q_buf_off        u64
	q_buf_len        u64
	k_buf_off        u64
	v_buf_off        u64
	attn_out_off     u64
	attn_out_len     u64
	gate_buf_off     u64
	gate_buf_len     u64
	up_buf_off       u64
	up_buf_len       u64
	moe_out_off      u64
	moe_out_len      u64
	work_x_off       u64
	work_x_len       u64
	streams_off      u64
	streams_len      u64
	moe_scratch_off  u64
	moe_scratch_len  u64
	shared_inter_off u64
	shared_inter_len u64
	shared_out_off   u64
	shared_out_len   u64
	router_off       u64
	scalar_off       u64
	hc_post_a_off    u64
	hc_post_b_off    u64
	hc_dots_off      u64
	kv_meta_off      u64
	mtp_off          u64
	expert_meta_off  u64
	gdn_a_off        u64
	gdn_b_off        u64
	gdn_alog_off     u64
	gdn_dtbias_off   u64
}

pub fn act_arena_layout(region_size u64) ActArenaLayout {
	if region_size >= act_region_large_len {
		return ActArenaLayout{
			region_len:       act_region_large_len
			hidden_off:       0
			residual_off:     64 * act_mib
			normed_off:       128 * act_mib
			q_buf_off:        192 * act_mib
			q_buf_len:        216 * act_mib
			k_buf_off:        408 * act_mib
			v_buf_off:        468 * act_mib
			attn_out_off:     528 * act_mib
			attn_out_len:     144 * act_mib
			gate_buf_off:     672 * act_mib
			gate_buf_len:     264 * act_mib
			up_buf_off:       936 * act_mib
			up_buf_len:       144 * act_mib
			moe_out_off:      1080 * act_mib
			moe_out_len:      80 * act_mib
			work_x_off:       1160 * act_mib
			work_x_len:       144 * act_mib
			streams_off:      1304 * act_mib
			streams_len:      448 * act_mib
			moe_scratch_off:  1752 * act_mib
			moe_scratch_len:  164 * act_mib
			shared_inter_off: 1916 * act_mib
			shared_inter_len: 60 * act_mib
			shared_out_off:   1976 * act_mib
			shared_out_len:   60 * act_mib
			router_off:       2036 * act_mib
			scalar_off:       2060 * act_mib
			hc_post_a_off:    2068 * act_mib
			hc_post_b_off:    2092 * act_mib
			hc_dots_off:      2116 * act_mib
			kv_meta_off:      2140 * act_mib
			mtp_off:          2180 * act_mib
			expert_meta_off:  2224 * act_mib
			gdn_a_off:        2520 * act_mib
			gdn_b_off:        2536 * act_mib
			gdn_alog_off:     2552 * act_mib
			gdn_dtbias_off:   2556 * act_mib
		}
	}
	return ActArenaLayout{
		region_len:       act_region_len
		hidden_off:       0
		residual_off:     28 * act_mib
		normed_off:       56 * act_mib
		q_buf_off:        84 * act_mib
		q_buf_len:        act_q_buf_len
		k_buf_off:        168 * act_mib
		v_buf_off:        192 * act_mib
		attn_out_off:     216 * act_mib
		attn_out_len:     act_attn_out_len
		gate_buf_off:     272 * act_mib
		gate_buf_len:     act_gate_buf_len
		up_buf_off:       376 * act_mib
		up_buf_len:       act_up_buf_len
		moe_out_off:      432 * act_mib
		moe_out_len:      act_moe_out_len
		work_x_off:       464 * act_mib
		work_x_len:       act_work_x_len
		streams_off:      streams_band_off
		streams_len:      streams_band_len
		moe_scratch_off:  streams_band_off + streams_band_len
		moe_scratch_len:  act_moe_scratch_len
		shared_inter_off: 760 * act_mib
		shared_inter_len: act_shared_inter_len
		shared_out_off:   784 * act_mib
		shared_out_len:   act_shared_out_len
		router_off:       808 * act_mib
		scalar_off:       816 * act_mib
		hc_post_a_off:    824 * act_mib
		hc_post_b_off:    832 * act_mib
		hc_dots_off:      840 * act_mib
		kv_meta_off:      848 * act_mib
		mtp_off:          888 * act_mib
		expert_meta_off:  932 * act_mib
		gdn_a_off:        act_gdn_a_off
		gdn_b_off:        act_gdn_b_off
		gdn_alog_off:     act_gdn_alog_off
		gdn_dtbias_off:   act_gdn_dtbias_off
	}
}

pub fn prefill_head_alias_scratch_bytes(q_buf_len u64, work_x_len u64) u64 {
	q_cap := if q_buf_len > 0 { q_buf_len } else { u64(0) }
	w_cap := work_x_len / 2
	return if q_cap < w_cap { q_cap } else { w_cap }
}
