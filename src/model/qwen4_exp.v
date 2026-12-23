module model

import config
import cuda
import kv as kvmod
import loader
import math
import multimodal
import os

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

// GdnRuntimeBuffers holds the four PLANE bases of the GDN ABI v2 state region
// (Phase-1 item 4): each plane spans num_gdn_layers * max_batch (slots),
// layer-major then slot-major; the kernel derives per-(layer, slot) pointers
// from its scalar geometry args. See ModelConfig::gdn_state_strides for the
// binding layout contract and es_kernels.h es_gdn_step_v2.
const gdn_max_verify_steps = 8
const gdn_proj_keep_max_rows = 1024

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
	// Fix-PR (PM spec seq 2752) item 3: exact-f32 A_log/dt_bias bands for GDN
	// ABI v2 (`const float*`). Checkpoint stores them BF16 [num_v_heads]; the
	// staged 2-byte pointers (lw.gdn_a_log/gdn_dt_bias) would be garbage read
	// as f32. Bands are indexed by ABSOLUTE layer idx, 256 B per row (64 f32);
	// placed in the tail of 'act_scratch_and_graph_desc' (1024 MiB reserved in
	// gpu_loader.v) and filled by loader.load_widened_f32 at weight-load time.
	a_log_f32   voidptr
	dt_bias_f32 voidptr
}

pub struct KvRuntimeBuffers {
pub mut:
	k_nvfp4               voidptr
	k_scales_e4m3         voidptr
	k_mean_fp16           voidptr
	v_nvfp4               voidptr
	v_scales_e4m3         voidptr
	sealkv_fp16           voidptr
	qsa_k_pooled          voidptr
	qsa_topk_indices      &i32 = unsafe { nil }
	page_fp16_slot        &i32 = unsafe { nil }
	fp16_ring             []i32 // host mirror of per-row 2-slot open-tail ring, idx = row*2 + (page&1); -1 = unassigned
	hydragen_active       bool
	hydragen_shared_pages int
	hydragen_shared_len   int
	hydragen_seq_lens     []int
	hydragen_scratch      voidptr
	hydragen_scratch_cap  u64
	fp16_slab             []i32 // staging values for ring H2D copies (rotating slots avoid cross-copy races)
	fp16_slab_pos         int
	d_seal_ids            &i32 = unsafe { nil } // device page-id staging for sealkv_seal_page (cold path)
	// Frontier mirror (Finding A fix): armed by the slot-ring block exactly when a
	// physical page first receives its FP16 slot; consumed at the top of each pass by
	// mirroring the page's already-resident tokens from the per-layer NVFP4 planes into
	// that slot's K/V planes (pre-fill/replay-agnostic). Cleared at ring-entry each step.
	mut     mirror_pending       bool
	mut     mirror_page          int = -1
	mut     mirror_phys          int = -1
	mut     mirror_slot          int = -1
	mut     mirror_pending_pages []int
	mut     mirror_pending_phys  []int
	mut     mirror_pending_slots []int
	d_positions                  &i32 = unsafe { nil }
	d_rope_positions             &i32 = unsafe { nil }
	d_seqlens                    &i32 = unsafe { nil }
	d_block_table                &i32 = unsafe { nil }
	d_slots                      &i32 = unsafe { nil }
	last_md_bsz                  int
	last_bt_hash                 u64
	last_slot_hash               u64
	last_bt_dst_ptr              u64
	max_blocks                   int = 4096
	qsa_cr                       int = 16
	qsa_topk                     int = 64
	kv_num_layers                int = 1
	layer_k_stride               u64
	layer_ks_stride              u64
	layer_km_stride              u64
	layer_v_stride               u64
	layer_vs_stride              u64
	layer_qsa_stride             u64
	// Per-layer base stride into the FP16 open-tail region (see sealkv_fp16).
	// Slot space stays global (page_fp16_slot maps phys page -> slot); each layer
	// reads/writes its own planes at base + kv_idx * layer_sk_stride.
	layer_sk_stride       u64
	photon_k_coarse       voidptr
	photon_v_coarse       voidptr
	photon_coarse_cap     u64
	photon_coarse_stride  u64
	photon_coarse_len     []int
	photon_owner_slot     int = -1
	flat_kv_k_buf         voidptr
	flat_kv_v_buf         voidptr
	flat_kv_cap           u64
	d_uniprefill_scores   &f32 = unsafe { nil }
	uniprefill_scores_cap u64
	mrope_pos_t           &i32 = unsafe { nil }
	mrope_pos_h           &i32 = unsafe { nil }
	mrope_pos_w           &i32 = unsafe { nil }
	mrope_cap             u64
	mrope_active          bool
	rope_pos_active       bool
	qsa_pooled_valid      []bool
	qsa_batch_valid       bool = true
	qsa_idx_k_blocks      voidptr
	qsa_idx_scores        &f32 = unsafe { nil }
	qsa_idx_recency       &i32 = unsafe { nil }
	qsa_idx_cap           u64
	qsa_idx_max_blocks    int
	specache_codes_2bit   &u8 = unsafe { nil }
	specache_scale_zero   voidptr
	specache_scores       &f32 = unsafe { nil }
	specache_cap_pages    int
	photon_fine_k_ring    voidptr
	photon_fine_v_ring    voidptr
	photon_fine_cap       u64
	photon_tail_cap       int
	pillar_ema_scores     &f32 = unsafe { nil }
	pillar_topk_pages     &i32 = unsafe { nil }
	pillar_cap_pages      int
	srh_head_scores       &f32 = unsafe { nil }
	srh_cap               int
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
	gdn_a_buf            voidptr // GDN ABI v2 decay gate: run_linear(gdn_a_lin) -> rows x num_v_heads f16
	gdn_b_buf            voidptr // GDN ABI v2 beta gate: run_linear(gdn_b_lin) -> rows x num_v_heads f16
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
	pre_fc_norm_hidden_len int     // elems as loaded (hc_mult * hidden => grouped product geometry)
	normed_streams_f16     voidptr // staging: grouped-norm f16 [bsz * hc_mult, hidden]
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

pub struct ImageEmbedSpan {
pub:
	start_pos  int
	num_tokens int
	grid_t     int
	grid_h     int
	grid_w     int
	embeds_f16 []u16
	img_hash   u64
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

pub struct ForwardResult {
pub:
	next_tokens            []i32
	logprobs               []f32
	top_logprobs           [][]ModelTopLogprob
	candidate_logits       []f32
	batch_candidate_logits [][]f32
	leviathan_used         bool
	leviathan_accepted     int
	leviathan_bonus        i32
	layers_executed        int
	gdn_steps              int
	qsa_steps              int
	moe_steps              int
	gr_mix_steps           int
	loop_passes_run        int
	graph_bucket           int
	graph_replayed         bool
	ple_hits               u64
	ple_reads              u64
	trace_ops              []string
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

struct StageProfiler {
mut:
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

pub struct Qwen4ExpModel {
pub:
	manifest   loader.ModelManifest
	arena      loader.ArenaAllocator
	layers     []LayerSpec
	gdn_layers []int
	qsa_layers []int
	streams    cuda.StreamPair
	vision_idx multimodal.VisionTensorIndex
	yarn_fac   f32 = 1.5
pub mut:
	cfg            config.RuntimeConfig
	device_arena   loader.DeviceArena
	layer_weights  []LayerRuntimeWeights
	loaded_tensors int
	ple            ?loader.PleTable
	ple_state      PleRuntimeState
	ple_row_bytes  int = 256
	hc_slots       HyperConnectionSlots
	gdn_bufs       GdnRuntimeBuffers
	kv_bufs        KvRuntimeBuffers
	kv_host_stage_dev voidptr
	kv_host_stage_cap u64
	async_attn     AsyncAttnState
	prefill_head_alias_plan PrefillHeadAliasPlan
	photon_hier    kvmod.PhotonHierarchy
	prefetch_ctrl  kvmod.InterLayerPrefetchController
	prefetch_ready bool
	act            ActivationScratch
	loop_state     LoopPassState
	mtp_head       MtpHeadDesc
	graph_runner   cuda.GraphBucketRunner
	// ES_DEBUG_TAPS dump seam (PB-2 per-layer receipts). Unset env => zero
	// executable-line change: every tap site is behind `m.tap_dir.len > 0`.
	tap_dir     string
	tap_sel     []string // stage-name globs ('*' prefix/suffix); empty when tap_all
	tap_all     bool
	tap_checked bool
	tap_step    int
	// Era-3 (all-`!`) boot #4 probes: one-shot logits finiteness/argmax receipt.
	logit_probe_done         bool
	step_meta_pinned         voidptr
	step_meta_cap            u64
	step_meta_parity         int
	step_meta_ev             [2]cuda.Event
	step_meta_ev_armed       [2]bool
	sample_out_pinned        voidptr
	sample_out_cap           u64
	sample_sync_ev           cuda.Event
	logit_bias_ids_pinned    voidptr
	logit_bias_deltas_pinned voidptr
	logit_bias_d_ids         &i32 = unsafe { nil }
	logit_bias_d_deltas      &f32 = unsafe { nil }
	logit_bias_cap           int
	aux_h2d_pinned_ring      [8]voidptr
	aux_h2d_cap_ring         [8]u64
	aux_h2d_ev_ring          [8]cuda.Event
	aux_h2d_armed_ring       [8]bool
	aux_h2d_ring_idx         int
	mtp_hot_cache            MtpHotBlocksCache
	mtp_pop_pinned           MtpPopPinnedPool
	hc_int8_slab             voidptr
	d_bitmask                &u32 = unsafe { nil }
	d_bitmask_cap            u64
	d_history                &i32 = unsafe { nil }
	d_history_cap            u64
	d_hist_lens              &i32 = unsafe { nil }
	d_hist_lens_cap          u64
	host_hist_scratch        []i32
	host_lens_scratch        []i32
	d_lev_draft              &i32 = unsafe { nil }
	d_lev_acc                &i32 = unsafe { nil }
	lev_acc_pinned           voidptr
	lev_draft_cap            int
	prof                     StageProfiler
	vision_enc               &multimodal.VisionEncoder = unsafe { nil }
	lora_stack               LoraStack
	ephemeral_patch          EphemeralWeightPatch
	dflash                   DFlashDrafter
	loopcd_ref_hidden        voidptr
	loopcd_ref_cap           u64
	expert_cache             ExpertCacheTracker
	ple_gather_cfg           PleGatherConfig
	last_routed_experts      []int
	green_decode_stream      voidptr
	green_prefill_stream     voidptr
	green_ctx_active         bool
	green_ctx_init_attempted bool
	ssm_l2_pinned            bool = true
	ssm_l2_dwell             int
	ssm_l2_applied           bool
	ssm_l2_last_pin          bool
	qsa_indexer_checked      bool
	qsa_indexer_present      bool
	d_spec_bucket            &i32 = unsafe { nil }
	d_spec_conf              &f32 = unsafe { nil }
	d_screen_ids             &i32 = unsafe { nil }
	d_screen_logits          &f32 = unsafe { nil }
	screen_cap_rows          int
	d_gdn_unwrite_u          voidptr
	d_gdn_unwrite_v          voidptr
	gdn_unwrite_cap          u64
	d_gdn_bf16_state         voidptr
	gdn_bf16_cap             u64
	d_lev_probs              &f32 = unsafe { nil }
	d_lev_bonus              &i32 = unsafe { nil }
	host_embed               HostEmbedTable
	moe_managed              MoeManagedExpertBank
	reordered_experts        []ReorderedNvfp4Experts
	cpu_mailbox              GpuCpuMailbox
	vram_arena               TwoPassVramArena
	weight_arena             ChunkedWeightArena
	vision_tower             VisionTowerSpec
	arch_registry            ArchRegistry
	active_arch              ArchFamilyDescriptor
	loop_adapter             LoopAdapterRuntime
	steering                 SteeringRuntime
	nc                       NemoChonkRuntimeState
	// Config-gated mHC Sinkhorn stream projection (arch_registry.v). 0 = disabled.
	mhc_sinkhorn_iters       int
	mhc_sinkhorn_applied     u64
	// Config-gated Block AttnRes depth attention state (arch_registry.v).
	depth_attn_enabled       bool
	depth_attn_temp          f32 = 1.0
	depth_attn_streams       bool
	depth_attn_rows          int
	depth_attn_dim           int
	depth_attn_blocks        []f32
	depth_attn_block_count   int
	depth_attn_step_key      u64
	// Config-gated CPU expert offload / NVFP4 expert reordering (expert_offload.v).
	expert_offload_enabled   bool
	host_expert_store        HostExpertStore
	offload_pending_active   bool
	offload_pending_out      [][]f32
	moe_reorder_enabled      bool
	moe_reorder_hot_prefix   int
	moe_reorder_min_steps    int
	moe_reorder_counts       map[int][]u64
	moe_reorder_steps        map[int]u64
	moe_reorder_applied      map[int]bool
	aqua_state               AquaKvRuntimeState
	// FITQ container-decoded weight state (active only for .fitq model folders).
	fitq_weights             FitqWeightsState
	// EXLR8 release-decoded weight state (active only for EXLR8 release folders).
	exlr8_weights            Exlr8WeightsState
}

struct ModelDims {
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

fn (m &Qwen4ExpModel) model_dims() ModelDims {
	c := m.manifest.cfg
	hidden_dim := if c.hidden_size > 0 { c.hidden_size } else { 2048 }
	head_dim := if c.head_dim > 0 { c.head_dim } else { 128 }
	return ModelDims{
		hidden_dim:   hidden_dim
		num_q_heads:  if c.num_attention_heads > 0 { c.num_attention_heads } else { 16 }
		num_kv_heads: if c.num_key_value_heads > 0 { c.num_key_value_heads } else { 4 }
		head_dim:     head_dim
		rotary_dim:   if c.rotary_dim > 0 { c.rotary_dim } else { head_dim }
		inter_dim:    if c.intermediate_size > 0 { c.intermediate_size } else { hidden_dim * 3 }
		vocab_size:   if c.vocab_size > 0 { c.vocab_size } else { 151936 }
		num_experts:  if c.num_experts > 0 { c.num_experts } else { 128 }
		top_k:        if c.num_experts_per_tok > 0 { c.num_experts_per_tok } else { 8 }
		hc_mult:      if c.hc_count > 0 { c.hc_count } else { 4 }
		hc_lowrank:   if c.hc_lowrank > 0 { c.hc_lowrank } else { 320 }
		gdn_k_heads:  if c.linear_num_key_heads > 0 { c.linear_num_key_heads } else { 16 }
		gdn_v_heads:  if c.linear_num_value_heads > 0 { c.linear_num_value_heads } else { 48 }
		gdn_k_dim:    if c.linear_key_head_dim > 0 { c.linear_key_head_dim } else { 128 }
		gdn_v_dim:    if c.linear_value_head_dim > 0 { c.linear_value_head_dim } else { 128 }
		page_size:    if m.cfg.page_size > 0 { m.cfg.page_size } else { 256 }
		rms_eps:      if c.rms_norm_eps > 0 { c.rms_norm_eps } else { f32(1e-6) }
		rope_theta:   if c.rope_theta > 1.0 { c.rope_theta } else { f32(10000000.0) }
		orig_max:     if c.original_max_position_embeddings > 0 {
			c.original_max_position_embeddings
		} else {
			32768
		}
	}
}

fn kv_bytes_per_token_for(n_attn int, kv_heads int, head_dim int) u64 {
	// Ensure 35% of kv_bytes_per_tok fits n_attn layers of K_nvfp4 (and 35% fits V_nvfp4, 6% fits scales).
	per_tok_k_bytes := u64(n_attn) * u64(kv_heads) * u64(head_dim / 2)
	needed_bpt := (per_tok_k_bytes * 100) / 35
	return if needed_bpt > u64(12480) { needed_bpt } else { u64(12480) }
}

fn (m &Qwen4ExpModel) mtp_max_kv_slots_for(slot int) int {
	if slot >= 0 && slot < m.mtp_head.max_kv_slots_per_slot.len && m.mtp_head.max_kv_slots_per_slot[slot] > 0 {
		return m.mtp_head.max_kv_slots_per_slot[slot]
	}
	return m.mtp_head.max_kv_slots
}

fn (mut m Qwen4ExpModel) set_mtp_max_kv_slots(slot int, val int) {
	if val <= 0 {
		return
	}
	if slot >= 0 {
		for m.mtp_head.max_kv_slots_per_slot.len <= slot {
			m.mtp_head.max_kv_slots_per_slot << 0
		}
		m.mtp_head.max_kv_slots_per_slot[slot] = val
	}
	m.mtp_head.max_kv_slots = val
}

// resolve_qwen4_arch_family maps the config identity onto a registered family
// fail-closed: unknown non-empty model_type/arch values are refused rather
// than silently falling back to Qwen4. Only the legacy both-empty config keeps
// the first-family default.
fn resolve_qwen4_arch_family(model_type string, arch string) !ArchFamilyDescriptor {
	arch_reg := new_default_arch_registry()
	if model_type.len == 0 && arch.len == 0 {
		return arch_reg.resolve_by_hf_arch('qwen4_exp')!
	}
	return arch_reg.resolve_by_hf_arch(model_type) or {
		arch_reg.resolve_by_hf_arch(arch) or {
			arch_reg.resolve_by_gguf_arch(arch) or {
				arch_reg.resolve_by_gguf_arch(model_type) or {
					return error('ESV_UNSUPPORTED_ARCH: unsupported architecture model_type="${model_type}" arch="${arch}" (supported: ${arch_reg.supported_family_ids()})')
				}
			}
		}
	}
}

pub fn build_qwen4_exp(cfg config.RuntimeConfig, manifest loader.ModelManifest, card_gib f64) !Qwen4ExpModel {
	n_layers := if manifest.cfg.num_hidden_layers > 0 { manifest.cfg.num_hidden_layers } else { 48 }
	interval := if manifest.cfg.full_attention_interval > 0 {
		manifest.cfg.full_attention_interval
	} else {
		4
	}
	mut layers := []LayerSpec{cap: n_layers}
	mut gdn_layers := []int{}
	mut qsa_layers := []int{}
	mut lw := []LayerRuntimeWeights{cap: n_layers}

	is_dense_attn := manifest.cfg.linear_num_value_heads == 0 && manifest.cfg.model_type in [
		'qwen3',
		'qwen2',
		'llama',
	]
	for i := 0; i < n_layers; i++ {
		mut is_full := is_dense_attn || ((i + 1) % interval == 0)
		if !is_dense_attn && i < manifest.cfg.layer_types.len {
			is_full = manifest.cfg.layer_types[i] == 'full_attention'
		}
		kind := if is_full { LayerKind.qsa_full_attention } else { LayerKind.gated_delta_net }
		if is_full {
			qsa_layers << i
		} else {
			gdn_layers << i
		}
		has_ple := !is_dense_attn && ((i + 1) in manifest.cfg.ple_layer_ids)
		layers << LayerSpec{
			idx:         i
			kind:        kind
			has_qsa:     !is_dense_attn && is_full
			has_moe:     manifest.cfg.num_experts > 0 || !is_dense_attn
			has_hc_mix:  !is_dense_attn
			has_ple:     has_ple
			post_slot_b: (i % 2) == 1
		}
		lw << LayerRuntimeWeights{
			idx:  i
			kind: kind
		}
	}

	mut n_attn := if qsa_layers.len > 0 { qsa_layers.len } else { 1 }
	if manifest.cfg.has_mtp || manifest.cfg.mtp_num_hidden_layers > 0 {
		n_attn += if manifest.cfg.mtp_num_hidden_layers > 0 {
			manifest.cfg.mtp_num_hidden_layers
		} else {
			1
		}
	}
	kv_heads := if manifest.cfg.num_key_value_heads > 0 {
		manifest.cfg.num_key_value_heads
	} else {
		4
	}
	h_dim := if manifest.cfg.head_dim > 0 { manifest.cfg.head_dim } else { 128 }
	kv_bpt := kv_bytes_per_token_for(n_attn, kv_heads, h_dim)
	arena := loader.plan_model_arenas_with_knobs(manifest, cfg.max_batch_size, cfg.max_seq_len, kv_bpt, card_gib, cfg.total_kv_tokens, cfg.vram_reserve_gib, cfg.gdn_state_f16, cfg.hc_int8, cfg.gdn_state_int8)!
	mhc_sinkhorn_iters := mhc_model_config_iters()!
	depth_attn_enabled, depth_attn_temp := depth_attn_model_config()!
	expert_offload_on := model_env_bool('ESV_MOE_OFFLOAD', false)!
	moe_reorder_on := model_env_bool('ESV_MOE_REORDER', false)!
	moe_reorder_prefix := model_env_int_range('ESV_MOE_REORDER_HOT_PREFIX', 8, 0, 1024)!
	moe_reorder_min_steps := model_env_int_range('ESV_MOE_REORDER_MIN_STEPS', 1, 1, 1000)!
	aqua_kv_on := model_env_bool('ESV_AQUA_KV', false)!
	aqua_sgf_on := model_env_bool('ESV_SGF_REROPE', false)!
	aqua_predictor_path := os.getenv_opt('ESV_AQUA_PREDICTOR_PATH') or { '' }
	if (mhc_sinkhorn_iters > 0 || depth_attn_enabled || expert_offload_on || moe_reorder_on || aqua_kv_on || aqua_sgf_on) && !cuda.is_cuda_enabled() {
		return error('model feature config (mHC Sinkhorn / Block AttnRes / expert offload / expert reorder) requires CUDA runtime')
	}
	mut eff_cfg := cfg
	if mhc_sinkhorn_iters > 0 || depth_attn_enabled || expert_offload_on || moe_reorder_on || aqua_kv_on || aqua_sgf_on {
		// These features execute host-side projections/transfers between layers;
		// CUDA graph capture/replay is intentionally disabled so they cannot be skipped.
		eff_cfg.graph_buckets = []int{}
	}
	for r in arena.regions {
		if r.name == 'kv_pool_nvfp4' && kv_bpt > 0 {
			actual_kv_toks := i64(r.size / kv_bpt)
			if actual_kv_toks > 0 && (eff_cfg.total_kv_tokens <= 0 || actual_kv_toks < eff_cfg.total_kv_tokens) {
				eff_cfg.total_kv_tokens = actual_kv_toks
			}
			break
		}
	}
	max_pages := if cfg.page_size > 0 {
		(cfg.max_seq_len + cfg.page_size - 1) / cfg.page_size
	} else {
		1536
	}
	yarn_fac := if manifest.cfg.rope_factor > 1.0 {
		manifest.cfg.rope_factor
	} else if is_dense_attn {
		f32(1.0)
	} else {
		f32(1.5)
	}

	mut ple_opt := ?loader.PleTable(none)
	mut ple_row_bytes := 256
	if manifest.ple_path.len == 0 && manifest.cfg.ple_layer_ids.len > 0
		&& loader.exlr8_manifest_is_exlr8(&manifest) {
		// EXLR8 releases carry dense/vocab/extra/experts only; there is no PLE
		// ngram-table sidecar format in exlr8 v4. A PLE-configured model whose
		// table is absent must fail closed instead of running PLE-less.
		return error('EXLR8 release ${manifest.dir} configures PLE layers (${manifest.cfg.ple_layer_ids}) but carries no PLE table; refusing silent PLE-less load')
	}
	if manifest.ple_path.len > 0 {
		ple_dim := if manifest.cfg.ple_embed_dim > 0 {
			manifest.cfg.ple_embed_dim
		} else {
			manifest.cfg.hidden_size
		}
		if loader.fitq_manifest_is_fitq(&manifest) {
			// FITQ: decode the ngram table rows straight from the container.
			mut fitq_ple := manifest.fitq_open()!
			mut ple_tbl := loader.new_ple_table('', 0, cfg.ple_hot_rows, cfg.ple_markov_pref)
			ple_tbl.load_ple_metadata_fitq(&fitq_ple, manifest.cfg.ngram_size, manifest.cfg.heads_per_ngram, ple_dim, manifest.cfg.eos_token_id) or {
				return error('FITQ PLE load failed: ${err}')
			}
			ple_row_bytes = ple_tbl.row_bytes
			ple_opt = ple_tbl
		} else {
			mut ple_off := u64(0)
			for s in manifest.shards {
				if s.path == manifest.ple_path {
					ple_off = s.data_offset
					break
				}
			}
			mut ple_tbl := loader.new_ple_table(manifest.ple_path, ple_off, cfg.ple_hot_rows, cfg.ple_markov_pref)
			ple_tbl.load_ple_metadata(&manifest, manifest.cfg.ngram_size, manifest.cfg.heads_per_ngram, ple_dim, manifest.cfg.eos_token_id) or {
				return error('PLE load failed: ${err}')
			}
			ple_row_bytes = ple_tbl.row_bytes
			if cfg.ngram_ram {
				_ = ple_tbl.preload_ram()
			}
			ple_opt = ple_tbl
		}
	}

	vision_tower := detect_vision_tower_family(manifest.cfg.model_type, []string{})
	mut vision_manifest := manifest
	mut vision_idx := multimodal.build_vision_tensor_index(vision_manifest)
	if cfg.vision_enabled && !vision_idx.has_vision() && vision_tower.family != .unknown {
		stem := os.file_name(cfg.model_dir)
		if cand := discover_sibling_mmproj(cfg.model_dir, stem, vision_tower.family) {
			if cand.is_safetensors {
				mut already_listed := false
				for sh in vision_manifest.shards {
					if sh.path == cand.path {
						already_listed = true
						break
					}
				}
				if !already_listed {
					st := loader.open_safetensors_header(cand.path)!
					mut shards := vision_manifest.shards.clone()
					shards << st
					vm_base := loader.ModelManifest{
						dir:          vision_manifest.dir
						cfg:          vision_manifest.cfg
						shards:       shards
						total_bytes:  vision_manifest.total_bytes + os.file_size(cand.path)
						ple_path:     vision_manifest.ple_path
						tensor_index: map[string]loader.TensorLoc{}
					}
					vision_manifest = loader.ModelManifest{
						dir:          vm_base.dir
						cfg:          vm_base.cfg
						shards:       vm_base.shards
						total_bytes:  vm_base.total_bytes
						ple_path:     vm_base.ple_path
						tensor_index: vm_base.build_tensor_index()
					}
					vision_idx = multimodal.build_vision_tensor_index(vision_manifest)
				}
			} else {
				eprintln('[model] WARN: sibling mmproj ${cand.path} is GGUF; vision projectors load from safetensors shards only')
			}
		}
	}
	mut vision_enc := &multimodal.VisionEncoder(unsafe { nil })
	if cfg.vision_enabled && vision_idx.has_vision() {
		mut ve := multimodal.new_vision_encoder(cfg.model_dir, vision_manifest, vision_idx, manifest.cfg.hidden_size, cfg.sysmem_multimodal_mb)
		vision_enc = &ve
	}

	mut overlays := []LoraPassOverlay{cap: 2}
	overlays << LoraPassOverlay{
		pass_idx: 0
		active:   false
	}
	overlays << LoraPassOverlay{
		pass_idx: 1
		active:   cfg.loop_passes >= 2
		rank:     16
		alpha:    1.0
	}

	cuda.set_prefill_nvfp4_enabled(if eff_cfg.prefill_nvfp4_enabled { 1 } else { 0 })
	cuda.set_moe_ballot_verify_enabled(if eff_cfg.moe_ballot_verify_enabled { 1 } else { 0 })
	cuda.set_nvfp4_4over6_enabled(if eff_cfg.nvfp4_4over6_enabled { 1 } else { 0 })
	cuda.set_moe_lda_enabled(if eff_cfg.moe_lda_enabled { 1 } else { 0 })
	cuda.set_pdl_enabled(if eff_cfg.pdl_enabled { 1 } else { 0 })
	cuda.set_sealkv_max_splits(config.effective_sealkv_max_splits(eff_cfg))
	arch_reg := new_default_arch_registry()
	active_arch := resolve_qwen4_arch_family(manifest.cfg.model_type, manifest.cfg.arch)!
	if depth_attn_enabled && !active_arch.caps.has_block_attnres {
		return error('ESV_DEPTH_ATTNRES requires a Block AttnRes architecture (resolved family=${active_arch.id})')
	}
	loop_passes_eff := if cfg.loop_passes > 1 { cfg.loop_passes } else { 1 }
	hidden_eff := if manifest.cfg.hidden_size > 0 { manifest.cfg.hidden_size } else { 2048 }
	return Qwen4ExpModel{
		cfg:           eff_cfg
		manifest:      manifest
		arena:         arena
		layers:        layers
		gdn_layers:    gdn_layers
		qsa_layers:    qsa_layers
		streams:       cuda.new_stream_pair()
		vision_idx:    vision_idx
		yarn_fac:      yarn_fac
		layer_weights: lw
		ple:           ple_opt
		ple_row_bytes: ple_row_bytes
		loop_state:    LoopPassState{
			configured_passes: loop_passes_eff
			overlays:          overlays
		}
		mtp_head:      MtpHeadDesc{
			active:       manifest.cfg.has_mtp || manifest.cfg.mtp_num_hidden_layers > 0
			num_heads:    if manifest.cfg.mtp_num_hidden_layers > 0 {
				manifest.cfg.mtp_num_hidden_layers
			} else {
				1
			}
			kv_layer_idx: qsa_layers.len
		}
		graph_runner:  cuda.new_graph_bucket_runner(eff_cfg.graph_buckets, max_pages)
		photon_hier:   kvmod.new_photon_hierarchy(kvmod.PhotonConfig{ enabled: cfg.photon_enabled })
		expert_cache:  new_expert_cache_tracker(if manifest.cfg.num_experts > 0 {
			manifest.cfg.num_experts * manifest.cfg.num_hidden_layers
		} else {
			1024
		})
		moe_managed:   new_moe_managed_bank(MoeManagedConfig{ enabled: manifest.cfg.num_experts > 0 })
		cpu_mailbox:   new_gpu_cpu_mailbox(32)
		vram_arena:    new_two_pass_vram_arena()
		weight_arena:  new_chunked_weight_arena(default_weight_arena_chunk_bytes, false)
		vision_enc:    vision_enc
		vision_tower:  vision_tower
		arch_registry: arch_reg
		active_arch:   active_arch
		loop_adapter:  new_loop_adapter_runtime(if cfg.max_batch_size > 0 {
			cfg.max_batch_size
		} else {
			1
		}, loop_passes_eff, hidden_eff, cfg.loopcd_omega)
		steering:              SteeringRuntime{}
		mhc_sinkhorn_iters:    mhc_sinkhorn_iters
		depth_attn_enabled:    depth_attn_enabled
		depth_attn_temp:       depth_attn_temp
		expert_offload_enabled: expert_offload_on
		moe_reorder_enabled:    moe_reorder_on
		moe_reorder_hot_prefix: moe_reorder_prefix
		moe_reorder_min_steps:  moe_reorder_min_steps
		moe_reorder_counts:     map[int][]u64{}
		moe_reorder_steps:      map[int]u64{}
		moe_reorder_applied:    map[int]bool{}
		aqua_state:             AquaKvRuntimeState{
			enabled:        aqua_kv_on
			sgf_enabled:    aqua_sgf_on
			predictor_path: aqua_predictor_path
		}
	}
}

pub fn (m &Qwen4ExpModel) has_vision_encoder() bool {
	return m.vision_enc != unsafe { nil } && m.vision_idx.has_vision()
}

pub fn (m &Qwen4ExpModel) gdn_fp8s_active() bool {
	return m.cfg.gdn_state_fp8s_mode > 0
}

pub fn (m &Qwen4ExpModel) gdn_fp32_mask() u64 {
	return m.cfg.gdn_state_fp32_mask
}

pub fn (m &Qwen4ExpModel) dflash_ready() bool {
	return m.dflash.active && m.dflash.gpu_ready
}

pub fn (mut m Qwen4ExpModel) encode_image_url(url string) !multimodal.EncodedImageTokens {
	if m.vision_enc == unsafe { nil } {
		return error('vision encoder is not initialized for this model')
	}
	imgs := m.encode_images_urls([url])!
	if imgs.len == 0 {
		return error('encode_image_url: vision encoder returned no result')
	}
	return imgs[0]
}

pub fn (mut m Qwen4ExpModel) encode_images_urls(urls []string) ![]multimodal.EncodedImageTokens {
	if m.vision_enc == unsafe { nil } {
		return error('vision encoder is not initialized for this model')
	}
	return m.vision_enc.encode_images_gpu(urls)
}

pub fn (mut m Qwen4ExpModel) encode_video_frames_gpu(frame_urls []string, fps f32) !multimodal.EncodedVideoTokens {
	if m.vision_enc == unsafe { nil } {
		return error('vision encoder is not initialized for this model')
	}
	return m.vision_enc.encode_video_frames_gpu(frame_urls, fps)
}

pub fn (mut m Qwen4ExpModel) screen_lm_head_topk_batch(x_f16 voidptr, rows int, top_k int, out_ids &i32, out_logits &f32) ! {
	if rows <= 0 || top_k <= 0 || x_f16 == unsafe { nil } || out_ids == unsafe { nil }
		|| out_logits == unsafe { nil } {
		return error('screen_lm_head_topk_batch: invalid arguments')
	}
	if m.act.lm_head_w == unsafe { nil } {
		return error('screen_lm_head_topk_batch: lm_head_w not initialized')
	}
	dims := m.model_dims()
	rc := cuda.lm_head_screen_topk_batch_f16(out_ids, out_logits, x_f16, m.act.lm_head_w, rows,
		dims.vocab_size, dims.hidden_dim, top_k, m.streams.compute)
	if rc != 0 {
		return error('lm_head_screen_topk_batch_f16 failed: rc=${rc}')
	}
}

pub fn (m &Qwen4ExpModel) vision_token_ids() (u32, u32, u32) {
	if m.vision_enc != unsafe { nil } {
		vc := m.vision_enc.vcfg
		return u32(vc.vision_start_token_id), u32(vc.image_token_id), u32(vc.vision_end_token_id)
	}
	return u32(248053), u32(248056), u32(248054)
}

pub fn (m &Qwen4ExpModel) vision_spatial_merge_size() int {
	if m.vision_enc != unsafe { nil } && m.vision_enc.vcfg.spatial_merge_size > 0 {
		return m.vision_enc.vcfg.spatial_merge_size
	}
	return 2
}

pub fn (m &Qwen4ExpModel) vision_pixtral_break_config() (bool, u32) {
	if m.vision_enc != unsafe { nil } {
		vc := m.vision_enc.vcfg
		return vc.is_pixtral, u32(vc.image_break_token_id)
	}
	return false, u32(0)
}

pub fn (m &Qwen4ExpModel) kv_page_byte_layout() (int, u64, u64, u64, u64, u64, u64) {
	n_kv_layers := m.kv_bufs.kv_num_layers
	ps := if m.cfg.page_size > 0 { m.cfg.page_size } else { 256 }
	kv_h := if m.manifest.cfg.num_key_value_heads > 0 {
		m.manifest.cfg.num_key_value_heads
	} else {
		1
	}
	hd := if m.manifest.cfg.head_dim > 0 { m.manifest.cfg.head_dim } else { 128 }
	k_b := u64(ps) * u64(kv_h) * u64(hd / 2)
	ks_b := u64(ps) * u64(kv_h) * u64(hd / 16)
	km_b := u64(kv_h) * u64(hd) * 2
	v_b := k_b
	vs_b := ks_b
	total_bytes := if n_kv_layers > 0 {
		u64(n_kv_layers) * (k_b + ks_b + km_b + v_b + vs_b)
	} else {
		u64(0)
	}
	return n_kv_layers, k_b, ks_b, km_b, v_b, vs_b, total_bytes
}

pub fn (mut m Qwen4ExpModel) export_kv_page_bytes(pid int) ![]u8 {
	if m.active_arch.family == .nemochonk {
		return m.export_nc_kv_page_bytes(pid)!
	}
	n_kv_layers, k_b, ks_b, km_b, v_b, vs_b, total_bytes := m.kv_page_byte_layout()
	if pid < 0 {
		return error('export_kv_page_bytes: invalid page id ${pid}')
	}
	if m.kv_bufs.k_nvfp4 == unsafe { nil } || m.kv_bufs.k_scales_e4m3 == unsafe { nil }
		|| m.kv_bufs.k_mean_fp16 == unsafe { nil } || m.kv_bufs.v_nvfp4 == unsafe { nil }
		|| m.kv_bufs.v_scales_e4m3 == unsafe { nil } {
		return error('export_kv_page_bytes: KV device buffers not initialized')
	}
	if n_kv_layers <= 0 || total_bytes == 0 {
		return error('export_kv_page_bytes: invalid KV layout (layers=${n_kv_layers}, total_bytes=${total_bytes})')
	}
	next_p := u64(pid + 1)
	if next_p * k_b > m.kv_bufs.layer_k_stride || next_p * ks_b > m.kv_bufs.layer_ks_stride
		|| next_p * km_b > m.kv_bufs.layer_km_stride || next_p * v_b > m.kv_bufs.layer_v_stride
		|| next_p * vs_b > m.kv_bufs.layer_vs_stride {
		return error('export_kv_page_bytes: page ${pid} exceeds KV layer stride bounds')
	}
	rc_sync := cuda.stream_synchronize(m.streams.compute)
	if rc_sync != 0 {
		return error('export_kv_page_bytes: stream_synchronize failed: rc=${rc_sync}')
	}
	ps := if m.cfg.page_size > 0 { m.cfg.page_size } else { 256 }
	kv_h := if m.manifest.cfg.num_key_value_heads > 0 {
		m.manifest.cfg.num_key_value_heads
	} else {
		1
	}
	hd := if m.manifest.cfg.head_dim > 0 { m.manifest.cfg.head_dim } else { 128 }
	fp16_layer_bytes := u64(2) * u64(ps) * u64(kv_h) * u64(hd) * u64(2)
	fp16_total_bytes := u64(n_kv_layers) * fp16_layer_bytes
	mut fp16_slot := i32(-1)
	if m.kv_bufs.page_fp16_slot != unsafe { nil } && m.kv_bufs.sealkv_fp16 != unsafe { nil }
		&& m.kv_bufs.layer_sk_stride > 0 {
		rc_sl := m.streams.dma_d2h_sync(voidptr(&fp16_slot), unsafe { voidptr(u64(m.kv_bufs.page_fp16_slot) + u64(pid) * 4) }, u64(4))
		if rc_sl != 0 {
			return error('export_kv_page_bytes: page_fp16_slot D2H failed for page ${pid}: rc=${rc_sl}')
		}
	}
	include_fp16 := fp16_slot >= 0 && m.kv_bufs.sealkv_fp16 != unsafe { nil }
		&& m.kv_bufs.layer_sk_stride > 0
		&& u64(fp16_slot + 1) * fp16_layer_bytes <= m.kv_bufs.layer_sk_stride
	alloc_bytes := if include_fp16 { total_bytes + fp16_total_bytes } else { total_bytes }
	mut buf := []u8{len: int(alloc_bytes)}
	mut off := u64(0)
	up := u64(pid)
	for li in 0 .. n_kv_layers {
		uli := u64(li)
		rc_k := m.streams.dma_d2h_sync(unsafe { voidptr(u64(buf.data) + off) }, unsafe { voidptr(u64(m.kv_bufs.k_nvfp4) + uli * m.kv_bufs.layer_k_stride + up * k_b) }, k_b)
		if rc_k != 0 {
			return error('export_kv_page_bytes: k_nvfp4 D2H failed at layer ${li}: rc=${rc_k}')
		}
		off += k_b

		rc_ks := m.streams.dma_d2h_sync(unsafe { voidptr(u64(buf.data) + off) }, unsafe { voidptr(u64(m.kv_bufs.k_scales_e4m3) + uli * m.kv_bufs.layer_ks_stride + up * ks_b) }, ks_b)
		if rc_ks != 0 {
			return error('export_kv_page_bytes: k_scales_e4m3 D2H failed at layer ${li}: rc=${rc_ks}')
		}
		off += ks_b

		rc_km := m.streams.dma_d2h_sync(unsafe { voidptr(u64(buf.data) + off) }, unsafe { voidptr(u64(m.kv_bufs.k_mean_fp16) + uli * m.kv_bufs.layer_km_stride + up * km_b) }, km_b)
		if rc_km != 0 {
			return error('export_kv_page_bytes: k_mean_fp16 D2H failed at layer ${li}: rc=${rc_km}')
		}
		off += km_b

		rc_v := m.streams.dma_d2h_sync(unsafe { voidptr(u64(buf.data) + off) }, unsafe { voidptr(u64(m.kv_bufs.v_nvfp4) + uli * m.kv_bufs.layer_v_stride + up * v_b) }, v_b)
		if rc_v != 0 {
			return error('export_kv_page_bytes: v_nvfp4 D2H failed at layer ${li}: rc=${rc_v}')
		}
		off += v_b

		rc_vs := m.streams.dma_d2h_sync(unsafe { voidptr(u64(buf.data) + off) }, unsafe { voidptr(u64(m.kv_bufs.v_scales_e4m3) + uli * m.kv_bufs.layer_vs_stride + up * vs_b) }, vs_b)
		if rc_vs != 0 {
			return error('export_kv_page_bytes: v_scales_e4m3 D2H failed at layer ${li}: rc=${rc_vs}')
		}
		off += vs_b
	}
	if include_fp16 {
		uslot := u64(fp16_slot)
		for li in 0 .. n_kv_layers {
			uli := u64(li)
			rc_fp16 := m.streams.dma_d2h_sync(unsafe { voidptr(u64(buf.data) + off) }, unsafe { voidptr(u64(m.kv_bufs.sealkv_fp16) + uli * m.kv_bufs.layer_sk_stride + uslot * fp16_layer_bytes) }, fp16_layer_bytes)
			if rc_fp16 != 0 {
				return error('export_kv_page_bytes: sealkv_fp16 D2H failed at layer ${li}: rc=${rc_fp16}')
			}
			off += fp16_layer_bytes
		}
	}
	return buf
}

pub fn (mut m Qwen4ExpModel) import_kv_page_bytes(pid int, data []u8) ! {
	if m.active_arch.family == .nemochonk {
		m.import_nc_kv_page_bytes(pid, data)!
		return
	}
	n_kv_layers, k_b, ks_b, km_b, v_b, vs_b, total_bytes := m.kv_page_byte_layout()
	if pid < 0 {
		return error('import_kv_page_bytes: invalid page id ${pid}')
	}
	if m.kv_bufs.k_nvfp4 == unsafe { nil } || m.kv_bufs.k_scales_e4m3 == unsafe { nil }
		|| m.kv_bufs.k_mean_fp16 == unsafe { nil } || m.kv_bufs.v_nvfp4 == unsafe { nil }
		|| m.kv_bufs.v_scales_e4m3 == unsafe { nil } {
		return error('import_kv_page_bytes: KV device buffers not initialized')
	}
	if n_kv_layers <= 0 || total_bytes == 0 {
		return error('import_kv_page_bytes: invalid KV layout (layers=${n_kv_layers}, total_bytes=${total_bytes})')
	}
	ps := if m.cfg.page_size > 0 { m.cfg.page_size } else { 256 }
	kv_h := if m.manifest.cfg.num_key_value_heads > 0 {
		m.manifest.cfg.num_key_value_heads
	} else {
		1
	}
	hd := if m.manifest.cfg.head_dim > 0 { m.manifest.cfg.head_dim } else { 128 }
	fp16_total_bytes := u64(n_kv_layers) * u64(2) * u64(ps) * u64(kv_h) * u64(hd) * u64(2)
	if u64(data.len) != total_bytes && u64(data.len) != total_bytes + fp16_total_bytes {
		return error('import_kv_page_bytes: byte length mismatch (got ${data.len}, want ${total_bytes} or ${total_bytes + fp16_total_bytes})')
	}
	next_p := u64(pid + 1)
	if next_p * k_b > m.kv_bufs.layer_k_stride || next_p * ks_b > m.kv_bufs.layer_ks_stride
		|| next_p * km_b > m.kv_bufs.layer_km_stride || next_p * v_b > m.kv_bufs.layer_v_stride
		|| next_p * vs_b > m.kv_bufs.layer_vs_stride {
		return error('import_kv_page_bytes: page ${pid} exceeds KV layer stride bounds')
	}
	mut off := u64(0)
	up := u64(pid)
	for li in 0 .. n_kv_layers {
		uli := u64(li)
		rc_k := m.streams.dma_h2d_sync(unsafe { voidptr(u64(m.kv_bufs.k_nvfp4) + uli * m.kv_bufs.layer_k_stride + up * k_b) }, unsafe { voidptr(u64(data.data) + off) }, k_b)
		if rc_k != 0 {
			return error('import_kv_page_bytes: k_nvfp4 H2D failed at layer ${li}: rc=${rc_k}')
		}
		off += k_b

		rc_ks := m.streams.dma_h2d_sync(unsafe { voidptr(u64(m.kv_bufs.k_scales_e4m3) + uli * m.kv_bufs.layer_ks_stride + up * ks_b) }, unsafe { voidptr(u64(data.data) + off) }, ks_b)
		if rc_ks != 0 {
			return error('import_kv_page_bytes: k_scales_e4m3 H2D failed at layer ${li}: rc=${rc_ks}')
		}
		off += ks_b

		rc_km := m.streams.dma_h2d_sync(unsafe { voidptr(u64(m.kv_bufs.k_mean_fp16) + uli * m.kv_bufs.layer_km_stride + up * km_b) }, unsafe { voidptr(u64(data.data) + off) }, km_b)
		if rc_km != 0 {
			return error('import_kv_page_bytes: k_mean_fp16 H2D failed at layer ${li}: rc=${rc_km}')
		}
		off += km_b

		rc_v := m.streams.dma_h2d_sync(unsafe { voidptr(u64(m.kv_bufs.v_nvfp4) + uli * m.kv_bufs.layer_v_stride + up * v_b) }, unsafe { voidptr(u64(data.data) + off) }, v_b)
		if rc_v != 0 {
			return error('import_kv_page_bytes: v_nvfp4 H2D failed at layer ${li}: rc=${rc_v}')
		}
		off += v_b

		rc_vs := m.streams.dma_h2d_sync(unsafe { voidptr(u64(m.kv_bufs.v_scales_e4m3) + uli * m.kv_bufs.layer_vs_stride + up * vs_b) }, unsafe { voidptr(u64(data.data) + off) }, vs_b)
		if rc_vs != 0 {
			return error('import_kv_page_bytes: v_scales_e4m3 H2D failed at layer ${li}: rc=${rc_vs}')
		}
		off += vs_b
	}
	if m.kv_bufs.page_fp16_slot != unsafe { nil } {
		rc_ms := cuda.memset_async(unsafe { voidptr(u64(m.kv_bufs.page_fp16_slot) + up * 4) }, 0xff, 4, m.streams.compute)
		if rc_ms != 0 {
			return error('import_kv_page_bytes: page_fp16_slot memset failed: rc=${rc_ms}')
		}
		rc_sync := cuda.stream_synchronize(m.streams.compute)
		if rc_sync != 0 {
			return error('import_kv_page_bytes: stream_synchronize failed: rc=${rc_sync}')
		}
	}
}

fn (m &Qwen4ExpModel) yarn_attn_factor() f32 {
	if m.yarn_fac > 1.0 {
		return f32(0.1 * math.log(f64(m.yarn_fac)) + 1.0)
	}
	return f32(1.0)
}
