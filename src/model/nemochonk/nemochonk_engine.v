// NemoChonkEngine owns all 88 nemochonk_*.v methods and splits the former
// 196-field NemoChonkRuntimeState into 9 cohesive sub-structs (max 39 fields).
module nemochonk

import config
import cuda
import loader.manifest as loader_manifest
import loader.runtime as loader_rt
import model.qwen4.infra
import model.qwen4.runtime as q4rt
import multimodal
import sync

pub struct NcWeightsState {
pub mut:
	loaded                   bool
	tok_embeddings           voidptr
	tok_embeddings_lin       infra.LinearTensor
	final_norm               voidptr
	output_lin               infra.LinearTensor
	wide_res_readout_logit   &f32 = unsafe { nil }
	layers                   []NemoChonkLayerWeights
	mtp                      NemoChonkMtpWeights
	owned_dev_ptrs           []voidptr
	lmhead_pruned_disabled   bool
	lmhead_pruned_planes     voidptr
	lmhead_pruned_scales     voidptr
	lmhead_pruned_num_planes i32
	lmhead_pruned_topk_ids   &i32 = unsafe { nil }
	lmhead_pruned_topk_vals  &f32 = unsafe { nil }
	lmhead_pruned_survivors  &i32 = unsafe { nil }
	lmhead_pruned_logits_f32 &f32 = unsafe { nil }
}

pub struct NcGdpState {
pub mut:
	max_slots                      int
	gdp_conv_q                     [][]voidptr
	gdp_conv_k                     [][]voidptr
	gdp_conv_v                     [][]voidptr
	gdp_ssm_state                  [][]&f32
	d_gdp_conv_q_ptrs              []&voidptr
	d_gdp_conv_k_ptrs              []&voidptr
	d_gdp_conv_v_ptrs              []&voidptr
	d_gdp_ssm_ptrs                 []&voidptr
	d_gdp_conv_q_layer_ptrs        &voidptr = unsafe { nil }
	d_gdp_conv_k_layer_ptrs        &voidptr = unsafe { nil }
	d_gdp_conv_v_layer_ptrs        &voidptr = unsafe { nil }
	d_gdp_ssm_layer_ptrs           &voidptr = unsafe { nil }
	d_verify_gdp_conv_q_ptrs       []&voidptr
	d_verify_gdp_conv_k_ptrs       []&voidptr
	d_verify_gdp_conv_v_ptrs       []&voidptr
	d_verify_gdp_ssm_ptrs          []&voidptr
	d_verify_gdp_conv_q_layer_ptrs &voidptr = unsafe { nil }
	d_verify_gdp_conv_k_layer_ptrs &voidptr = unsafe { nil }
	d_verify_gdp_conv_v_layer_ptrs &voidptr = unsafe { nil }
	d_verify_gdp_ssm_layer_ptrs    &voidptr = unsafe { nil }
	d_stage_gdp_conv_q_ptrs        []&voidptr
	d_stage_gdp_conv_k_ptrs        []&voidptr
	d_stage_gdp_conv_v_ptrs        []&voidptr
	d_stage_gdp_ssm_ptrs           []&voidptr
	d_stage_gdp_conv_q_layer_ptrs  &voidptr = unsafe { nil }
	d_stage_gdp_conv_k_layer_ptrs  &voidptr = unsafe { nil }
	d_stage_gdp_conv_v_layer_ptrs  &voidptr = unsafe { nil }
	d_stage_gdp_ssm_layer_ptrs     &voidptr = unsafe { nil }
}

pub struct NcDsaState {
pub mut:
	dsa_use_fp8                bool
	dsa_k_cache                [][]voidptr
	dsa_v_cache                [][]voidptr
	dsa_idx_k_cache            [][]voidptr
	dsa_k_scale                [][]voidptr
	dsa_v_scale                [][]voidptr
	dsa_idx_k_scale            [][]voidptr
	d_dsa_k_ptrs               []&voidptr
	d_dsa_v_ptrs               []&voidptr
	d_dsa_idx_k_ptrs           []&voidptr
	d_dsa_k_scale_ptrs         []&voidptr
	d_dsa_v_scale_ptrs         []&voidptr
	d_dsa_idx_k_scale_ptrs     []&voidptr
	dsa_kv_cap                 int
	dsa_slot_caps              []int
	dsa_kv_lens                []int
	dsa_page_cache             map[int][]u8
	dsa_cache_mu               sync.Mutex
	dsa_cache_bytes            u64
	dsa_cache_lru              map[int]u64
	dsa_cache_seq              u64
	dsa_cache_max_bytes        u64
	mtp_dsa_k_cache            []voidptr
	mtp_dsa_v_cache            []voidptr
	mtp_dsa_idx_k_cache        []voidptr
	mtp_dsa_k_scale            []voidptr
	mtp_dsa_v_scale            []voidptr
	mtp_dsa_idx_k_scale        []voidptr
	d_mtp_dsa_k_ptrs           &voidptr = unsafe { nil }
	d_mtp_dsa_v_ptrs           &voidptr = unsafe { nil }
	d_mtp_dsa_idx_k_ptrs       &voidptr = unsafe { nil }
	d_mtp_dsa_k_scale_ptrs     &voidptr = unsafe { nil }
	d_mtp_dsa_v_scale_ptrs     &voidptr = unsafe { nil }
	d_mtp_dsa_idx_k_scale_ptrs &voidptr = unsafe { nil }
	mtp_dsa_slot_caps          []int
	mtp_dsa_kv_lens            []int
}

pub struct NcSlotsState {
pub mut:
	saved_mtp_dsa_kv_lens     []int
	stage_gdp_conv_q          [][]voidptr
	stage_gdp_conv_k          [][]voidptr
	stage_gdp_conv_v          [][]voidptr
	stage_gdp_ssm_state       [][]&f32
	saved_dsa_kv_lens         []int
	stage_slot_allocated      []bool
	stage_slot_valid          []bool
	verify_gdp_conv_q         [][][]voidptr
	verify_gdp_conv_k         [][][]voidptr
	verify_gdp_conv_v         [][][]voidptr
	verify_gdp_ssm_state      [][][]&f32
	verify_hidden_f16         []voidptr
	verify_hidden_caps        []int
	verify_hidden_large_f16   []voidptr
	verify_hidden_staging_f16 voidptr
	verify_slot_allocated     []bool
	verify_slot_stride        []int
	verify_slot_toks          [][]u32
	pending_mtp_h             []voidptr
	pending_mtp_valid         []bool
	pending_mtp_pos           []int
	proj_keep_q               [][]voidptr
	proj_keep_k               [][]voidptr
	proj_keep_v               [][]voidptr
	proj_keep_beta            [][]voidptr
	proj_keep_decay           [][]voidptr
	proj_keep_slot_stride     []int
	proj_keep_slot_cap        []int
}

pub struct NcScratchState {
pub mut:
	wide_res_state     voidptr
	norm_buf           voidptr
	shortcut_norm_buf  voidptr
	sub_out_buf        voidptr
	q_buf              voidptr
	k_buf              voidptr
	v_buf              voidptr
	attn_out_buf       voidptr
	gdp_gate_buf       voidptr
	gdp_decay_buf      voidptr
	gdp_beta_buf       voidptr
	idx_q_buf          voidptr
	idx_k_buf          voidptr
	idx_w_buf          voidptr
	idx_topk_buf       &i32 = unsafe { nil }
	ffn_h_buf          voidptr
	ffn_act_buf        voidptr
	moe_ids_buf        &i32 = unsafe { nil }
	moe_ids_pinned     voidptr
	moe_ids_pinned_cap int
	moe_weights_buf    &f32 = unsafe { nil }
	moe_latent_buf     voidptr
	moe_sum_buf        voidptr
	moe_norm_buf       voidptr
	moe_exp_h_buf      voidptr
	moe_exp_act_buf    voidptr
	moe_exp_out_buf    voidptr
	moe_batched_h_buf  voidptr
	moe_scalar_w_buf   &f32 = unsafe { nil }
	exl3_work_x        voidptr
	exl3_work_x_aux    voidptr
	logits_f16_buf     voidptr
	logits_f32_buf     &f32 = unsafe { nil }
	mtp_e_buf          voidptr
	mtp_h_buf          voidptr
	mtp_cat_buf        voidptr
	mtp_proj_buf       voidptr
	last_hidden_f16    voidptr
	scratch_rows_cap   int
}

pub struct NcIoState {
pub mut:
	d_token_ids       &i32 = unsafe { nil }
	d_logprobs        &f32 = unsafe { nil }
	d_pos             &i32 = unsafe { nil }
	d_slot_ids        &i32 = unsafe { nil }
	d_positions       &i32 = unsafe { nil }
	h_pinned_meta     &i32 = unsafe { nil }
	h_pinned_out      &i32 = unsafe { nil }
	h_pinned_mtp_toks &i32 = unsafe { nil }
	d_mtp_out_ids     &i32 = unsafe { nil }
	h_pinned_mtp_meta &i32 = unsafe { nil }
	h_pinned_mtp_out  &i32 = unsafe { nil }
}

pub struct NcFeatureState {
pub mut:
	mtp_shortlist_disabled   bool
	mtp_shortlist_num_blocks int
	d_mtp_shortlist_blocks   &i32 = unsafe { nil }
	d_mtp_sl_vals            &f32 = unsafe { nil }
	d_mtp_sl_ids             &i32 = unsafe { nil }
	mtp_subvocab             NemoChonkMtpSubvocabState
	mtp_ring_enabled         bool
	mtp_coprune_enabled      bool
	mtp_coprune_k_min        int
	mtp_coprune_window       []i32
	treewy_enabled           bool
	treewy_ready             bool
	treewy_q_norm            voidptr
	treewy_k_norm            voidptr
	treewy_v_in              voidptr
	treewy_beta_in           voidptr
	treewy_g_step            &f32 = unsafe { nil }
	treewy_parent_idx        &i32 = unsafe { nil }
	treewy_out_raw           voidptr
	treewy_out_states        &f32 = unsafe { nil }
	unwrite_enabled          bool
	unwrite_u_log            [][]&f32
	unwrite_k_log            [][]&f32
	unwrite_gamma_log        [][]&f32
	unwrite_fallback_flags   [][]&i32
	unwrite_slot_m           []int
	unwrite_slot_ready       []bool
}

pub struct NcGraphsState {
pub mut:
	decode_graph          cuda.GraphBucketRunner
	decode_graph_captured map[int]bool
	verify_graph          cuda.GraphBucketRunner
	verify_graph_captured map[int]bool
	mtp_graph             cuda.GraphBucketRunner
	mtp_graph_captured    map[int]bool
}

pub struct NcTelemetryState {
pub mut:
	mtp_desync_skips        u64
	mtp_coprune_reused      u64
	treewy_last_used_branch bool
	prof_checked            bool
	prof_enabled            bool
	prof_decode_printed     int
	prof                    NemoChonkStageProf
}

pub struct NemoChonkRuntimeState {
pub mut:
	weights   NcWeightsState
	gdp       NcGdpState
	dsa       NcDsaState
	slots     NcSlotsState
	scratch   NcScratchState
	io        NcIoState
	feat      NcFeatureState
	graphs    NcGraphsState
	telemetry NcTelemetryState
}

@[heap]
pub struct NemoChonkEngine {
pub mut:
	nc             NemoChonkRuntimeState
	active_arch    infra.ArchFamilyDescriptor
	env            infra.NemoChonkEnvConfig
	arenas         &q4rt.Qwen4Arenas            = unsafe { nil }
	weight_loader  &q4rt.Qwen4WeightLoader      = unsafe { nil }
	exlr8          &infra.Exlr8WeightsState     = unsafe { nil }
	vision_enc     &multimodal.VisionEncoder    = unsafe { nil }
	aux_ring       &infra.AuxH2dRing            = unsafe { nil }
	bias           &infra.LogitBiasState        = unsafe { nil }
	ptrs           &q4rt.ArenaScratchPtrs       = unsafe { nil }
	streams        cuda.StreamPair
	manifest       loader_manifest.ModelManifest
	cfg            config.RuntimeConfig
	device_arena   &loader_rt.DeviceArena       = unsafe { nil }
	graph_runner   &cuda.GraphBucketRunner      = unsafe { nil }
	obs            ?infra.StepObserver
	forward_step_cb fn (&infra.ForwardBatch) !infra.ForwardResult = unsafe { nil }
}

pub fn (e &NemoChonkEngine) is_loaded() bool {
	return e.nc.weights.loaded
}

pub fn (e &NemoChonkEngine) max_slots() int {
	return e.nc.gdp.max_slots
}

pub fn (mut e NemoChonkEngine) set_max_slots(n int) {
	e.nc.gdp.max_slots = n
}

pub fn (e &NemoChonkEngine) dsa_kv_cap() int {
	return e.nc.dsa.dsa_kv_cap
}

pub fn (mut e NemoChonkEngine) set_dsa_kv_cap(cap int) {
	e.nc.dsa.dsa_kv_cap = cap
}

pub fn (e &NemoChonkEngine) dsa_kv_lens() []int {
	return e.nc.dsa.dsa_kv_lens
}

pub fn (e &NemoChonkEngine) stage_valid_lens() (int, int) {
	return e.nc.slots.stage_slot_valid.len, e.nc.slots.verify_slot_stride.len
}

pub fn (e &NemoChonkEngine) is_slot_staged(sid int) bool {
	return sid >= 0 && sid < e.nc.slots.stage_slot_valid.len && e.nc.slots.stage_slot_valid[sid]
}

pub fn (e &NemoChonkEngine) is_slot_strided(sid int) bool {
	return sid >= 0 && sid < e.nc.slots.verify_slot_stride.len && e.nc.slots.verify_slot_stride[sid] != 0
}

pub fn (e &NemoChonkEngine) saved_dsa_kv_len(sid int) int {
	if sid >= 0 && sid < e.nc.slots.saved_dsa_kv_lens.len {
		return e.nc.slots.saved_dsa_kv_lens[sid]
	}
	return 0
}

pub fn (mut e NemoChonkEngine) invalidate_main_graphs() {
	if e.nc.graphs.decode_graph_captured.len > 0 {
		e.nc.graphs.decode_graph.invalidate_captured()
		e.nc.graphs.decode_graph_captured.clear()
	}
	if e.nc.graphs.verify_graph_captured.len > 0 {
		e.nc.graphs.verify_graph.invalidate_captured()
		e.nc.graphs.verify_graph_captured.clear()
	}
}
