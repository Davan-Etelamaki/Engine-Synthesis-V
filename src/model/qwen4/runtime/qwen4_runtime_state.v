// Pointer/ref-backed runtime owner structs for model.qwen4.runtime (Rule 22):
// Qwen4Arenas, Qwen4MtpRuntime, Qwen4SlotBank, Qwen4WeightLoader, HostKvStager.
module runtime

import config
import cuda
import kv.alloc
import kv.codecs
import loader.manifest as loader_manifest
import loader.ple
import loader.runtime as loader_rt
import model.adapters
import model.dflash
import model.qwen4.infra
import multimodal

@[heap]
pub struct ArenaScratchPtrs {
pub mut:
	kv_host_stage_dev        voidptr
	kv_host_stage_cap        u64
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
	d_lev_probs              &f32 = unsafe { nil }
	d_lev_bonus              &i32 = unsafe { nil }
	loopcd_ref_hidden        voidptr
	loopcd_ref_cap           u64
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
}

@[heap]
pub struct ArenaPinnedState {
pub mut:
	step_meta_pinned         voidptr
	step_meta_cap            u64
	step_meta_parity         int
	step_meta_ev             [2]cuda.Event
	step_meta_ev_armed       [2]bool
	sample_out_pinned        voidptr
	sample_out_cap           u64
	sample_sync_ev           cuda.Event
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
}

@[heap]
pub struct Qwen4Arenas {
pub mut:
	cfg                      config.RuntimeConfig
	manifest                 loader_manifest.ModelManifest
	arena                    loader_rt.ArenaAllocator
	device_arena             loader_rt.DeviceArena
	streams                  cuda.StreamPair
	layers                   []infra.LayerSpec
	gdn_layers               []int
	qsa_layers               []int
	layer_weights            []infra.LayerRuntimeWeights
	active_arch              infra.ArchFamilyDescriptor
	vision_tower             infra.VisionTowerSpec
	act                      infra.ActivationScratch
	gdn_bufs                 infra.GdnRuntimeBuffers
	kv_bufs                  infra.KvRuntimeBuffers
	hc_slots                 infra.HyperConnectionSlots
	async_attn               infra.AsyncAttnState
	ple                      ?ple.PleTable
	ple_state                infra.PleRuntimeState
	ple_row_bytes            int = 256
	ple_clock_cache          &infra.PleFourWayClockCache = unsafe { nil }
	ple_clock_path           string
	gdn_milestone_uva        &infra.GdnMilestoneUvaCache = unsafe { nil }
	gdn_milestone_slots      int
	host_embed_uva           &infra.HostEmbedUvaBinding = unsafe { nil }
	host_embed_uva_bytes     u64
	host_embed               infra.HostEmbedTable
	ple_gather_cfg           infra.PleGatherConfig
	prefill_head_alias_plan  infra.PrefillHeadAliasPlan
	photon_hier              codecs.PhotonHierarchy
	prefetch_ctrl            alloc.InterLayerPrefetchController
	prefetch_ready           bool
	mtp_head                 infra.MtpHeadDesc
	graph_runner             cuda.GraphBucketRunner
	vram_arena               TwoPassVramArena
	weight_arena             ChunkedWeightArena
	dflash                   &dflash.DFlashDrafter     = unsafe { nil }
	vision_enc               &multimodal.VisionEncoder = unsafe { nil }
	aux_ring                 &infra.AuxH2dRing     = &infra.AuxH2dRing{}
	bias                     &infra.LogitBiasState = &infra.LogitBiasState{}
	ptrs                     &ArenaScratchPtrs     = &ArenaScratchPtrs{}
	pinned                   &ArenaPinnedState     = &ArenaPinnedState{}
	nc_hooks                 infra.NcArenaHooks
	nc_resize_slots_cb       fn (int) ! = unsafe { nil }
	nc_close_cb              fn () = unsafe { nil }
	lora_close_cb            fn () = unsafe { nil }
	ephemeral_clear_cb       fn () = unsafe { nil }
	dflash_close_cb          fn () = unsafe { nil }
	vision_close_cb          fn () = unsafe { nil }
	reordered_clear_cb       fn () = unsafe { nil }
	fused_lora_free_cb       fn () = unsafe { nil }
	flush_moe_heat_cb        fn () = unsafe { nil }
	close_moe_heat_cb        fn () = unsafe { nil }
	ext_init_warmup_cb       fn () = unsafe { nil }
	flush_gdn_deltalog_cb    fn (int) ! = unsafe { nil }
	mtp_hot_cache_free_cb    fn () = unsafe { nil }
	mtp_pop_pinned_free_cb   fn () = unsafe { nil }
	aqua_release_cb          fn () = unsafe { nil }
}

pub fn (a &Qwen4Arenas) model_dims() infra.ModelDims {
	c := a.manifest.cfg
	hidden_dim := if c.hidden_size > 0 { c.hidden_size } else { 2048 }
	head_dim := if c.head_dim > 0 { c.head_dim } else { 128 }
	return infra.ModelDims{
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
		page_size:    if a.cfg.page_size > 0 { a.cfg.page_size } else { 256 }
		rms_eps:      if c.rms_norm_eps > 0 { c.rms_norm_eps } else { f32(1e-6) }
		rope_theta:   if c.rope_theta > 1.0 { c.rope_theta } else { f32(10000000.0) }
		orig_max:     if c.original_max_position_embeddings > 0 {
			c.original_max_position_embeddings
		} else {
			32768
		}
	}
}

pub fn (a &Qwen4Arenas) mtp_max_kv_slots_for(slot int) int {
	if slot >= 0 && slot < a.mtp_head.max_kv_slots_per_slot.len
		&& a.mtp_head.max_kv_slots_per_slot[slot] > 0 {
		return a.mtp_head.max_kv_slots_per_slot[slot]
	}
	return a.mtp_head.max_kv_slots
}

pub fn (mut a Qwen4Arenas) set_mtp_max_kv_slots(slot int, val int) {
	if val <= 0 {
		return
	}
	if slot >= 0 {
		for a.mtp_head.max_kv_slots_per_slot.len <= slot {
			a.mtp_head.max_kv_slots_per_slot << 0
		}
		a.mtp_head.max_kv_slots_per_slot[slot] = val
	}
	a.mtp_head.max_kv_slots = val
}

pub fn (a &Qwen4Arenas) run_linear(x voidptr, t &infra.LinearTensor, y voidptr, rows int, k_dim int, n_dim int) int {
	if t.w == unsafe { nil } {
		return cuda.es_err_invalid_arg
	}
	if t.is_exl3 {
		return cuda.gemv_exl3_had(x, t.w, t.suh, t.svh, a.act.work_x, y, i32(rows), i32(k_dim), i32(n_dim), i32(t.bpw), i32(t.cb), a.streams.compute)
	}
	if t.sc == unsafe { nil } {
		return cuda.gemv_dense(x, t.w, y, i32(rows), i32(k_dim), i32(n_dim), 0, a.streams.compute)
	}
	return cuda.gemv_nvfp4(x, t.w, t.sc, t.global_sc, y, i32(rows), i32(k_dim), i32(n_dim), a.streams.compute)
}

pub fn (a &Qwen4Arenas) kv_page_byte_layout() (int, u64, u64, u64, u64, u64, u64) {
	n_kv_layers := a.kv_bufs.kv_num_layers
	ps := if a.cfg.page_size > 0 { a.cfg.page_size } else { 256 }
	kv_h := if a.manifest.cfg.num_key_value_heads > 0 {
		a.manifest.cfg.num_key_value_heads
	} else {
		1
	}
	hd := if a.manifest.cfg.head_dim > 0 { a.manifest.cfg.head_dim } else { 128 }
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

@[heap]
pub struct Qwen4MtpRuntime {
pub mut:
	arenas              &Qwen4Arenas          = unsafe { nil }
	dflash              &dflash.DFlashDrafter = unsafe { nil }
	lora_stack          &adapters.LoraStack   = unsafe { nil }
	slot_bank           &Qwen4SlotBank        = unsafe { nil }
	hot_cache           MtpHotBlocksCache
	pop_pinned          MtpPopPinnedPool
	hot_blocks_cfg      int
	aqua_enabled        bool
	sgf_enabled         bool
	obs                 ?infra.StepObserver
	dflash_ready_cb     fn () bool = unsafe { nil }
	forward_step_cb     fn (&infra.ForwardBatch) !infra.ForwardResult = unsafe { nil }
	run_qsa_attn_cb     fn (&infra.LayerRuntimeWeights, string, bool, int, int, int, int, int, int, int, int, int, int, int, int, int, f32, f32, int, f32, i32, bool, bool, bool, &u16, voidptr, voidptr, []i32, []i32) ! = unsafe { nil }
	run_moe_exl3_cb     fn (&infra.LayerRuntimeWeights, string, int, int, int, int, int, int, f32, bool) ! = unsafe { nil }
	yarn_attn_factor_cb fn () f32 = unsafe { nil }
}

pub fn (mut rt Qwen4MtpRuntime) free_hot_cache() {
	if rt.arenas != unsafe { nil } {
		if !rt.arenas.device_arena.dry_run && cuda.is_cuda_enabled()
			&& rt.arenas.streams.compute != unsafe { nil } {
			cuda.stream_synchronize(rt.arenas.streams.compute)
		}
		rt.arenas.graph_runner.invalidate_captured()
	}
	if rt.hot_cache.d_hot_blocks != unsafe { nil } {
		cuda.free_device(voidptr(rt.hot_cache.d_hot_blocks))
		rt.hot_cache.d_hot_blocks = unsafe { nil }
		rt.hot_cache.num_hot = 0
	}
	if rt.hot_cache.d_block_proto != unsafe { nil } {
		cuda.free_device(rt.hot_cache.d_block_proto)
		rt.hot_cache.d_block_proto = unsafe { nil }
	}
	if rt.hot_cache.d_pinned_blocks != unsafe { nil } {
		cuda.free_device(voidptr(rt.hot_cache.d_pinned_blocks))
		rt.hot_cache.d_pinned_blocks = unsafe { nil }
		rt.hot_cache.num_pinned = 0
	}
	if rt.hot_cache.d_dyn_hot_blocks != unsafe { nil } {
		cuda.free_device(voidptr(rt.hot_cache.d_dyn_hot_blocks))
		rt.hot_cache.d_dyn_hot_blocks = unsafe { nil }
	}
}

pub fn (mut rt Qwen4MtpRuntime) free_pop_pinned() {
	for si := 0; si < 2; si++ {
		if rt.pop_pinned.slots[si].ptr != unsafe { nil } {
			cuda.free_host_pinned(rt.pop_pinned.slots[si].ptr)
			rt.pop_pinned.slots[si].ptr = unsafe { nil }
			rt.pop_pinned.slots[si].cap = 0
		}
	}
}

@[heap]
pub struct Qwen4SlotBank {
pub mut:
	arenas                   &Qwen4Arenas          = unsafe { nil }
	dflash                   &dflash.DFlashDrafter = unsafe { nil }
	mtp_rt                   &Qwen4MtpRuntime      = unsafe { nil }
	nc_hooks                 infra.NcSlotHooks
	nc_reset_slot_cb         fn (int) !            = unsafe { nil }
	nc_commit_stage_cb       fn ([]int)            = unsafe { nil }
	nc_restore_slot_cb       fn (int) !            = unsafe { nil }
	nc_gdp_milestone_bytes_cb fn () u64            = unsafe { nil }
	nc_snapshot_milestone_cb fn (int, voidptr) !([]i64, int) = unsafe { nil }
	nc_restore_milestone_cb  fn (int, voidptr, []i64, int) ! = unsafe { nil }
	dflash_ready_cb          fn () bool            = unsafe { nil }
	forward_step_cb          fn (&infra.ForwardBatch) !infra.ForwardResult = unsafe { nil }
	clear_sgf_slot_cb        fn (int)              = unsafe { nil }
	yarn_fac                 f32 = 1.5
}

@[heap]
pub struct Qwen4WeightLoader {
pub mut:
	arenas                   &Qwen4Arenas              = unsafe { nil }
	exlr8                    &infra.Exlr8WeightsState  = unsafe { nil }
	vision_enc               &multimodal.VisionEncoder = unsafe { nil }
	dflash                   &dflash.DFlashDrafter     = unsafe { nil }
	fitq_weights             FitqWeightsState
	aqua_state               AquaKvRuntimeState
	debug_bands              bool
	loaded_tensors           int
	load_nc_weights_cb        fn (bool) !int                    = unsafe { nil }
	maybe_load_folded_lora_cb fn (bool) !                       = unsafe { nil }
	probe_band_cb             fn (string, voidptr, []f32, int) ! = unsafe { nil }
	ensure_mtp_hot_blocks_cb  fn (int) (&u16, int)              = unsafe { nil }
}

@[heap]
pub struct HostKvStager {
pub mut:
	arenas                 &Qwen4Arenas                 = unsafe { nil }
	main_sink_ring         infra.MainSinkRingConfig
	main_sink_ring_state   infra.MainSinkRingState
	sgf_ctrl               &codecs.SgfOrbitalController = unsafe { nil }
	sink_ring_rehydrate_cb ?codecs.RehydrateFn
	sink_ring_conv_id      string
	sink_ring_sys_prompt   string
	sink_ring_prompt       string
	sink_ring_is_followup  bool
	sink_ring_sem_scores   map[string]f64
	sink_ring_rehydrated   []codecs.SgfExactToken
}
