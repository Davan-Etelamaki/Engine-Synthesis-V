module model

import cuda
import loader

fn (m &Qwen4ExpModel) gdn_milestone_elem_count() int {
	n_gdn := m.gdn_layers.len
	if n_gdn <= 0 {
		return 0
	}
	cs, ss := m.manifest.cfg.gdn_state_strides()
	elems_per_layer := (cs / u64(2)) + (ss / u64(4))
	if elems_per_layer == 0 || u64(n_gdn) > u64(max_int) / elems_per_layer {
		return 0
	}
	return int(u64(n_gdn) * elems_per_layer)
}

fn (mut m Qwen4ExpModel) ensure_optional_host_uva_caches() ! {
	if m.ple_clock_cache == unsafe { nil } && m.ple_clock_path.len > 0 {
		ple := m.ple or {
			return error('ensure_optional_host_uva_caches: ple_clock_path set without loaded PLE metadata')
		}
		if !ple.raw_bf16 || ple.shards.len != 1 || ple.row_bytes <= 0 {
			return error('ensure_optional_host_uva_caches: ple_clock_cache requires single-shard raw_bf16 PLE table')
		}
		if ple.data_offset > ple_max_i64 || ple.shards[0].offset > ple_max_i64 - ple.data_offset {
			return error('ensure_optional_host_uva_caches: PLE shard base offset overflows i64')
		}
		base_off := i64(ple.data_offset + ple.shards[0].offset)
		mut c := new_ple_four_way_clock_cache(m.ple_clock_path, base_off, 64, ple.row_bytes)!
		m.ple_clock_cache = &c
	}
	if m.gdn_milestone_uva == unsafe { nil } && m.gdn_milestone_slots > 0 {
		gdn_elems := m.gdn_milestone_elem_count()
		if gdn_elems <= 0 {
			return error('ensure_optional_host_uva_caches: invalid GDN milestone element count ${gdn_elems}')
		}
		mut mc := new_gdn_milestone_uva_cache(m.gdn_milestone_slots, gdn_elems, u64(2 * 1024 * 1024 * 1024))!
		m.gdn_milestone_uva = &mc
	}
	if m.host_embed_uva == unsafe { nil } && m.host_embed_uva_bytes > 0 {
		mut eb := register_host_embed_uva_region(m.host_embed_uva_bytes, u64(2 * 1024 * 1024 * 1024))!
		m.host_embed_uva = &eb
	}
}

pub fn (mut m Qwen4ExpModel) close() {
	m.graph_runner.invalidate_captured()
	m.tap_sel.clear()
	m.reordered_experts.clear()
	m.moe_reorder_counts.clear()
	m.moe_reorder_steps.clear()
	m.moe_reorder_applied.clear()
	if m.kv_host_stage_dev != unsafe { nil } {
		cuda.free_device(m.kv_host_stage_dev)
		m.kv_host_stage_dev = unsafe { nil }
		m.kv_host_stage_cap = 0
	}
	if mut p := m.ple {
		p.close()
	}
	if m.ple_clock_cache != unsafe { nil } {
		m.ple_clock_cache.close() or {
			eprintln('[model] WARN: ple_clock_cache close failed: ${err}')
		}
		m.ple_clock_cache = unsafe { nil }
	}
	if m.gdn_milestone_uva != unsafe { nil } {
		mut gdn_closed := true
		m.gdn_milestone_uva.close() or {
			gdn_closed = false
			eprintln('[model] ERROR: gdn_milestone_uva close failed: ${err}')
		}
		if gdn_closed {
			m.gdn_milestone_uva = unsafe { nil }
		}
	}
	if m.host_embed_uva != unsafe { nil } {
		mut eb_closed := true
		m.host_embed_uva.close() or {
			eb_closed = false
			eprintln('[model] ERROR: host_embed_uva close failed: ${err}')
		}
		if eb_closed {
			m.host_embed_uva = unsafe { nil }
		}
	}
	if m.fused_lora_w_folded != unsafe { nil } {
		cuda.free_device(m.fused_lora_w_folded)
		m.fused_lora_w_folded = unsafe { nil }
	}
	if m.fused_lora_workspace != unsafe { nil } {
		cuda.free_device(voidptr(m.fused_lora_workspace))
		m.fused_lora_workspace = unsafe { nil }
	}
	if m.fused_lora_done_counter != unsafe { nil } {
		cuda.free_device(voidptr(m.fused_lora_done_counter))
		m.fused_lora_done_counter = unsafe { nil }
	}
	m.fused_lora_epoch = 0
	if m.ple_state.emb_f16_dev != unsafe { nil } {
		cuda.free_device(m.ple_state.emb_f16_dev)
		m.ple_state.emb_f16_dev = unsafe { nil }
		m.ple_state.emb_f16_cap = 0
	}
	if m.ple_state.emb_bf16_dev != unsafe { nil } {
		cuda.free_device(m.ple_state.emb_bf16_dev)
		m.ple_state.emb_bf16_dev = unsafe { nil }
		m.ple_state.emb_bf16_cap = 0
	}
	if m.ple_state.table_bf16_dev != unsafe { nil } {
		cuda.free_device(m.ple_state.table_bf16_dev)
		m.ple_state.table_bf16_dev = unsafe { nil }
	}
	if m.ple_state.d_head_offsets != unsafe { nil } {
		cuda.free_device(voidptr(m.ple_state.d_head_offsets))
		m.ple_state.d_head_offsets = unsafe { nil }
	}
	if m.ple_state.d_head_vocab_sizes != unsafe { nil } {
		cuda.free_device(voidptr(m.ple_state.d_head_vocab_sizes))
		m.ple_state.d_head_vocab_sizes = unsafe { nil }
	}
	if m.ple_state.d_layer_multipliers != unsafe { nil } {
		cuda.free_device(voidptr(m.ple_state.d_layer_multipliers))
		m.ple_state.d_layer_multipliers = unsafe { nil }
	}
	if m.ple_state.d_slot_tok_hist != unsafe { nil } {
		cuda.free_device(voidptr(m.ple_state.d_slot_tok_hist))
		m.ple_state.d_slot_tok_hist = unsafe { nil }
	}
	m.ple_state.gpu_table_ready = false
	if m.ple_state.ple_host_pinned != unsafe { nil } {
		cuda.free_host_pinned(m.ple_state.ple_host_pinned)
		m.ple_state.ple_host_pinned = unsafe { nil }
		m.ple_state.ple_host_cap = 0
	}
	if m.ple_state.cast_done_ev != unsafe { nil } {
		cuda.event_destroy(m.ple_state.cast_done_ev)
		m.ple_state.cast_done_ev = unsafe { nil }
		m.ple_state.cast_done_armed = false
	}
	for si := 0; si < 2; si++ {
		if m.ple_state.ple_dma_slot_ev[si] != unsafe { nil } {
			cuda.event_destroy(m.ple_state.ple_dma_slot_ev[si])
			m.ple_state.ple_dma_slot_ev[si] = unsafe { nil }
		}
		m.ple_state.ple_dma_slot_in_flight[si] = false
	}
	m.ple_state.ple_dma_in_flight = false
	m.ple_state.ple_dma_next_slot = 0
	if m.step_meta_pinned != unsafe { nil } {
		cuda.free_host_pinned(m.step_meta_pinned)
		m.step_meta_pinned = unsafe { nil }
		m.step_meta_cap = 0
	}
	for hi := 0; hi < 2; hi++ {
		if m.step_meta_ev[hi] != unsafe { nil } {
			cuda.event_destroy(m.step_meta_ev[hi])
			m.step_meta_ev[hi] = unsafe { nil }
			m.step_meta_ev_armed[hi] = false
		}
	}
	if m.sample_sync_ev != unsafe { nil } {
		cuda.event_destroy(m.sample_sync_ev)
		m.sample_sync_ev = unsafe { nil }
	}
	for ai := 0; ai < 8; ai++ {
		if m.aux_h2d_ev_ring[ai] != unsafe { nil } {
			cuda.event_destroy(m.aux_h2d_ev_ring[ai])
			m.aux_h2d_ev_ring[ai] = unsafe { nil }
			m.aux_h2d_armed_ring[ai] = false
		}
		if m.aux_h2d_pinned_ring[ai] != unsafe { nil } {
			cuda.free_host_pinned(m.aux_h2d_pinned_ring[ai])
			m.aux_h2d_pinned_ring[ai] = unsafe { nil }
			m.aux_h2d_cap_ring[ai] = 0
		}
	}
	m.aux_h2d_ring_idx = 0
	if m.logit_bias_ids_pinned != unsafe { nil } {
		cuda.free_host_pinned(m.logit_bias_ids_pinned)
		m.logit_bias_ids_pinned = unsafe { nil }
	}
	if m.logit_bias_deltas_pinned != unsafe { nil } {
		cuda.free_host_pinned(m.logit_bias_deltas_pinned)
		m.logit_bias_deltas_pinned = unsafe { nil }
	}
	if m.logit_bias_d_ids != unsafe { nil } {
		cuda.free_device(voidptr(m.logit_bias_d_ids))
		m.logit_bias_d_ids = unsafe { nil }
	}
	if m.logit_bias_d_deltas != unsafe { nil } {
		cuda.free_device(voidptr(m.logit_bias_d_deltas))
		m.logit_bias_d_deltas = unsafe { nil }
	}
	m.logit_bias_cap = 0
	if m.mtp_hot_cache.d_hot_blocks != unsafe { nil } {
		cuda.free_device(voidptr(m.mtp_hot_cache.d_hot_blocks))
		m.mtp_hot_cache.d_hot_blocks = unsafe { nil }
		m.mtp_hot_cache.num_hot = 0
	}
	if m.mtp_hot_cache.d_block_proto != unsafe { nil } {
		cuda.free_device(m.mtp_hot_cache.d_block_proto)
		m.mtp_hot_cache.d_block_proto = unsafe { nil }
	}
	if m.mtp_hot_cache.d_pinned_blocks != unsafe { nil } {
		cuda.free_device(voidptr(m.mtp_hot_cache.d_pinned_blocks))
		m.mtp_hot_cache.d_pinned_blocks = unsafe { nil }
		m.mtp_hot_cache.num_pinned = 0
	}
	if m.mtp_hot_cache.d_dyn_hot_blocks != unsafe { nil } {
		cuda.free_device(voidptr(m.mtp_hot_cache.d_dyn_hot_blocks))
		m.mtp_hot_cache.d_dyn_hot_blocks = unsafe { nil }
	}
	for si := 0; si < 2; si++ {
		if m.mtp_pop_pinned.slots[si].ptr != unsafe { nil } {
			cuda.free_host_pinned(m.mtp_pop_pinned.slots[si].ptr)
			m.mtp_pop_pinned.slots[si].ptr = unsafe { nil }
			m.mtp_pop_pinned.slots[si].cap = 0
		}
	}
	if m.sample_out_pinned != unsafe { nil } {
		cuda.free_host_pinned(m.sample_out_pinned)
		m.sample_out_pinned = unsafe { nil }
		m.sample_out_cap = 0
	}
	if m.kv_bufs.photon_k_coarse != unsafe { nil } {
		cuda.free_device(m.kv_bufs.photon_k_coarse)
		m.kv_bufs.photon_k_coarse = unsafe { nil }
	}
	if m.kv_bufs.photon_v_coarse != unsafe { nil } {
		cuda.free_device(m.kv_bufs.photon_v_coarse)
		m.kv_bufs.photon_v_coarse = unsafe { nil }
	}
	if m.kv_bufs.flat_kv_k_buf != unsafe { nil } {
		cuda.free_device(m.kv_bufs.flat_kv_k_buf)
		m.kv_bufs.flat_kv_k_buf = unsafe { nil }
	}
	if m.kv_bufs.flat_kv_v_buf != unsafe { nil } {
		cuda.free_device(m.kv_bufs.flat_kv_v_buf)
		m.kv_bufs.flat_kv_v_buf = unsafe { nil }
	}
	if m.kv_bufs.d_uniprefill_scores != unsafe { nil } {
		cuda.free_device(voidptr(m.kv_bufs.d_uniprefill_scores))
		m.kv_bufs.d_uniprefill_scores = unsafe { nil }
		m.kv_bufs.uniprefill_scores_cap = 0
	}
	m.kv_bufs.flat_kv_cap = 0
	m.kv_bufs.photon_coarse_cap = 0
	m.kv_bufs.photon_coarse_stride = 0
	if m.ple_state.conv_state_dev != unsafe { nil } {
		cuda.free_device(voidptr(m.ple_state.conv_state_dev))
		m.ple_state.conv_state_dev = unsafe { nil }
		m.ple_state.conv_state_slots = 0
	}
	for p in m.ple_state.stage_conv_state_dev {
		if p != unsafe { nil } {
			cuda.free_device(p)
		}
	}
	m.ple_state.stage_conv_state_dev = []voidptr{}
	m.ple_state.stage_conv_bytes = []u64{}
	for p in m.mtp_head.prev_trunk_streams {
		if p != unsafe { nil } {
			cuda.free_device(p)
		}
	}
	m.mtp_head.prev_trunk_streams = []voidptr{}
	if m.hc_int8_slab != unsafe { nil } {
		cuda.free_device(m.hc_int8_slab)
		m.hc_int8_slab = unsafe { nil }
	}
	if m.d_bitmask != unsafe { nil } {
		cuda.free_device(voidptr(m.d_bitmask))
		m.d_bitmask = unsafe { nil }
		m.d_bitmask_cap = 0
	}
	if m.d_history != unsafe { nil } {
		cuda.free_device(voidptr(m.d_history))
		m.d_history = unsafe { nil }
		m.d_history_cap = 0
	}
	if m.d_hist_lens != unsafe { nil } {
		cuda.free_device(voidptr(m.d_hist_lens))
		m.d_hist_lens = unsafe { nil }
		m.d_hist_lens_cap = 0
	}
	if m.d_lev_draft != unsafe { nil } {
		cuda.free_device(voidptr(m.d_lev_draft))
		m.d_lev_draft = unsafe { nil }
		m.lev_draft_cap = 0
	}
	if m.d_lev_acc != unsafe { nil } {
		cuda.free_device(voidptr(m.d_lev_acc))
		m.d_lev_acc = unsafe { nil }
	}
	if m.lev_acc_pinned != unsafe { nil } {
		cuda.free_host_pinned(m.lev_acc_pinned)
		m.lev_acc_pinned = unsafe { nil }
	}
	if m.gdn_bufs.verify_ring_base != unsafe { nil } {
		cuda.free_device(m.gdn_bufs.verify_ring_base)
		m.gdn_bufs.verify_ring_base = unsafe { nil }
		m.gdn_bufs.verify_conv_ring = unsafe { nil }
		m.gdn_bufs.verify_ssm_ring = unsafe { nil }
		m.gdn_bufs.verify_ring_bytes = 0
	}
	if m.gdn_bufs.proj_keep_base != unsafe { nil } {
		cuda.free_device(m.gdn_bufs.proj_keep_base)
		m.gdn_bufs.proj_keep_base = unsafe { nil }
		m.gdn_bufs.proj_keep_bytes = 0
		m.gdn_bufs.proj_keep_cap_rows = 0
		m.gdn_bufs.proj_keep_qkv = unsafe { nil }
		m.gdn_bufs.proj_keep_a = unsafe { nil }
		m.gdn_bufs.proj_keep_b = unsafe { nil }
		m.gdn_bufs.proj_keep_conv_hist = unsafe { nil }
		m.gdn_bufs.proj_keep_qkv_stride = 0
		m.gdn_bufs.proj_keep_ab_stride = 0
		m.gdn_bufs.proj_keep_conv_stride = 0
		m.gdn_bufs.proj_keep_active = false
		m.gdn_bufs.proj_keep_aux_pending = false
	}
	if m.gdn_bufs.deltalog_base != unsafe { nil } {
		cuda.free_device(m.gdn_bufs.deltalog_base)
		m.gdn_bufs.deltalog_base = unsafe { nil }
		m.gdn_bufs.deltalog_bytes = 0
		m.gdn_bufs.deltalog_slots = 0
		m.gdn_bufs.deltalog_window = 0
		m.gdn_bufs.deltalog_k = unsafe { nil }
		m.gdn_bufs.deltalog_delta = unsafe { nil }
		m.gdn_bufs.deltalog_g = unsafe { nil }
		m.gdn_bufs.deltalog_conv_ring = unsafe { nil }
		m.gdn_bufs.d_log_len = unsafe { nil }
		m.gdn_bufs.host_log_len = []int{}
	}
	if m.gdn_bufs.d_parent_idx != unsafe { nil } {
		cuda.free_device(voidptr(m.gdn_bufs.d_parent_idx))
		m.gdn_bufs.d_parent_idx = unsafe { nil }
	}
	if m.gdn_bufs.d_tree_mask != unsafe { nil } {
		cuda.free_device(voidptr(m.gdn_bufs.d_tree_mask))
		m.gdn_bufs.d_tree_mask = unsafe { nil }
	}
	if m.gdn_bufs.d_accept_path != unsafe { nil } {
		cuda.free_device(voidptr(m.gdn_bufs.d_accept_path))
		m.gdn_bufs.d_accept_path = unsafe { nil }
	}
	if m.gdn_bufs.ssm_i8_base != unsafe { nil } {
		cuda.free_device(m.gdn_bufs.ssm_i8_base)
		m.gdn_bufs.ssm_i8_base = unsafe { nil }
		m.gdn_bufs.ssm_i8_bytes = 0
		m.gdn_bufs.ssm_i8_slots = 0
		m.gdn_bufs.base_ssm_i8 = unsafe { nil }
		m.gdn_bufs.base_ssm_scales = unsafe { nil }
		m.gdn_bufs.base_ssm_err_i4 = unsafe { nil }
		m.gdn_bufs.stage_ssm_i8 = unsafe { nil }
		m.gdn_bufs.stage_ssm_scales = unsafe { nil }
		m.gdn_bufs.stage_ssm_err_i4 = unsafe { nil }
		m.gdn_bufs.slot_gdn_is_i8 = []bool{}
		m.gdn_bufs.slot_gdn_is_ef = []bool{}
	}
	if m.gdn_bufs.ssm_fp8s_base != unsafe { nil } {
		cuda.free_device(m.gdn_bufs.ssm_fp8s_base)
		m.gdn_bufs.ssm_fp8s_base = unsafe { nil }
		m.gdn_bufs.ssm_fp8s_bytes = 0
		m.gdn_bufs.ssm_fp8s_slots = 0
		m.gdn_bufs.base_ssm_fp8s = unsafe { nil }
		m.gdn_bufs.base_ssm_fp8s_scales = unsafe { nil }
		m.gdn_bufs.stage_ssm_fp8s = unsafe { nil }
		m.gdn_bufs.stage_ssm_fp8s_scales = unsafe { nil }
		m.gdn_bufs.slot_gdn_is_fp8s = []bool{}
	}
	if m.kv_bufs.hydragen_scratch != unsafe { nil } {
		cuda.free_device(m.kv_bufs.hydragen_scratch)
		m.kv_bufs.hydragen_scratch = unsafe { nil }
		m.kv_bufs.hydragen_scratch_cap = 0
	}
	m.free_async_attn_state()
	if m.act.lm_head_screen_hi != unsafe { nil } {
		cuda.free_device(voidptr(m.act.lm_head_screen_hi))
		m.act.lm_head_screen_hi = unsafe { nil }
	}
	if m.act.lm_head_screen_sc != unsafe { nil } {
		cuda.free_device(m.act.lm_head_screen_sc)
		m.act.lm_head_screen_sc = unsafe { nil }
	}
	m.act.lm_head_screen_w = unsafe { nil }
	m.act.lm_head_screen_tried = false
	// Draft LM-head buffers are carved from m.weight_arena (see qwen4_mtp.v);
	// drop the views here and let weight_arena.free_all() release the chunks.
	m.mtp_head.draft_lm32k_w_i8 = unsafe { nil }
	m.mtp_head.draft_lm32k_sc_f16 = unsafe { nil }
	m.mtp_head.draft_lm32k_ids = unsafe { nil }
	m.mtp_head.draft_lm32k_n = 0
	m.mtp_head.draft_lm32k_lm_w = unsafe { nil }
	m.mtp_head.draft_lm32k_tried = false
	for p in m.mtp_head.d_supp_ids {
		if p != unsafe { nil } {
			cuda.free_device(voidptr(p))
		}
	}
	if m.mtp_head.d_supp_blocks_active != unsafe { nil } {
		cuda.free_device(voidptr(m.mtp_head.d_supp_blocks_active))
		m.mtp_head.d_supp_blocks_active = unsafe { nil }
	}
	if m.mtp_head.d_num_supp_blocks != unsafe { nil } {
		cuda.free_device(voidptr(m.mtp_head.d_num_supp_blocks))
		m.mtp_head.d_num_supp_blocks = unsafe { nil }
	}
	m.mtp_head.supp_active_slot = -1
	m.mtp_head.supp_active_count = -1
	m.mtp_head.d_supp_ids = []&i32{}
	m.mtp_head.supp_ids_host = [][]i32{}
	m.mtp_head.supp_ids_set = []map[i32]bool{}
	m.mtp_head.supp_dirty = []bool{}
	destroy_mtp_step_graph(mut m.mtp_head)
	m.lora_stack.close()
	m.ephemeral_patch.clear()
	m.dflash.close()
	if m.loopcd_ref_hidden != unsafe { nil } {
		cuda.free_device(m.loopcd_ref_hidden)
		m.loopcd_ref_hidden = unsafe { nil }
		m.loopcd_ref_cap = 0
	}
	if m.kv_bufs.qsa_idx_k_blocks != unsafe { nil } {
		cuda.free_device(m.kv_bufs.qsa_idx_k_blocks)
		m.kv_bufs.qsa_idx_k_blocks = unsafe { nil }
		m.kv_bufs.qsa_idx_scores = unsafe { nil }
		m.kv_bufs.qsa_idx_recency = unsafe { nil }
		m.kv_bufs.qsa_idx_cap = 0
		m.kv_bufs.qsa_idx_max_blocks = 0
	}
	if m.kv_bufs.specache_codes_2bit != unsafe { nil } {
		cuda.free_device(voidptr(m.kv_bufs.specache_codes_2bit))
		m.kv_bufs.specache_codes_2bit = unsafe { nil }
		m.kv_bufs.specache_scale_zero = unsafe { nil }
		m.kv_bufs.specache_scores = unsafe { nil }
		m.kv_bufs.specache_cap_pages = 0
	}
	if m.kv_bufs.photon_fine_k_ring != unsafe { nil } {
		cuda.free_device(m.kv_bufs.photon_fine_k_ring)
		m.kv_bufs.photon_fine_k_ring = unsafe { nil }
		m.kv_bufs.photon_fine_v_ring = unsafe { nil }
		m.kv_bufs.photon_fine_cap = 0
		m.kv_bufs.photon_tail_cap = 0
	}
	if m.kv_bufs.pillar_ema_scores != unsafe { nil } {
		cuda.free_device(voidptr(m.kv_bufs.pillar_ema_scores))
		m.kv_bufs.pillar_ema_scores = unsafe { nil }
		m.kv_bufs.pillar_topk_pages = unsafe { nil }
		m.kv_bufs.pillar_cap_pages = 0
	}
	if m.kv_bufs.srh_head_scores != unsafe { nil } {
		cuda.free_device(voidptr(m.kv_bufs.srh_head_scores))
		m.kv_bufs.srh_head_scores = unsafe { nil }
		m.kv_bufs.srh_cap = 0
	}
	if m.d_spec_bucket != unsafe { nil } {
		cuda.free_device(voidptr(m.d_spec_bucket))
		m.d_spec_bucket = unsafe { nil }
		m.d_spec_conf = unsafe { nil }
	}
	if m.d_screen_ids != unsafe { nil } {
		cuda.free_device(voidptr(m.d_screen_ids))
		m.d_screen_ids = unsafe { nil }
		m.d_screen_logits = unsafe { nil }
		m.screen_cap_rows = 0
	}
	if m.d_gdn_unwrite_u != unsafe { nil } {
		cuda.free_device(m.d_gdn_unwrite_u)
		m.d_gdn_unwrite_u = unsafe { nil }
		m.d_gdn_unwrite_v = unsafe { nil }
		m.gdn_unwrite_cap = 0
	}
	if m.d_gdn_bf16_state != unsafe { nil } {
		cuda.free_device(m.d_gdn_bf16_state)
		m.d_gdn_bf16_state = unsafe { nil }
		m.gdn_bf16_cap = 0
	}
	if m.d_lev_probs != unsafe { nil } {
		cuda.free_device(voidptr(m.d_lev_probs))
		m.d_lev_probs = unsafe { nil }
	}
	if m.d_lev_bonus != unsafe { nil } {
		cuda.free_device(voidptr(m.d_lev_bonus))
		m.d_lev_bonus = unsafe { nil }
	}
	if m.green_ctx_active {
		rc_gc := cuda.green_ctx_destroy_pair(m.green_decode_stream, m.green_prefill_stream)
		if rc_gc != 0 {
			eprintln('[arenas] WARN: green_ctx_destroy_pair rc=${rc_gc}')
		}
		m.green_decode_stream = unsafe { nil }
		m.green_prefill_stream = unsafe { nil }
		m.green_ctx_active = false
	}
	if m.active_arch.family == .nemochonk {
		m.free_nemochonk_resources()
	}
	if m.vision_enc != unsafe { nil } {
		m.vision_enc.close()
	}
	m.host_embed.free()
	m.weight_arena.graph_runner = &m.graph_runner
	m.weight_arena.free_all()
	m.weight_arena.graph_runner = unsafe { nil }
	m.graph_runner.destroy()
	m.device_arena.free()
	m.streams.destroy()
}

// ---- D4-13: Two-Pass Single-cudaMalloc VRAMArena (assert_exact_fill) & 64 MiB Chunked WeightArena ----

pub enum VramArenaPass {
	measure
	bind
}

pub struct VramArenaSlice {
pub:
	name   string
	offset u64
	bytes  u64
	align  u64
}

pub struct TwoPassVramArena {
pub mut:
	pass           VramArenaPass = .measure
	cursor         u64
	measured_bytes u64
	base_ptr       voidptr
	slices         []VramArenaSlice
	bind_idx       int
	bound_cursor   u64
	exact_verified bool
}

pub fn new_two_pass_vram_arena() TwoPassVramArena {
	return TwoPassVramArena{
		pass:   .measure
		slices: []VramArenaSlice{}
	}
}

pub fn (mut a TwoPassVramArena) begin_measure() {
	a.pass = .measure
	a.cursor = 0
	a.measured_bytes = 0
	a.base_ptr = unsafe { nil }
	a.slices = []VramArenaSlice{}
	a.bind_idx = 0
	a.bound_cursor = 0
	a.exact_verified = false
}

pub fn (mut a TwoPassVramArena) measure_aligned(name string, bytes u64, align u64) !u64 {
	if a.pass != .measure {
		return error('measure_aligned called outside measure pass for ${name}')
	}
	if bytes == 0 {
		return error('measure_aligned requires bytes > 0 for ${name}')
	}
	eff_align := if align > 0 && (align & (align - 1)) == 0 { align } else { u64(256) }
	off := loader.align_up(a.cursor, eff_align)
	a.cursor = off + bytes
	a.slices << VramArenaSlice{
		name:   name
		offset: off
		bytes:  bytes
		align:  eff_align
	}
	return off
}

pub fn (mut a TwoPassVramArena) finalize_measure() !u64 {
	if a.pass != .measure {
		return error('finalize_measure called outside measure pass')
	}
	a.measured_bytes = loader.align_up(a.cursor, u64(256))
	return a.measured_bytes
}

pub fn (mut a TwoPassVramArena) begin_bind(base_ptr voidptr) ! {
	if a.measured_bytes == 0 && a.slices.len > 0 {
		a.measured_bytes = loader.align_up(a.cursor, u64(256))
	}
	if base_ptr == unsafe { nil } && a.measured_bytes > 0 {
		return error('begin_bind requires non-nil base_ptr for ${a.measured_bytes} B arena')
	}
	a.pass = .bind
	a.base_ptr = base_ptr
	a.bind_idx = 0
	a.bound_cursor = 0
	a.exact_verified = false
}

pub fn (mut a TwoPassVramArena) bind_aligned(name string, bytes u64, align u64) !voidptr {
	if a.pass != .bind {
		return error('bind_aligned called outside bind pass for ${name}')
	}
	if a.bind_idx >= a.slices.len {
		return error('bind_aligned overflow: extra allocation ${name} beyond ${a.slices.len} measured slices')
	}
	eff_align := if align > 0 && (align & (align - 1)) == 0 { align } else { u64(256) }
	expected := a.slices[a.bind_idx]
	off := loader.align_up(a.bound_cursor, eff_align)
	if expected.name != name || expected.bytes != bytes || expected.offset != off {
		return error('bind_aligned drift at slice ${a.bind_idx}: expected (${expected.name}, off=${expected.offset}, len=${expected.bytes}), got (${name}, off=${off}, len=${bytes})')
	}
	a.bound_cursor = off + bytes
	a.bind_idx++
	return unsafe { voidptr(u64(a.base_ptr) + off) }
}

pub fn (mut a TwoPassVramArena) assert_exact_fill() ! {
	if a.pass != .bind {
		return error('assert_exact_fill called before bind pass')
	}
	if a.bind_idx != a.slices.len {
		return error('VRAMArena slice count mismatch: bound ${a.bind_idx} != measured ${a.slices.len}')
	}
	aligned_bound := loader.align_up(a.bound_cursor, u64(256))
	if aligned_bound != a.measured_bytes {
		return error('VRAMArena fill mismatch: bound ${aligned_bound} B != measured ${a.measured_bytes} B')
	}
	a.exact_verified = true
}

pub const default_weight_arena_chunk_bytes = u64(64 * 1024 * 1024)

pub struct WeightArenaChunk {
pub:
	chunk_id int
	capacity u64
	is_gpu   bool
pub mut:
	base_ptr voidptr
	used     u64
}

pub struct ChunkedWeightArena {
pub:
	chunk_bytes u64 = default_weight_arena_chunk_bytes
	align_bytes u64 = 256
	dry_run     bool
pub mut:
	chunks        []WeightArenaChunk
	total_alloced u64
	total_used    u64
	alloc_count   int
	graph_runner  &cuda.GraphBucketRunner = unsafe { nil }
}

pub fn new_chunked_weight_arena(chunk_bytes u64, dry_run bool) ChunkedWeightArena {
	cb := if chunk_bytes >= 4096 { chunk_bytes } else { default_weight_arena_chunk_bytes }
	return ChunkedWeightArena{
		chunk_bytes: cb
		align_bytes: 256
		dry_run:     dry_run
		chunks:      []WeightArenaChunk{}
	}
}

pub fn (mut wa ChunkedWeightArena) alloc(bytes u64) !(int, u64, voidptr) {
	if bytes == 0 {
		return error('ChunkedWeightArena.alloc requires bytes > 0')
	}
	// Try fitting into the active (last) chunk first.
	if wa.chunks.len > 0 {
		last_idx := wa.chunks.len - 1
		off := loader.align_up(wa.chunks[last_idx].used, wa.align_bytes)
		if off + bytes <= wa.chunks[last_idx].capacity {
			wa.chunks[last_idx].used = off + bytes
			wa.total_used += bytes
			wa.alloc_count++
			ptr := unsafe { voidptr(u64(wa.chunks[last_idx].base_ptr) + off) }
			return last_idx, off, ptr
		}
	}
	// Allocate a new chunk (at least chunk_bytes, or aligned bytes for oversized tensors).
	cap_bytes := if bytes > wa.chunk_bytes {
		loader.align_up(bytes, wa.align_bytes)
	} else {
		wa.chunk_bytes
	}
	cid := wa.chunks.len
	mut base := voidptr(unsafe { nil })
	mut is_gpu := false
	if wa.dry_run || !cuda.is_cuda_enabled() {
		// Deterministic synthetic non-nil virtual address in dry-run/CPU mode.
		base = unsafe { voidptr(u64(0x10000000) + u64(cid) * u64(0x10000000)) }
	} else {
		base = cuda.malloc_device(cap_bytes)!
		is_gpu = true
	}
	wa.chunks << WeightArenaChunk{
		chunk_id: cid
		capacity: cap_bytes
		is_gpu:   is_gpu
		base_ptr: base
		used:     bytes
	}
	wa.total_alloced += cap_bytes
	wa.total_used += bytes
	wa.alloc_count++
	return cid, u64(0), base
}

pub fn (wa &ChunkedWeightArena) utilization() f64 {
	if wa.total_alloced == 0 {
		return 0.0
	}
	return f64(wa.total_used) / f64(wa.total_alloced)
}

pub fn (m &Qwen4ExpModel) weight_arena_stats() (int, u64, u64, f64) {
	return m.weight_arena.chunks.len, m.weight_arena.total_alloced, m.weight_arena.total_used, m.weight_arena.utilization()
}

pub fn (mut wa ChunkedWeightArena) free_all() {
	if wa.graph_runner != unsafe { nil } {
		wa.graph_runner.invalidate_captured()
	}
	for i := 0; i < wa.chunks.len; i++ {
		if wa.chunks[i].is_gpu && wa.chunks[i].base_ptr != unsafe { nil } {
			cuda.free_device(wa.chunks[i].base_ptr)
		}
		wa.chunks[i].base_ptr = unsafe { nil }
		wa.chunks[i].used = 0
	}
	wa.chunks.clear()
	wa.total_alloced = 0
	wa.total_used = 0
	wa.alloc_count = 0
}
