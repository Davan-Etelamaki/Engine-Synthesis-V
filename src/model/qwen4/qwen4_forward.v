module qwen4

import contracts
import cuda
import kv.codecs
import model.adapters
import model.dflash
import model.qwen4.infra
import model.qwen4.runtime as q4rt

fn (m &Qwen4ExpModel) lm_head_linear() infra.LinearTensor {
	return infra.LinearTensor{ w: m.act.lm_head_w, sc: m.act.lm_head_sc, suh: m.act.lm_head_suh, svh: m.act.lm_head_svh, is_exl3: m.act.lm_head_exl3, bpw: m.act.lm_head_bpw, cb: m.act.lm_head_cb, global_sc: m.act.lm_head_gsc }
}

pub fn (mut m Qwen4ExpModel) forward_step(batch &infra.ForwardBatch) !infra.ForwardResult {
	if m.active_arch.family == .nemochonk {
		if m.nc_engine == unsafe { nil } {
			return error('forward_step: nemochonk engine not initialized')
		}
		m.sync_to_arenas()
		return m.nc_engine.run_nemochonk_forward(batch)
	}
	if !batch.dry_run && m.arenas == unsafe { nil } {
		return error('forward_step: model runtime arenas not initialized')
	}
	if mut o := m.obs {
		o.step_begin()
	}
	if !batch.dry_run && cuda.is_cuda_enabled() && !m.arenas.pinned.green_ctx_active && !m.arenas.pinned.green_ctx_init_attempted {
		m.arenas.pinned.green_ctx_init_attempted = true
		dev_id := cuda.current_device() or {
			eprintln('[green_ctx] init disabled: device query failed: ${err}')
			-1
		}
		if dev_id >= 0 {
			sm_count := cuda.device_multi_processor_count(dev_id) or {
				eprintln('[green_ctx] init disabled: SM count unavailable: ${err}')
				0
			}
			if sm_count > 0 {
				mut decode_sms := ((sm_count * 3) / 4 / 8) * 8
				if decode_sms < 8 { decode_sms = 8 }
				if decode_sms >= sm_count { decode_sms = ((sm_count - 8) / 8) * 8 }
				prefill_sms := sm_count - decode_sms
				if decode_sms > 0 && prefill_sms > 0 {
					m.arenas.pinned.green_ctx_active = m.arenas.init_green_context_pair(decode_sms, prefill_sms)
				}
				if !m.arenas.pinned.green_ctx_active {
					eprintln('[green_ctx] init failed (sms=${sm_count} decode=${decode_sms} prefill=${prefill_sms}); disabled for this model')
				}
			}
		}
	}
	if batch.token_ids.len == 0 {
		return error('forward_step requires at least 1 token')
	}
	bsz := if batch.seq_lens.len > 0 { batch.seq_lens.len } else { 1 }
	// Async attention is a bsz==1 fast path only. For batched steps it is cleanly
	// inactive rather than a hard error (graph eligibility tracks the effective
	// per-step flag, not the static config knob).
	async_attn_active := m.cfg.async_attn_enabled && bsz == 1
	rows := batch.token_ids.len
	defer {
		m.drain_pending_prefill_ple()
		m.kv_bufs.mrope_active = false
		m.kv_bufs.rope_pos_active = false
	}
	if !batch.dry_run {
		if batch.is_prefill {
			m.arenas.pinned.ssm_l2_pinned = false
			m.arenas.pinned.ssm_l2_dwell = 0
			m.apply_l2_persist_mode(false)
		} else {
			next_pin, next_dwell := q4rt.should_pin_ssm_l2(bsz, m.arenas.pinned.ssm_l2_pinned, m.arenas.pinned.ssm_l2_dwell)
			m.arenas.pinned.ssm_l2_pinned = next_pin
			m.arenas.pinned.ssm_l2_dwell = next_dwell
			m.apply_l2_persist_mode(next_pin)
		}
		seq0 := if batch.seq_lens.len > 0 { int(batch.seq_lens[0]) } else { rows }
		m.ext_step_dispatch(rows, seq0, batch.is_prefill, batch.dry_run)!
		l4_note := m.run_optional_l4_step_hooks(rows, seq0, batch.token_ids, 0, 0)!
		if l4_note.len > 0 {
			if o := m.obs {
				if o.is_active() {
					eprintln('[qwen4] l4_hooks=${l4_note}')
				}
			}
		}
		m.codec_sealkv_step_dispatch(rows, seq0, batch.is_prefill, batch.dry_run)
		m.fused_ops_step_dispatch(rows, seq0, batch.is_prefill, batch.dry_run)
		m.block_factor_step_dispatch(rows, seq0, batch.is_prefill, batch.dry_run)
		m.mxfp4_splitd_step_dispatch(rows, seq0, batch.is_prefill, batch.dry_run)
		m.streamk_scan_step_dispatch(rows, seq0, batch.is_prefill, batch.dry_run)
		m.givens_reservoir_step_dispatch(rows, seq0, batch.is_prefill, batch.dry_run)
		m.synth_kernels_step_dispatch(rows, seq0, batch.is_prefill, batch.dry_run)!
	}
	dims := m.model_dims()
	hidden_dim := dims.hidden_dim
	num_q_heads := dims.num_q_heads
	num_kv_heads := dims.num_kv_heads
	head_dim := dims.head_dim
	rotary_dim := dims.rotary_dim
	inter_dim := dims.inter_dim
	num_experts := dims.num_experts
	top_k := dims.top_k
	vocab_size := dims.vocab_size
	passes := if batch.loop_passes > 0 { batch.loop_passes } else { m.loop_state.configured_passes }
	mut loop_layer_kinds := []adapters.HybridLayerKind{cap: m.layers.len}
	for l in m.layers {
		loop_layer_kinds << if l.kind == .gated_delta_net {
			adapters.HybridLayerKind.gdn_linear
		} else {
			adapters.HybridLayerKind.qsa_full_attn
		}
	}
	is_dense_arch := m.manifest.cfg.linear_num_value_heads == 0 && m.manifest.cfg.model_type in [
		'qwen3',
		'qwen2',
		'llama',
	]
	hc_mult := dims.hc_mult
	hc_lowrank := dims.hc_lowrank
	slot0 := if batch.slot_ids.len > 0 { batch.slot_ids[0] } else { 0 }
	for b := 0; b < bsz; b++ {
		pos_idx := if bsz > 1 && batch.extra_tokens > 1 && batch.positions.len == bsz * batch.extra_tokens {
			b * batch.extra_tokens
		} else {
			b
		}
		if pos_idx < batch.positions.len && batch.positions[pos_idx] == 0 {
			sid := if b < batch.slot_ids.len { int(batch.slot_ids[b]) } else { 0 }
			m.reset_slot_state(sid)
			if m.arenas != unsafe { nil } {
				m.arenas.reset_async_attn_slot(sid)
			}
			if m.loop_adapter.state_pool.max_slots > 0 && sid >= 0
				&& sid < m.loop_adapter.state_pool.max_slots {
				if m.loop_adapter.reset_slot_pass_state(sid)! < 1 {
					return error('loop pass slot ${sid} cleared 0 passes on sequence reset')
				}
			}
		}
	}
	if !batch.dry_run && !batch.is_prefill && m.cfg.qsa_sparse_enabled && cuda.is_cuda_enabled()
		&& m.kv_bufs.qsa_k_pooled != unsafe { nil } && m.kv_bufs.k_nvfp4 != unsafe { nil }
		&& m.kv_bufs.k_scales_e4m3 != unsafe { nil } && m.kv_bufs.d_block_table != unsafe { nil }
		&& batch.block_table.len > 0 && bsz > 0 {
		bt_stride_rp := batch.block_table.len / bsz
		ps_rp := if m.cfg.page_size > 0 { m.cfg.page_size } else { 256 }
		qsa_max_b := if m.kv_bufs.max_blocks > 0 { m.kv_bufs.max_blocks } else { 4096 }
		n_qsa_layers := if m.qsa_layers.len > 0 {
			m.qsa_layers.len
		} else {
			m.kv_bufs.kv_num_layers
		}
		for b := 0; b < bsz; b++ {
			sid := if b < batch.slot_ids.len { int(batch.slot_ids[b]) } else { 0 }
			seq_b := if b < batch.seq_lens.len { int(batch.seq_lens[b]) } else { 0 }
			if sid >= 0 && sid < m.kv_bufs.qsa_pooled_valid.len && !m.kv_bufs.qsa_pooled_valid[sid]
				&& seq_b > 0 && bt_stride_rp > 0 {
				mut n_pg := (seq_b + ps_rp - 1) / ps_rp
				if n_pg > bt_stride_rp {
					n_pg = bt_stride_rp
				}
				if n_pg > qsa_max_b {
					n_pg = qsa_max_b
				}
				if n_pg > 0 {
					bt_off := b * bt_stride_rp
					m.arenas.stage_aux_h2d_async(voidptr(m.kv_bufs.d_block_table), unsafe { voidptr(&batch.block_table[bt_off]) }, u64(n_pg) * 4)!
					sk_slot_rp := if m.kv_bufs.sealkv_fp16 != unsafe { nil } {
						m.kv_bufs.page_fp16_slot
					} else {
						unsafe { &i32(nil) }
					}
					for ki := 0; ki < n_qsa_layers; ki++ {
						lk := unsafe { voidptr(u64(m.kv_bufs.k_nvfp4) + u64(ki) * m.kv_bufs.layer_k_stride) }
						lks := unsafe { voidptr(u64(m.kv_bufs.k_scales_e4m3) + u64(ki) * m.kv_bufs.layer_ks_stride) }
						lkm := if m.kv_bufs.k_mean_fp16 != unsafe { nil } {
							unsafe { voidptr(u64(m.kv_bufs.k_mean_fp16) + u64(ki) * m.kv_bufs.layer_km_stride) }
						} else {
							unsafe { nil }
						}
						lsk := if m.kv_bufs.sealkv_fp16 != unsafe { nil } && m.kv_bufs.layer_sk_stride > 0 {
							unsafe { voidptr(u64(m.kv_bufs.sealkv_fp16) + u64(ki) * m.kv_bufs.layer_sk_stride) }
						} else {
							unsafe { nil }
						}
						lqp := unsafe { voidptr(u64(m.kv_bufs.qsa_k_pooled) + u64(ki) * m.kv_bufs.layer_qsa_stride) }
						rc_rp := cuda.qsa_repool_nvfp4_f16(lk, lks, lkm, lsk, sk_slot_rp, m.kv_bufs.d_block_table, lqp, i32(sid), i32(seq_b), i32(qsa_max_b), i32(num_kv_heads), i32(head_dim), i32(ps_rp), m.streams.compute)
						if rc_rp != 0 {
							return error('qsa_repool_nvfp4_f16(slot=${sid},ki=${ki}) failed: rc=${rc_rp}')
						}
					}
					m.kv_bufs.qsa_pooled_valid[sid] = true
				}
			}
		}
	}
	mut all_qsa_valid := true
	for b := 0; b < bsz; b++ {
		sid := if b < batch.slot_ids.len { int(batch.slot_ids[b]) } else { 0 }
		if sid >= 0 && sid < m.kv_bufs.qsa_pooled_valid.len && !m.kv_bufs.qsa_pooled_valid[sid] {
			all_qsa_valid = false
			break
		}
	}
	m.kv_bufs.qsa_batch_valid = all_qsa_valid
	if !batch.dry_run && m.cfg.draft_lm_32k_enabled && m.mtp_head.active && m.mtp_rt != unsafe { nil } {
		m.sync_to_arenas()
		if bsz == 1 {
			m.mtp_rt.record_slot_supp_tokens(int(slot0), batch.token_ids)
		} else if batch.slot_ids.len == rows {
			for r := 0; r < rows; r++ {
				m.mtp_rt.record_slot_supp_tokens(int(batch.slot_ids[r]), [batch.token_ids[r]])
			}
		}
		m.sync_from_arenas()
	}

	skip_lm_head := !batch.dry_run && batch.is_prefill && !m.obs_active() && !batch.want_logprobs
		&& batch.candidate_token_ids.len == 0
		&& batch.token_bitmask.len == 0 && batch.logit_bias.len == 0
		&& (batch.sample_last_n <= 0 || batch.history_tokens.len == 0)

	mut trace := []string{}
	$if es_stage_prof ? {
		m.prof_begin(.ple)
	}
	ple_out := m.stage_ple_for_step(batch, bsz, rows, hidden_dim, hc_mult, passes, slot0, skip_lm_head)!
	ple_emb := ple_out.ple_emb
	ple_dim_cur := ple_out.ple_dim_cur
	mut ple_cast_deferred := ple_out.ple_cast_deferred
	mut ple_gpu_gather_deferred := ple_out.ple_gpu_gather_deferred
	$if es_stage_prof ? {
		m.prof_end(.ple)
	}

	is_tree_verify := !batch.dry_run && !batch.is_prefill && bsz == 1 && batch.tree_parent_idx.len == rows && rows > 1 && rows <= 16
	if !batch.dry_run && cuda.is_cuda_enabled() {
		m.join_proj_keep_aux()
	}
	bucket := if !batch.is_prefill { m.graph_runner.select_bucket(rows) } else { 0 }
	has_penalties := batch.history_tokens.len > 0 && ((batch.rep_penalty > 0.0 && batch.rep_penalty != 1.0) || batch.freq_penalty != 0.0 || batch.pres_penalty != 0.0)
	if !batch.dry_run && cuda.is_cuda_enabled() {
		dl_win := if m.cfg.gdn_deltalog_window > 0 {
			m.cfg.gdn_deltalog_window
		} else if is_tree_verify {
			8
		} else {
			0
		}
		if dl_win > 0 {
			m.sync_to_arenas()
			m.arenas.ensure_deltalog_buffers(dl_win)
			m.sync_from_arenas()
		}
	}
	if !batch.dry_run && cuda.is_cuda_enabled() && m.gdn_bufs.deltalog_k != unsafe { nil }
		&& m.gdn_bufs.deltalog_window > 0 {
		step_rows_dl := if bsz == 1 { rows } else { batch.extra_tokens }
		for b := 0; b < bsz; b++ {
			sid := if b < batch.slot_ids.len { int(batch.slot_ids[b]) } else { 0 }
			if sid >= 0 && sid < m.gdn_bufs.host_log_len.len && m.gdn_bufs.host_log_len[sid] > 0 {
				if batch.is_prefill || bsz > 1 || rows == 1 || rows >= 64 || (bsz == 1 && rows <= infra.gdn_max_verify_steps && !is_tree_verify) || (m.cfg.gdn_deltalog_window <= 0 && !is_tree_verify)
					|| m.gdn_bufs.host_log_len[sid] + step_rows_dl > m.gdn_bufs.deltalog_window {
					m.flush_gdn_deltalog(sid)!
				}
			}
		}
	}
	eff_dl_win := if m.cfg.gdn_deltalog_window > 0 {
		m.cfg.gdn_deltalog_window
	} else if is_tree_verify {
		8
	} else {
		0
	}
	use_deltalog_step := !batch.dry_run && !batch.is_prefill && !is_tree_verify && batch.staged_gdn && bsz == 1 && rows > bsz && rows > infra.gdn_max_verify_steps && eff_dl_win > 0
		&& rows <= eff_dl_win && m.gdn_bufs.deltalog_k != unsafe { nil }
		&& m.gdn_bufs.deltalog_window >= rows
	if !batch.dry_run && cuda.is_cuda_enabled() {
		want_gdn_int8 := !batch.is_prefill && rows == bsz && !(batch.dflash_active && m.dflash_ready()) && m.cfg.gdn_state_int8 && !use_deltalog_step
		for b := 0; b < bsz; b++ {
			sid := if b < batch.slot_ids.len { int(batch.slot_ids[b]) } else { 0 }
			if want_gdn_int8 {
				m.quant_slot_gdn_to_i8(sid)!
			} else if sid >= 0 && sid < m.gdn_bufs.slot_gdn_is_i8.len && m.gdn_bufs.slot_gdn_is_i8[sid] {
				m.dequant_slot_gdn_from_i8(sid)!
			}
		}
		if !batch.is_prefill && rows >= 1 && rows <= 16 && m.cfg.lm_head_screen_enabled && m.act.lm_head_exl3 && m.act.lm_head_bpw > 4 {
			m.sync_to_arenas()
			if !m.arenas.ensure_lm_head_screen(hidden_dim, vocab_size) {
				eprintln('[lm_head] WARN: ensure_lm_head_screen failed for hidden=${hidden_dim} vocab=${vocab_size}')
			}
			m.sync_from_arenas()
		}
		if m.gdn_fp8s_active() {
			if !m.ensure_gdn_fp8s_buffers() {
				eprintln('[gdn] WARN: ensure_gdn_fp8s_buffers failed while gdn_state_fp8s_mode=${m.cfg.gdn_state_fp8s_mode}')
			}
		}
	}
	fp8s_bufs_ready := !batch.dry_run && cuda.is_cuda_enabled() && m.gdn_fp8s_active()
		&& m.gdn_bufs.base_ssm_fp8s != unsafe { nil } && m.gdn_bufs.base_ssm_fp8s_scales != unsafe { nil }
		&& m.gdn_bufs.stage_ssm_fp8s != unsafe { nil } && m.gdn_bufs.stage_ssm_fp8s_scales != unsafe { nil }
	mut any_slot_fp8s := false
	for b := 0; b < bsz; b++ {
		sid := if b < batch.slot_ids.len { int(batch.slot_ids[b]) } else { 0 }
		if sid >= 0 && sid < m.gdn_bufs.slot_gdn_is_fp8s.len && m.gdn_bufs.slot_gdn_is_fp8s[sid] {
			any_slot_fp8s = true
		}
	}
	fp8s_block_non_fp8s := fp8s_bufs_ready || any_slot_fp8s
	if fp8s_bufs_ready && !is_tree_verify {
		for b := 0; b < bsz; b++ {
			sid := if b < batch.slot_ids.len { int(batch.slot_ids[b]) } else { 0 }
			if sid >= 0 && sid < m.gdn_bufs.slot_gdn_is_fp8s.len && !m.gdn_bufs.slot_gdn_is_fp8s[sid] {
				slot_pos := if b < batch.positions.len { int(batch.positions[b]) } else { 0 }
				slot_len := if b < batch.seq_lens.len { int(batch.seq_lens[b]) } else { 0 }
				// Never flip slot_gdn_is_fp8s from FP16/FP32 -> FP8s on a slot that already has
				// live non-FP8s GDN state without an explicit state conversion kernel.
				if !(batch.is_prefill && slot_pos == 0) && (slot_pos > 0 || slot_len > 0) {
					return error('cannot enable GDN fp8s on slot ${sid} with existing FP16/FP32 state (pos=${slot_pos}, seq_len=${slot_len}) without state conversion')
				}
				m.gdn_bufs.slot_gdn_is_fp8s[sid] = true
			}
		}
	}
	m.gdn_bufs.deltalog_verify_active = !fp8s_block_non_fp8s && use_deltalog_step && rows > 1 && batch.staged_gdn && m.cfg.gdn_staged
	want_verify_ckpt := !fp8s_block_non_fp8s && !use_deltalog_step && !batch.dry_run && !batch.is_prefill && bsz == 1 && rows > 1 && rows <= infra.gdn_max_verify_steps && batch.staged_gdn && m.cfg.gdn_staged && int(slot0) >= 0 && int(slot0) < m.cfg.max_batch_size
	if want_verify_ckpt {
		m.sync_to_arenas()
		m.arenas.ensure_verify_ring()
		m.sync_from_arenas()
	}
	m.gdn_bufs.verify_ckpt_active = want_verify_ckpt && m.gdn_bufs.verify_conv_ring != unsafe { nil } && m.gdn_bufs.verify_ssm_ring != unsafe { nil }
	want_proj_keep_b1 := ((!use_deltalog_step && !m.gdn_bufs.verify_ckpt_active) || is_tree_verify) && bsz == 1 && rows > 1 && ((batch.staged_gdn && m.cfg.gdn_staged) || is_tree_verify) && int(slot0) >= 0 && int(slot0) < m.cfg.max_batch_size
	want_proj_keep_bn := bsz > 1 && bsz <= 8 && batch.extra_tokens > 1 && batch.staged_gdn && m.cfg.gdn_staged
	want_proj_keep := !fp8s_block_non_fp8s && !batch.dry_run && !batch.is_prefill && rows <= infra.gdn_proj_keep_max_rows && (want_proj_keep_b1 || want_proj_keep_bn)
	if want_proj_keep {
		m.sync_to_arenas()
		m.arenas.ensure_proj_keep_arena(rows)
		m.sync_from_arenas()
	}
	m.gdn_bufs.proj_keep_active = want_proj_keep && m.gdn_bufs.proj_keep_base != unsafe { nil } && m.gdn_bufs.proj_keep_cap_rows >= rows
	ps_key := if m.cfg.page_size > 0 { m.cfg.page_size } else { 256 }
	qsa_topk_n_key := if m.kv_bufs.qsa_topk > 0 { m.kv_bufs.qsa_topk } else { 64 }
	mut min_kv_key := if batch.seq_lens.len > 0 { int(batch.seq_lens[0]) } else { rows }
	mut max_kv_key := min_kv_key
	if !batch.is_prefill && bsz > 1 && batch.seq_lens.len > 1 {
		limit_k := if bsz < batch.seq_lens.len { bsz } else { batch.seq_lens.len }
		for b := 1; b < limit_k; b++ {
			if int(batch.seq_lens[b]) < min_kv_key {
				min_kv_key = int(batch.seq_lens[b])
			}
			if int(batch.seq_lens[b]) > max_kv_key {
				max_kv_key = int(batch.seq_lens[b])
			}
		}
	}
	if !batch.dry_run && cuda.is_cuda_enabled() && m.cfg.photon_enabled && bsz == 1 && batch.is_prefill && rows >= 16 {
		photon_layers := if m.kv_bufs.kv_num_layers > 0 { m.kv_bufs.kv_num_layers } else { 1 }
		start_pos := if batch.positions.len > 0 { int(batch.positions[0]) } else { 0 }
		if m.kv_bufs.photon_owner_slot < 0 {
			m.kv_bufs.photon_owner_slot = int(slot0)
		} else if m.kv_bufs.photon_owner_slot != int(slot0) && batch.is_prefill && start_pos == 0 {
			prev_owner := m.kv_bufs.photon_owner_slot
			m.slot_bank.set_photon_coarse_len(prev_owner, 0)
			m.kv_bufs.photon_owner_slot = int(slot0)
			m.graph_runner.invalidate_captured()
		}
		if m.kv_bufs.photon_owner_slot == int(slot0) {
			chunk_off := if start_pos > 0 { start_pos / 16 } else { 0 }
			num_chunks := rows / 16
			total_chunks := chunk_off + num_chunks
			chunk_bytes := u64(num_kv_heads) * u64(head_dim) * 2
			stride_b := u64(total_chunks) * chunk_bytes
			total_b := u64(photon_layers) * stride_b
			prev_cl := m.slot_bank.photon_coarse_len_for(int(slot0))
			if chunk_off > 0 && (m.kv_bufs.photon_k_coarse == unsafe { nil } || prev_cl < chunk_off) {
				// Prefix chunks [0..chunk_off) are not present on GPU (e.g., disk/RAM milestone restore
				// or a different sequence); disable PHOTON for this slot so QSA min/max pool handles it cleanly.
				if prev_cl != 0 {
					m.slot_bank.set_photon_coarse_len(int(slot0), 0)
					m.graph_runner.invalidate_captured()
				}
			} else {
				if total_b > 0 && (m.kv_bufs.photon_k_coarse == unsafe { nil } || m.kv_bufs.photon_coarse_cap < total_b || (chunk_off > 0 && stride_b > m.kv_bufs.photon_coarse_stride)) {
					old_pk := m.kv_bufs.photon_k_coarse
					old_pv := m.kv_bufs.photon_v_coarse
					old_stride := m.kv_bufs.photon_coarse_stride
					free_b_ph, _ := cuda.mem_info_bytes() or { u64(0), u64(0) }
					// Pre-size PHOTON coarse buffers up to configured max_seq_len on initial allocation
					// (when free VRAM allows) to avoid mid-serving reallocation & graph invalidation.
					mut alloc_chunks := total_chunks
					if m.kv_bufs.photon_k_coarse == unsafe { nil } && m.cfg.max_seq_len > 0 {
						cfg_chunks := (m.cfg.max_seq_len + 15) / 16
						if cfg_chunks > alloc_chunks {
							cfg_stride_b := u64(cfg_chunks) * chunk_bytes
							cfg_total_b := u64(photon_layers) * cfg_stride_b
							if free_b_ph > cfg_total_b * 2 + u64(512) * 1024 * 1024 {
								alloc_chunks = cfg_chunks
							}
						}
					}
					alloc_stride_b := u64(alloc_chunks) * chunk_bytes
					alloc_total_b := u64(photon_layers) * alloc_stride_b
					mut allocated := false
					if free_b_ph > alloc_total_b * 2 + u64(512) * 1024 * 1024 {
						if pk := cuda.malloc_device(alloc_total_b) {
							if pv := cuda.malloc_device(alloc_total_b) {
								if chunk_off > 0 && old_pk != unsafe { nil } && old_pv != unsafe { nil } && old_stride > 0 {
									mut copy_b := u64(chunk_off) * chunk_bytes
									if copy_b > old_stride {
										copy_b = old_stride
									}
									if copy_b > alloc_stride_b {
										copy_b = alloc_stride_b
									}
									if copy_b > 0 {
										for li := 0; li < photon_layers; li++ {
											src_k := unsafe { voidptr(u64(old_pk) + u64(li) * old_stride) }
											dst_k := unsafe { voidptr(u64(pk) + u64(li) * alloc_stride_b) }
											src_v := unsafe { voidptr(u64(old_pv) + u64(li) * old_stride) }
											dst_v := unsafe { voidptr(u64(pv) + u64(li) * alloc_stride_b) }
											rc_ck := cuda.memcpy_async(dst_k, src_k, copy_b, cuda.cuda_memcpy_device_to_device, m.streams.compute)
											if rc_ck != 0 {
												cuda.free_device(pv)
												cuda.free_device(pk)
												return error('photon coarse K copy failed: rc=${rc_ck}')
											}
											rc_cv := cuda.memcpy_async(dst_v, src_v, copy_b, cuda.cuda_memcpy_device_to_device, m.streams.compute)
											if rc_cv != 0 {
												cuda.free_device(pv)
												cuda.free_device(pk)
												return error('photon coarse V copy failed: rc=${rc_cv}')
											}
										}
									}
								}
								if old_pk != unsafe { nil } {
									rc_ps := cuda.stream_synchronize(m.streams.compute)
									if rc_ps != 0 {
										cuda.free_device(pv)
										cuda.free_device(pk)
										return error('stream_synchronize before photon coarse free failed: rc=${rc_ps}')
									}
									cuda.free_device(old_pk)
									cuda.free_device(old_pv)
									m.graph_runner.invalidate_captured()
								}
								m.kv_bufs.photon_k_coarse = pk
								m.kv_bufs.photon_v_coarse = pv
								m.kv_bufs.photon_coarse_cap = alloc_total_b
								m.kv_bufs.photon_coarse_stride = alloc_stride_b
								allocated = true
							} else {
								cuda.free_device(pk)
							}
						}
					}
					if !allocated && old_pk != unsafe { nil } {
						cuda.stream_synchronize(m.streams.compute)
						cuda.free_device(old_pk)
						cuda.free_device(old_pv)
						m.kv_bufs.photon_k_coarse = unsafe { nil }
						m.kv_bufs.photon_v_coarse = unsafe { nil }
						m.kv_bufs.photon_coarse_cap = 0
						m.kv_bufs.photon_coarse_stride = 0
						m.slot_bank.set_photon_coarse_len(int(slot0), 0)
						m.graph_runner.invalidate_captured()
					}
				} else if chunk_off == 0 && stride_b > m.kv_bufs.photon_coarse_stride && u64(photon_layers) * stride_b <= m.kv_bufs.photon_coarse_cap {
					m.kv_bufs.photon_coarse_stride = stride_b
					m.graph_runner.invalidate_captured()
				}
				if stride_b > 0 && m.kv_bufs.photon_k_coarse != unsafe { nil } && m.kv_bufs.photon_coarse_stride >= stride_b {
					cur_cl := m.slot_bank.photon_coarse_len_for(int(slot0))
					m.slot_bank.set_photon_coarse_len(int(slot0), total_chunks)
					if total_chunks != cur_cl {
						m.graph_runner.invalidate_captured()
					}
				}
			}
		}
		m.arenas.photon_hier.advance(rows)
		pv3_cfg := codecs.PhotonV3Config{ enabled: m.cfg.photon_enabled }
		pv3_plan := codecs.plan_photon_v3_prefill(start_pos + rows, pv3_cfg)
		if pv3_plan.compressed_chunks > 0 {
			exact_tail := (start_pos + rows) - pv3_plan.exact_tail_start
			tail_cap := if exact_tail > 512 { exact_tail } else { 512 }
			m.sync_to_arenas()
			if !m.arenas.ensure_photon_fine_ring(tail_cap, num_kv_heads, head_dim) {
				eprintln('[photon] WARN: ensure_photon_fine_ring failed for tail_cap=${tail_cap}')
			}
			m.sync_from_arenas()
			if m.cfg.kv_codec == 'photon_v3_streams' && m.hc_slots.streams_f32 != unsafe { nil } && rows > exact_tail && exact_tail > 0 {
				hc_mult_p := if m.manifest.cfg.hc_count > 0 { m.manifest.cfg.hc_count } else { 4 }
				rc_pc := cuda.photon_compress_streams_f32(m.hc_slots.streams_f32, m.hc_slots.streams_f32, i32(rows), i32(exact_tail), i32(pv3_cfg.compress_ratio), i32(hidden_dim), i32(hc_mult_p), m.streams.compute)
				if rc_pc != 0 {
					return error('qwen4_forward.v: photon_compress_streams_f32 failed: rc=${rc_pc}')
				}
			}
		}
	} else if !batch.dry_run && m.cfg.photon_enabled && bsz == 1 && !batch.is_prefill {
		m.arenas.photon_hier.advance(rows)
	}
	n_pages_key := if ps_key > 0 { (min_kv_key + ps_key - 1) / ps_key } else { 0 }
	if !batch.dry_run && cuda.is_cuda_enabled() && m.cfg.qsa_sparse_enabled && n_pages_key > qsa_topk_n_key {
		if bsz == 1 {
			idx_heads_k := if m.manifest.cfg.indexer_n_heads > 0 {
				m.manifest.cfg.indexer_n_heads
			} else {
				4
			}
			idx_dim_k := if m.manifest.cfg.indexer_head_dim > 0 {
				m.manifest.cfg.indexer_head_dim
			} else {
				128
			}
			idx_cr_k := if m.manifest.cfg.indexer_compress_ratio > 0 {
				m.manifest.cfg.indexer_compress_ratio
			} else {
				4
			}
			idx_blks_k := (max_kv_key + idx_cr_k - 1) / idx_cr_k
			if m.any_trained_qsa_indexer() {
				m.sync_to_arenas()
				if !m.arenas.ensure_qsa_indexer_buffers(idx_blks_k, idx_heads_k, idx_dim_k) {
					eprintln('[qsa] WARN: ensure_qsa_indexer_buffers failed for blocks=${idx_blks_k}')
				}
				m.sync_from_arenas()
			}
		}
		if m.cfg.sparse_spec_enabled {
			m.sync_to_arenas()
			if !m.arenas.ensure_specache_buffers(n_pages_key, num_kv_heads, head_dim) {
				eprintln('[specache] WARN: ensure_specache_buffers failed for pages=${n_pages_key}')
			}
			if m.cfg.photon_enabled {
				if !m.arenas.ensure_pillar_buffers(n_pages_key) {
					eprintln('[pillar] WARN: ensure_pillar_buffers failed for pages=${n_pages_key}')
				}
			}
			m.sync_from_arenas()
		}
	}
	if !batch.dry_run && cuda.is_cuda_enabled() && m.cfg.kv_codec == 'srh_retro' {
		m.sync_to_arenas()
		if !m.arenas.ensure_srh_scores_buffer(num_q_heads) {
			eprintln('[srh] WARN: ensure_srh_scores_buffer failed for heads=${num_q_heads}')
		}
		m.sync_from_arenas()
	}
	if !batch.dry_run && m.dflash.loaded && !m.dflash.gpu_ready {
		m.dflash.load_gpu_weights(batch.dry_run)!
	}
	if !batch.dry_run && m.lora_stack.active {
		m.lora_stack.validate_base_fingerprint(m.manifest.cfg.arch)!
	}
	if !batch.dry_run && cuda.is_cuda_enabled() && passes > 1
		&& (m.cfg.loopcd_omega > 0.0 || m.cfg.loop_recur_gate > 0.0 || m.cfg.loop_cd_enabled) {
		lcd_ref_pre := if !is_dense_arch {
			u64(rows) * u64(hc_mult) * u64(hidden_dim) * 4
		} else {
			u64(rows) * u64(hidden_dim) * 2
		}
		need_lcd_pre := ((lcd_ref_pre + 3) & ~u64(3)) + 4
		if m.arenas.ptrs.loopcd_ref_hidden == unsafe { nil } || m.arenas.ptrs.loopcd_ref_cap < need_lcd_pre {
			if m.arenas.ptrs.loopcd_ref_hidden != unsafe { nil } {
				cuda.stream_synchronize(m.streams.compute)
				m.graph_runner.invalidate_captured()
				cuda.free_device(m.arenas.ptrs.loopcd_ref_hidden)
				m.arenas.ptrs.loopcd_ref_hidden = unsafe { nil }
				m.arenas.ptrs.loopcd_ref_cap = 0
			}
			m.arenas.ptrs.loopcd_ref_hidden = cuda.malloc_device(need_lcd_pre) or { return err }
			m.arenas.ptrs.loopcd_ref_cap = need_lcd_pre
			m.graph_runner.invalidate_captured()
		}
	}
	has_trained_qsa_indexer := if m.cfg.qsa_sparse_enabled || m.cfg.photon_enabled {
		m.any_trained_qsa_indexer()
	} else {
		false
	}
	qsa_sparse_safe := (m.cfg.qsa_sparse_enabled && has_trained_qsa_indexer) || n_pages_key <= qsa_topk_n_key * 4
	photon_sparse_safe := has_trained_qsa_indexer || n_pages_key <= qsa_topk_n_key * 4
	use_qsa_topk_key := !batch.is_prefill && m.kv_bufs.qsa_batch_valid && (rows <= bsz || bsz == 1) && n_pages_key >= qsa_topk_n_key * 2 && m.kv_bufs.qsa_topk_indices != unsafe { nil } && qsa_sparse_safe
	photon_chunk_bytes_key := u64(num_kv_heads) * u64(head_dim) * 2
	max_photon_chunks_key := if photon_chunk_bytes_key > 0 {
		int(m.kv_bufs.photon_coarse_stride / photon_chunk_bytes_key)
	} else {
		0
	}
	slot_pcl := if m.slot_bank != unsafe { nil } {
		m.slot_bank.photon_coarse_len_for(int(slot0))
	} else {
		0
	}
	eff_photon_chunks_key := if slot_pcl < max_photon_chunks_key {
		slot_pcl
	} else {
		max_photon_chunks_key
	}
	photon_active := !batch.is_prefill && !use_qsa_topk_key && m.cfg.photon_enabled && bsz == 1 && min_kv_key > 2048 && n_pages_key >= qsa_topk_n_key * 2
		&& m.kv_bufs.photon_owner_slot == int(slot0) && m.kv_bufs.photon_k_coarse != unsafe { nil }
		&& eff_photon_chunks_key > 0 && m.kv_bufs.qsa_topk_indices != unsafe { nil } && photon_sparse_safe
	slot_key := q4rt.graph_bucket_slot_key(bsz, rows, m.ple_state.loaded, int(slot0))
	mut f16_chunk_cap := if vocab_size > 0 { (32 * 1024 * 1024) / (vocab_size * 2) } else { 1 }
	if vocab_size > 0 && m.arenas != unsafe { nil } && m.arenas.act_region_size() > 0 {
		f16_cap := int(infra.act_arena_layout(m.arenas.act_region_size()).q_buf_len / (u64(vocab_size) * 2))
		if f16_cap > 0 { f16_chunk_cap = f16_cap }
	}
	f16_chunk_cap = if f16_chunk_cap < 1 {
		1
	} else if f16_chunk_cap > 65536 {
		65536
	} else {
		f16_chunk_cap
	}
	full_graph_max_rows := if vocab_size >= 4096 {
		if f16_chunk_cap < 64 { f16_chunk_cap } else { 64 }
	} else {
		8
	}
	mut can_graph := q4rt.can_use_cuda_graph_for_rows(rows, bsz, bucket, is_tree_verify, batch.dry_run, batch.image_spans.len > 0, false, async_attn_active, batch.use_cuda_graph, batch.is_prefill, m.ple_state.loaded, m.ple_state.gpu_ready, batch.candidate_token_ids.len > 0) && !m.obs_active() && !m.ephemeral_patch.active
	mut full_graph := can_graph && passes == 1 && (bsz == 1 || rows == bsz) && rows >= 1 && rows <= full_graph_max_rows && (batch.sample_last_n <= 0 || batch.sample_last_n == rows) && !batch.dry_run && batch.temperature <= 0.0 && batch.row_samplers.len == 0 && batch.token_bitmask.len == 0 && batch.logit_bias.len == 0 && !batch.want_logprobs && !has_penalties && m.act.lm_head_w != unsafe { nil } && m.act.logits_f16 != unsafe { nil } && m.act.logits != unsafe { nil } && m.act.d_out_tokens != unsafe { nil } && !m.obs_active()
	mut graph_guard := contracts.SharedGraphPoolGuard{}
	mut graph_guard_decision := contracts.GraphCaptureDecision{}
	if m.host_kv_stager != unsafe { nil } && m.host_kv_stager.main_sink_ring.enabled {
		_ = infra.validate_main_sink_ring_config(m.host_kv_stager.main_sink_ring)!
		mut has_qsa_layer := m.qsa_layers.len > 0 || m.layers.len == 0
		if !has_qsa_layer {
			for l in m.layers {
				if l.kind != .gated_delta_net {
					has_qsa_layer = true
					break
				}
			}
		}
		if has_qsa_layer && batch.positions.len > 0 {
			if m.host_kv_stager.main_sink_ring_state.active_cap > 0 && int(batch.positions[0]) < m.host_kv_stager.main_sink_ring_state.logical_cursor {
				_ = m.rollback_sink_ring(m.host_kv_stager.main_sink_ring_state.logical_cursor - int(batch.positions[0]))!
			}
			mut log_pos := []int{cap: batch.positions.len}
			for p in batch.positions {
				log_pos << int(p)
			}
			kv_bps := if head_dim > 0 && num_kv_heads > 0 {
				u64(num_kv_heads) * u64(head_dim) * 4
			} else {
				u64(1)
			}
			_, rope_pos := m.resolve_sink_ring_step(.qsa_full_attention, log_pos, kv_bps)!
			if m.host_kv_stager.main_sink_ring.recalled_cap > 0 {
				m.host_kv_stager.sync_sink_ring_rehydrate_hook(i64(log_pos[0]))!
			}
			if batch.image_spans.len == 0 && batch.rope_positions.len == rope_pos.len {
				for ri := 0; ri < rope_pos.len; ri++ {
					if int(batch.rope_positions[ri]) != rope_pos[ri] {
						return error('main_sink_ring: d_rope_positions[${ri}]=${batch.rope_positions[ri]} diverged from monotonic logical_pos=${rope_pos[ri]}')
					}
				}
			}
		}
	}
	use_rope_positions := !batch.dry_run && batch.image_spans.len == 0 && batch.rope_positions.len > 0 && m.kv_bufs.d_rope_positions != unsafe { nil }
	moe_budget_active := !batch.is_prefill && rows > 1 && m.cfg.moe_spec_budget > 0
	if moe_budget_active && bsz > 1 && rows % bsz != 0 {
		return error('qwen4_forward: moe_spec_budget requires rows(${rows}) divisible by bsz(${bsz})')
	}
	moe_budget_root_stride := if !moe_budget_active {
		0
	} else if bsz <= 1 {
		rows
	} else {
		rows / bsz
	}
	moe_budget_launch := moe_budget_active && moe_budget_root_stride > 1
	gkey := cuda.GraphBucketKey{
		bucket_rows:            if batch.is_prefill {
			bsz
		} else if bucket > 0 {
			bucket
		} else {
			rows
		}
		max_seq_pages:          m.graph_runner.max_seq_pages
		rows:                   if !batch.is_prefill && rows > 1 { rows } else { 0 }
		bsz:                    if !batch.is_prefill && bsz > 1 { bsz } else { 0 }
		full_greedy:            full_graph
		staged_gdn:             !batch.is_prefill && rows > 1 && batch.staged_gdn && m.cfg.gdn_staged
		use_qsa_topk:           use_qsa_topk_key
		gdn_state_ef_enabled:   m.cfg.gdn_state_ef_enabled && m.cfg.gdn_state_int8
		long_kv:                !batch.is_prefill && max_kv_key >= 2048
		photon_active:          photon_active
		slot_id:                slot_key
		rope_pos_active:        use_rope_positions
		dflash_active:          !batch.is_prefill && batch.dflash_active && m.dflash_ready()
		tree_verify:            is_tree_verify
		gdn_state_int8:         m.cfg.gdn_state_int8
		gdn_state_f16:          m.cfg.gdn_state_f16
		gdn_fp8s:               fp8s_block_non_fp8s
		hc_int8:                m.cfg.hc_int8
		hc_int4:                m.cfg.hc_int4
		sealkv_enabled:         m.cfg.sealkv_enabled
		lora_active:            m.lora_stack.active && m.lora_stack.adapters.len > 0
		verify_ckpt_active:     m.gdn_bufs.verify_ckpt_active
		proj_keep_active:       m.gdn_bufs.proj_keep_active
		deltalog_verify_active: m.gdn_bufs.deltalog_verify_active
		loop_passes:            if passes > 1 { passes } else { 0 }
		kv_codec:               m.cfg.kv_codec
		gr_coop_enabled:        m.cfg.gr_coop_enabled
		power_mode:             m.cfg.power_mode
		loopcd_omega:           m.cfg.loopcd_omega
		loopcd_ref:             m.cfg.loopcd_ref
		loop_recur_gate:        m.cfg.loop_recur_gate
		loop_cd_enabled:        m.cfg.loop_cd_enabled
		lm_head_screen:         !batch.is_prefill && rows >= 1 && rows <= 16 && m.cfg.lm_head_screen_enabled && m.act.lm_head_exl3 && m.act.lm_head_bpw > 4 && m.act.lm_head_screen_hi != unsafe { nil } && m.act.lm_head_screen_sc != unsafe { nil }
		moe_conf_topk:          !batch.is_prefill && rows >= 2 && m.cfg.moe_conf_topk
		moe_conf_thresh:        if !batch.is_prefill && rows >= 2 && m.cfg.moe_conf_topk {
			m.cfg.moe_conf_thresh
		} else {
			f32(0.0)
		}
		moe_budget_tokens:      if moe_budget_launch { m.cfg.moe_spec_budget } else { 0 }
		moe_budget_rows:        if moe_budget_launch { rows } else { 0 }
		moe_budget_top_k:       if moe_budget_launch { top_k } else { 0 }
		moe_budget_root_stride: if moe_budget_launch { moe_budget_root_stride } else { 0 }
		aqua_active:            m.weight_loader != unsafe { nil } && m.weight_loader.aqua_state.enabled
		sgf_active:             m.weight_loader != unsafe { nil } && m.weight_loader.aqua_state.sgf_enabled
		lora_id:                m.lora_stack.graph_cache_key()
	}
	if can_graph && cuda.is_cuda_enabled() {
		if !m.graph_runner.graph_pool_ready {
			dev_id := cuda.current_device() or {
				return error('qwen4_forward.v: graph capture device query failed: ${err}')
			}
			pool := cuda.device_default_mem_pool(dev_id) or {
				return error('qwen4_forward.v: graph capture shared mempool unavailable: ${err}')
			}
			m.graph_runner.graph_pool = pool
			m.graph_runner.graph_pool_device = dev_id
			m.graph_runner.graph_pool_ready = true
		}
		dev_id := m.graph_runner.graph_pool_device
		pool := m.graph_runner.graph_pool
		stream_id := unsafe { u64(m.streams.compute) }
		pool_handle := unsafe { u64(pool) }
		graph_guard = contracts.new_shared_graph_pool_guard(dev_id, stream_id, pool_handle, m.cfg.max_seq_len,
			m.layers.len, m.qsa_layers)!
		graph_guard.captured_graph_keys = m.graph_runner.graph_guard_captured_keys.clone()
		graph_guard.next_graph_id = m.graph_runner.graph_guard_next_id
		graph_guard.eager_fallback_count = m.graph_runner.graph_guard_eager_fallbacks
		graph_guard.rejected_stream_mismatch_count = m.graph_runner.graph_guard_stream_rejects
		graph_guard.validate_pool_invariants()!
		graph_guard.capture_key = gkey.str_key()
		graph_guard_decision = graph_guard.request_capture(rows, stream_id, pool_handle)!
		m.graph_runner.graph_guard_eager_fallbacks = graph_guard.eager_fallback_count
		m.graph_runner.graph_guard_stream_rejects = graph_guard.rejected_stream_mismatch_count
		if !graph_guard_decision.should_capture {
			can_graph = false
			full_graph = false
		}
	}
	mut entry := m.graph_runner.get_or_alloc(gkey)!
	seq_host := if batch.seq_lens.len > 0 {
		batch.seq_lens
	} else {
		[]i32{len: bsz, init: i32(rows)}
	}
	bt_host := if batch.block_table.len > 0 {
		batch.block_table
	} else {
		[]i32{len: bsz, init: i32(index)}
	}
	slot_host := if batch.slot_ids.len > 0 {
		batch.slot_ids
	} else {
		[]i32{len: bsz, init: i32(0)}
	}
	mut exec_desc := cuda.EsGraphDesc{
		active_rows:     i32(bsz)
		bucket_rows:     entry.desc.bucket_rows
		max_seq_pages:   entry.desc.max_seq_pages
		extra_tokens:    i32(batch.extra_tokens)
		d_cache_seqlens: if m.kv_bufs.d_seqlens != unsafe { nil } {
			m.kv_bufs.d_seqlens
		} else {
			entry.desc.d_cache_seqlens
		}
		d_block_table:   if m.kv_bufs.d_block_table != unsafe { nil } {
			m.kv_bufs.d_block_table
		} else {
			entry.desc.d_block_table
		}
		d_row_ids:       if m.kv_bufs.d_slots != unsafe { nil } {
			m.kv_bufs.d_slots
		} else {
			entry.desc.d_row_ids
		}
	}
	mut meta_coalesced := false
	orig_d_tok, orig_d_pos, orig_d_seq := m.act.d_token_ids, m.kv_bufs.d_positions, m.kv_bufs.d_seqlens
	orig_d_bt, orig_d_slots, orig_d_loglen := m.kv_bufs.d_block_table, m.kv_bufs.d_slots, m.gdn_bufs.d_log_len
	defer {
		if meta_coalesced {
			m.act.d_token_ids, m.kv_bufs.d_positions, m.kv_bufs.d_seqlens = orig_d_tok, orig_d_pos, orig_d_seq
			m.kv_bufs.d_block_table, m.kv_bufs.d_slots, m.gdn_bufs.d_log_len = orig_d_bt, orig_d_slots, orig_d_loglen
		}
	}
	meta_out := m.stage_step_metadata_and_embed(batch, bsz, rows, hidden_dim, vocab_size, hc_mult, num_kv_heads, head_dim, passes, slot0, ps_key, is_dense_arch, is_tree_verify, can_graph, use_rope_positions, photon_active, seq_host, bt_host, slot_host, orig_d_tok, orig_d_pos, orig_d_seq, orig_d_bt, orig_d_slots, mut entry, mut trace)!
	meta_coalesced = meta_out.meta_coalesced
	mut embed_deferred := meta_out.embed_deferred
	if meta_coalesced {
		exec_desc.d_cache_seqlens, exec_desc.d_block_table, exec_desc.d_row_ids = m.kv_bufs.d_seqlens, m.kv_bufs.d_block_table, m.kv_bufs.d_slots
	}

	mut total_gdn := 0
	mut total_qsa := 0
	mut total_moe := 0
	mut total_gr := 0
	mut replayed := false
	mut full_graph_executed := false

	m.kv_bufs.hydragen_active = false
	m.kv_bufs.hydragen_shared_pages = 0
	m.kv_bufs.hydragen_shared_len = 0
	if !batch.dry_run && !batch.is_prefill && !use_qsa_topk_key && rows == bsz && bsz >= 2 && m.cfg.hydragen_prefix_enabled
		&& cuda.is_cuda_enabled() && m.kv_bufs.k_nvfp4 != unsafe { nil }
		&& m.kv_bufs.d_block_table != unsafe { nil } && head_dim <= 256 && (head_dim % 16) == 0
		&& m.cfg.page_size > 0 && bt_host.len > 0 {
		h_stride := if entry.desc.max_seq_pages > 0 {
			int(entry.desc.max_seq_pages)
		} else {
			bt_host.len / bsz
		}
		if h_stride >= 2 && h_stride * bsz <= bt_host.len {
			mut min_tot_len := int(seq_host[0]) + batch.extra_tokens
			for b := 1; b < bsz; b++ {
				tl := int(seq_host[b]) + batch.extra_tokens
				if tl < min_tot_len {
					min_tot_len = tl
				}
			}
			max_full_pages := min_tot_len / m.cfg.page_size
			mut n_shared := 0
			for p := 0; p < max_full_pages && p < h_stride; p++ {
				pid0 := bt_host[p]
				if pid0 < 0 {
					break
				}
				mut same := true
				for b := 1; b < bsz; b++ {
					if bt_host[b * h_stride + p] != pid0 {
						same = false
						break
					}
				}
				if !same {
					break
				}
				n_shared++
			}
			mut hyd_ok := false
			if n_shared >= 8 && (!can_graph || n_shared * m.cfg.page_size >= 4096) {
				m.sync_to_arenas()
				hyd_ok = m.arenas.ensure_hydragen_scratch(bsz, num_q_heads, head_dim)
				m.sync_from_arenas()
			}
			if hyd_ok {
				m.kv_bufs.hydragen_active = true
				m.kv_bufs.hydragen_shared_pages = n_shared
				m.kv_bufs.hydragen_shared_len = n_shared * m.cfg.page_size
				m.kv_bufs.hydragen_seq_lens = []int{len: bsz}
				for b := 0; b < bsz; b++ {
					m.kv_bufs.hydragen_seq_lens[b] = int(seq_host[b]) + batch.extra_tokens
				}
				// Bypass CUDA graph replay when Hydragen fires so shared-prefix attention executes.
				can_graph = false
				full_graph = false
			}
		}
	}

	m.act.last_prefill_rows = rows
	mut passes_executed := 0
	cd_active := passes > 1 && m.cfg.loop_cd_enabled
	mut cd_state := if cd_active {
		contracts.new_loop_cd_state(passes, 1, m.cfg.loop_cd_delta_thresh, m.cfg.loop_cd_conf_thresh)
	} else {
		contracts.LoopCDState{}
	}
	mut pass_slots := []i32{len: if passes > 1 { slot_host.len } else { 0 }}
	mut steer_probe := []f32{len: if m.steering.is_active() { 4 } else { 0 }}
	for pass_i := 0; pass_i < passes; pass_i++ {
		m.loop_state.current_pass = pass_i
		// Finding A fix: on the frontier-assignment step mirror the whole page from
		// the per-layer NVFP4 planes into its freshly claimed FP16 slot before this
		// step's attention runs — eager, capture, or replay alike. Stream order puts
		// the exact-FP16 appends (and replayed graph) after this kernel.
		if !batch.is_prefill && !batch.dry_run && m.cfg.sealkv_enabled && m.kv_bufs.mirror_pending
			&& m.kv_bufs.sealkv_fp16 != unsafe { nil } && m.kv_bufs.layer_sk_stride > 0 && m.kv_bufs.mirror_pending_phys.len > 0 {
			for mi := 0; mi < m.kv_bufs.mirror_pending_phys.len; mi++ {
				mp_phys := m.kv_bufs.mirror_pending_phys[mi]
				mp_page := m.kv_bufs.mirror_pending_pages[mi]
				mp_slot := m.kv_bufs.mirror_pending_slots[mi]
				if mp_phys < 0 {
					continue
				}
				for ki := 0; ki < m.qsa_layers.len; ki++ {
					mk_nvfp4 := unsafe { voidptr(u64(m.kv_bufs.k_nvfp4) + u64(ki) * m.kv_bufs.layer_k_stride) }
					mk_scales := unsafe { voidptr(u64(m.kv_bufs.k_scales_e4m3) + u64(ki) * m.kv_bufs.layer_ks_stride) }
					mk_mean := unsafe { voidptr(u64(m.kv_bufs.k_mean_fp16) + u64(ki) * m.kv_bufs.layer_km_stride) }
					mv_nvfp4 := unsafe { voidptr(u64(m.kv_bufs.v_nvfp4) + u64(ki) * m.kv_bufs.layer_v_stride) }
					mv_scales := unsafe { voidptr(u64(m.kv_bufs.v_scales_e4m3) + u64(ki) * m.kv_bufs.layer_vs_stride) }
					mk_fp16 := unsafe { voidptr(u64(m.kv_bufs.sealkv_fp16) + u64(ki) * m.kv_bufs.layer_sk_stride) }
					rc_mp := cuda.nvfp4_mirror_page(mk_nvfp4, mk_scales, mk_mean, mv_nvfp4, mv_scales, mk_fp16, &exec_desc, i32(mp_page), i32(mp_phys), i32(mp_slot), i32(num_kv_heads), i32(head_dim), i32(m.cfg.page_size), m.streams.compute)
					if rc_mp != 0 {
						return error('sealkv frontier mirror failed (kv layer ${ki}): rc=${rc_mp}')
					}
				}
			}
		}
		has_lora := pass_i < m.loop_state.overlays.len && m.loop_state.overlays[pass_i].active
		if passes > 1 && !batch.dry_run {
			if m.loop_adapter.state_pool.max_slots > 0 {
				for b := 0; b < slot_host.len; b++ {
					sid := int(slot_host[b])
					if sid < 0 || sid >= m.loop_adapter.state_pool.max_slots {
						continue
					}
					token_delta := if bsz == 1 { rows } else { batch.extra_tokens }
					tok_pos := if batch.positions.len > 0 {
						if b < batch.positions.len {
							int(batch.positions[b])
						} else {
							int(batch.positions[0])
						}
					} else if b < seq_host.len {
						int(seq_host[b])
					} else {
						0
					}
					if tok_pos < 0 {
						return error('loop pass invalid negative token position=${tok_pos} at slot ${sid}')
					}
					mut pass_checksum := u64(14695981039346656037)
					for t in batch.token_ids {
						pass_checksum = (pass_checksum ^ u64(t)) * u64(1099511628211)
					}
					pass_checksum = (pass_checksum ^ u64(sid + 1)) * u64(1099511628211)
					pass_checksum = (pass_checksum ^ u64(tok_pos + 1)) * u64(1099511628211)
					pass_checksum = (pass_checksum ^ u64(pass_i + 1)) * u64(1099511628211)
					st := m.loop_adapter.record_pass_state(sid, pass_i, token_delta, pass_checksum)!
					if st.pass_idx != pass_i || st.checksum != pass_checksum {
						return error('loop pass state mismatch at slot ${sid} pass ${pass_i}')
					}
					if m.loop_adapter.pass_qsa_page_base(sid, pass_i) < 0 {
						return error('loop pass QSA page base invalid at slot ${sid} pass ${pass_i}')
					}
				}
			}
			if loop_layer_kinds.len > 0 && m.loop_adapter.workspace.len >= adapters.loop_adapter_streams
				&& m.loop_adapter.workspace[0].data.len > 0 {
				m.loop_adapter.advance_delayed_hc_pass(pass_i, loop_layer_kinds)!
			}
		}
		if passes > 1 && !batch.dry_run && m.kv_bufs.d_slots != unsafe { nil } && slot_host.len > 0 {
			for b := 0; b < slot_host.len; b++ {
				pass_slots[b] = i32(m.loop_adapter.pass_kv_slot(int(slot_host[b]), pass_i))
			}
			m.arenas.stage_aux_h2d_async(voidptr(m.kv_bufs.d_slots), pass_slots.data, u64(pass_slots.len) * 4)!
		}
		if batch.dry_run {
			trace << 'pass=' + pass_i.str() + '(lora=' + has_lora.str() + ')'
			if batch.use_cuda_graph && !batch.is_prefill {
				trace << 'graph_key=' + gkey.shape_key() + '/' + gkey.moving_key()
				graph_reused := m.graph_runner.update_or_instantiate_cpu(gkey, true) or {
					eprintln('[qwen4] WARN: dry_run graph update_or_instantiate_cpu failed (${gkey.str_key()}): ${err}')
					false
				}
				trace << 'graph_reused=${graph_reused}'
			}
		}
		if can_graph {
			// Finish async PLE gather + DMA + BF16->FP16 cast before CUDA graph capture/replay.
			m.finish_pending_prefill_ple()!
			if entry.captured {
				replayed = m.graph_runner.launch_entry(mut entry, gkey, bsz, batch.extra_tokens, &m.streams)!
				if replayed {
					if full_graph {
						full_graph_executed = true
					}
					if m.layer_weights.len > 0 && m.expert_offload.moe_managed.cfg.enabled && m.act.d_expert_ids != unsafe { nil } {
						// Under CUDA graph replay, d_expert_ids holds the final MoE layer's routed IDs
						// (single-last-layer granularity; intermediate layers are overwritten in-graph).
						for li := m.layer_weights.len - 1; li >= 0; li-- {
							last_lw := m.layer_weights[li]
							if last_lw.d_gate_trellis != unsafe { nil } && last_lw.moe_router != unsafe { nil } {
								eff_k := if last_lw.shared_expert_folded && rows <= 63 {
									top_k + 1
								} else {
									top_k
								}
								m.enqueue_moe_heat_readback(last_lw.idx, rows, eff_k, num_experts)!
								break
							}
						}
					}
					total_gdn += m.gdn_layers.len
					total_qsa += m.qsa_layers.len
					total_moe += m.layers.len
					total_gr += m.layers.len
					continue
				}
			} else if m.graph_runner.should_capture(gkey) {
				mut cap_started := true
				if cuda.gdn_v2_prewarm_scratch(m.streams.compute) != 0 {
					eprintln('[engine-synthesis] gdn_v2_prewarm_scratch failed; falling back to eager (${gkey.str_key()})')
					cap_started = false
				}
				if cap_started && cuda.sealkv_prewarm_scratch(m.streams.compute) != 0 {
					eprintln('[engine-synthesis] sealkv_prewarm_scratch failed; falling back to eager (${gkey.str_key()})')
					cap_started = false
				}
				if cap_started && cuda.gr_mix_prewarm_scratch(m.streams.compute) != 0 {
					eprintln('[engine-synthesis] gr_mix_prewarm_scratch failed; falling back to eager (${gkey.str_key()})')
					cap_started = false
				}
				if cap_started {
					m.graph_runner.begin_capture(gkey, m.streams.compute) or {
						eprintln('[engine-synthesis] graph begin_capture fallback to eager (${gkey.str_key()}): ${err}')
						cap_started = false
					}
				}
				if cap_started {
					mut capture_open := true
					defer {
						if capture_open {
							m.graph_runner.abort_capture(m.streams.compute)
						}
					}
					if ple_gpu_gather_deferred {
						if ple := m.ple {
							rc_ple_g := cuda.ple_ngram_gather_f16(m.act.d_token_ids, m.kv_bufs.d_slots,
								m.ple_state.d_slot_tok_hist, m.ple_state.table_bf16_dev,
								m.ple_state.d_head_offsets, m.ple_state.d_head_vocab_sizes,
								m.ple_state.d_layer_multipliers, m.ple_state.emb_f16_dev,
								i32(rows), i32(ple.ngram_size), i32(ple.heads_per_ngram),
								i32(ple.num_heads), i32(ple.head_dim), ple.total_rows,
								ple.eos_token_id, 1, m.streams.compute)
							if rc_ple_g != 0 {
								return error('ple_ngram_gather_f16 (graph) failed: rc=${rc_ple_g}')
							}
						}
					}
					if ple_cast_deferred {
						rc_cast_ple := cuda.cast_bf16_to_f16(m.ple_state.emb_bf16_dev, m.ple_state.emb_f16_dev, i64(rows) * i64(ple_dim_cur), m.streams.compute)
						if rc_cast_ple != 0 {
							return error('ple cast_bf16_to_f16 (graph) failed: rc=${rc_cast_ple}')
						}
					}
					if embed_deferred {
						if !is_dense_arch && m.hc_slots.streams_f32 != unsafe { nil } {
							rc_emb_ex := cuda.embed_hc_expand_f32(m.act.d_token_ids, m.act.embed_w, m.hc_slots.streams_f32, i32(rows), i32(hidden_dim), i32(vocab_size), i32(hc_mult), m.streams.compute)
							if rc_emb_ex != 0 {
								return error('embed_hc_expand_f32 (graph) failed: rc=${rc_emb_ex}')
							}
						} else {
							rc_emb := cuda.embed_lookup_f16(m.act.d_token_ids, m.act.embed_w, m.act.hidden, i32(rows), i32(hidden_dim), i32(vocab_size), m.streams.compute)
							if rc_emb != 0 {
								return error('embed_lookup_f16 (graph) failed: rc=${rc_emb}')
							}
						}
					}
					g, q, mo, gr := m.execute_layer_pipeline(batch, bsz, rows, hidden_dim, num_q_heads, num_kv_heads, head_dim, rotary_dim, inter_dim, num_experts, top_k, ple_dim_cur, ple_emb, m.gdn_bufs.deltalog_verify_active, &exec_desc, mut trace)!
					if full_graph {
						// Fold final collapse/norm + lm_head + direct FP16 multi-row greedy argmax
						// into the same CUDA graph capture so the entire token/verify step executes in one launch.
						final_eps := if m.manifest.cfg.rms_norm_eps > 0 {
							m.manifest.cfg.rms_norm_eps
						} else {
							f32(1e-6)
						}
						mut head_in := m.act.hidden
						if !is_dense_arch && m.hc_slots.streams_f32 != unsafe { nil } && m.act.final_hc_norm_w != unsafe { nil } {
							rc_col := if m.cfg.hc_int8 && rows <= 15 && m.act.final_hc_down_i8 != unsafe { nil } && m.act.final_hc_up_i8 != unsafe { nil } {
								cuda.gr_mix_int8_f32(m.hc_slots.streams_f32, m.act.final_hc_norm_w, m.act.final_hc_down_i8, m.act.final_hc_down_sc, m.act.final_hc_up_i8, m.act.final_hc_up_sc, unsafe { nil }, unsafe { nil }, final_eps, unsafe { nil }, m.act.normed, unsafe { nil }, i32(rows), i32(hidden_dim), i32(hc_mult), i32(hc_lowrank), m.streams.compute)
							} else {
								cuda.hc_collapse_f16(m.hc_slots.streams_f32, m.act.final_hc_norm_w, m.act.final_hc_down_w, m.act.final_hc_up_w, final_eps, m.act.normed, i32(rows), i32(hidden_dim), i32(hc_mult), i32(hc_lowrank), m.streams.compute)
							}
							if rc_col != 0 {
								return error('final hc_collapse_f16 (full_graph) failed: rc=${rc_col}')
							}
							head_in = m.act.normed
							if batch.dflash_active || m.mtp_head.active || m.obs_active() {
								last_normed := unsafe { voidptr(u64(m.act.normed) + u64(rows - bsz) * u64(hidden_dim) * 2) }
								cuda.memcpy_async(m.act.hidden, last_normed, u64(bsz) * u64(hidden_dim) * 2, cuda.cuda_memcpy_device_to_device, m.streams.compute)
							}
						} else if m.act.final_norm_w != unsafe { nil } {
							rc_fn := cuda.rmsnorm_f16(m.act.hidden, m.act.final_norm_w, unsafe { nil }, m.act.normed, i32(rows), i32(hidden_dim), final_eps, 0, 0, m.streams.compute)
							if rc_fn != 0 {
								return error('final rmsnorm (full_graph) failed: rc=${rc_fn}')
							}
							head_in = m.act.normed
						}
						if rows >= 1 && rows <= 16 && m.cfg.lm_head_screen_enabled && m.act.lm_head_exl3 && m.act.lm_head_bpw > 4
							&& m.act.lm_head_screen_hi != unsafe { nil } && m.act.lm_head_screen_sc != unsafe { nil } {
							rc_sc := if rows == 1 {
								cuda.lm_head_screen_argmax_f16(head_in, m.act.lm_head_screen_hi, m.act.lm_head_screen_sc, m.act.lm_head_w, m.act.lm_head_suh, m.act.lm_head_svh, i32(hidden_dim), i32(vocab_size), i32(m.act.lm_head_bpw), i32(m.act.lm_head_cb), m.act.d_out_tokens, m.streams.compute)
							} else {
								cuda.lm_head_screen_argmax_f16_rows(head_in, m.act.lm_head_screen_hi, m.act.lm_head_screen_sc, m.act.lm_head_w, m.act.lm_head_suh, m.act.lm_head_svh, i32(rows), i32(hidden_dim), i32(vocab_size), i32(m.act.lm_head_bpw), i32(m.act.lm_head_cb), m.act.d_out_tokens, m.streams.compute)
							}
							if rc_sc != 0 {
								return error('lm_head_screen_argmax_f16 (full_graph) failed: rc=${rc_sc}')
							}
						} else if rows == 1 && m.act.lm_head_exl3 && (vocab_size & 127) == 0 && (hidden_dim & 15) == 0 {
							rc_arg := cuda.gemv_exl3_argmax_f16(head_in, m.act.lm_head_w, m.act.lm_head_suh, m.act.lm_head_svh, m.act.d_out_tokens, i32(hidden_dim), i32(vocab_size), i32(m.act.lm_head_bpw), i32(m.act.lm_head_cb), unsafe { &u16(nil) }, 0, m.streams.compute)
							if rc_arg != 0 {
								return error('gemv_exl3_argmax_f16 (full_graph) failed: rc=${rc_arg}')
							}
						} else {
							lm_lin := m.lm_head_linear()
							if vocab_size >= 4096 {
								for off := 0; off < rows; {
									c_rows := contracts.lm_head_chunk_rows(rows - off, f16_chunk_cap)
									c_head_in := unsafe { voidptr(u64(head_in) + u64(off) * u64(hidden_dim) * 2) }
									c_out_tok := unsafe { &i32(u64(m.act.d_out_tokens) + u64(off) * 4) }
									rc_lm := m.run_linear(c_head_in, &lm_lin, m.act.logits_f16, c_rows, hidden_dim, vocab_size)
									if rc_lm != 0 {
										return error('lm_head linear (full_graph) failed: rc=${rc_lm}')
									}
									rc_arg := cuda.argmax_f16_rows(m.act.logits_f16, c_out_tok, i32(c_rows), i32(vocab_size), m.streams.compute)
									if rc_arg != 0 {
										return error('argmax_f16_rows (full_graph) failed: rc=${rc_arg}')
									}
									off += c_rows
								}
							} else {
								rc_lm := m.run_linear(head_in, &lm_lin, m.act.logits_f16, rows, hidden_dim, vocab_size)
								if rc_lm != 0 {
									return error('lm_head linear (full_graph) failed: rc=${rc_lm}')
								}
								rc_cast := cuda.cast_f16_to_f32(m.act.logits_f16, m.act.logits, i32(rows * vocab_size), m.streams.compute)
								if rc_cast != 0 {
									return error('cast_f16_to_f32 (full_graph) failed: rc=${rc_cast}')
								}
								rc_s := cuda.sample_top_k_p(m.act.logits, unsafe { nil }, unsafe { nil }, m.act.d_out_tokens, m.act.d_out_logprob, i32(rows), i32(vocab_size), 0, f32(0.0), 1, f32(1.0), f32(1.0), f32(0.0), f32(0.0), u64(0), m.streams.compute)
								if rc_s != 0 {
									return error('sample_top_k_p (full_graph) failed: rc=${rc_s}')
								}
							}
						}
					}
					capture_open = false
					mut inst_ok := true
					m.graph_runner.end_capture_and_instantiate(gkey, m.streams.compute) or {
						_ = m.graph_runner.evict_other_graphs(gkey)
						eprintln('[engine-synthesis] graph instantiate fallback to eager (${gkey.str_key()}): ${err}')
						inst_ok = false
					}
					if inst_ok {
						rc_gu := cuda.graph_upload(entry.exec, m.streams.compute)
						if rc_gu != 0 {
							return error('qwen4_forward.v: graph_upload failed: rc=${rc_gu}')
						}
						m.graph_runner.graph_guard_captured_keys.clear()
						for ck, cv in graph_guard.captured_graph_keys {
							m.graph_runner.graph_guard_captured_keys[ck] = cv
						}
						m.graph_runner.graph_guard_next_id = graph_guard.next_graph_id
						replayed = m.graph_runner.launch_entry(mut entry, gkey, bsz, batch.extra_tokens, &m.streams)!
						if replayed && full_graph {
							full_graph_executed = true
						}
						total_gdn += g
						total_qsa += q
						total_moe += mo
						total_gr += gr
						continue
					}
				}
			}
		}
		if ple_gpu_gather_deferred {
			if ple := m.ple {
				rc_ple_g := cuda.ple_ngram_gather_f16(m.act.d_token_ids, m.kv_bufs.d_slots,
					m.ple_state.d_slot_tok_hist, m.ple_state.table_bf16_dev,
					m.ple_state.d_head_offsets, m.ple_state.d_head_vocab_sizes,
					m.ple_state.d_layer_multipliers, m.ple_state.emb_f16_dev,
					i32(rows), i32(ple.ngram_size), i32(ple.heads_per_ngram),
					i32(ple.num_heads), i32(ple.head_dim), ple.total_rows,
					ple.eos_token_id, 1, m.streams.compute)
				if rc_ple_g != 0 {
					return error('ple_ngram_gather_f16 (eager fallback) failed: rc=${rc_ple_g}')
				}
			}
			ple_gpu_gather_deferred = false
		}
		if ple_cast_deferred {
			rc_cast_ple := cuda.cast_bf16_to_f16(m.ple_state.emb_bf16_dev, m.ple_state.emb_f16_dev, i64(rows) * i64(ple_dim_cur), m.streams.compute)
			if rc_cast_ple != 0 {
				return error('ple cast_bf16_to_f16 (eager fallback) failed: rc=${rc_cast_ple}')
			}
			ple_cast_deferred = false
		}
		if embed_deferred {
			rc_emb := cuda.embed_lookup_f16(m.act.d_token_ids, m.act.embed_w, m.act.hidden, i32(rows), i32(hidden_dim), i32(vocab_size), m.streams.compute)
			if rc_emb != 0 {
				return error('embed_lookup_f16 (eager fallback) failed: rc=${rc_emb}')
			}
			if !is_dense_arch && m.hc_slots.streams_f32 != unsafe { nil } {
				rc_ex := cuda.hc_expand_f32(m.act.hidden, m.hc_slots.streams_f32, i32(rows), i32(hidden_dim), i32(hc_mult), m.streams.compute)
				if rc_ex != 0 {
					return error('hc_expand_f32 (eager fallback) failed: rc=${rc_ex}')
				}
			}
			embed_deferred = false
		}
		m.loop_adapter.prepare_pass(pass_i, passes)
		use_hc_loop := !is_dense_arch && m.hc_slots.streams_f32 != unsafe { nil }
		lcd_bytes := if use_hc_loop {
			u64(rows) * u64(hc_mult) * u64(hidden_dim) * 4
		} else {
			u64(rows) * u64(hidden_dim) * 2
		}
		lcd_delta_off := (lcd_bytes + 3) & ~u64(3)
		lcd_has_buf := m.arenas != unsafe { nil } && m.arenas.ptrs.loopcd_ref_hidden != unsafe { nil } && m.arenas.ptrs.loopcd_ref_cap >= lcd_bytes
		if !batch.dry_run && passes > 1 && (cd_active || m.cfg.loop_recur_gate > 0.0) && lcd_has_buf {
			if use_hc_loop {
				cuda.memcpy_async(m.arenas.ptrs.loopcd_ref_hidden, voidptr(m.hc_slots.streams_f32), lcd_bytes,
					cuda.cuda_memcpy_device_to_device, m.streams.compute)
			} else if m.act.hidden != unsafe { nil } {
				cuda.memcpy_async(m.arenas.ptrs.loopcd_ref_hidden, m.act.hidden, lcd_bytes,
					cuda.cuda_memcpy_device_to_device, m.streams.compute)
			}
		}
		g, q, mo, gr := m.execute_layer_pipeline(batch, bsz, rows, hidden_dim, num_q_heads, num_kv_heads, head_dim, rotary_dim, inter_dim, num_experts, top_k, ple_dim_cur, ple_emb, m.gdn_bufs.deltalog_verify_active, &exec_desc, mut trace)!
		passes_executed++
		total_gdn += g
		total_qsa += q
		total_moe += mo
		total_gr += gr
		if !batch.dry_run && passes > 1 && pass_i > 0 && m.cfg.loop_recur_gate > 0.0 && lcd_has_buf {
			rc_rg := if use_hc_loop {
				cuda.loopcd_extrapolate_guarded_f32(m.hc_slots.streams_f32, m.hc_slots.streams_f32,
					unsafe { &f32(m.arenas.ptrs.loopcd_ref_hidden) }, unsafe { &u8(nil) }, i32(rows * hc_mult),
					i32(hidden_dim), -m.cfg.loop_recur_gate, f32(4.0), true, m.streams.compute)
			} else if m.act.hidden != unsafe { nil } {
				cuda.loopcd_extrapolate_guarded_f16(m.act.hidden, m.act.hidden, m.arenas.ptrs.loopcd_ref_hidden,
					unsafe { &u8(nil) }, rows, hidden_dim, -m.cfg.loop_recur_gate, f32(4.0), true, m.streams.compute)
			} else {
				0
			}
			if rc_rg != 0 {
				return error('recurloop convex blend failed: rc=${rc_rg}')
			}
		}
		if cd_active && pass_i + 1 < passes {
			mut est_delta := m.cfg.loop_cd_delta_thresh * f32(passes - 1 - pass_i)
			if !batch.dry_run && cuda.is_cuda_enabled() && m.arenas.ptrs.loopcd_ref_hidden != unsafe { nil }
				&& m.arenas.ptrs.loopcd_ref_cap >= lcd_delta_off + 4 {
				d_delta := unsafe { &f32(u64(m.arenas.ptrs.loopcd_ref_hidden) + lcd_delta_off) }
				rc_dn := if use_hc_loop {
					cuda.loopcd_delta_norm_f32(m.hc_slots.streams_f32, unsafe { &f32(m.arenas.ptrs.loopcd_ref_hidden) },
						i32(rows * hc_mult), i32(hidden_dim), d_delta, m.streams.compute)
				} else if m.act.hidden != unsafe { nil } {
					cuda.loopcd_delta_norm_f16(m.act.hidden, m.arenas.ptrs.loopcd_ref_hidden,
						i32(rows), i32(hidden_dim), d_delta, m.streams.compute)
				} else {
					-1
				}
				if rc_dn == 0 {
					mut host_delta := f32(0.0)
					cuda.memcpy_async(voidptr(&host_delta), voidptr(d_delta), 4,
						cuda.cuda_memcpy_device_to_host, m.streams.compute)
					cuda.stream_synchronize(m.streams.compute)
					est_delta = host_delta
				}
			}
			est_conf := if est_delta < f32(1.0) { f32(1.0) - est_delta } else { f32(0.0) }
			if !cd_state.should_continue(pass_i, est_delta, est_conf) {
				if !batch.dry_run && m.layers.len >= 3 {
					m.loop_state.force_coda_only = true
					cg, cq, cmo, cgr := m.execute_layer_pipeline(batch, bsz, rows, hidden_dim, num_q_heads, num_kv_heads, head_dim, rotary_dim, inter_dim, num_experts, top_k, ple_dim_cur, ple_emb, m.gdn_bufs.deltalog_verify_active, &exec_desc, mut trace)!
					m.loop_state.force_coda_only = false
					total_gdn += cg
					total_qsa += cq
					total_moe += cmo
					total_gr += cgr
				}
				break
			}
		}
		if m.steering.is_active() {
			for si := 0; si < steer_probe.len; si++ {
				steer_probe[si] = 0.0
			}
			_ = m.steering.apply_layer(pass_i, mut steer_probe) or {
				eprintln('[qwen4] WARN: steering apply_layer(${pass_i}) probe failed: ${err}')
				0
			}
		}
		if !batch.dry_run && m.cfg.loopcd_omega > 0.0 && passes > 1 && lcd_has_buf {
			if pass_i == m.cfg.loopcd_ref {
				if use_hc_loop {
					cuda.memcpy_async(m.arenas.ptrs.loopcd_ref_hidden, voidptr(m.hc_slots.streams_f32), lcd_bytes,
						cuda.cuda_memcpy_device_to_device, m.streams.compute)
				} else if m.act.hidden != unsafe { nil } {
					cuda.memcpy_async(m.arenas.ptrs.loopcd_ref_hidden, m.act.hidden, lcd_bytes,
						cuda.cuda_memcpy_device_to_device, m.streams.compute)
				}
			} else if pass_i == passes - 1 {
				rc_lcd := if use_hc_loop {
					cuda.loopcd_extrapolate_guarded_f32(m.hc_slots.streams_f32, m.hc_slots.streams_f32,
						unsafe { &f32(m.arenas.ptrs.loopcd_ref_hidden) }, unsafe { &u8(nil) }, i32(rows * hc_mult),
						i32(hidden_dim), m.cfg.loopcd_omega, f32(4.0), true, m.streams.compute)
				} else if m.act.hidden != unsafe { nil } {
					if m.cfg.loopcd_ref >= 0 {
						cuda.loopcd_extrapolate_guarded_f16(m.act.hidden, m.act.hidden, m.arenas.ptrs.loopcd_ref_hidden, unsafe { &u8(nil) }, rows, hidden_dim, m.cfg.loopcd_omega, f32(4.0), true, m.streams.compute)
					} else {
						cuda.loopcd_extrapolate_f16(m.act.hidden, m.act.hidden, m.arenas.ptrs.loopcd_ref_hidden, rows, hidden_dim, m.cfg.loopcd_omega, true, m.streams.compute)
					}
				} else {
					0
				}
				if rc_lcd != 0 {
					return error('loopcd_extrapolate_guarded failed: rc=${rc_lcd}')
				}
			}
		}
	}
	if !batch.dry_run && batch.dflash_active && m.dflash_ready() && (batch.is_prefill || !batch.staged_gdn) && bsz <= dflash.dflash_max_batch {
		if !m.dflash.scratch_ready || m.dflash.scratch_bsz < bsz {
			m.ensure_dflash_runtime_buffers()!
		}
		cap := if m.dflash.tap_cap_rows > 0 {
			m.dflash.tap_cap_rows
		} else {
			dflash.dflash_max_batch * 8
		}
		mut eff_new := if bsz == 1 { rows } else { batch.extra_tokens }
		mut ring_starts := []i32{len: bsz}
		if bsz == 1 {
			start_p := if batch.positions.len > 0 {
				int(batch.positions[0])
			} else if seq_host.len > 0 {
				int(seq_host[0])
			} else {
				0
			}
			en, _, ring_start := dflash.dflash_prefill_ring_window(start_p, rows, cap)
			eff_new = en
			ring_starts[0] = i32(ring_start)
		} else {
			per_slot_cap := if cap / bsz > 0 { cap / bsz } else { 1 }
			for b := 0; b < bsz; b++ {
				pos_idx := b * batch.extra_tokens
				start_p := if pos_idx < batch.positions.len {
					int(batch.positions[pos_idx])
				} else if b < seq_host.len {
					int(seq_host[b])
				} else {
					0
				}
				en, _, ring_start := dflash.dflash_prefill_ring_window(start_p, batch.extra_tokens, per_slot_cap)
				if b == 0 {
					eff_new = en
				}
				ring_starts[b] = i32(ring_start)
			}
		}
		if eff_new > 0 {
			mut df_slots := []i32{len: bsz}
			for b := 0; b < bsz; b++ {
				df_slots[b] = if b < slot_host.len { slot_host[b] } else { i32(0) }
			}
			m.append_dflash2_context_kv(df_slots, ring_starts, eff_new)!
		}
	}
	if use_deltalog_step && (!batch.staged_gdn || rows == 1) && rows < 64 {
		step_inc := if bsz == 1 { rows } else { batch.extra_tokens }
		for b := 0; b < bsz; b++ {
			sid := if b < slot_host.len { int(slot_host[b]) } else { 0 }
			if sid >= 0 {
				for m.gdn_bufs.host_log_len.len <= sid {
					m.gdn_bufs.host_log_len << 0
				}
				m.gdn_bufs.host_log_len[sid] += step_inc
			}
		}
	}

	eff_rows := if batch.is_prefill && m.act.last_prefill_rows > 0 && m.act.last_prefill_rows < rows {
		m.act.last_prefill_rows
	} else {
		rows
	}
	req_sample := if batch.sample_last_n > 0 {
		batch.sample_last_n
	} else if batch.is_prefill {
		bsz
	} else {
		eff_rows
	}
	mut chunk_cap := if vocab_size > 0 { (32 * 1024 * 1024) / (vocab_size * 4) } else { 1 }
	// When prefill-head aliasing is active, the logits projection aliases the
	// prefill scratch workspace: logits_f16 must be the q_buf band and logits
	// must be the work_x band (no separate head staging buffer). Verify the live
	// pointers still match those bands and bound per-step logits rows to the
	// scratch capacity; if the plan reports no alias, fall back to chunked
	// staging bounded by the same scratch bands.
	head_alias_active := m.arenas != unsafe { nil } && m.arenas.prefill_head_alias_plan.enabled && m.arenas.prefill_head_alias_plan.aliased
	if head_alias_active
		&& (m.act.logits_f16 == unsafe { nil } || m.act.logits == unsafe { nil }
			|| m.act.logits_f16 != m.act.q_buf || u64(m.act.logits) != u64(m.act.work_x)) {
		return error('prefill_head_alias: logits buffers are not aliased onto the q_buf/work_x scratch bands')
	}
	if vocab_size > 0 && m.arenas != unsafe { nil } && m.arenas.act_region_size() > 0 {
		lay_lm := infra.act_arena_layout(m.arenas.act_region_size())
		f16_cap := int(lay_lm.q_buf_len / (u64(vocab_size) * 2))
		f32_cap := int(lay_lm.work_x_len / (u64(vocab_size) * 4))
		if f16_cap > 0 && f16_cap < chunk_cap {
			chunk_cap = f16_cap
		}
		if f32_cap > 0 && f32_cap < chunk_cap {
			chunk_cap = f32_cap
		}
	}
	if chunk_cap < 1 {
		chunk_cap = 1
	}
	if head_alias_active {
		// Alias capacity is expressed in f16-logits bytes (vocab*2 per row). A
		// complete aliased prefill logits buffer must also fit work_x for the
		// f32 cast target; cap rows accordingly.
		alias_rows := int(m.arenas.prefill_head_alias_plan.scratch_bytes / (u64(vocab_size) * 2 + 1))
		if alias_rows > 0 && alias_rows < chunk_cap {
			chunk_cap = alias_rows
		}
	}
	mut sample_rows := if req_sample < eff_rows { req_sample } else { eff_rows }
	if sample_rows < 1 {
		sample_rows = 1
	}
	sample_start := eff_rows - sample_rows
	m.hc_slots.last_offset = eff_rows - bsz

	samp_out := m.run_lm_head_and_sample(batch, bsz, rows, eff_rows, sample_rows, sample_start, chunk_cap, f16_chunk_cap, hidden_dim, vocab_size, hc_mult, hc_lowrank, slot0, is_dense_arch, has_penalties, skip_lm_head, full_graph_executed, mut trace)!
	out_toks := samp_out.out_toks
	out_lps := samp_out.out_lps
	out_cand_logits := samp_out.out_cand_logits
	out_batch_cand_logits := samp_out.out_batch_cand_logits
	leviathan_used := samp_out.leviathan_used
	leviathan_accepted := samp_out.leviathan_accepted
	leviathan_bonus := samp_out.leviathan_bonus

	if m.obs != none {
		if o := m.obs {
			if o.is_active() && rows > 1 {
				eprintln('[ESV_PROFILE] prefill rows=${rows}')
			}
		}
	}

	mut ple_hits := u64(0)
	mut ple_reads := u64(0)
	if ple := m.ple {
		ple_hits = ple.hot_hits
		ple_reads = ple.disk_reads
	}

	m.sync_to_arenas()
	return infra.ForwardResult{
		next_tokens:            out_toks
		logprobs:               out_lps
		candidate_logits:       out_cand_logits
		batch_candidate_logits: out_batch_cand_logits
		leviathan_used:         leviathan_used
		leviathan_accepted:     leviathan_accepted
		leviathan_bonus:        leviathan_bonus
		layers_executed:        m.layers.len * passes
		gdn_steps:              total_gdn
		qsa_steps:              total_qsa
		moe_steps:              total_moe
		gr_mix_steps:           total_gr
		loop_passes_run:        if passes_executed > 0 { passes_executed } else { passes }
		graph_bucket:           bucket
		graph_replayed:         replayed
		ple_hits:               ple_hits
		ple_reads:              ple_reads
		trace_ops:              trace
	}
}
