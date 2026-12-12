module model

import contracts
import cuda
import kv as kvmod
import loader

fn (m &Qwen4ExpModel) lm_head_linear() LinearTensor {
	return LinearTensor{ w: m.act.lm_head_w, sc: m.act.lm_head_sc, suh: m.act.lm_head_suh, svh: m.act.lm_head_svh, is_exl3: m.act.lm_head_exl3, bpw: m.act.lm_head_bpw, cb: m.act.lm_head_cb, global_sc: m.act.lm_head_gsc }
}

fn ple_stage_raw_bf16_fast_worker(mmap_base u64, mmap_len u64, data_offset u64, rows_per_shard i64, total_rows i64, row_bytes u64, shards_ptr &loader.PleShardLoc, num_shards int, row_ids &i64, dst_bf16 &u16, start_idx int, end_idx int, copy_bytes int) {
	copy_u64 := u64(copy_bytes)
	for idx := start_idx; idx < end_idx; idx++ {
		gid := unsafe { row_ids[idx] }
		dst_ptr := unsafe { voidptr(u64(dst_bf16) + u64(idx) * copy_u64) }
		if gid >= 0 && gid < total_rows && rows_per_shard > 0 {
			s_idx := int(gid / rows_per_shard)
			local := gid % rows_per_shard
			if s_idx >= 0 && s_idx < num_shards {
				sh := unsafe { shards_ptr[s_idx] }
				if local < sh.num_rows {
					abs_off := data_offset + sh.offset + u64(local) * row_bytes
					if abs_off + row_bytes <= mmap_len {
						unsafe {
							C.memcpy(dst_ptr, voidptr(mmap_base + abs_off), copy_bytes)
						}
						continue
					}
				}
			}
		}
		unsafe {
			C.memset(dst_ptr, 0, copy_bytes)
		}
	}
}

fn (mut m Qwen4ExpModel) drain_pending_prefill_ple() {
	if !m.ple_state.pending_prefill_active {
		return
	}
	if m.ple_state.pending_prefill_threads.len > 0 {
		m.ple_state.pending_prefill_threads.wait()
		m.ple_state.pending_prefill_threads.clear()
	}
	m.ple_state.pending_prefill_rids = []i64{}
	m.ple_state.pending_prefill_active = false
}

fn (mut m Qwen4ExpModel) finish_pending_prefill_ple() ! {
	if !m.ple_state.pending_prefill_active {
		return
	}
	if m.ple_state.pending_prefill_threads.len > 0 {
		m.ple_state.pending_prefill_threads.wait()
		m.ple_state.pending_prefill_threads.clear()
	}
	m.ple_state.pending_prefill_rids = []i64{}
	host_slot := m.ple_state.pending_prefill_host
	need_emb := m.ple_state.pending_prefill_bytes
	n_elems := m.ple_state.pending_prefill_elems
	is_raw_bf16 := m.ple_state.pending_prefill_raw_bf16
	m.ple_state.pending_prefill_active = false
	if is_raw_bf16 {
		cuda.memcpy_async(m.ple_state.emb_bf16_dev, host_slot, need_emb, cuda.cuda_memcpy_host_to_device, m.streams.dma)
		m.ple_state.ple_dma_in_flight = true
		m.streams.record_dma_wait_compute()
		rc_cast_ple := cuda.cast_bf16_to_f16(m.ple_state.emb_bf16_dev, m.ple_state.emb_f16_dev, n_elems, m.streams.compute)
		if rc_cast_ple != 0 {
			return error('ple cast_bf16_to_f16 failed: rc=${rc_cast_ple}')
		}
	} else {
		cuda.memcpy_async(m.ple_state.emb_f16_dev, host_slot, need_emb, cuda.cuda_memcpy_host_to_device, m.streams.compute)
	}
}

pub fn (mut m Qwen4ExpModel) forward_step(batch ForwardBatch) !ForwardResult {
	m.ensure_taps()
	m.ensure_prof()
	if m.tap_dir.len > 0 {
		m.tap_step++
	}
	if batch.token_ids.len == 0 {
		return error('forward_step requires at least 1 token')
	}
	bsz := if batch.seq_lens.len > 0 { batch.seq_lens.len } else { 1 }
	if m.cfg.async_attn_enabled && bsz > 1 {
		return error('async_attn_enabled currently requires bsz == 1, got bsz=${bsz}')
	}
	rows := batch.token_ids.len
	m.prof.active = (m.prof.enabled || m.cfg.profile_stages) && !batch.dry_run
	defer {
		m.drain_pending_prefill_ple()
		m.kv_bufs.mrope_active = false
		m.kv_bufs.rope_pos_active = false
		m.prof.active = false
	}
	if !batch.dry_run {
		if batch.is_prefill {
			m.ssm_l2_pinned = false
			m.ssm_l2_dwell = 0
			m.apply_l2_persist_mode(false)
		} else {
			next_pin, next_dwell := should_pin_ssm_l2(bsz, m.ssm_l2_pinned, m.ssm_l2_dwell)
			m.ssm_l2_pinned = next_pin
			m.ssm_l2_dwell = next_dwell
			m.apply_l2_persist_mode(next_pin)
		}
		seq0 := if batch.seq_lens.len > 0 { int(batch.seq_lens[0]) } else { rows }
		m.ext_step_dispatch(rows, seq0, batch.is_prefill, batch.dry_run)
		m.codec_sealkv_step_dispatch(rows, seq0, batch.is_prefill, batch.dry_run)
		m.fused_ops_step_dispatch(rows, seq0, batch.is_prefill, batch.dry_run)
		m.block_factor_step_dispatch(rows, seq0, batch.is_prefill, batch.dry_run)
		m.mxfp4_splitd_step_dispatch(rows, seq0, batch.is_prefill, batch.dry_run)
		m.streamk_scan_step_dispatch(rows, seq0, batch.is_prefill, batch.dry_run)
		m.givens_reservoir_step_dispatch(rows, seq0, batch.is_prefill, batch.dry_run)
	}
	prof_pre := if m.prof.active && rows > 1 { m.prof } else { StageProfiler{} }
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
	is_dense_arch := m.manifest.cfg.linear_num_value_heads == 0 && m.manifest.cfg.model_type in [
		'qwen3',
		'qwen2',
		'llama',
	]
	hc_mult := dims.hc_mult
	hc_lowrank := dims.hc_lowrank
	slot0 := if batch.slot_ids.len > 0 { batch.slot_ids[0] } else { 0 }
	for b := 0; b < bsz; b++ {
		if b < batch.positions.len && batch.positions[b] == 0 {
			sid := if b < batch.slot_ids.len { int(batch.slot_ids[b]) } else { 0 }
			m.reset_slot_state(sid)
			m.reset_async_attn_slot(sid)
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
	if !batch.dry_run && m.cfg.draft_lm_32k_enabled && m.mtp_head.active {
		if bsz == 1 {
			m.record_slot_supp_tokens(int(slot0), batch.token_ids)
		} else if batch.slot_ids.len == rows {
			for r := 0; r < rows; r++ {
				m.record_slot_supp_tokens(int(batch.slot_ids[r]), [batch.token_ids[r]])
			}
		}
	}

	skip_lm_head := !batch.dry_run && batch.is_prefill && m.tap_dir.len == 0 && !batch.want_logprobs
		&& batch.candidate_token_ids.len == 0
		&& batch.token_bitmask.len == 0 && batch.logit_bias.len == 0
		&& (batch.sample_last_n <= 0 || batch.history_tokens.len == 0)

	mut trace := []string{}
	mut ple_emb := []f32{}
	mut ple_dim_cur := 0
	t_ple_host0 := m.prof_mark()
	if mut ple := m.ple {
		if ple.metadata_loaded {
			ctx := ple.ngram_size - 1
			mm_tok := i64(m.manifest.cfg.image_token_id)
			ple_dim := ple.num_heads * ple.head_dim
			ple_dim_cur = ple_dim
			use_gpu_direct := !batch.dry_run && m.ple_state.gpu_ready && ple_dim > 0
			min_ple_rows := if m.cfg.max_batch_size > 256 { m.cfg.max_batch_size } else { 256 }
			min_ple_bytes := u64(min_ple_rows) * u64(ple_dim) * 2
			mut ple_host_slot := unsafe { nil }
			if use_gpu_direct {
				need_emb := u64(rows) * u64(ple_dim) * 2
				alloc_emb := if need_emb < min_ple_bytes {
					min_ple_bytes
				} else if need_emb < u64(64 * 1024) {
					u64(64 * 1024)
				} else {
					need_emb
				}
				if m.ple_state.emb_f16_dev == unsafe { nil } || m.ple_state.emb_f16_cap < need_emb {
					if m.ple_state.emb_f16_dev != unsafe { nil } {
						cuda.stream_synchronize(m.streams.compute)
						cuda.free_device(m.ple_state.emb_f16_dev)
						m.graph_runner.invalidate_captured()
					}
					m.ple_state.emb_f16_dev = m.malloc_device_reclaim(alloc_emb)!
					m.ple_state.emb_f16_cap = alloc_emb
				}
				if m.ple_state.conv_state_dev == unsafe { nil } {
					dilation := if m.manifest.cfg.ngram_size > 0 { m.manifest.cfg.ngram_size } else { 3 }
					k_sz := if m.manifest.cfg.ple_conv_kernel_size > 0 { m.manifest.cfg.ple_conv_kernel_size } else { 4 }
					win := if k_sz > 1 { (k_sz - 1) * dilation } else { 0 }
					max_slots := if m.cfg.max_batch_size > 0 { m.cfg.max_batch_size } else { 1 }
					if win > 0 {
						cs_bytes := u64(max_slots) * u64(win) * u64(hc_mult * hidden_dim) * 4
						m.ple_state.conv_state_dev = unsafe { &f32(m.malloc_device_reclaim(cs_bytes)!) }
						m.ple_state.conv_state_slots = max_slots
						cuda.memset_async(voidptr(m.ple_state.conv_state_dev), 0, cs_bytes, m.streams.compute)
					}
				}
				if m.ple_gather_cfg.gpu_vram_gib == 0 && cuda.is_cuda_enabled() {
					fb_p, tb_p := cuda.mem_info_bytes() or { u64(0), u64(0) }
					m.ple_gather_cfg = plan_ple_gather(int(tb_p / (u64(1024) * 1024 * 1024)), need_emb, fb_p)
				}
				need_host_pair := need_emb * 2
				if m.ple_state.ple_host_pinned == unsafe { nil } || m.ple_state.ple_host_cap < need_host_pair {
					if m.ple_state.ple_host_pinned != unsafe { nil } {
						cuda.stream_synchronize(m.streams.dma)
						cuda.stream_synchronize(m.streams.compute)
						m.ple_state.ple_dma_in_flight = false
						cuda.free_host_pinned(m.ple_state.ple_host_pinned)
					}
					hcap_b := alloc_emb * 2
					m.ple_state.ple_host_pinned = cuda.malloc_host_pinned(hcap_b)!
					m.ple_state.ple_host_cap = hcap_b
				}
				ple_host_slot = m.ple_state.ple_host_pinned
			} else {
				ple_emb = []f32{len: rows * ple_dim}
			}
			mut all_row_ids := []i64{}
			is_tree_ple := !batch.is_prefill && bsz == 1 && batch.tree_parent_idx.len == rows && rows > 1 && rows <= 16
			if is_tree_ple {
				m.ple_state.last_tree_toks = batch.token_ids.clone()
				all_row_ids = []i64{len: rows * ple.num_heads}
				prev := m.ple_state.slot_id_hist[slot0] or { []i64{len: ctx, init: ple.eos_token_id} }
				for r := 0; r < rows; r++ {
					mut hist_r := []i64{len: ctx + 1}
					tok_r := batch.token_ids[r]
					hist_r[ctx] = if tok_r >= 10_000_000 { mm_tok } else { i64(tok_r) }
					mut cur_p := int(batch.tree_parent_idx[r])
					mut pre_off := 0
					for k := ctx - 1; k >= 0; k-- {
						if cur_p >= 0 && cur_p < rows {
							ptok := batch.token_ids[cur_p]
							hist_r[k] = if ptok >= 10_000_000 { mm_tok } else { i64(ptok) }
							cur_p = int(batch.tree_parent_idx[cur_p])
						} else {
							pre_idx := prev.len - 1 - pre_off
							hist_r[k] = if pre_idx >= 0 && pre_idx < prev.len { prev[pre_idx] } else { ple.eos_token_id }
							pre_off++
						}
					}
					row_ids := ple.compute_ngram_row_ids(hist_r)
					for h := 0; h < ple.num_heads && h < row_ids.len; h++ {
						all_row_ids[r * ple.num_heads + h] = row_ids[h]
					}
				}
			} else if batch.slot_ids.len == rows && rows > 1 {
				all_row_ids = []i64{len: rows * ple.num_heads}
				for t := 0; t < rows; t++ {
					sid := int(batch.slot_ids[t])
					prev := m.ple_state.slot_id_hist[sid] or { []i64{len: ctx, init: ple.eos_token_id} }
					mut hist_t := []i64{len: ctx + 1}
					for c := 0; c < ctx; c++ {
						hist_t[c] = if c < prev.len { prev[c] } else { ple.eos_token_id }
					}
					tok := batch.token_ids[t]
					hist_t[ctx] = if tok >= 10_000_000 { mm_tok } else { i64(tok) }
					row_ids := ple.compute_ngram_row_ids(hist_t)
					for h := 0; h < ple.num_heads && h < row_ids.len; h++ {
						all_row_ids[t * ple.num_heads + h] = row_ids[h]
					}
					if ctx > 0 {
						mut next_prev := []i64{len: ctx}
						for c := 0; c < ctx; c++ {
							next_prev[c] = hist_t[1 + c]
						}
						m.ple_state.slot_id_hist[sid] = next_prev
					}
				}
			} else {
				mut hist := []i64{len: ctx + rows}
				prev := m.ple_state.slot_id_hist[slot0] or { []i64{len: ctx, init: ple.eos_token_id} }
				for c := 0; c < ctx; c++ {
					hist[c] = if c < prev.len { prev[c] } else { ple.eos_token_id }
				}
				for idx, tok in batch.token_ids {
					hist[ctx + idx] = if tok >= 10_000_000 { mm_tok } else { i64(tok) }
				}
				all_row_ids = ple.compute_ngram_row_ids(hist)
				if ctx > 0 {
					mut next_prev := []i64{len: ctx}
					for c := 0; c < ctx; c++ {
						next_prev[c] = hist[rows + c]
					}
					m.ple_state.slot_id_hist[slot0] = next_prev
				}
			}
			// Mask PLE row IDs for image-pad token rows so PLE does not corrupt spliced vision embeddings.
			if all_row_ids.len >= rows * ple.num_heads && batch.image_spans.len > 0 {
				_, img_pad_id, _ := m.vision_token_ids()
				b_start_ple := if batch.positions.len > 0 { int(batch.positions[0]) } else { 0 }
				b_end_ple := b_start_ple + rows
				for span in batch.image_spans {
					ov_s := if span.start_pos > b_start_ple { span.start_pos } else { b_start_ple }
					ov_e := if span.start_pos + span.num_tokens < b_end_ple {
						span.start_pos + span.num_tokens
					} else {
						b_end_ple
					}
					for p := ov_s; p < ov_e; p++ {
						r := p - b_start_ple
						for h := 0; h < ple.num_heads; h++ {
							all_row_ids[r * ple.num_heads + h] = -1
						}
					}
				}
				for r := 0; r < rows; r++ {
					if batch.token_ids[r] == img_pad_id {
						for h := 0; h < ple.num_heads; h++ {
							all_row_ids[r * ple.num_heads + h] = -1
						}
					}
				}
			}
			mut raw_bf16_staged := false
			if use_gpu_direct && m.ple_state.ple_dma_in_flight {
				need_emb := u64(rows) * u64(ple_dim) * 2
				half_cap := m.ple_state.ple_host_cap / 2
				if !skip_lm_head && need_emb <= half_cap {
					// Previous step's DMA used slot 0; stage this step into slot 1 without syncing dma.
					ple_host_slot = unsafe { voidptr(u64(m.ple_state.ple_host_pinned) + half_cap) }
				} else {
					cuda.stream_synchronize(m.streams.dma)
					m.ple_state.ple_dma_in_flight = false
				}
			}
			if use_gpu_direct && ple.file_open && ple.raw_bf16 && all_row_ids.len >= rows * ple.num_heads && ple_dim > 0 {
				need_emb := u64(rows) * u64(ple_dim) * 2
				if m.ple_state.emb_bf16_dev == unsafe { nil } || m.ple_state.emb_bf16_cap < need_emb {
					if m.ple_state.emb_bf16_dev != unsafe { nil } {
						cuda.stream_synchronize(m.streams.dma)
						cuda.stream_synchronize(m.streams.compute)
						cuda.free_device(m.ple_state.emb_bf16_dev)
						m.graph_runner.invalidate_captured()
					}
					cap_b := if need_emb < min_ple_bytes {
						min_ple_bytes
					} else if need_emb < u64(64 * 1024) {
						u64(64 * 1024)
					} else {
						need_emb
					}
					m.ple_state.emb_bf16_dev = m.malloc_device_reclaim(cap_b)!
					m.ple_state.emb_bf16_cap = cap_b
				}
				can_async_ple := rows >= 32
					&& !batch.dry_run && ple.mmap_ptr != unsafe { nil }
					&& ple.rows_per_shard > 0 && ple.shards.len > 0 && ple.head_dim > 0
					&& ple.row_bytes >= ple.head_dim * 2
				if can_async_ple {
					// Overlap CPU mmap gather with embed + Layers 0..1 on sp.compute;
					// execute_ple_injection joins and issues DMA+cast right before PLE injection
					// (or right before CUDA graph capture/launch when can_graph is true).
					total_ids := rows * ple.num_heads
					copy_bytes := ple.head_dim * 2
					n_workers := if rows >= 512 { 16 } else if rows >= 32 { 8 } else { 1 }
					chunk := (total_ids + n_workers - 1) / n_workers
					mmap_base := u64(ple.mmap_ptr)
					shards_ptr := unsafe { &loader.PleShardLoc(ple.shards.data) }
					m.ple_state.pending_prefill_rids = all_row_ids
					rids_ptr := unsafe { &i64(m.ple_state.pending_prefill_rids.data) }
					dst_bf16 := unsafe { &u16(ple_host_slot) }
					m.ple_state.pending_prefill_threads.clear()
					for w := 0; w < n_workers; w++ {
						r0 := w * chunk
						if r0 >= total_ids {
							break
						}
						r1 := if r0 + chunk < total_ids { r0 + chunk } else { total_ids }
						m.ple_state.pending_prefill_threads << spawn ple_stage_raw_bf16_fast_worker(mmap_base,
							ple.mmap_len, ple.data_offset, ple.rows_per_shard, ple.total_rows,
							u64(ple.row_bytes), shards_ptr, ple.shards.len, rids_ptr, dst_bf16,
							r0, r1, copy_bytes)
					}
					m.ple_state.pending_prefill_host = ple_host_slot
					m.ple_state.pending_prefill_bytes = need_emb
					m.ple_state.pending_prefill_elems = i64(rows) * i64(ple_dim)
					m.ple_state.pending_prefill_raw_bf16 = true
					m.ple_state.pending_prefill_active = true
					ple.disk_reads += u64(rows) * u64(ple.num_heads)
					raw_bf16_staged = true
				} else {
					if rows >= 512 && ple.mmap_ptr != unsafe { nil } && ple.rows_per_shard > 0
						&& ple.shards.len > 0 && ple.head_dim > 0 && ple.row_bytes >= ple.head_dim * 2 {
						total_ids := rows * ple.num_heads
						copy_bytes := ple.head_dim * 2
						n_workers := 16
						chunk := (total_ids + n_workers - 1) / n_workers
						mmap_base := u64(ple.mmap_ptr)
						shards_ptr := unsafe { &loader.PleShardLoc(ple.shards.data) }
						rids_ptr := unsafe { &i64(all_row_ids.data) }
						dst_bf16 := unsafe { &u16(ple_host_slot) }
						mut threads := []thread{cap: n_workers}
						for w := 0; w < n_workers; w++ {
							r0 := w * chunk
							if r0 >= total_ids {
								break
							}
							r1 := if r0 + chunk < total_ids { r0 + chunk } else { total_ids }
							threads << spawn ple_stage_raw_bf16_fast_worker(mmap_base, ple.mmap_len,
								ple.data_offset, ple.rows_per_shard, ple.total_rows,
								u64(ple.row_bytes), shards_ptr, ple.shards.len, rids_ptr, dst_bf16,
								r0, r1, copy_bytes)
						}
						threads.wait()
					} else {
						if rows > 1 && rows < 512 {
							ple.ple_advise_rows(all_row_ids)
						}
						ple.ple_stage_raw_bf16_range(all_row_ids, unsafe { &u16(ple_host_slot) })!
					}
					ple.disk_reads += u64(rows) * u64(ple.num_heads)
					cuda.memcpy_async(m.ple_state.emb_bf16_dev, ple_host_slot, need_emb, cuda.cuda_memcpy_host_to_device, m.streams.dma)
					m.ple_state.ple_dma_in_flight = true
					m.streams.record_dma_wait_compute()
					rc_cast_ple := cuda.cast_bf16_to_f16(m.ple_state.emb_bf16_dev, m.ple_state.emb_f16_dev, i64(rows) * i64(ple_dim), m.streams.compute)
					if rc_cast_ple != 0 {
						return error('ple cast_bf16_to_f16 failed: rc=${rc_cast_ple}')
					}
					raw_bf16_staged = true
				}
			} else if ple.file_open && all_row_ids.len >= rows * ple.num_heads && ple_dim > 0 {
				dst_f16 := if use_gpu_direct {
					unsafe { &u16(ple_host_slot) }
				} else {
					unsafe { &u16(nil) }
				}
				dst_f32 := if !use_gpu_direct && ple_emb.len >= rows * ple_dim {
					unsafe { &f32(ple_emb.data) }
				} else {
					unsafe { &f32(nil) }
				}
				ple_ref := &ple
				rids_ptr := unsafe { &i64(all_row_ids.data) }
				if rows >= 32 {
					n_workers := if rows >= 512 { 16 } else { 8 }
					chunk := (rows + n_workers - 1) / n_workers
					mut threads := []thread{cap: n_workers}
					for w := 0; w < n_workers; w++ {
						r0 := w * chunk
						if r0 >= rows {
							break
						}
						r1 := if r0 + chunk < rows { r0 + chunk } else { rows }
						threads << spawn ple_decode_range(ple_ref, rids_ptr, dst_f16, dst_f32, r0, r1, ple_dim)
					}
					threads.wait()
				} else {
					ple_decode_range(ple_ref, rids_ptr, dst_f16, dst_f32, 0, rows, ple_dim)
				}
				ple.disk_reads += u64(rows) * u64(ple.num_heads)
			} else if use_gpu_direct {
				mut host_f16 := unsafe { &u16(ple_host_slot) }
				for ei := 0; ei < rows * ple_dim; ei++ {
					unsafe {
						host_f16[ei] = 0
					}
				}
			}
			if use_gpu_direct && !raw_bf16_staged {
				need_emb := u64(rows) * u64(ple_dim) * 2
				cuda.memcpy_async(m.ple_state.emb_f16_dev, ple_host_slot, need_emb, cuda.cuda_memcpy_host_to_device, m.streams.compute)
			}
		} else {
			for idx, tok in batch.token_ids {
				if ple.file_open {
					_ = ple.fetch_token_row(tok, m.ple_row_bytes) or { []u8{} }
					if idx > 0 {
						ple.update_markov(batch.token_ids[idx - 1], tok)
					}
					_ = ple.prefetch_next(tok, m.ple_row_bytes)
				}
			}
		}
	}
	if m.prof.active {
		m.prof.ple_us += m.prof_mark() - t_ple_host0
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
			m.ensure_deltalog_buffers(dl_win)
		}
	}
	if !batch.dry_run && cuda.is_cuda_enabled() && m.gdn_bufs.deltalog_k != unsafe { nil }
		&& m.gdn_bufs.deltalog_window > 0 {
		step_rows_dl := if bsz == 1 { rows } else { batch.extra_tokens }
		for b := 0; b < bsz; b++ {
			sid := if b < batch.slot_ids.len { int(batch.slot_ids[b]) } else { 0 }
			if sid >= 0 && sid < m.gdn_bufs.host_log_len.len && m.gdn_bufs.host_log_len[sid] > 0 {
				if batch.is_prefill || rows == 1 || rows >= 64 || (m.cfg.gdn_deltalog_window <= 0 && !is_tree_verify)
					|| m.gdn_bufs.host_log_len[sid] + step_rows_dl > m.gdn_bufs.deltalog_window {
					m.flush_gdn_deltalog(sid)!
				}
			}
		}
	}
	if !batch.dry_run && cuda.is_cuda_enabled() {
		want_gdn_int8 := !batch.is_prefill && rows == 1 && m.cfg.gdn_state_int8
		for b := 0; b < bsz; b++ {
			sid := if b < batch.slot_ids.len { int(batch.slot_ids[b]) } else { 0 }
			if want_gdn_int8 {
				m.quant_slot_gdn_to_i8(sid)!
			} else if sid >= 0 && sid < m.gdn_bufs.slot_gdn_is_i8.len && m.gdn_bufs.slot_gdn_is_i8[sid] {
				m.dequant_slot_gdn_from_i8(sid)!
			}
		}
		if !batch.is_prefill && rows >= 1 && rows <= 16 && bsz == 1 && m.cfg.lm_head_screen_enabled && m.act.lm_head_exl3 {
			_ = m.ensure_lm_head_screen(hidden_dim, vocab_size)
		}
		if m.gdn_fp8s_active() {
			_ = m.ensure_gdn_fp8s_buffers()
		}
	}
	eff_dl_win := if m.cfg.gdn_deltalog_window > 0 {
		m.cfg.gdn_deltalog_window
	} else if is_tree_verify {
		8
	} else {
		0
	}
	use_deltalog_step := !batch.dry_run && !batch.is_prefill && !is_tree_verify && rows > 1 && eff_dl_win > 0
		&& rows <= eff_dl_win && m.gdn_bufs.deltalog_k != unsafe { nil }
		&& m.gdn_bufs.deltalog_window >= rows
	m.gdn_bufs.deltalog_verify_active = use_deltalog_step && rows > 1 && batch.staged_gdn && m.cfg.gdn_staged
	want_verify_ckpt := !use_deltalog_step && !batch.dry_run && !batch.is_prefill && bsz == 1 && rows > 1 && rows <= gdn_max_verify_steps && batch.staged_gdn && m.cfg.gdn_staged && int(slot0) >= 0 && int(slot0) < m.cfg.max_batch_size
	if want_verify_ckpt {
		m.ensure_verify_ring()
	}
	m.gdn_bufs.verify_ckpt_active = want_verify_ckpt && m.gdn_bufs.verify_conv_ring != unsafe { nil } && m.gdn_bufs.verify_ssm_ring != unsafe { nil }
	want_proj_keep_b1 := ((!use_deltalog_step && !m.gdn_bufs.verify_ckpt_active) || is_tree_verify) && bsz == 1 && rows > 1 && ((batch.staged_gdn && m.cfg.gdn_staged) || is_tree_verify) && int(slot0) >= 0 && int(slot0) < m.cfg.max_batch_size
	want_proj_keep_bn := bsz > 1 && bsz <= 8 && batch.extra_tokens > 1 && batch.staged_gdn && m.cfg.gdn_staged
	want_proj_keep := !batch.dry_run && !batch.is_prefill && rows <= gdn_proj_keep_max_rows && (want_proj_keep_b1 || want_proj_keep_bn)
	if want_proj_keep {
		m.ensure_proj_keep_arena(rows)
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
			m.set_photon_coarse_len(prev_owner, 0)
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
			prev_cl := m.photon_coarse_len_for(int(slot0))
			if chunk_off > 0 && (m.kv_bufs.photon_k_coarse == unsafe { nil } || prev_cl < chunk_off) {
				// Prefix chunks [0..chunk_off) are not present on GPU (e.g., disk/RAM milestone restore
				// or a different sequence); disable PHOTON for this slot so QSA min/max pool handles it cleanly.
				if prev_cl != 0 {
					m.set_photon_coarse_len(int(slot0), 0)
					m.graph_runner.invalidate_captured()
				}
			} else {
				if total_b > 0 && (m.kv_bufs.photon_k_coarse == unsafe { nil } || m.kv_bufs.photon_coarse_cap < total_b || (chunk_off > 0 && stride_b > m.kv_bufs.photon_coarse_stride)) {
					old_pk := m.kv_bufs.photon_k_coarse
					old_pv := m.kv_bufs.photon_v_coarse
					old_stride := m.kv_bufs.photon_coarse_stride
					free_b_ph, _ := cuda.mem_info_bytes() or { u64(0), u64(0) }
					mut allocated := false
					if free_b_ph > total_b * 2 + u64(512) * 1024 * 1024 {
						if pk := cuda.malloc_device(total_b) {
							if pv := cuda.malloc_device(total_b) {
								if chunk_off > 0 && old_pk != unsafe { nil } && old_pv != unsafe { nil } && old_stride > 0 {
									mut copy_b := u64(chunk_off) * chunk_bytes
									if copy_b > old_stride {
										copy_b = old_stride
									}
									if copy_b > stride_b {
										copy_b = stride_b
									}
									if copy_b > 0 {
										for li := 0; li < photon_layers; li++ {
											src_k := unsafe { voidptr(u64(old_pk) + u64(li) * old_stride) }
											dst_k := unsafe { voidptr(u64(pk) + u64(li) * stride_b) }
											src_v := unsafe { voidptr(u64(old_pv) + u64(li) * old_stride) }
											dst_v := unsafe { voidptr(u64(pv) + u64(li) * stride_b) }
											cuda.memcpy_async(dst_k, src_k, copy_b, cuda.cuda_memcpy_device_to_device, m.streams.compute)
											cuda.memcpy_async(dst_v, src_v, copy_b, cuda.cuda_memcpy_device_to_device, m.streams.compute)
										}
									}
								}
								if old_pk != unsafe { nil } {
									cuda.stream_synchronize(m.streams.compute)
									cuda.free_device(old_pk)
									cuda.free_device(old_pv)
									m.graph_runner.invalidate_captured()
								}
								m.kv_bufs.photon_k_coarse = pk
								m.kv_bufs.photon_v_coarse = pv
								m.kv_bufs.photon_coarse_cap = total_b
								m.kv_bufs.photon_coarse_stride = stride_b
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
						m.set_photon_coarse_len(int(slot0), 0)
						m.graph_runner.invalidate_captured()
					}
				} else if chunk_off == 0 && stride_b > m.kv_bufs.photon_coarse_stride && u64(photon_layers) * stride_b <= m.kv_bufs.photon_coarse_cap {
					m.kv_bufs.photon_coarse_stride = stride_b
					m.graph_runner.invalidate_captured()
				}
				if stride_b > 0 && m.kv_bufs.photon_k_coarse != unsafe { nil } && m.kv_bufs.photon_coarse_stride >= stride_b {
					cur_cl := m.photon_coarse_len_for(int(slot0))
					m.set_photon_coarse_len(int(slot0), total_chunks)
					if total_chunks != cur_cl {
						m.graph_runner.invalidate_captured()
					}
				}
			}
		}
		m.photon_hier.advance(rows)
		pv3_cfg := kvmod.PhotonV3Config{ enabled: m.cfg.photon_enabled }
		pv3_plan := kvmod.plan_photon_v3_prefill(start_pos + rows, pv3_cfg)
		if pv3_plan.compressed_chunks > 0 {
			exact_tail := (start_pos + rows) - pv3_plan.exact_tail_start
			tail_cap := if exact_tail > 512 { exact_tail } else { 512 }
			_ = m.ensure_photon_fine_ring(tail_cap, num_kv_heads, head_dim)
			if m.cfg.kv_codec == 'photon_v3_streams' && m.hc_slots.streams_f32 != unsafe { nil } && rows > exact_tail && exact_tail > 0 {
				hc_mult_p := if m.manifest.cfg.hc_count > 0 { m.manifest.cfg.hc_count } else { 4 }
				_ = cuda.photon_compress_streams_f32(m.hc_slots.streams_f32, m.hc_slots.streams_f32, i32(rows), i32(exact_tail), i32(pv3_cfg.compress_ratio), i32(hidden_dim), i32(hc_mult_p), m.streams.compute)
			}
		}
	} else if !batch.dry_run && m.cfg.photon_enabled && bsz == 1 && !batch.is_prefill {
		m.photon_hier.advance(rows)
	}
	n_pages_key := if ps_key > 0 { (min_kv_key + ps_key - 1) / ps_key } else { 0 }
	if !batch.dry_run && cuda.is_cuda_enabled() && m.cfg.qsa_sparse_enabled && n_pages_key > qsa_topk_n_key {
		if bsz == 1 {
			idx_heads_k := if m.manifest.cfg.indexer_n_heads > 0 { m.manifest.cfg.indexer_n_heads } else { 4 }
			idx_dim_k := if m.manifest.cfg.indexer_head_dim > 0 { m.manifest.cfg.indexer_head_dim } else { 128 }
			idx_cr_k := if m.manifest.cfg.indexer_compress_ratio > 0 { m.manifest.cfg.indexer_compress_ratio } else { 4 }
			idx_blks_k := (max_kv_key + idx_cr_k - 1) / idx_cr_k
			for lw_chk in m.layer_weights {
				if m.has_trained_qsa_indexer(lw_chk) {
					_ = m.ensure_qsa_indexer_buffers(idx_blks_k, idx_heads_k, idx_dim_k)
					break
				}
			}
		}
		if m.cfg.sparse_spec_enabled {
			_ = m.ensure_specache_buffers(n_pages_key, num_kv_heads, head_dim)
			if m.cfg.photon_enabled {
				_ = m.ensure_pillar_buffers(n_pages_key)
			}
		}
	}
	if !batch.dry_run && cuda.is_cuda_enabled() && m.cfg.kv_codec == 'srh_retro' {
		_ = m.ensure_srh_scores_buffer(num_q_heads)
	}
	if !batch.dry_run && m.dflash.loaded && !m.dflash.gpu_ready {
		m.dflash.load_gpu_weights(batch.dry_run)!
	}
	if !batch.dry_run && m.lora_stack.active {
		m.lora_stack.validate_base_fingerprint(m.manifest.cfg.arch)!
	}
	if !batch.dry_run && cuda.is_cuda_enabled() && m.cfg.loopcd_omega > 0.0 && passes > 1 {
		need_lcd_pre := u64(rows) * u64(hidden_dim) * 2
		if m.loopcd_ref_hidden == unsafe { nil } || m.loopcd_ref_cap < need_lcd_pre {
			if m.loopcd_ref_hidden != unsafe { nil } {
				cuda.stream_synchronize(m.streams.compute)
				m.graph_runner.invalidate_captured()
				cuda.free_device(m.loopcd_ref_hidden)
				m.loopcd_ref_hidden = unsafe { nil }
				m.loopcd_ref_cap = 0
			}
			m.loopcd_ref_hidden = cuda.malloc_device(need_lcd_pre)!
			m.loopcd_ref_cap = need_lcd_pre
			m.graph_runner.invalidate_captured()
		}
	}
	use_qsa_topk_key := !batch.is_prefill && m.kv_bufs.qsa_batch_valid && (rows <= bsz || bsz == 1) && n_pages_key >= qsa_topk_n_key * 2 && m.kv_bufs.qsa_topk_indices != unsafe { nil }
	photon_chunk_bytes_key := u64(num_kv_heads) * u64(head_dim) * 2
	max_photon_chunks_key := if photon_chunk_bytes_key > 0 { int(m.kv_bufs.photon_coarse_stride / photon_chunk_bytes_key) } else { 0 }
	eff_photon_chunks_key := if m.photon_coarse_len_for(int(slot0)) < max_photon_chunks_key { m.photon_coarse_len_for(int(slot0)) } else { max_photon_chunks_key }
	photon_active := !batch.is_prefill && !use_qsa_topk_key && m.cfg.photon_enabled && bsz == 1 && min_kv_key > 2048 && n_pages_key >= qsa_topk_n_key * 2
		&& m.kv_bufs.photon_owner_slot == int(slot0) && m.kv_bufs.photon_k_coarse != unsafe { nil }
		&& eff_photon_chunks_key > 0 && m.kv_bufs.qsa_topk_indices != unsafe { nil }
	slot_baked_path := (m.gdn_bufs.verify_ckpt_active || (bsz == 1 && rows > 1 && m.ple_state.loaded)) && int(slot0) != 0
	mut f16_chunk_cap := if vocab_size > 0 { (32 * 1024 * 1024) / (vocab_size * 2) } else { 1 }
	if vocab_size > 0 && m.act_region_size() > 0 {
		f16_cap := int(act_arena_layout(m.act_region_size()).q_buf_len / (u64(vocab_size) * 2))
		if f16_cap > 0 { f16_chunk_cap = f16_cap }
	}
	f16_chunk_cap = if f16_chunk_cap < 1 { 1 } else if f16_chunk_cap > 65536 { 65536 } else { f16_chunk_cap }
	full_graph_max_rows := if vocab_size >= 4096 { 16 } else { 8 }
	// Keep CUDA graphs on rows <= 16; wide rows (17..256) run eager for Tensor Core prefill/MoE.
	mut can_graph := !batch.dry_run && batch.image_spans.len == 0 && (!is_tree_verify || rows <= 16) && !m.prof.active && !m.cfg.async_attn_enabled && batch.use_cuda_graph && !batch.is_prefill && bucket > 0 && (!m.ple_state.loaded || m.ple_state.gpu_ready) && batch.candidate_token_ids.len == 0 && ((rows == bsz && rows >= 1 && rows <= bucket && rows <= 8) || (bsz == 1 && rows > 1 && rows <= bucket && rows <= 16))
	mut full_graph := can_graph && passes == 1 && (bsz == 1 || rows == bsz) && rows >= 1 && rows <= full_graph_max_rows && (batch.sample_last_n <= 0 || batch.sample_last_n == rows) && !batch.dry_run && batch.temperature <= 0.0 && batch.row_samplers.len == 0 && batch.token_bitmask.len == 0 && batch.logit_bias.len == 0 && !batch.want_logprobs && !has_penalties && m.act.lm_head_w != unsafe { nil } && m.act.logits_f16 != unsafe { nil } && m.act.logits != unsafe { nil } && m.act.d_out_tokens != unsafe { nil } && m.tap_dir.len == 0
	use_rope_positions := !batch.dry_run && batch.image_spans.len == 0 && batch.rope_positions.len > 0 && m.kv_bufs.d_rope_positions != unsafe { nil }
	gkey := cuda.GraphBucketKey{
		bucket_rows:          if batch.is_prefill { bsz } else if bucket > 0 { bucket } else { rows }
		max_seq_pages:        m.graph_runner.max_seq_pages
		rows:                 if !batch.is_prefill && rows > 1 { rows } else { 0 }
		bsz:                  if !batch.is_prefill && bsz > 1 { bsz } else { 0 }
		full_greedy:          full_graph
		staged_gdn:           !batch.is_prefill && rows > 1 && batch.staged_gdn && m.cfg.gdn_staged
		use_qsa_topk:         use_qsa_topk_key
		gdn_state_ef_enabled: m.cfg.gdn_state_ef_enabled && m.cfg.gdn_state_int8
		long_kv:              !batch.is_prefill && max_kv_key >= 2048
		photon_active:        photon_active
		slot_id:              if slot_baked_path { int(slot0) } else { 0 }
		rope_pos_active:      use_rope_positions, dflash_active: !batch.is_prefill && batch.dflash_active && m.dflash_ready()
	}
	mut entry := m.graph_runner.get_or_alloc(gkey)!
	mut seq_host := if batch.seq_lens.len > 0 {
		batch.seq_lens.clone()
	} else {
		[]i32{len: bsz, init: i32(rows)}
	}
	mut bt_host := if batch.block_table.len > 0 {
		batch.block_table.clone()
	} else {
		[]i32{len: bsz, init: i32(index)}
	}
	mut slot_host := if batch.slot_ids.len > 0 {
		batch.slot_ids.clone()
	} else {
		[]i32{len: bsz, init: i32(0)}
	}
	mut exec_desc := C.EsGraphDesc{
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
	if !batch.dry_run && cuda.is_cuda_enabled() {
		pos_n := if batch.positions.len > 0 { batch.positions.len } else { rows }
		tok_off := 0
		pos_off := tok_off + rows
		seq_off := pos_off + pos_n
		bt_off := seq_off + seq_host.len
		slot_off := bt_off + bt_host.len
		loglen_n := if m.gdn_bufs.d_log_len != unsafe { nil } && m.gdn_bufs.host_log_len.len > 0 { m.gdn_bufs.host_log_len.len } else { 0 }
		loglen_off := slot_off + slot_host.len
		need_meta_bytes := u64(loglen_off + loglen_n) * 4
		meta_base, meta_half := m.acquire_step_meta_pinned(need_meta_bytes)!
		mut meta_i32 := unsafe { &i32(meta_base) }
		for i := 0; i < rows; i++ { unsafe { meta_i32[tok_off + i] = i32(batch.token_ids[i]) } }
		if batch.positions.len > 0 {
			for i := 0; i < pos_n; i++ { unsafe { meta_i32[pos_off + i] = batch.positions[i] } }
		} else {
			for i := 0; i < pos_n; i++ { unsafe { meta_i32[pos_off + i] = i32(i) } }
		}
		for i := 0; i < seq_host.len; i++ { unsafe { meta_i32[seq_off + i] = seq_host[i] } }
		for i := 0; i < bt_host.len; i++ { unsafe { meta_i32[bt_off + i] = bt_host[i] } }
		for i := 0; i < slot_host.len; i++ { unsafe { meta_i32[slot_off + i] = slot_host[i] } }
		for i := 0; i < loglen_n; i++ { unsafe { meta_i32[loglen_off + i] = i32(m.gdn_bufs.host_log_len[i]) } }
		tok_ptr, pos_ptr, seq_ptr := unsafe { voidptr(&meta_i32[tok_off]) }, unsafe { voidptr(&meta_i32[pos_off]) }, unsafe { voidptr(&meta_i32[seq_off]) }
		bt_ptr, slot_ptr, loglen_ptr := unsafe { voidptr(&meta_i32[bt_off]) }, unsafe { voidptr(&meta_i32[slot_off]) }, unsafe { voidptr(&meta_i32[loglen_off]) }
		entry.desc.active_rows = i32(bsz)
		entry.desc.extra_tokens = i32(batch.extra_tokens)
		can_coalesce_h2d := !can_graph && need_meta_bytes > 0 && need_meta_bytes <= u64(2 * 1024 * 1024)
			&& orig_d_tok != unsafe { nil } && orig_d_pos != unsafe { nil }
			&& orig_d_seq != unsafe { nil } && orig_d_bt != unsafe { nil } && orig_d_slots != unsafe { nil }
		if can_coalesce_h2d {
			cuda.memcpy_async(voidptr(orig_d_pos), meta_base, need_meta_bytes, cuda.cuda_memcpy_host_to_device, m.streams.compute)
			base_u64 := u64(orig_d_pos)
			m.act.d_token_ids = unsafe { &i32(base_u64 + u64(tok_off) * 4) }
			m.kv_bufs.d_positions = unsafe { &i32(base_u64 + u64(pos_off) * 4) }
			m.kv_bufs.d_seqlens = unsafe { &i32(base_u64 + u64(seq_off) * 4) }
			m.kv_bufs.d_block_table = unsafe { &i32(base_u64 + u64(bt_off) * 4) }
			m.kv_bufs.d_slots = unsafe { &i32(base_u64 + u64(slot_off) * 4) }
			if loglen_n > 0 { m.gdn_bufs.d_log_len = unsafe { &i32(base_u64 + u64(loglen_off) * 4) } }
			exec_desc.d_cache_seqlens, exec_desc.d_block_table, exec_desc.d_row_ids = m.kv_bufs.d_seqlens, m.kv_bufs.d_block_table, m.kv_bufs.d_slots
			meta_coalesced = true
		}
		if m.act.d_token_ids != unsafe { nil } {
			if !meta_coalesced {
				cuda.memcpy_async(voidptr(m.act.d_token_ids), tok_ptr, u64(rows) * 4, cuda.cuda_memcpy_host_to_device, m.streams.compute)
			}
			if m.act.embed_w != unsafe { nil } && m.act.hidden != unsafe { nil } {
				rc_emb := cuda.embed_lookup_f16(m.act.d_token_ids, m.act.embed_w, m.act.hidden, i32(rows), i32(hidden_dim), i32(vocab_size), m.streams.compute)
				if rc_emb != 0 {
					return error('embed_lookup_f16 failed: rc=${rc_emb} (rows=${rows}, bsz=${bsz}, start_pos=${seq_host[0]}, rope_pos=${use_rope_positions}, photon=${photon_active})')
				}
				if batch.image_spans.len > 0 {
					batch_start_pos := if batch.positions.len > 0 { int(batch.positions[0]) } else { 0 }
					batch_end_pos := batch_start_pos + rows
					mut copied_any_img := false
					for span in batch.image_spans {
						span_end := span.start_pos + span.num_tokens
						ov_start := if span.start_pos > batch_start_pos {
							span.start_pos
						} else {
							batch_start_pos
						}
						ov_end := if span_end < batch_end_pos { span_end } else { batch_end_pos }
						if ov_end > ov_start {
							ov_toks := ov_end - ov_start
							src_tok_off := ov_start - span.start_pos
							dst_tok_off := ov_start - batch_start_pos
							need_elems := (src_tok_off + ov_toks) * hidden_dim
							if span.embeds_f16.len < need_elems {
								return error('image span embeds_f16 too short: have ${span.embeds_f16.len}, need ${need_elems}')
							}
							copy_bytes := u64(ov_toks) * u64(hidden_dim) * 2
							dst_ptr := unsafe { voidptr(u64(m.act.hidden) + u64(dst_tok_off) * u64(hidden_dim) * 2) }
							src_ptr := unsafe { voidptr(&span.embeds_f16[src_tok_off * hidden_dim]) }
							rc_img := cuda.memcpy_async(dst_ptr, src_ptr, copy_bytes, cuda.cuda_memcpy_host_to_device, m.streams.compute)
							if rc_img != 0 {
								return error('image span memcpy_async failed: rc=${rc_img}')
							}
							copied_any_img = true
						}
					}
					if copied_any_img {
						cuda.stream_synchronize(m.streams.compute)
						m.mark_compute_stream_synced()
					}
					m.prepare_mrope_3d_positions(batch, rows)!
				}
				if !is_dense_arch && m.hc_slots.streams_f32 != unsafe { nil } {
					rc_ex := cuda.hc_expand_f32(m.act.hidden, m.hc_slots.streams_f32, i32(rows), i32(hidden_dim), i32(hc_mult), m.streams.compute)
					if rc_ex != 0 {
						return error('hc_expand_f32 failed: rc=${rc_ex}')
					}
				}
			}
		}
		if !meta_coalesced && m.kv_bufs.d_positions != unsafe { nil } && pos_n > 0 {
			cuda.memcpy_async(voidptr(m.kv_bufs.d_positions), pos_ptr, u64(pos_n) * 4, cuda.cuda_memcpy_host_to_device, m.streams.compute)
		}
		if use_rope_positions {
			rp_n := if batch.rope_positions.len < rows { batch.rope_positions.len } else { rows }
			if rp_n > 0 {
				cuda.memcpy_async(voidptr(m.kv_bufs.d_rope_positions), batch.rope_positions.data, u64(rp_n) * 4, cuda.cuda_memcpy_host_to_device, m.streams.compute)
				m.kv_bufs.rope_pos_active = true
			}
		}
		if !meta_coalesced {
			if m.kv_bufs.d_seqlens != unsafe { nil } && seq_host.len > 0 {
				cuda.memcpy_async(voidptr(m.kv_bufs.d_seqlens), seq_ptr, u64(seq_host.len) * 4, cuda.cuda_memcpy_host_to_device, m.streams.compute)
			} else if entry.desc.d_cache_seqlens != unsafe { nil } && seq_host.len > 0 {
				cuda.memcpy_async(voidptr(entry.desc.d_cache_seqlens), seq_ptr, u64(seq_host.len) * 4, cuda.cuda_memcpy_host_to_device, m.streams.compute)
			}
			if m.kv_bufs.d_block_table != unsafe { nil } && bt_host.len > 0 {
				cuda.memcpy_async(voidptr(m.kv_bufs.d_block_table), bt_ptr, u64(bt_host.len) * 4, cuda.cuda_memcpy_host_to_device, m.streams.compute)
			} else if entry.desc.d_block_table != unsafe { nil } && bt_host.len > 0 {
				max_bt := int(entry.desc.bucket_rows) * int(entry.desc.max_seq_pages)
				bt_copy := if bt_host.len < max_bt { bt_host.len } else { max_bt }
				if bt_copy > 0 {
					cuda.memcpy_async(voidptr(entry.desc.d_block_table), bt_ptr, u64(bt_copy) * 4, cuda.cuda_memcpy_host_to_device, m.streams.compute)
				}
			}
		}
		if bsz == 1 && m.cfg.page_size > 0 && bt_host.len > 0 {
			m.set_mtp_max_kv_slots(int(slot0), bt_host.len * m.cfg.page_size)
		} else if bsz > 1 && m.cfg.page_size > 0 && entry.desc.max_seq_pages > 0 {
			for b := 0; b < bsz; b++ {
				sid := if b < slot_host.len { int(slot_host[b]) } else { b }
				m.set_mtp_max_kv_slots(sid, int(entry.desc.max_seq_pages) * m.cfg.page_size)
			}
		}
		if !meta_coalesced {
			if m.kv_bufs.d_slots != unsafe { nil } && slot_host.len > 0 {
				cuda.memcpy_async(voidptr(m.kv_bufs.d_slots), slot_ptr, u64(slot_host.len) * 4, cuda.cuda_memcpy_host_to_device, m.streams.compute)
			} else if entry.desc.d_row_ids != unsafe { nil } && slot_host.len > 0 {
				cuda.memcpy_async(voidptr(entry.desc.d_row_ids), slot_ptr, u64(slot_host.len) * 4, cuda.cuda_memcpy_host_to_device, m.streams.compute)
			}
			if m.gdn_bufs.d_log_len != unsafe { nil } && loglen_n > 0 {
				cuda.memcpy_async(voidptr(m.gdn_bufs.d_log_len), loglen_ptr, u64(loglen_n) * 4, cuda.cuda_memcpy_host_to_device, m.streams.compute)
			}
		}
		if batch.is_prefill {
			m.release_step_meta_pinned(meta_half)
		}
		if is_tree_verify {
			if m.gdn_bufs.d_parent_idx == unsafe { nil } {
				m.gdn_bufs.d_parent_idx = unsafe { &i32(cuda.malloc_device(64)!) }
			}
			if m.gdn_bufs.d_tree_mask == unsafe { nil } {
				m.gdn_bufs.d_tree_mask = unsafe { &u16(cuda.malloc_device(64)!) }
			}
			m.stage_aux_h2d_async(voidptr(m.gdn_bufs.d_parent_idx), batch.tree_parent_idx.data, u64(rows) * 4)!
			if batch.tree_mask.len == rows {
				m.stage_aux_h2d_async(voidptr(m.gdn_bufs.d_tree_mask), batch.tree_mask.data, u64(rows) * 2)!
			} else {
				mut mask_host := []u16{len: rows}
				for r := 0; r < rows; r++ {
					mut bits := u16(1 << r)
					mut p := int(batch.tree_parent_idx[r])
					for hops := 0; hops < rows && p >= 0 && p < rows; hops++ {
						bits |= u16(1 << p)
						p = int(batch.tree_parent_idx[p])
					}
					mask_host[r] = bits
				}
				m.stage_aux_h2d_async(voidptr(m.gdn_bufs.d_tree_mask), mask_host.data, u64(rows) * 2)!
			}
		}
		// Zero stale per-page K channel means before writing newly allocated pages
		// so LIFO-reused physical pages cannot leak a prior request's sealed k_mean_fp16.
		if m.kv_bufs.k_mean_fp16 != unsafe { nil } && m.kv_bufs.layer_km_stride > 0
			&& m.cfg.page_size > 0 && bt_host.len > 0 {
			n_km_layers := if m.kv_bufs.kv_num_layers > 0 {
				m.kv_bufs.kv_num_layers
			} else {
				m.qsa_layers.len
			}
			page_km_bytes := u64(num_kv_heads) * u64(head_dim) * 2
			if n_km_layers > 0 && page_km_bytes > 0 {
				ps := m.cfg.page_size
				seq_stride := if bsz == 1 {
					bt_host.len
				} else if entry.desc.max_seq_pages > 0 {
					int(entry.desc.max_seq_pages)
				} else {
					bt_host.len / bsz
				}
				if seq_stride > 0 {
					for b := 0; b < bsz; b++ {
						row_base := b * seq_stride
						if row_base >= bt_host.len {
							break
						}
						s_pos := if b < batch.seq_lens.len {
							int(batch.seq_lens[b])
						} else if b < batch.positions.len {
							int(batch.positions[b])
						} else {
							0
						}
						toks_b := if bsz == 1 {
							rows
						} else if batch.extra_tokens > 0 {
							batch.extra_tokens
						} else {
							1
						}
						if toks_b <= 0 {
							continue
						}
						first_new_p := if s_pos <= 0 { 0 } else { (s_pos + ps - 1) / ps }
						mut last_p := (s_pos + toks_b - 1) / ps
						if bsz == 1 && (s_pos <= 0 || batch.is_prefill) && bt_host.len - 1 > last_p {
							last_p = bt_host.len - 1
						}
						max_row_p := if row_base + seq_stride <= bt_host.len {
							seq_stride - 1
						} else {
							bt_host.len - 1 - row_base
						}
						if last_p > max_row_p {
							last_p = max_row_p
						}
						for p := first_new_p; p <= last_p; p++ {
							phys := int(bt_host[row_base + p])
							if phys < 0 {
								continue
							}
							km_off := u64(phys) * page_km_bytes
							if km_off + page_km_bytes <= m.kv_bufs.layer_km_stride {
								for ki := 0; ki < n_km_layers; ki++ {
									km_ptr := unsafe {
										voidptr(u64(m.kv_bufs.k_mean_fp16) +
											u64(ki) * m.kv_bufs.layer_km_stride + km_off)
									}
									cuda.memset_async(km_ptr, 0, page_km_bytes, m.streams.compute)
								}
							}
						}
					}
				}
			}
		}
		// SealKV open-tail slot ring (P0 part 2). Sole writer of the global
		// page_fp16_slot table; assigns exactly the decode-ring layout both readers
		// expect: plane = slot*2 + {0=k,1=v} at stride page_size*num_kv_heads*head_dim
		// (es_kv_ops.cu:60-61 append == es_nvfp4_sealkv.cu:190,200-201 decode).
		// Decode-scoped only: prefill never assigns (architect's asymmetry ruling),
		// leaving slot=-1 -> per-token NVFP4 fallback. Steady-state decodes assign
		// nothing; copies fire only on page-boundary / context transitions.
		if m.cfg.sealkv_enabled && m.kv_bufs.page_fp16_slot != unsafe { nil } && m.kv_bufs.fp16_ring.len >= 2
			&& m.cfg.page_size > 0 && m.cfg.page_size <= 256 {
			m.kv_bufs.mirror_pending = false
			m.kv_bufs.mirror_pending_pages.clear()
			m.kv_bufs.mirror_pending_phys.clear()
			m.kv_bufs.mirror_pending_slots.clear()
			mut stage := m.kv_bufs.fp16_slab_pos
			if batch.is_prefill || rows > m.cfg.page_size * bsz {
				// Release the prefilling slot(s)' open FP16 pages without sealing stale pages
				// from previously finished requests (which may have been reallocated to live slots).
				start_pos_pre := if batch.positions.len > 0 { int(batch.positions[0]) } else { 0 }
				for b := 0; b < bsz; b++ {
					sid := if b < slot_host.len { int(slot_host[b]) } else { b }
					if sid < 0 || sid * 2 + 1 >= m.kv_bufs.fp16_ring.len {
						continue
					}
					for off := 0; off < 2; off++ {
						ridx := sid * 2 + off
						old_phys := m.kv_bufs.fp16_ring[ridx]
						if old_phys >= 0 {
							if start_pos_pre > 0 && i32(old_phys) in bt_host {
								m.seal_fp16_page(old_phys, num_kv_heads, head_dim)!
							}
							m.write_fp16_slot(old_phys, -1, stage)
							stage += 1
							m.kv_bufs.fp16_ring[ridx] = -1
						}
					}
				}
			} else if batch.candidate_token_ids.len == 0 && rows >= 1 && rows <= m.cfg.page_size * bsz && bt_host.len > 0 {
				seq_stride := if bsz == 1 {
					bt_host.len
				} else if entry.desc.max_seq_pages > 0 {
					int(entry.desc.max_seq_pages)
				} else {
					bt_host.len / bsz
				}
				if seq_stride > 0 {
					for b := 0; b < bsz; b++ {
						sid := if b < slot_host.len { int(slot_host[b]) } else { b }
						if sid < 0 || sid * 2 + 1 >= m.kv_bufs.fp16_ring.len {
							continue
						}
						row_base := b * seq_stride
						if row_base >= bt_host.len {
							break
						}
						row_end := if row_base + seq_stride < bt_host.len { row_base + seq_stride } else { bt_host.len }
						mut p_last := -1
						mut phys_last := -1
						for q := row_end - 1; q >= row_base; q -= 1 {
							if bt_host[q] >= 0 {
								p_last = q - row_base
								phys_last = int(bt_host[q])
								break
							}
						}
						if phys_last < 0 || p_last < 0 {
							continue
						}
						ring_base := sid * 2
						tail_slot := ring_base + (p_last & 1)
						if m.kv_bufs.fp16_ring[tail_slot] != phys_last {
							old_phys := m.kv_bufs.fp16_ring[tail_slot]
							if old_phys >= 0 {
								if p_last >= 2 && row_base + p_last - 2 < row_end
									&& int(bt_host[row_base + p_last - 2]) == old_phys {
									m.seal_fp16_page(old_phys, num_kv_heads, head_dim)!
								}
								m.write_fp16_slot(old_phys, -1, stage)
								stage += 1
							}
							m.write_fp16_slot(phys_last, tail_slot, stage)
							stage += 1
							m.kv_bufs.fp16_ring[tail_slot] = phys_last
							m.kv_bufs.mirror_pending = true
							m.kv_bufs.mirror_page = p_last
							m.kv_bufs.mirror_phys = phys_last
							m.kv_bufs.mirror_slot = tail_slot
							m.kv_bufs.mirror_pending_pages << p_last
							m.kv_bufs.mirror_pending_phys << phys_last
							m.kv_bufs.mirror_pending_slots << tail_slot
						}
						other_slot := ring_base + ((p_last + 1) & 1)
						phys_prev := if p_last >= 1 && row_base + p_last - 1 < bt_host.len {
							int(bt_host[row_base + p_last - 1])
						} else {
							-1
						}
						if m.kv_bufs.fp16_ring[other_slot] >= 0 && m.kv_bufs.fp16_ring[other_slot] != phys_prev {
							old_other := m.kv_bufs.fp16_ring[other_slot]
							if p_last >= 2 {
								mut owned := false
								for q := row_base; q < row_end; q++ {
									if int(bt_host[q]) == old_other {
										owned = true
										break
									}
								}
								if owned {
									m.seal_fp16_page(old_other, num_kv_heads, head_dim)!
								}
							}
							m.write_fp16_slot(old_other, -1, stage)
							stage += 1
							m.kv_bufs.fp16_ring[other_slot] = -1
						}
					}
				}
			}
			slab_mod := if m.kv_bufs.fp16_slab.len > 0 { m.kv_bufs.fp16_slab.len } else { 1024 }
			m.kv_bufs.fp16_slab_pos = stage % slab_mod
		}
	} else if batch.dry_run {
		trace << 'embed:es_embed_lookup_f16(rows=${rows},dim=${hidden_dim},vocab=${vocab_size})'
		if !is_dense_arch {
			trace << 'hc_expand:hc_expand_f32(rows=${rows},dim=${hidden_dim},hc_mult=${hc_mult})'
		}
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
	if !batch.dry_run && !batch.is_prefill && !can_graph && !use_qsa_topk_key && rows == bsz && bsz >= 2 && m.cfg.hydragen_prefix_enabled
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
			if n_shared >= 8 && m.ensure_hydragen_scratch(bsz, num_q_heads, head_dim) {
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
		if passes > 1 && !batch.dry_run && m.kv_bufs.d_slots != unsafe { nil } && slot_host.len > 0 {
			mut pass_slots := []i32{len: slot_host.len}
			for b := 0; b < slot_host.len; b++ {
				pass_slots[b] = i32(m.loop_adapter.pass_kv_slot(int(slot_host[b]), pass_i))
			}
			m.stage_aux_h2d_async(voidptr(m.kv_bufs.d_slots), pass_slots.data, u64(pass_slots.len) * 4)!
		}
		if batch.dry_run {
			trace << 'pass=${pass_i}(lora=${has_lora})'
			if batch.use_cuda_graph && !batch.is_prefill {
				trace << 'graph_key=${gkey.shape_key()}/${gkey.moving_key()}'
				_ = m.graph_runner.update_or_instantiate_cpu(gkey, true) or { false }
			}
		}
		if can_graph {
			// Finish async PLE gather + DMA + BF16->FP16 cast before CUDA graph capture/replay.
			m.finish_pending_prefill_ple()!
			if bsz > 1 && slot_host.len > 0 {
				_ = m.graph_runner.stage_lane_table(slot_host, m.streams.compute) or { unsafe { &i32(nil) } }
			}
			if entry.captured {
				replayed = m.graph_runner.launch_only(gkey, bsz, batch.extra_tokens, &m.streams)!
				if replayed {
					if full_graph {
						full_graph_executed = true
					}
					total_gdn += m.gdn_layers.len
					total_qsa += m.qsa_layers.len
					total_moe += m.layers.len
					total_gr += m.layers.len
					continue
				}
			} else if m.graph_runner.should_capture(gkey) {
				mut cap_started := true
				m.graph_runner.begin_capture(gkey, m.streams.compute) or {
					eprintln('[engine-synthesis] graph begin_capture fallback to eager (${gkey.str_key()}): ${err}')
					cap_started = false
				}
				if cap_started {
					mut capture_open := true
					defer {
						if capture_open {
							m.graph_runner.abort_capture(m.streams.compute)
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
						last_normed := unsafe { voidptr(u64(m.act.normed) + u64(rows - 1) * u64(hidden_dim) * 2) }
						cuda.memcpy_async(m.act.hidden, last_normed, u64(hidden_dim) * 2, cuda.cuda_memcpy_device_to_device, m.streams.compute)
					} else if m.act.final_norm_w != unsafe { nil } {
						rc_fn := cuda.rmsnorm_f16(m.act.hidden, m.act.final_norm_w, unsafe { nil }, m.act.normed, i32(rows), i32(hidden_dim), final_eps, 0, 0, m.streams.compute)
						if rc_fn != 0 {
							return error('final rmsnorm (full_graph) failed: rc=${rc_fn}')
						}
						head_in = m.act.normed
					}
					if rows >= 1 && rows <= 16 && bsz == 1 && m.cfg.lm_head_screen_enabled && m.act.lm_head_exl3
						&& m.act.lm_head_screen_hi != unsafe { nil } && m.act.lm_head_screen_sc != unsafe { nil } {
						rc_sc := if rows == 1 {
							cuda.lm_head_screen_argmax_f16(head_in, m.act.lm_head_screen_hi, m.act.lm_head_screen_sc, m.act.lm_head_w, m.act.lm_head_suh, m.act.lm_head_svh, i32(hidden_dim), i32(vocab_size), i32(m.act.lm_head_bpw), i32(m.act.lm_head_cb), m.act.d_out_tokens, m.streams.compute)
						} else {
							cuda.lm_head_screen_argmax_f16_rows(head_in, m.act.lm_head_screen_hi, m.act.lm_head_screen_sc, m.act.lm_head_w, m.act.lm_head_suh, m.act.lm_head_svh, i32(rows), i32(hidden_dim), i32(vocab_size), i32(m.act.lm_head_bpw), i32(m.act.lm_head_cb), m.act.d_out_tokens, m.streams.compute)
						}
						if rc_sc != 0 { return error('lm_head_screen_argmax_f16 (full_graph) failed: rc=${rc_sc}') }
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
								rc_lm := m.run_linear(c_head_in, lm_lin, m.act.logits_f16, c_rows, hidden_dim, vocab_size)
								if rc_lm != 0 { return error('lm_head linear (full_graph) failed: rc=${rc_lm}') }
								rc_arg := cuda.argmax_f16_rows(m.act.logits_f16, c_out_tok, i32(c_rows), i32(vocab_size), m.streams.compute)
								if rc_arg != 0 { return error('argmax_f16_rows (full_graph) failed: rc=${rc_arg}') }
								off += c_rows
							}
						} else {
							rc_lm := m.run_linear(head_in, lm_lin, m.act.logits_f16, rows, hidden_dim, vocab_size)
							if rc_lm != 0 { return error('lm_head linear (full_graph) failed: rc=${rc_lm}') }
							rc_cast := cuda.cast_f16_to_f32(m.act.logits_f16, m.act.logits, i32(rows * vocab_size), m.streams.compute)
							if rc_cast != 0 { return error('cast_f16_to_f32 (full_graph) failed: rc=${rc_cast}') }
							rc_s := cuda.sample_top_k_p(m.act.logits, unsafe { nil }, unsafe { nil }, m.act.d_out_tokens, m.act.d_out_logprob, i32(rows), i32(vocab_size), 0, f32(0.0), 1, f32(1.0), f32(1.0), f32(0.0), f32(0.0), u64(0), m.streams.compute)
							if rc_s != 0 { return error('sample_top_k_p (full_graph) failed: rc=${rc_s}') }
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
						replayed = m.graph_runner.launch_only(gkey, bsz, batch.extra_tokens, &m.streams)!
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
		m.loop_adapter.prepare_pass(pass_i, passes)
		g, q, mo, gr := m.execute_layer_pipeline(batch, bsz, rows, hidden_dim, num_q_heads, num_kv_heads, head_dim, rotary_dim, inter_dim, num_experts, top_k, ple_dim_cur, ple_emb, m.gdn_bufs.deltalog_verify_active, &exec_desc, mut trace)!
		total_gdn += g
		total_qsa += q
		total_moe += mo
		total_gr += gr
		if m.steering.is_active() {
			mut steer_probe := []f32{len: 4}
			_ = m.steering.apply_layer(pass_i, mut steer_probe) or { 0 }
		}
		if !batch.dry_run && m.cfg.loopcd_omega > 0.0 && passes > 1 && m.act.hidden != unsafe { nil } {
			need_lcd := u64(rows) * u64(hidden_dim) * 2
			if pass_i == m.cfg.loopcd_ref && m.loopcd_ref_hidden != unsafe { nil } && m.loopcd_ref_cap >= need_lcd {
				cuda.memcpy_async(m.loopcd_ref_hidden, m.act.hidden, need_lcd, cuda.cuda_memcpy_device_to_device, m.streams.compute)
			} else if pass_i == passes - 1 && m.loopcd_ref_hidden != unsafe { nil } && m.loopcd_ref_cap >= need_lcd {
				rc_lcd := if m.cfg.loopcd_ref >= 0 {
					cuda.loopcd_extrapolate_guarded_f16(m.act.hidden, m.act.hidden, m.loopcd_ref_hidden, unsafe { &u8(nil) }, rows, hidden_dim, m.cfg.loopcd_omega, f32(4.0), true, m.streams.compute)
				} else {
					cuda.loopcd_extrapolate_f16(m.act.hidden, m.act.hidden, m.loopcd_ref_hidden, rows, hidden_dim, m.cfg.loopcd_omega, true, m.streams.compute)
				}
				if rc_lcd != 0 {
					return error('loopcd_extrapolate_guarded_f16 failed: rc=${rc_lcd}')
				}
			}
		}
	}
	if !batch.dry_run && batch.dflash_active && m.dflash_ready() && (batch.is_prefill || !batch.staged_gdn) && bsz <= dflash_max_batch {
		if !m.dflash.scratch_ready || m.dflash.scratch_bsz < bsz {
			m.ensure_dflash_runtime_buffers()!
		}
		cap := if m.dflash.tap_cap_rows > 0 { m.dflash.tap_cap_rows } else { dflash_max_batch * 8 }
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
			en, _, ring_start := dflash_prefill_ring_window(start_p, rows, cap)
			eff_new = en
			ring_starts[0] = i32(ring_start)
		} else {
			if bsz * eff_new > cap {
				eff_new = if cap / bsz > 0 { cap / bsz } else { 1 }
			}
			for b := 0; b < bsz; b++ {
				pos_idx := b * batch.extra_tokens
				ring_starts[b] = if pos_idx < batch.positions.len {
					batch.positions[pos_idx]
				} else if b < seq_host.len {
					seq_host[b]
				} else {
					i32(0)
				}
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
	if vocab_size > 0 && m.act_region_size() > 0 {
		lay_lm := act_arena_layout(m.act_region_size())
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
	mut sample_rows := if req_sample < eff_rows { req_sample } else { eff_rows }
	if sample_rows < 1 {
		sample_rows = 1
	}
	sample_start := eff_rows - sample_rows
	m.hc_slots.last_offset = eff_rows - bsz

	mut out_toks := []i32{len: sample_rows, init: i32(0)}
	mut out_lps := []f32{len: sample_rows, init: f32(0.0)}
	mut out_cand_logits := []f32{}
	mut out_batch_cand_logits := [][]f32{}
	mut leviathan_used := false
	mut leviathan_accepted := 0
	mut leviathan_bonus := i32(0)
	if batch.dry_run {
		if batch.candidate_token_ids.len > 0 {
			n_dry_rows := if rows == bsz && bsz > 1 { sample_rows } else { 1 }
			out_cand_logits = []f32{len: batch.candidate_token_ids.len, init: f32(0.0)}
			out_batch_cand_logits = [][]f32{cap: n_dry_rows}
			for _ in 0 .. n_dry_rows {
				out_batch_cand_logits << []f32{len: batch.candidate_token_ids.len, init: f32(0.0)}
			}
		}
		if !is_dense_arch {
			trace << 'final:hc_collapse_f16+lm_head+cast_f16_to_f32+es_sample_top_k_p(rows=${sample_rows},vocab=${vocab_size},top_k=${batch.top_k},top_p=${batch.top_p})'
		} else {
			trace << 'final:es_rmsnorm_f16+lm_head+cast_f16_to_f32+es_sample_top_k_p(rows=${sample_rows},vocab=${vocab_size},top_k=${batch.top_k},top_p=${batch.top_p})'
		}
	} else if !skip_lm_head && m.act.logits != unsafe { nil } && m.act.d_out_tokens != unsafe { nil } {
		if m.lora_stack.active && m.lora_stack.abl_proj.active && m.act.hidden != unsafe { nil } {
			rc_abl := m.lora_stack.abl_proj.apply(m.act.hidden, eff_rows, hidden_dim, m.streams.compute)
			if rc_abl != 0 {
				return error('abl_proj apply failed: rc=${rc_abl}')
			}
		}
		if m.cfg.lm_head_screen_enabled && sample_rows >= 2 && sample_rows <= 8 && !m.act.lm_head_exl3
			&& m.act.lm_head_sc == unsafe { nil } && m.act.lm_head_w != unsafe { nil } && m.act.hidden != unsafe { nil }
			&& m.ensure_screen_batch_buffers(sample_rows, 64) {
			head_src_scr := unsafe { voidptr(u64(m.act.hidden) + u64(sample_start) * u64(hidden_dim) * 2) }
			m.screen_lm_head_topk_batch(head_src_scr, sample_rows, 64, m.d_screen_ids, m.d_screen_logits)!
		}
		t_lm0 := m.prof_mark()
		mut used_fast_sample := false
		if !full_graph_executed {
			final_eps := if m.manifest.cfg.rms_norm_eps > 0 {
				m.manifest.cfg.rms_norm_eps
			} else {
				f32(1e-6)
			}
			last_hidden := unsafe { voidptr(u64(m.act.hidden) + u64(sample_start) * u64(hidden_dim) * 2) }
			mut head_in := voidptr(last_hidden)
			// Boot-#5 bisect: trunk-end hidden feeding the final norm (QA required
			// trunk-end/lm_head-input taps; binary dumps, bsz-tier rows × 2048 f16).
			m.tap_stage('final:hidden_pre', last_hidden, sample_rows, hidden_dim, false)!
			if !is_dense_arch && m.hc_slots.streams_f32 != unsafe { nil } && m.act.final_hc_norm_w != unsafe { nil } {
				streams_tail := unsafe { &f32(u64(m.hc_slots.streams_f32) + u64(sample_start) * u64(hc_mult) * u64(hidden_dim) * 4) }
				rc_col := if m.cfg.hc_int8 && sample_rows <= 15 && m.act.final_hc_down_i8 != unsafe { nil } && m.act.final_hc_up_i8 != unsafe { nil } {
					cuda.gr_mix_int8_f32(streams_tail, m.act.final_hc_norm_w, m.act.final_hc_down_i8, m.act.final_hc_down_sc, m.act.final_hc_up_i8, m.act.final_hc_up_sc, unsafe { nil }, unsafe { nil }, final_eps, unsafe { nil }, m.act.normed, unsafe { nil }, i32(sample_rows), i32(hidden_dim), i32(hc_mult), i32(hc_lowrank), m.streams.compute)
				} else {
					cuda.hc_collapse_f16(streams_tail, m.act.final_hc_norm_w, m.act.final_hc_down_w, m.act.final_hc_up_w, final_eps, m.act.normed, i32(sample_rows), i32(hidden_dim), i32(hc_mult), i32(hc_lowrank), m.streams.compute)
				}
				if rc_col != 0 {
					return error('final hc_collapse_f16 failed: rc=${rc_col}')
				}
				head_in = m.act.normed
				// Save last collapsed hidden state at m.act.hidden[0..bsz*hidden] for fallback taps
				last_normed := unsafe { voidptr(u64(m.act.normed) + u64(sample_rows - bsz) * u64(hidden_dim) * 2) }
				cuda.memcpy_async(m.act.hidden, last_normed, u64(bsz) * u64(hidden_dim) * 2, cuda.cuda_memcpy_device_to_device, m.streams.compute)
			} else if m.act.final_norm_w != unsafe { nil } {
				rc_fn := cuda.rmsnorm_f16(last_hidden, m.act.final_norm_w, unsafe { nil }, m.act.normed, i32(sample_rows), i32(hidden_dim), final_eps, 0, 0, m.streams.compute)
				if rc_fn != 0 {
					return error('final rmsnorm failed: rc=${rc_fn}')
				}
				head_in = m.act.normed
			}
			// Boot-#5 bisect: tensor actually fed to lm_head (final-norm/collapse out).
			m.tap_stage('final:head_in', head_in, sample_rows, hidden_dim, false)!
			can_screen_greedy := !batch.is_prefill && rows >= 1 && rows <= 16 && bsz == 1 && sample_rows == rows
				&& batch.temperature <= 0.0 && !has_penalties && batch.logit_bias.len == 0
				&& batch.token_bitmask.len == 0 && !batch.want_logprobs
				&& batch.candidate_token_ids.len == 0 && m.tap_dir.len == 0
				&& m.cfg.lm_head_screen_enabled && m.act.lm_head_exl3
				&& m.act.lm_head_screen_hi != unsafe { nil } && m.act.lm_head_screen_sc != unsafe { nil }
			can_raw_f16_sample := !batch.is_prefill && rows == 1 && bsz == 1 && sample_rows == 1
				&& batch.temperature > 0.0 && batch.top_k > 0 && batch.top_k <= 32
				&& batch.min_p <= 0.0 && !has_penalties && batch.logit_bias.len == 0
				&& batch.token_bitmask.len == 0 && !batch.want_logprobs
				&& batch.candidate_token_ids.len == 0 && m.tap_dir.len == 0
				&& m.act.lm_head_w != unsafe { nil } && m.act.logits_f16 != unsafe { nil }
			can_f16_argmax_greedy := batch.temperature <= 0.0 && !has_penalties && batch.token_bitmask.len == 0
				&& batch.logit_bias.len == 0 && !batch.want_logprobs && batch.row_samplers.len == 0
				&& batch.candidate_token_ids.len == 0 && m.tap_dir.len == 0 && vocab_size >= 4096
				&& m.act.lm_head_w != unsafe { nil } && m.act.logits_f16 != unsafe { nil }
			if can_screen_greedy {
				rc_sc := if rows == 1 {
					cuda.lm_head_screen_argmax_f16(head_in, m.act.lm_head_screen_hi, m.act.lm_head_screen_sc, m.act.lm_head_w, m.act.lm_head_suh, m.act.lm_head_svh, i32(hidden_dim), i32(vocab_size), i32(m.act.lm_head_bpw), i32(m.act.lm_head_cb), m.act.d_out_tokens, m.streams.compute)
				} else {
					cuda.lm_head_screen_argmax_f16_rows(head_in, m.act.lm_head_screen_hi, m.act.lm_head_screen_sc, m.act.lm_head_w, m.act.lm_head_suh, m.act.lm_head_svh, i32(rows), i32(hidden_dim), i32(vocab_size), i32(m.act.lm_head_bpw), i32(m.act.lm_head_cb), m.act.d_out_tokens, m.streams.compute)
				}
				if rc_sc != 0 { return error('lm_head_screen_argmax_f16 failed: rc=${rc_sc}') }
				used_fast_sample = true
			} else if can_raw_f16_sample {
				lm_lin := m.lm_head_linear()
				rc_lm := m.run_linear(head_in, lm_lin, m.act.logits_f16, 1, hidden_dim, vocab_size)
				if rc_lm != 0 { return error('lm_head linear (raw_f16) failed: rc=${rc_lm}') }
				rc_raw := cuda.sample_top_k_p_raw_f16(m.act.logits_f16, i32(vocab_size), batch.temperature, i32(batch.top_k), batch.top_p, batch.rng_seed, m.act.d_out_tokens, m.streams.compute)
				if rc_raw != 0 { return error('sample_top_k_p_raw_f16 failed: rc=${rc_raw}') }
				used_fast_sample = true
			} else if can_f16_argmax_greedy {
				lm_lin := m.lm_head_linear()
				for off := 0; off < sample_rows; {
					c_rows := contracts.lm_head_chunk_rows(sample_rows - off, f16_chunk_cap)
					c_head_in := unsafe { voidptr(u64(head_in) + u64(off) * u64(hidden_dim) * 2) }
					c_out_tok := unsafe { &i32(u64(m.act.d_out_tokens) + u64(off) * 4) }
					rc_lm := m.run_linear(c_head_in, lm_lin, m.act.logits_f16, c_rows, hidden_dim, vocab_size)
					if rc_lm != 0 { return error('lm_head linear (f16_argmax) failed: rc=${rc_lm}') }
					rc_arg := cuda.argmax_f16_rows(m.act.logits_f16, c_out_tok, i32(c_rows), i32(vocab_size), m.streams.compute)
					if rc_arg != 0 { return error('argmax_f16_rows (f16_argmax) failed: rc=${rc_arg}') }
					off += c_rows
				}
				used_fast_sample = true
			}
			if !used_fast_sample && sample_rows > chunk_cap {
				lm_lin_mc := m.lm_head_linear()
				mut lb_valid_mc := 0
				if batch.logit_bias.len > 0 && cuda.is_cuda_enabled() && m.act.logits != unsafe { nil } {
					for tok_id, bias in batch.logit_bias {
						if tok_id >= 0 && tok_id < vocab_size && bias != 0.0 {
							lb_valid_mc++
						}
					}
					if lb_valid_mc > 0 {
						if m.logit_bias_cap < lb_valid_mc {
							if m.logit_bias_ids_pinned != unsafe { nil } {
								cuda.stream_synchronize(m.streams.compute)
								cuda.free_host_pinned(m.logit_bias_ids_pinned)
								cuda.free_host_pinned(m.logit_bias_deltas_pinned)
								cuda.free_device(voidptr(m.logit_bias_d_ids))
								cuda.free_device(voidptr(m.logit_bias_d_deltas))
								m.logit_bias_ids_pinned = unsafe { nil }
								m.logit_bias_deltas_pinned = unsafe { nil }
								m.logit_bias_d_ids = unsafe { nil }
								m.logit_bias_d_deltas = unsafe { nil }
								m.logit_bias_cap = 0
							}
							new_cap := if lb_valid_mc < 256 { 256 } else { lb_valid_mc }
							m.logit_bias_ids_pinned = cuda.malloc_host_pinned(u64(new_cap) * 4)!
							m.logit_bias_deltas_pinned = cuda.malloc_host_pinned(u64(new_cap) * 4)!
							m.logit_bias_d_ids = unsafe { &i32(cuda.malloc_device(u64(new_cap) * 4)!) }
							m.logit_bias_d_deltas = unsafe { &f32(cuda.malloc_device(u64(new_cap) * 4)!) }
							m.logit_bias_cap = new_cap
						}
						mut p_ids := unsafe { &i32(m.logit_bias_ids_pinned) }
						mut p_deltas := unsafe { &f32(m.logit_bias_deltas_pinned) }
						mut bi := 0
						for tok_id, bias in batch.logit_bias {
							if tok_id >= 0 && tok_id < vocab_size && bias != 0.0 {
								unsafe {
									p_ids[bi] = i32(tok_id)
									p_deltas[bi] = bias
								}
								bi++
							}
						}
						cuda.memcpy_async(voidptr(m.logit_bias_d_ids), m.logit_bias_ids_pinned, u64(lb_valid_mc) * 4, cuda.cuda_memcpy_host_to_device, m.streams.compute)
						cuda.memcpy_async(voidptr(m.logit_bias_d_deltas), m.logit_bias_deltas_pinned, u64(lb_valid_mc) * 4, cuda.cuda_memcpy_host_to_device, m.streams.compute)
					}
				}
				eff_seed_mc := if batch.temperature <= 0.0 { u64(0) } else { batch.rng_seed }
				can_chunked_lev := !batch.is_prefill && bsz == 1 && batch.temperature > 0.0
					&& batch.verify_draft_tokens.len > 0
					&& sample_rows == batch.verify_draft_tokens.len + 1
					&& !has_penalties && batch.row_samplers.len == 0
					&& batch.candidate_token_ids.len == 0 && cuda.is_cuda_enabled()
					&& m.act.lm_head_w != unsafe { nil } && m.act.logits_f16 != unsafe { nil }
				if can_chunked_lev {
					max_lev := if chunk_cap < 32 { chunk_cap } else { 32 }
					if m.d_lev_draft == unsafe { nil } || m.lev_draft_cap < max_lev {
						if m.d_lev_draft != unsafe { nil } {
							cuda.stream_synchronize(m.streams.compute)
							cuda.free_device(voidptr(m.d_lev_draft))
							m.d_lev_draft = unsafe { nil }
						}
						cap_d := if max_lev < 32 { 32 } else { max_lev }
						m.d_lev_draft = unsafe { &i32(m.malloc_device_reclaim(u64(cap_d) * 4)!) }
						m.lev_draft_cap = cap_d
					}
					if m.d_lev_acc == unsafe { nil } {
						m.d_lev_acc = unsafe { &i32(m.malloc_device_reclaim(16)!) }
					}
					total_draft := batch.verify_draft_tokens.len
					mut total_acc := 0
					mut off := 0
					mut rejected := false
					mut final_bonus_ready := false
					mut final_bonus_row := 0
					for off < total_draft {
						c_dlen := if total_draft - off < max_lev { total_draft - off } else { max_lev }
						include_bonus := (off + c_dlen == total_draft) && (c_dlen + 1 <= chunk_cap)
						c_rows := if include_bonus { c_dlen + 1 } else { c_dlen }
						c_head_in := unsafe { voidptr(u64(head_in) + u64(off) * u64(hidden_dim) * 2) }
						rc_lm := m.run_linear(c_head_in, lm_lin_mc, m.act.logits_f16, c_rows, hidden_dim, vocab_size)
						if rc_lm != 0 {
							return error('lm_head linear (chunked lev) failed: rc=${rc_lm}')
						}
						rc_cast := cuda.cast_f16_to_f32(m.act.logits_f16, m.act.logits, i32(c_rows * vocab_size), m.streams.compute)
						if rc_cast != 0 {
							return error('cast_f16_to_f32 (chunked lev) failed: rc=${rc_cast}')
						}
						if batch.token_bitmask.len > 0 {
							bm_words := (vocab_size + 31) >> 5
							bm_rows := if bm_words > 0 { batch.token_bitmask.len / bm_words } else { 0 }
							if off < bm_rows && bm_words > 0 {
								rem_bm := bm_rows - off
								eff_bm := if rem_bm < c_rows { rem_bm } else { c_rows }
								bm_bytes := u64(eff_bm * bm_words) * 4
								if m.d_bitmask == unsafe { nil } || m.d_bitmask_cap < bm_bytes {
									if m.d_bitmask != unsafe { nil } {
										cuda.stream_synchronize(m.streams.compute)
										cuda.free_device(voidptr(m.d_bitmask))
										m.d_bitmask = unsafe { nil }
										m.d_bitmask_cap = 0
									}
									m.d_bitmask = unsafe { &u32(m.malloc_device_reclaim(bm_bytes)!) }
									m.d_bitmask_cap = bm_bytes
								}
								bm_src := unsafe { voidptr(&batch.token_bitmask[off * bm_words]) }
								m.stage_aux_h2d_async(voidptr(m.d_bitmask), bm_src, bm_bytes)!
								rc_bm := cuda.apply_token_bitmask_f32(m.act.logits, m.d_bitmask, i32(vocab_size), i32(eff_bm), m.streams.compute)
								if rc_bm != 0 {
									return error('apply_token_bitmask_f32 (chunked lev) failed: rc=${rc_bm}')
								}
							}
						}
						if lb_valid_mc > 0 {
							for sr := 0; sr < c_rows; sr++ {
								row_logits := unsafe { &f32(u64(m.act.logits) + u64(sr) * u64(vocab_size) * 4) }
								rc_lb := cuda.apply_logit_bias_f32(row_logits, m.logit_bias_d_ids, m.logit_bias_d_deltas, lb_valid_mc, vocab_size, m.streams.compute)
								if rc_lb != 0 {
									return error('apply_logit_bias_f32 (chunked lev) failed: rc=${rc_lb}')
								}
							}
						}
						if batch.min_p > 0.0 {
							inv_temp := if batch.temperature > 1e-6 { f32(1.0) / batch.temperature } else { f32(1.0) }
							rc_mp := cuda.min_p_filter_f32(m.act.logits, i32(vocab_size), i32(c_rows), batch.min_p, inv_temp, m.streams.compute)
							if rc_mp != 0 {
								return error('min_p_filter_f32 (chunked lev) failed: rc=${rc_mp}')
							}
						}
						if batch.top_k > 0 || (batch.top_p > 0.0 && batch.top_p < 1.0) {
							rc_tkp := cuda.top_k_p_filter_f32(m.act.logits, i32(vocab_size), i32(c_rows), batch.temperature, i32(batch.top_k), batch.top_p, m.streams.compute)
							if rc_tkp != 0 {
								return error('top_k_p_filter_f32 (chunked lev) failed: rc=${rc_tkp}')
							}
						}
						draft_src := unsafe { voidptr(&batch.verify_draft_tokens[off]) }
						m.stage_aux_h2d_async(voidptr(m.d_lev_draft), draft_src, u64(c_dlen) * 4)!
						rc_lv := if m.cfg.kv_codec == 'lev_f16' && m.act.logits_f16 != unsafe { nil } && m.d_lev_probs != unsafe { nil } && m.d_lev_bonus != unsafe { nil } {
							cuda.spec_leviathan_verify_f16(m.d_lev_acc, m.d_lev_bonus, m.act.logits_f16, m.d_lev_draft, m.d_lev_probs, c_dlen, vocab_size, batch.temperature, batch.top_p, batch.top_k, eff_seed_mc ^ u64(off), m.streams.compute)
						} else {
							cuda.spec_leviathan_accept_f32(m.d_lev_acc, m.act.logits, m.d_lev_draft, i32(c_dlen), i32(vocab_size), batch.temperature, eff_seed_mc ^ u64(off), m.streams.compute)
						}
						if rc_lv != 0 {
							return error('spec_leviathan_accept_f32 (chunked) failed: rc=${rc_lv}')
						}
						mut acc_host := i32(0)
						cuda.memcpy_async(voidptr(&acc_host), voidptr(m.d_lev_acc), 4, cuda.cuda_memcpy_device_to_host, m.streams.compute)
						cuda.stream_synchronize(m.streams.compute)
						m.mark_compute_stream_synced()
						mut acc_n := int(acc_host)
						if acc_n < 0 {
							acc_n = 0
						} else if acc_n > c_dlen {
							acc_n = c_dlen
						}
						total_acc += acc_n
						if acc_n < c_dlen {
							bonus_logits := unsafe { &f32(u64(m.act.logits) + u64(acc_n) * u64(vocab_size) * 4) }
							bonus_seed := eff_seed_mc ^ u64(0x9E3779B97F4A7C15)
							rc_bs := cuda.sample_top_k_p(bonus_logits, unsafe { nil }, unsafe { nil }, m.act.d_out_tokens, m.act.d_out_logprob, 1, i32(vocab_size), 0, batch.temperature, 0, f32(1.0), f32(1.0), f32(0.0), f32(0.0), bonus_seed, m.streams.compute)
							if rc_bs != 0 {
								return error('sample_top_k_p(chunked_lev_bonus) failed: rc=${rc_bs}')
							}
							rejected = true
							break
						}
						if include_bonus {
							final_bonus_ready = true
							final_bonus_row = c_dlen
						}
						off += c_dlen
					}
					if !rejected {
						if final_bonus_ready {
							bonus_logits := unsafe { &f32(u64(m.act.logits) + u64(final_bonus_row) * u64(vocab_size) * 4) }
							bonus_seed := eff_seed_mc ^ u64(0x9E3779B97F4A7C15)
							rc_bs := cuda.sample_top_k_p(bonus_logits, unsafe { nil }, unsafe { nil }, m.act.d_out_tokens, m.act.d_out_logprob, 1, i32(vocab_size), 0, batch.temperature, 0, f32(1.0), f32(1.0), f32(0.0), f32(0.0), bonus_seed, m.streams.compute)
							if rc_bs != 0 {
								return error('sample_top_k_p(chunked_lev_final_bonus) failed: rc=${rc_bs}')
							}
						} else {
							b_head_in := unsafe { voidptr(u64(head_in) + u64(total_draft) * u64(hidden_dim) * 2) }
							rc_lm := m.run_linear(b_head_in, lm_lin_mc, m.act.logits_f16, 1, hidden_dim, vocab_size)
							if rc_lm != 0 {
								return error('lm_head linear (chunked lev bonus) failed: rc=${rc_lm}')
							}
							rc_cast := cuda.cast_f16_to_f32(m.act.logits_f16, m.act.logits, i32(vocab_size), m.streams.compute)
							if rc_cast != 0 {
								return error('cast_f16_to_f32 (chunked lev bonus) failed: rc=${rc_cast}')
							}
							if batch.token_bitmask.len > 0 {
								bm_words := (vocab_size + 31) >> 5
								bm_rows := if bm_words > 0 { batch.token_bitmask.len / bm_words } else { 0 }
								if total_draft < bm_rows && bm_words > 0 {
									bm_bytes := u64(bm_words) * 4
									if m.d_bitmask == unsafe { nil } || m.d_bitmask_cap < bm_bytes {
										if m.d_bitmask != unsafe { nil } {
											cuda.stream_synchronize(m.streams.compute)
											cuda.free_device(voidptr(m.d_bitmask))
											m.d_bitmask = unsafe { nil }
											m.d_bitmask_cap = 0
										}
										m.d_bitmask = unsafe { &u32(m.malloc_device_reclaim(bm_bytes)!) }
										m.d_bitmask_cap = bm_bytes
									}
									bm_src := unsafe { voidptr(&batch.token_bitmask[total_draft * bm_words]) }
									m.stage_aux_h2d_async(voidptr(m.d_bitmask), bm_src, bm_bytes)!
									rc_bm := cuda.apply_token_bitmask_f32(m.act.logits, m.d_bitmask, i32(vocab_size), 1, m.streams.compute)
									if rc_bm != 0 {
										return error('apply_token_bitmask_f32 (chunked lev bonus) failed: rc=${rc_bm}')
									}
								}
							}
							if lb_valid_mc > 0 {
								rc_lb := cuda.apply_logit_bias_f32(m.act.logits, m.logit_bias_d_ids, m.logit_bias_d_deltas, lb_valid_mc, vocab_size, m.streams.compute)
								if rc_lb != 0 {
									return error('apply_logit_bias_f32 (chunked lev bonus) failed: rc=${rc_lb}')
								}
							}
							if batch.min_p > 0.0 {
								inv_temp := if batch.temperature > 1e-6 { f32(1.0) / batch.temperature } else { f32(1.0) }
								rc_mp := cuda.min_p_filter_f32(m.act.logits, i32(vocab_size), 1, batch.min_p, inv_temp, m.streams.compute)
								if rc_mp != 0 {
									return error('min_p_filter_f32 (chunked lev bonus) failed: rc=${rc_mp}')
								}
							}
							bonus_seed := eff_seed_mc ^ u64(0x9E3779B97F4A7C15)
							rc_bs := cuda.sample_top_k_p(m.act.logits, unsafe { nil }, unsafe { nil }, m.act.d_out_tokens, m.act.d_out_logprob, 1, i32(vocab_size), 0, batch.temperature, i32(batch.top_k), batch.top_p, f32(1.0), f32(0.0), f32(0.0), bonus_seed, m.streams.compute)
							if rc_bs != 0 {
								return error('sample_top_k_p(chunked_lev_bonus_1) failed: rc=${rc_bs}')
							}
						}
					}
					if !is_dense_arch && m.act.normed != unsafe { nil } && m.act.hidden != unsafe { nil } {
						acc_normed := unsafe { voidptr(u64(m.act.normed) + u64(total_acc) * u64(hidden_dim) * 2) }
						cuda.memcpy_async(m.act.hidden, acc_normed, u64(hidden_dim) * 2, cuda.cuda_memcpy_device_to_device, m.streams.compute)
					}
					leviathan_used = true
					leviathan_accepted = total_acc
				} else {
					mut d_hist_mc := unsafe { &i32(nil) }
					mut d_hist_lens_mc := unsafe { &i32(nil) }
					mut hist_stride_mc := i32(0)
					if has_penalties && cuda.is_cuda_enabled() {
						h_len := if batch.history_tokens.len > 4096 { 4096 } else { batch.history_tokens.len }
						h_start := batch.history_tokens.len - h_len
						hist_stride_mc = i32(h_len)
						need_hist_b := u64(chunk_cap) * u64(h_len) * 4
						need_lens_b := u64(chunk_cap) * 4
						if m.d_history == unsafe { nil } || m.d_history_cap < need_hist_b {
							if m.d_history != unsafe { nil } {
								cuda.stream_synchronize(m.streams.compute)
								cuda.free_device(voidptr(m.d_history))
								m.d_history = unsafe { nil }
								m.d_history_cap = 0
							}
							cap_h := if need_hist_b < u64(16384) { u64(16384) } else { need_hist_b }
							m.d_history = unsafe { &i32(m.malloc_device_reclaim(cap_h)!) }
							m.d_history_cap = cap_h
						}
						if m.d_hist_lens == unsafe { nil } || m.d_hist_lens_cap < need_lens_b {
							if m.d_hist_lens != unsafe { nil } {
								cuda.stream_synchronize(m.streams.compute)
								cuda.free_device(voidptr(m.d_hist_lens))
								m.d_hist_lens = unsafe { nil }
								m.d_hist_lens_cap = 0
							}
							cap_l := if need_lens_b < u64(256) { u64(256) } else { need_lens_b }
							m.d_hist_lens = unsafe { &i32(m.malloc_device_reclaim(cap_l)!) }
							m.d_hist_lens_cap = cap_l
						}
						mut h_host := []i32{len: chunk_cap * h_len}
						mut l_host := []i32{len: chunk_cap, init: i32(h_len)}
						for sr := 0; sr < chunk_cap; sr++ {
							for hi := 0; hi < h_len; hi++ {
								h_host[sr * h_len + hi] = i32(batch.history_tokens[h_start + hi])
							}
						}
						m.stage_aux_h2d_async(voidptr(m.d_history), h_host.data, need_hist_b)!
						m.stage_aux_h2d_async(voidptr(m.d_hist_lens), l_host.data, need_lens_b)!
						d_hist_mc = m.d_history
						d_hist_lens_mc = m.d_hist_lens
					}
					for off := 0; off < sample_rows; off += chunk_cap {
						c_rows := if off + chunk_cap <= sample_rows { chunk_cap } else { sample_rows - off }
						c_head_in := unsafe { voidptr(u64(head_in) + u64(off) * u64(hidden_dim) * 2) }
						if m.act.lm_head_w != unsafe { nil } && m.act.logits_f16 != unsafe { nil } {
							rc_lm := m.run_linear(c_head_in, lm_lin_mc, m.act.logits_f16, c_rows, hidden_dim, vocab_size)
							if rc_lm != 0 {
								return error('lm_head linear (chunked) failed: rc=${rc_lm}')
							}
							rc_cast := cuda.cast_f16_to_f32(m.act.logits_f16, m.act.logits, i32(c_rows * vocab_size), m.streams.compute)
							if rc_cast != 0 {
								return error('cast_f16_to_f32 (chunked) failed: rc=${rc_cast}')
							}
						}
						if batch.token_bitmask.len > 0 && cuda.is_cuda_enabled() && m.act.logits != unsafe { nil } {
							bm_words := (vocab_size + 31) >> 5
							bm_rows := if bm_words > 0 { batch.token_bitmask.len / bm_words } else { 0 }
							if off < bm_rows && bm_words > 0 {
								rem_bm := bm_rows - off
								eff_bm := if rem_bm < c_rows { rem_bm } else { c_rows }
								bm_bytes := u64(eff_bm * bm_words) * 4
								if m.d_bitmask == unsafe { nil } || m.d_bitmask_cap < bm_bytes {
									if m.d_bitmask != unsafe { nil } {
										cuda.stream_synchronize(m.streams.compute)
										cuda.free_device(voidptr(m.d_bitmask))
										m.d_bitmask = unsafe { nil }
										m.d_bitmask_cap = 0
									}
									m.d_bitmask = unsafe { &u32(m.malloc_device_reclaim(bm_bytes)!) }
									m.d_bitmask_cap = bm_bytes
								}
								bm_src := unsafe { voidptr(&batch.token_bitmask[off * bm_words]) }
								m.stage_aux_h2d_async(voidptr(m.d_bitmask), bm_src, bm_bytes)!
								rc_bm := cuda.apply_token_bitmask_f32(m.act.logits, m.d_bitmask, i32(vocab_size), i32(eff_bm), m.streams.compute)
								if rc_bm != 0 {
									return error('apply_token_bitmask_f32 (chunked) failed: rc=${rc_bm}')
								}
							}
						}
						if lb_valid_mc > 0 && cuda.is_cuda_enabled() && m.act.logits != unsafe { nil } {
							for sr := 0; sr < c_rows; sr++ {
								row_logits := unsafe { &f32(u64(m.act.logits) + u64(sr) * u64(vocab_size) * 4) }
								rc_lb := cuda.apply_logit_bias_f32(row_logits, m.logit_bias_d_ids, m.logit_bias_d_deltas, lb_valid_mc, vocab_size, m.streams.compute)
								if rc_lb != 0 {
									return error('apply_logit_bias_f32 (chunked) failed: rc=${rc_lb}')
								}
							}
						}
						if batch.temperature > 0.0 && batch.min_p > 0.0 && m.act.logits != unsafe { nil } {
							inv_temp := if batch.temperature > 1e-6 { f32(1.0) / batch.temperature } else { f32(1.0) }
							rc_mp := cuda.min_p_filter_f32(m.act.logits, i32(vocab_size), i32(c_rows), batch.min_p, inv_temp, m.streams.compute)
							if rc_mp != 0 {
								return error('min_p_filter_f32 (chunked) failed: rc=${rc_mp}')
							}
						}
						c_out_tok := unsafe { &i32(u64(m.act.d_out_tokens) + u64(off) * 4) }
						c_out_lp := if m.act.d_out_logprob != unsafe { nil } {
							unsafe { &f32(u64(m.act.d_out_logprob) + u64(off) * 4) }
						} else {
							unsafe { &f32(nil) }
						}
						c_seed := if batch.temperature <= 0.0 { u64(0) } else { eff_seed_mc ^ u64(off) }
						rc_samp := cuda.sample_top_k_p(m.act.logits, d_hist_mc, d_hist_lens_mc, c_out_tok, c_out_lp, i32(c_rows), i32(vocab_size), hist_stride_mc, batch.temperature, i32(batch.top_k), batch.top_p, batch.rep_penalty, batch.freq_penalty, batch.pres_penalty, c_seed, m.streams.compute)
						if rc_samp != 0 {
							return error('sample_top_k_p (chunked) failed: rc=${rc_samp}')
						}
					}
				}
			} else if !used_fast_sample {
				if m.act.lm_head_w != unsafe { nil } && m.act.logits_f16 != unsafe { nil } {
					lm_lin := m.lm_head_linear()
					rc_lm := m.run_linear(head_in, lm_lin, m.act.logits_f16, sample_rows, hidden_dim, vocab_size)
					if rc_lm != 0 {
						return error('lm_head linear failed: rc=${rc_lm}')
					}
					rc_cast := cuda.cast_f16_to_f32(m.act.logits_f16, m.act.logits, i32(sample_rows * vocab_size), m.streams.compute)
					if rc_cast != 0 {
						return error('cast_f16_to_f32 failed: rc=${rc_cast}')
					}
					m.tap_stage('final:logits_f16', m.act.logits_f16, sample_rows, vocab_size, false)!
					m.probe_logits(m.act.logits, i32(vocab_size))
				}
				if batch.token_bitmask.len > 0 && cuda.is_cuda_enabled() && m.act.logits != unsafe { nil } {
					bm_words := (vocab_size + 31) >> 5
					bm_rows := if bm_words > 0 { batch.token_bitmask.len / bm_words } else { 0 }
					eff_bm_rows := if bm_rows < sample_rows { bm_rows } else { sample_rows }
					if eff_bm_rows > 0 {
						bm_bytes := u64(eff_bm_rows * bm_words) * 4
						if m.d_bitmask == unsafe { nil } || m.d_bitmask_cap < bm_bytes {
							if m.d_bitmask != unsafe { nil } {
								cuda.stream_synchronize(m.streams.compute)
								cuda.free_device(voidptr(m.d_bitmask))
								m.d_bitmask = unsafe { nil }
								m.d_bitmask_cap = 0
							}
							m.d_bitmask = unsafe { &u32(m.malloc_device_reclaim(bm_bytes)!) }
							m.d_bitmask_cap = bm_bytes
						}
						m.stage_aux_h2d_async(voidptr(m.d_bitmask), batch.token_bitmask.data, bm_bytes)!
						rc_bm := cuda.apply_token_bitmask_f32(m.act.logits, m.d_bitmask, i32(vocab_size), i32(eff_bm_rows), m.streams.compute)
						if rc_bm != 0 {
							return error('apply_token_bitmask_f32 failed: rc=${rc_bm}')
						}
					}
				}
				if batch.logit_bias.len > 0 && cuda.is_cuda_enabled() && m.act.logits != unsafe { nil } {
					mut valid_n := 0
					for tok_id, bias in batch.logit_bias {
						if tok_id >= 0 && tok_id < vocab_size && bias != 0.0 {
							valid_n++
						}
					}
					if valid_n > 0 {
						if m.logit_bias_cap < valid_n {
							if m.logit_bias_ids_pinned != unsafe { nil } {
								cuda.stream_synchronize(m.streams.compute)
								cuda.free_host_pinned(m.logit_bias_ids_pinned)
								cuda.free_host_pinned(m.logit_bias_deltas_pinned)
								cuda.free_device(voidptr(m.logit_bias_d_ids))
								cuda.free_device(voidptr(m.logit_bias_d_deltas))
								m.logit_bias_ids_pinned = unsafe { nil }
								m.logit_bias_deltas_pinned = unsafe { nil }
								m.logit_bias_d_ids = unsafe { nil }
								m.logit_bias_d_deltas = unsafe { nil }
								m.logit_bias_cap = 0
							}
							new_cap := if valid_n < 256 { 256 } else { valid_n }
							m.logit_bias_ids_pinned = cuda.malloc_host_pinned(u64(new_cap) * 4)!
							m.logit_bias_deltas_pinned = cuda.malloc_host_pinned(u64(new_cap) * 4)!
							m.logit_bias_d_ids = unsafe { &i32(cuda.malloc_device(u64(new_cap) * 4)!) }
							m.logit_bias_d_deltas = unsafe { &f32(cuda.malloc_device(u64(new_cap) * 4)!) }
							m.logit_bias_cap = new_cap
						}
						mut p_ids := unsafe { &i32(m.logit_bias_ids_pinned) }
						mut p_deltas := unsafe { &f32(m.logit_bias_deltas_pinned) }
						mut bi := 0
						for tok_id, bias in batch.logit_bias {
							if tok_id >= 0 && tok_id < vocab_size && bias != 0.0 {
								unsafe {
									p_ids[bi] = i32(tok_id)
									p_deltas[bi] = bias
								}
								bi++
							}
						}
						cuda.memcpy_async(voidptr(m.logit_bias_d_ids), m.logit_bias_ids_pinned, u64(valid_n) * 4, cuda.cuda_memcpy_host_to_device, m.streams.compute)
						cuda.memcpy_async(voidptr(m.logit_bias_d_deltas), m.logit_bias_deltas_pinned, u64(valid_n) * 4, cuda.cuda_memcpy_host_to_device, m.streams.compute)
						for sr := 0; sr < sample_rows; sr++ {
							row_logits := unsafe { &f32(u64(m.act.logits) + u64(sr) * u64(vocab_size) * 4) }
							rc_lb := cuda.apply_logit_bias_f32(row_logits, m.logit_bias_d_ids, m.logit_bias_d_deltas, valid_n, vocab_size, m.streams.compute)
							if rc_lb != 0 {
								return error('apply_logit_bias_f32 failed: rc=${rc_lb}')
							}
						}
					}
				}
				if batch.row_samplers.len == sample_rows && sample_rows > 1 {
					for sr := 0; sr < sample_rows; sr++ {
						rs := batch.row_samplers[sr]
						row_logits := unsafe { &f32(u64(m.act.logits) + u64(sr) * u64(vocab_size) * 4) }
						row_out_tok := unsafe { &i32(u64(m.act.d_out_tokens) + u64(sr) * 4) }
						row_out_lp := if m.act.d_out_logprob != unsafe { nil } {
							unsafe { &f32(u64(m.act.d_out_logprob) + u64(sr) * 4) }
						} else {
							unsafe { &f32(nil) }
						}
						mut r_hist_ptr := unsafe { &i32(nil) }
						mut r_lens_ptr := unsafe { &i32(nil) }
						mut r_hist_stride := i32(0)
						r_has_pen := ((rs.rep_penalty > 0.0 && rs.rep_penalty != 1.0)
							|| rs.freq_penalty != 0.0 || rs.pres_penalty != 0.0)
							&& rs.history_tokens.len > 0 && cuda.is_cuda_enabled()
						if r_has_pen {
							h_len := if rs.history_tokens.len > 4096 { 4096 } else { rs.history_tokens.len }
							h_start := rs.history_tokens.len - h_len
							r_hist_stride = i32(h_len)
							need_h := u64(h_len) * 4
							if m.d_history == unsafe { nil } || m.d_history_cap < need_h {
								if m.d_history != unsafe { nil } {
									cuda.stream_synchronize(m.streams.compute)
									cuda.free_device(voidptr(m.d_history))
									m.d_history = unsafe { nil }
									m.d_history_cap = 0
								}
								cap_h := if need_h < u64(16384) { u64(16384) } else { need_h }
								m.d_history = unsafe { &i32(m.malloc_device_reclaim(cap_h)!) }
								m.d_history_cap = cap_h
							}
							if m.d_hist_lens == unsafe { nil } || m.d_hist_lens_cap < u64(4) {
								m.d_hist_lens = unsafe { &i32(m.malloc_device_reclaim(256)!) }
								m.d_hist_lens_cap = 256
							}
							mut h_host := []i32{len: h_len}
							for hi := 0; hi < h_len; hi++ {
								h_host[hi] = i32(rs.history_tokens[h_start + hi])
							}
							l_host := [i32(h_len)]
							m.stage_aux_h2d_async(voidptr(m.d_history), h_host.data, need_h)!
							m.stage_aux_h2d_async(voidptr(m.d_hist_lens), l_host.data, 4)!
							r_hist_ptr = m.d_history
							r_lens_ptr = m.d_hist_lens
						}
						if rs.temperature > 0.0 && rs.min_p > 0.0 {
							inv_t := if rs.temperature > 1e-6 { f32(1.0) / rs.temperature } else { f32(1.0) }
							rc_mp := cuda.min_p_filter_f32(row_logits, i32(vocab_size), 1, rs.min_p, inv_t, m.streams.compute)
							if rc_mp != 0 {
								return error('min_p_filter_f32(row=${sr}) failed: rc=${rc_mp}')
							}
						}
						r_seed := if rs.temperature <= 0.0 { u64(0) } else { rs.rng_seed }
						rc_rs := cuda.sample_top_k_p(row_logits, r_hist_ptr, r_lens_ptr, row_out_tok, row_out_lp, 1, i32(vocab_size), r_hist_stride, rs.temperature, i32(rs.top_k), rs.top_p, rs.rep_penalty, rs.freq_penalty, rs.pres_penalty, r_seed, m.streams.compute)
						if rc_rs != 0 {
							return error('sample_top_k_p(row=${sr}) failed: rc=${rc_rs}')
						}
					}
				} else {
					if batch.temperature > 0.0 && batch.min_p > 0.0 && m.act.logits != unsafe { nil } {
						inv_temp := if batch.temperature > 1e-6 { f32(1.0) / batch.temperature } else { f32(1.0) }
						rc_mp := cuda.min_p_filter_f32(m.act.logits, i32(vocab_size), i32(sample_rows), batch.min_p, inv_temp, m.streams.compute)
						if rc_mp != 0 {
							return error('min_p_filter_f32 failed: rc=${rc_mp}')
						}
					}
					mut d_hist_ptr := unsafe { &i32(nil) }
					mut d_hist_lens_ptr := unsafe { &i32(nil) }
					mut hist_stride := i32(0)
					if has_penalties && cuda.is_cuda_enabled() {
						h_len := if batch.history_tokens.len > 4096 { 4096 } else { batch.history_tokens.len }
						h_start := batch.history_tokens.len - h_len
						hist_stride = i32(h_len)
						need_hist_b := u64(sample_rows) * u64(h_len) * 4
						need_lens_b := u64(sample_rows) * 4
						if m.d_history == unsafe { nil } || m.d_history_cap < need_hist_b {
							if m.d_history != unsafe { nil } {
								cuda.stream_synchronize(m.streams.compute)
								cuda.free_device(voidptr(m.d_history))
								m.d_history = unsafe { nil }
								m.d_history_cap = 0
							}
							cap_h := if need_hist_b < u64(16384) { u64(16384) } else { need_hist_b }
							m.d_history = unsafe { &i32(m.malloc_device_reclaim(cap_h)!) }
							m.d_history_cap = cap_h
						}
						if m.d_hist_lens == unsafe { nil } || m.d_hist_lens_cap < need_lens_b {
							if m.d_hist_lens != unsafe { nil } {
								cuda.stream_synchronize(m.streams.compute)
								cuda.free_device(voidptr(m.d_hist_lens))
								m.d_hist_lens = unsafe { nil }
								m.d_hist_lens_cap = 0
							}
							cap_l := if need_lens_b < u64(256) { u64(256) } else { need_lens_b }
							m.d_hist_lens = unsafe { &i32(m.malloc_device_reclaim(cap_l)!) }
							m.d_hist_lens_cap = cap_l
						}
						mut h_host := []i32{len: sample_rows * h_len}
						mut l_host := []i32{len: sample_rows, init: i32(h_len)}
						for sr := 0; sr < sample_rows; sr++ {
							for hi := 0; hi < h_len; hi++ {
								h_host[sr * h_len + hi] = i32(batch.history_tokens[h_start + hi])
							}
						}
						m.stage_aux_h2d_async(voidptr(m.d_history), h_host.data, need_hist_b)!
						m.stage_aux_h2d_async(voidptr(m.d_hist_lens), l_host.data, need_lens_b)!
						d_hist_ptr = m.d_history
						d_hist_lens_ptr = m.d_hist_lens
					}
					eff_seed := if batch.temperature <= 0.0 { u64(0) } else { batch.rng_seed }
					want_leviathan := !batch.is_prefill && bsz == 1 && batch.temperature > 0.0
						&& batch.verify_draft_tokens.len > 0
						&& sample_rows == batch.verify_draft_tokens.len + 1
						&& !has_penalties && cuda.is_cuda_enabled()
					if want_leviathan {
						d_len := batch.verify_draft_tokens.len
						lev_step_cap := 32
						need_lev_buf := if d_len < lev_step_cap { d_len } else { lev_step_cap }
						if m.d_lev_draft == unsafe { nil } || m.lev_draft_cap < need_lev_buf {
							if m.d_lev_draft != unsafe { nil } {
								cuda.stream_synchronize(m.streams.compute)
								cuda.free_device(voidptr(m.d_lev_draft))
								m.d_lev_draft = unsafe { nil }
							}
							cap_d := if need_lev_buf < 32 { 32 } else { need_lev_buf }
							m.d_lev_draft = unsafe { &i32(m.malloc_device_reclaim(u64(cap_d) * 4)!) }
							m.lev_draft_cap = cap_d
						}
						if m.d_lev_acc == unsafe { nil } {
							m.d_lev_acc = unsafe { &i32(m.malloc_device_reclaim(16)!) }
						}
						if batch.top_k > 0 || (batch.top_p > 0.0 && batch.top_p < 1.0) {
							rc_tkp := cuda.top_k_p_filter_f32(m.act.logits, i32(vocab_size), i32(sample_rows), batch.temperature, i32(batch.top_k), batch.top_p, m.streams.compute)
							if rc_tkp != 0 {
								return error('top_k_p_filter_f32 failed: rc=${rc_tkp}')
							}
						}
						mut acc_n := 0
						mut lev_off := 0
						for lev_off < d_len {
							c_dlen := if d_len - lev_off < lev_step_cap { d_len - lev_off } else { lev_step_cap }
							row_logits := unsafe { &f32(u64(m.act.logits) + u64(lev_off) * u64(vocab_size) * 4) }
							draft_src := unsafe { voidptr(&batch.verify_draft_tokens[lev_off]) }
							m.stage_aux_h2d_async(voidptr(m.d_lev_draft), draft_src, u64(c_dlen) * 4)!
							step_seed := if lev_off == 0 { eff_seed } else { eff_seed ^ u64(lev_off) }
							rc_lv := cuda.spec_leviathan_accept_f32(m.d_lev_acc, row_logits, m.d_lev_draft, i32(c_dlen), i32(vocab_size), batch.temperature, step_seed, m.streams.compute)
							if rc_lv != 0 {
								return error('spec_leviathan_accept_f32 failed: rc=${rc_lv}')
							}
							mut acc_host := i32(0)
							cuda.memcpy_async(voidptr(&acc_host), voidptr(m.d_lev_acc), 4, cuda.cuda_memcpy_device_to_host, m.streams.compute)
							cuda.stream_synchronize(m.streams.compute)
							m.mark_compute_stream_synced()
							mut step_acc := int(acc_host)
							if step_acc < 0 {
								step_acc = 0
							} else if step_acc > c_dlen {
								step_acc = c_dlen
							}
							acc_n += step_acc
							if step_acc < c_dlen {
								break
							}
							lev_off += c_dlen
						}
						bonus_logits := unsafe { &f32(u64(m.act.logits) + u64(acc_n) * u64(vocab_size) * 4) }
						bonus_seed := eff_seed ^ u64(0x9E3779B97F4A7C15)
						rc_bs := cuda.sample_top_k_p(bonus_logits, unsafe { nil }, unsafe { nil }, m.act.d_out_tokens, m.act.d_out_logprob, 1, i32(vocab_size), 0, batch.temperature, 0, f32(1.0), f32(1.0), f32(0.0), f32(0.0), bonus_seed, m.streams.compute)
						if rc_bs != 0 {
							return error('sample_top_k_p(leviathan_bonus) failed: rc=${rc_bs}')
						}
						if !is_dense_arch && m.act.normed != unsafe { nil } && m.act.hidden != unsafe { nil } {
							acc_normed := unsafe { voidptr(u64(m.act.normed) + u64(acc_n) * u64(hidden_dim) * 2) }
							cuda.memcpy_async(m.act.hidden, acc_normed, u64(hidden_dim) * 2, cuda.cuda_memcpy_device_to_device, m.streams.compute)
						}
						leviathan_used = true
						leviathan_accepted = acc_n
					} else {
						rc_samp := cuda.sample_top_k_p(m.act.logits, d_hist_ptr, d_hist_lens_ptr, m.act.d_out_tokens, m.act.d_out_logprob, i32(sample_rows), i32(vocab_size), hist_stride, batch.temperature, i32(batch.top_k), batch.top_p, batch.rep_penalty, batch.freq_penalty, batch.pres_penalty, eff_seed, m.streams.compute)
						if rc_samp != 0 {
							return error('sample_top_k_p failed: rc=${rc_samp}')
						}
					}
				}
			}
		} else if !m.logit_probe_done && !m.act.lm_head_exl3 {
			m.probe_logits(m.act.logits, i32(vocab_size))
		}
		d2h_bytes := u64(sample_rows) * 8
		copy_logprob := !full_graph_executed && !used_fast_sample && m.act.d_out_logprob != unsafe { nil }
		if d2h_bytes > 0 && cuda.is_cuda_enabled() {
			if m.sample_out_pinned == unsafe { nil } || m.sample_out_cap < d2h_bytes {
				if m.sample_out_pinned != unsafe { nil } {
					cuda.stream_synchronize(m.streams.compute)
					cuda.free_host_pinned(m.sample_out_pinned)
				}
				cap_b := if d2h_bytes < u64(64) { u64(64) } else { d2h_bytes }
				m.sample_out_pinned = cuda.malloc_host_pinned(cap_b)!
				m.sample_out_cap = cap_b
			}
			tok_dst := m.sample_out_pinned
			lp_dst := unsafe { voidptr(u64(m.sample_out_pinned) + u64(sample_rows) * 4) }
			cuda.memcpy_async(tok_dst, m.act.d_out_tokens, u64(sample_rows) * 4, cuda.cuda_memcpy_device_to_host, m.streams.compute)
			if copy_logprob {
				cuda.memcpy_async(lp_dst, m.act.d_out_logprob, u64(sample_rows) * 4, cuda.cuda_memcpy_device_to_host, m.streams.compute)
			}
			want_cands := batch.candidate_token_ids.len > 0 && m.act.logits_f16 != unsafe { nil } && vocab_size > 0
			is_multi_cand := rows == bsz && bsz > 1
			n_cand_rows := if is_multi_cand { sample_rows } else { 1 }
			mut cand_host_f16 := []u16{}
			if want_cands {
				src_row_start := if is_multi_cand { 0 } else { sample_rows - 1 }
				n_f16 := n_cand_rows * vocab_size
				cand_host_f16 = []u16{len: n_f16}
				src_ptr := unsafe { voidptr(u64(m.act.logits_f16) + u64(src_row_start) * u64(vocab_size) * 2) }
				cuda.memcpy_async(cand_host_f16.data, src_ptr, u64(n_f16) * 2, cuda.cuda_memcpy_device_to_host, m.streams.compute)
			}
			cuda.stream_synchronize(m.streams.compute)
			m.mark_compute_stream_synced()
			// Compute waited on dma via record_dma_wait_compute, so prior PLE DMA is complete.
			m.ple_state.ple_dma_in_flight = false
			pinned_toks := unsafe { &i32(tok_dst) }
			pinned_lps := unsafe { &f32(lp_dst) }
			if leviathan_used {
				leviathan_bonus = unsafe { pinned_toks[0] }
				for si := 0; si < leviathan_accepted && si < batch.verify_draft_tokens.len && si < out_toks.len; si++ {
					out_toks[si] = batch.verify_draft_tokens[si]
				}
				if leviathan_accepted < out_toks.len {
					out_toks[leviathan_accepted] = leviathan_bonus
				}
				if copy_logprob && leviathan_accepted < out_lps.len {
					out_lps[leviathan_accepted] = unsafe { pinned_lps[0] }
				}
			} else {
				for si := 0; si < sample_rows; si++ {
					out_toks[si] = unsafe { pinned_toks[si] }
					if copy_logprob {
						out_lps[si] = unsafe { pinned_lps[si] }
					}
				}
			}
			if want_cands {
				out_batch_cand_logits = [][]f32{cap: n_cand_rows}
				for r := 0; r < n_cand_rows; r++ {
					row_off := r * vocab_size
					mut row_vals := []f32{len: batch.candidate_token_ids.len}
					for ci, tid in batch.candidate_token_ids {
						idx := int(tid)
						if idx >= 0 && idx < vocab_size {
							row_vals[ci] = f16_u16_to_f32(cand_host_f16[row_off + idx])
						} else {
							row_vals[ci] = f32(-1e30)
						}
					}
					out_batch_cand_logits << row_vals
				}
				if out_batch_cand_logits.len > 0 {
					out_cand_logits = out_batch_cand_logits[0].clone()
					if m.cfg.cjk_head_block && out_cand_logits.len > 0 {
						_ = apply_cached_cjk_head_block(mut out_cand_logits)
					}
				}
			}
		} else {
			m.streams.dma_d2h_sync(out_toks.data, m.act.d_out_tokens, u64(sample_rows) * 4)
			if copy_logprob {
				m.streams.dma_d2h_sync(out_lps.data, m.act.d_out_logprob, u64(sample_rows) * 4)
			}
			if batch.candidate_token_ids.len > 0 && m.act.logits_f16 != unsafe { nil } && vocab_size > 0 {
				is_multi_cand := rows == bsz && bsz > 1
				n_cand_rows := if is_multi_cand { sample_rows } else { 1 }
				src_row_start := if is_multi_cand { 0 } else { sample_rows - 1 }
				n_f16 := n_cand_rows * vocab_size
				mut cand_host_f16 := []u16{len: n_f16}
				src_ptr := unsafe { voidptr(u64(m.act.logits_f16) + u64(src_row_start) * u64(vocab_size) * 2) }
				m.streams.dma_d2h_sync(cand_host_f16.data, src_ptr, u64(n_f16) * 2)
				out_batch_cand_logits = [][]f32{cap: n_cand_rows}
				for r := 0; r < n_cand_rows; r++ {
					row_off := r * vocab_size
					mut row_vals := []f32{len: batch.candidate_token_ids.len}
					for ci, tid in batch.candidate_token_ids {
						idx := int(tid)
						if idx >= 0 && idx < vocab_size {
							row_vals[ci] = f16_u16_to_f32(cand_host_f16[row_off + idx])
						} else {
							row_vals[ci] = f32(-1e30)
						}
					}
					out_batch_cand_logits << row_vals
				}
				if out_batch_cand_logits.len > 0 {
					out_cand_logits = out_batch_cand_logits[0].clone()
					if m.cfg.cjk_head_block && out_cand_logits.len > 0 {
						_ = apply_cached_cjk_head_block(mut out_cand_logits)
					}
				}
			}
		}
		if m.prof.active {
			m.prof.lm_head_us += m.prof_mark() - t_lm0
		}
		if !batch.dry_run && m.cfg.draft_lm_32k_enabled && m.mtp_head.active && bsz == 1 {
			for ot in out_toks {
				if ot >= 32768 {
					m.record_slot_supp_tokens(int(slot0), [u32(ot)])
				}
			}
		}
	}

	if m.prof.active {
		if rows > 1 {
			delta := StageProfiler{
				ple_us:           m.prof.ple_us - prof_pre.ple_us
				gr_mix_us:        m.prof.gr_mix_us - prof_pre.gr_mix_us
				gdn_proj_us:      m.prof.gdn_proj_us - prof_pre.gdn_proj_us
				gdn_recur_us:     m.prof.gdn_recur_us - prof_pre.gdn_recur_us
				qsa_proj_us:      m.prof.qsa_proj_us - prof_pre.qsa_proj_us
				qsa_attn_us:      m.prof.qsa_attn_us - prof_pre.qsa_attn_us
				moe_route_us:     m.prof.moe_route_us - prof_pre.moe_route_us
				moe_experts_us:   m.prof.moe_experts_us - prof_pre.moe_experts_us
				shared_expert_us: m.prof.shared_expert_us - prof_pre.shared_expert_us
				lm_head_us:       m.prof.lm_head_us - prof_pre.lm_head_us
			}
			m.prof = prof_pre
			m.prof.last_breakdown = delta.to_breakdown(1000.0)
			eprintln(delta.format_line('prefill rows=${rows}', 1000.0))
		} else {
			m.prof.decode_steps++
			rem := m.prof.decode_steps % 64
			win := if rem == 0 { 64 } else { rem }
			m.prof.last_breakdown = m.prof.to_breakdown(f64(win) * 1000.0)
			if rem == 0 {
				eprintln(m.prof.format_line('decode steps=${m.prof.decode_steps} (avg/64)', 64000.0))
				m.prof.ple_us = 0
				m.prof.gr_mix_us = 0
				m.prof.gdn_proj_us = 0
				m.prof.gdn_recur_us = 0
				m.prof.qsa_proj_us = 0
				m.prof.qsa_attn_us = 0
				m.prof.moe_route_us = 0
				m.prof.moe_experts_us = 0
				m.prof.shared_expert_us = 0
				m.prof.lm_head_us = 0
			}
		}
	}

	mut ple_hits := u64(0)
	mut ple_reads := u64(0)
	if ple := m.ple {
		ple_hits = ple.hot_hits
		ple_reads = ple.disk_reads
	}

	return ForwardResult{
		next_tokens:            out_toks
		logprobs:               out_lps
		candidate_logits:       out_cand_logits
		batch_candidate_logits: out_batch_cand_logits
		leviathan_used:         leviathan_used
		leviathan_accepted:     leviathan_accepted
		leviathan_bonus:        leviathan_bonus
		layers_executed:        m.layers.len * passes
		gdn_steps:       total_gdn
		qsa_steps:       total_qsa
		moe_steps:       total_moe
		gr_mix_steps:    total_gr
		loop_passes_run: passes
		graph_bucket:    bucket
		graph_replayed:  replayed
		ple_hits:        ple_hits
		ple_reads:       ple_reads
		trace_ops:       trace
	}
}

pub fn compute_mrope_sections(rotary_dim int) (int, int, int) {
	half_rot := rotary_dim / 2
	sec_t := (half_rot + 2) / 3
	sec_h := (half_rot + 1) / 3
	sec_w := half_rot - sec_t - sec_h
	return sec_t, sec_h, sec_w
}

pub fn compute_mrope_3d_positions(rows int, positions []i32, image_spans []ImageEmbedSpan) ([]i32, []i32, []i32, int) {
	batch_start_pos := if positions.len > 0 { int(positions[0]) } else { 0 }
	mut sorted_spans := image_spans.clone()
	sorted_spans.sort(a.start_pos < b.start_pos)
	mut pos_t := []i32{len: rows}
	mut pos_h := []i32{len: rows}
	mut pos_w := []i32{len: rows}
	for r := 0; r < rows; r++ {
		abs_p := if r < positions.len { int(positions[r]) } else { batch_start_pos + r }
		mut delta := 0
		mut in_span := false
		for span in sorted_spans {
			gt := if span.grid_t > 0 { span.grid_t } else { 1 }
			gh := if span.grid_h > 0 { span.grid_h } else { 1 }
			gw := if span.grid_w > 0 { span.grid_w } else { 1 }
			span_end := span.start_pos + span.num_tokens
			if abs_p < span.start_pos {
				break
			}
			if abs_p < span_end {
				base_p := span.start_pos + delta
				idx := abs_p - span.start_pos
				hw := gh * gw
				t_idx := idx / hw
				rem := idx % hw
				h_idx := rem / gw
				w_idx := rem % gw
				pos_t[r] = i32(base_p + t_idx)
				pos_h[r] = i32(base_p + h_idx)
				pos_w[r] = i32(base_p + w_idx)
				in_span = true
				break
			}
			max_dim := if gt >= gh && gt >= gw {
				gt
			} else if gh >= gw {
				gh
			} else {
				gw
			}
			delta += max_dim - span.num_tokens
		}
		if !in_span {
			adj_p := if abs_p + delta >= 0 { abs_p + delta } else { 0 }
			pos_t[r] = i32(adj_p)
			pos_h[r] = i32(adj_p)
			pos_w[r] = i32(adj_p)
		}
	}
	mut total_delta := 0
	for span in sorted_spans {
		gt := if span.grid_t > 0 { span.grid_t } else { 1 }
		gh := if span.grid_h > 0 { span.grid_h } else { 1 }
		gw := if span.grid_w > 0 { span.grid_w } else { 1 }
		max_dim := if gt >= gh && gt >= gw {
			gt
		} else if gh >= gw {
			gh
		} else {
			gw
		}
		total_delta += max_dim - span.num_tokens
	}
	return pos_t, pos_h, pos_w, total_delta
}

fn (mut m Qwen4ExpModel) prepare_mrope_3d_positions(batch ForwardBatch, rows int) ! {
	if batch.image_spans.len == 0 || rows <= 0 || batch.dry_run {
		m.kv_bufs.mrope_active = false
		return
	}
	pos_t, pos_h, pos_w, _ := compute_mrope_3d_positions(rows, batch.positions, batch.image_spans)
	need_bytes := u64(rows) * 4
	if m.kv_bufs.mrope_pos_t == unsafe { nil } || m.kv_bufs.mrope_cap < need_bytes {
		if m.kv_bufs.mrope_pos_t != unsafe { nil } {
			cuda.stream_synchronize(m.streams.compute)
			m.graph_runner.invalidate_captured()
			cuda.free_device(voidptr(m.kv_bufs.mrope_pos_t))
		}
		if m.kv_bufs.mrope_pos_h != unsafe { nil } {
			cuda.free_device(voidptr(m.kv_bufs.mrope_pos_h))
		}
		if m.kv_bufs.mrope_pos_w != unsafe { nil } {
			cuda.free_device(voidptr(m.kv_bufs.mrope_pos_w))
		}
		m.kv_bufs.mrope_pos_t = unsafe { &i32(cuda.malloc_device(need_bytes)!) }
		m.kv_bufs.mrope_pos_h = unsafe { &i32(cuda.malloc_device(need_bytes)!) }
		m.kv_bufs.mrope_pos_w = unsafe { &i32(cuda.malloc_device(need_bytes)!) }
		m.kv_bufs.mrope_cap = need_bytes
	}
	cuda.memcpy_async(voidptr(m.kv_bufs.mrope_pos_t), pos_t.data, need_bytes, cuda.cuda_memcpy_host_to_device, m.streams.compute)
	cuda.memcpy_async(voidptr(m.kv_bufs.mrope_pos_h), pos_h.data, need_bytes, cuda.cuda_memcpy_host_to_device, m.streams.compute)
	cuda.memcpy_async(voidptr(m.kv_bufs.mrope_pos_w), pos_w.data, need_bytes, cuda.cuda_memcpy_host_to_device, m.streams.compute)
	m.kv_bufs.mrope_active = true
}

fn (m &Qwen4ExpModel) apply_mrope_3d_f16(rows int, num_q_heads int, num_kv_heads int, head_dim int, rotary_dim int, theta f32, orig_max int) int {
	sec_t, sec_h, sec_w := compute_mrope_sections(rotary_dim)
	return cuda.rope_mrope_3d_yarn_f16(m.act.q_buf, m.act.k_buf, m.kv_bufs.mrope_pos_t,
		m.kv_bufs.mrope_pos_h, m.kv_bufs.mrope_pos_w, rows, num_q_heads, num_kv_heads, head_dim,
		rotary_dim, sec_t, sec_h, sec_w, theta, m.yarn_fac, 1.0, 32.0, 1.0, orig_max, m.streams.compute)
}
