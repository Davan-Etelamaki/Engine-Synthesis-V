module qwen4

import cuda
import loader.ple as loader_ple
import model.qwen4.infra
import sys

struct PleStageOut {
	ple_emb                 []f32
	ple_dim_cur             int
	ple_cast_deferred       bool
	ple_gpu_gather_deferred bool
}

fn (mut m Qwen4ExpModel) ensure_ple_slot_hist(sid int, ctx int, eos_id i64) {
	if sid !in m.ple_state.slot_id_hist || m.ple_state.slot_id_hist[sid].len != ctx {
		m.ple_state.slot_id_hist[sid] = []i64{len: ctx, init: eos_id}
	}
}

fn (mut m Qwen4ExpModel) stage_ple_for_step(batch &infra.ForwardBatch, bsz int, rows int, hidden_dim int, hc_mult int, passes int, slot0 int, skip_lm_head bool) !PleStageOut {
	mut ple_emb := []f32{}
	mut ple_dim_cur := 0
	mut ple_cast_deferred := false
	mut ple_gpu_gather_deferred := false
	if mut ple := m.ple {
		if ple.metadata_loaded {
			ctx := ple.ngram_size - 1
			mm_tok := i64(m.manifest.cfg.image_token_id)
			ple_dim := ple.num_heads * ple.head_dim
			ple_dim_cur = ple_dim
			m.sync_to_arenas()
			m.arenas.ensure_optional_host_uva_caches()!
			m.sync_from_arenas()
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
						m.graph_runner.invalidate_captured()
						cuda.free_device(m.ple_state.emb_f16_dev)
						m.ple_state.emb_f16_dev = unsafe { nil }
						m.ple_state.emb_f16_cap = 0
					}
					new_emb_f16 := m.arenas.malloc_device_reclaim(alloc_emb)!
					m.ple_state.emb_f16_dev = new_emb_f16
					m.ple_state.emb_f16_cap = alloc_emb
				}
				if m.ple_state.conv_state_dev == unsafe { nil } {
					dilation := if m.manifest.cfg.ngram_size > 0 {
						m.manifest.cfg.ngram_size
					} else {
						3
					}
					k_sz := if m.manifest.cfg.ple_conv_kernel_size > 0 {
						m.manifest.cfg.ple_conv_kernel_size
					} else {
						4
					}
					win := if k_sz > 1 { (k_sz - 1) * dilation } else { 0 }
					max_slots := if m.cfg.max_batch_size > 0 { m.cfg.max_batch_size } else { 1 }
					if win > 0 {
						cs_bytes := u64(max_slots) * u64(win) * u64(hc_mult * hidden_dim) * 4
						m.ple_state.conv_state_dev = unsafe { &f32(m.arenas.malloc_device_reclaim(cs_bytes)!) }
						m.ple_state.conv_state_slots = max_slots
						cuda.memset_async(voidptr(m.ple_state.conv_state_dev), 0, cs_bytes, m.streams.compute)
					}
				}
				if m.arenas.ple_gather_cfg.gpu_vram_gib == 0 && cuda.is_cuda_enabled() {
					fb_p, tb_p := cuda.mem_info_bytes() or { u64(0), u64(0) }
					m.arenas.ple_gather_cfg = infra.plan_ple_gather(int(tb_p / (u64(1024) * 1024 * 1024)), need_emb, fb_p)
				}
				need_host_pair := need_emb * 2
				if m.ple_state.ple_host_pinned == unsafe { nil } || m.ple_state.ple_host_cap < need_host_pair {
					if m.ple_state.ple_host_pinned != unsafe { nil } {
						cuda.stream_synchronize(m.streams.dma)
						cuda.stream_synchronize(m.streams.compute)
						m.ple_state.ple_dma_slot_in_flight[0] = false
						m.ple_state.ple_dma_slot_in_flight[1] = false
						m.ple_state.ple_dma_in_flight = false
						m.ple_state.ple_dma_next_slot = 0
						cuda.free_host_pinned(m.ple_state.ple_host_pinned)
						m.ple_state.ple_host_pinned = unsafe { nil }
						m.ple_state.ple_host_cap = 0
					}
					hcap_b := alloc_emb * 2
					new_pinned := cuda.malloc_host_pinned(hcap_b)!
					m.ple_state.ple_host_pinned = new_pinned
					m.ple_state.ple_host_cap = hcap_b
				}
				ple_host_slot = m.ple_state.ple_host_pinned
			} else {
				ple_emb = []f32{len: rows * ple_dim}
			}
			m.ple_state.scratch_row_ids.clear()
			mut all_row_ids := []i64{}
			use_gpu_ple_gather := use_gpu_direct && !batch.is_prefill && rows == bsz
				&& batch.image_spans.len == 0 && !batch.dry_run && passes == 1
				&& m.ple_state.gpu_table_ready && m.ple_state.table_bf16_dev != unsafe { nil }
				&& m.ple_state.d_slot_tok_hist != unsafe { nil } && m.kv_bufs.d_slots != unsafe { nil }
				&& m.ple_state.d_head_offsets != unsafe { nil }
				&& m.ple_state.d_head_vocab_sizes != unsafe { nil }
				&& m.ple_state.d_layer_multipliers != unsafe { nil }
			if use_gpu_ple_gather {
				// Mirror host slot_id_hist in 2 integer ops per lane; GPU kernel gathers BF16->FP16
				// and shifts d_slot_tok_hist in-place inside the captured CUDA graph. Row IDs are
				// computed from the same pre-shift history so the VRAM-hot promotion below records
				// the real device-resident rows on this primary decode path too.
				for _ in 0 .. rows * ple.num_heads {
					m.ple_state.scratch_row_ids << 0
				}
				if rows > 1 && batch.slot_ids.len != rows {
					// Mirror the scalar else branch: one slot0 history plus the whole batch token
					// sequence, producing rows*num_heads row IDs.
					if ctx > 0 && (slot0 !in m.ple_state.slot_id_hist || m.ple_state.slot_id_hist[slot0].len != ctx) {
						m.ple_state.slot_id_hist[slot0] = []i64{len: ctx, init: ple.eos_token_id}
					}
					m.ple_state.scratch_hist.clear()
					if ctx > 0 {
						for c := 0; c < ctx; c++ {
							m.ple_state.scratch_hist << m.ple_state.slot_id_hist[slot0][c]
						}
					}
					for tok in batch.token_ids {
						m.ple_state.scratch_hist << if tok >= 10_000_000 {
							mm_tok
						} else {
							i64(tok)
						}
					}
					row_ids := ple.compute_ngram_row_ids(m.ple_state.scratch_hist)
					for k := 0; k < rows * ple.num_heads && k < row_ids.len; k++ {
						m.ple_state.scratch_row_ids[k] = row_ids[k]
					}
					if ctx > 0 {
						for c := 0; c < ctx; c++ {
							m.ple_state.slot_id_hist[slot0][c] = m.ple_state.scratch_hist[rows + c]
						}
					}
				} else {
					for t := 0; t < rows; t++ {
						sid := if t < batch.slot_ids.len { int(batch.slot_ids[t]) } else { slot0 }
						tok := batch.token_ids[t]
						tok_id := if tok >= 10_000_000 {
							mm_tok
						} else {
							i64(tok)
						}
						if ctx > 0 {
							m.ensure_ple_slot_hist(sid, ctx, ple.eos_token_id)
							m.ple_state.scratch_hist.clear()
							for c := 0; c < ctx; c++ {
								m.ple_state.scratch_hist << m.ple_state.slot_id_hist[sid][c]
							}
							m.ple_state.scratch_hist << tok_id
							row_ids := ple.compute_ngram_row_ids(m.ple_state.scratch_hist)
							for h := 0; h < ple.num_heads && h < row_ids.len; h++ {
								m.ple_state.scratch_row_ids[t * ple.num_heads + h] = row_ids[h]
							}
							for c := 0; c < ctx - 1; c++ {
								m.ple_state.slot_id_hist[sid][c] = m.ple_state.slot_id_hist[sid][c + 1]
							}
							m.ple_state.slot_id_hist[sid][ctx - 1] = tok_id
						} else {
							m.ple_state.scratch_hist.clear()
							m.ple_state.scratch_hist << tok_id
							row_ids := ple.compute_ngram_row_ids(m.ple_state.scratch_hist)
							for h := 0; h < ple.num_heads && h < row_ids.len; h++ {
								m.ple_state.scratch_row_ids[t * ple.num_heads + h] = row_ids[h]
							}
						}
					}
				}
				all_row_ids = m.ple_state.scratch_row_ids
				ple_gpu_gather_deferred = true
			} else {
				is_tree_ple := !batch.is_prefill && bsz == 1 && batch.tree_parent_idx.len == rows && rows > 1 && rows <= 16
				if is_tree_ple {
					m.ple_state.last_tree_toks = batch.token_ids.clone()
					for _ in 0 .. rows * ple.num_heads {
						m.ple_state.scratch_row_ids << 0
					}
					has_prev := slot0 in m.ple_state.slot_id_hist
					for r := 0; r < rows; r++ {
						m.ple_state.scratch_hist.clear()
						for _ in 0 .. ctx + 1 {
							m.ple_state.scratch_hist << 0
						}
						tok_r := batch.token_ids[r]
						m.ple_state.scratch_hist[ctx] = if tok_r >= 10_000_000 {
							mm_tok
						} else {
							i64(tok_r)
						}
						mut cur_p := int(batch.tree_parent_idx[r])
						mut pre_off := 0
						for k := ctx - 1; k >= 0; k-- {
							if cur_p >= 0 && cur_p < rows {
								ptok := batch.token_ids[cur_p]
								m.ple_state.scratch_hist[k] = if ptok >= 10_000_000 {
									mm_tok
								} else {
									i64(ptok)
								}
								cur_p = int(batch.tree_parent_idx[cur_p])
							} else {
								if has_prev {
									pre_idx := m.ple_state.slot_id_hist[slot0].len - 1 - pre_off
									m.ple_state.scratch_hist[k] = if pre_idx >= 0 && pre_idx < m.ple_state.slot_id_hist[slot0].len {
										m.ple_state.slot_id_hist[slot0][pre_idx]
									} else {
										ple.eos_token_id
									}
								} else {
									m.ple_state.scratch_hist[k] = ple.eos_token_id
								}
								pre_off++
							}
						}
						row_ids := ple.compute_ngram_row_ids(m.ple_state.scratch_hist)
						for h := 0; h < ple.num_heads && h < row_ids.len; h++ {
							m.ple_state.scratch_row_ids[r * ple.num_heads + h] = row_ids[h]
						}
					}
					all_row_ids = m.ple_state.scratch_row_ids
				} else if batch.slot_ids.len == rows && rows > 1 {
					for _ in 0 .. rows * ple.num_heads {
						m.ple_state.scratch_row_ids << 0
					}
					for t := 0; t < rows; t++ {
						sid := int(batch.slot_ids[t])
						if ctx > 0 {
							m.ensure_ple_slot_hist(sid, ctx, ple.eos_token_id)
						}
						m.ple_state.scratch_hist.clear()
						for c := 0; c < ctx; c++ {
							m.ple_state.scratch_hist << m.ple_state.slot_id_hist[sid][c]
						}
						tok := batch.token_ids[t]
						m.ple_state.scratch_hist << if tok >= 10_000_000 {
							mm_tok
						} else {
							i64(tok)
						}
						row_ids := ple.compute_ngram_row_ids(m.ple_state.scratch_hist)
						for h := 0; h < ple.num_heads && h < row_ids.len; h++ {
							m.ple_state.scratch_row_ids[t * ple.num_heads + h] = row_ids[h]
						}
						if ctx > 0 {
							for c := 0; c < ctx; c++ {
								m.ple_state.slot_id_hist[sid][c] = m.ple_state.scratch_hist[1 + c]
							}
							m.slot_bank.sync_ple_slot_hist_to_gpu(sid)
						}
					}
					all_row_ids = m.ple_state.scratch_row_ids
				} else if bsz > 1 && batch.slot_ids.len == bsz && batch.extra_tokens > 1
					&& rows == bsz * batch.extra_tokens {
					stride := batch.extra_tokens
					for _ in 0 .. rows * ple.num_heads {
						m.ple_state.scratch_row_ids << 0
					}
					for b := 0; b < bsz; b++ {
						sid := int(batch.slot_ids[b])
						if ctx > 0 {
							m.ensure_ple_slot_hist(sid, ctx, ple.eos_token_id)
						}
						m.ple_state.scratch_hist.clear()
						for c := 0; c < ctx; c++ {
							m.ple_state.scratch_hist << m.ple_state.slot_id_hist[sid][c]
						}
						for j := 0; j < stride; j++ {
							tok := batch.token_ids[b * stride + j]
							m.ple_state.scratch_hist << if tok >= 10_000_000 {
								mm_tok
							} else {
								i64(tok)
							}
						}
						lane_ids := ple.compute_ngram_row_ids(m.ple_state.scratch_hist)
						base := b * stride * ple.num_heads
						for k := 0; k < stride * ple.num_heads && k < lane_ids.len; k++ {
							m.ple_state.scratch_row_ids[base + k] = lane_ids[k]
						}
						if ctx > 0 {
							for c := 0; c < ctx; c++ {
								m.ple_state.slot_id_hist[sid][c] = m.ple_state.scratch_hist[stride + c]
							}
							m.slot_bank.sync_ple_slot_hist_to_gpu(sid)
						}
					}
					all_row_ids = m.ple_state.scratch_row_ids
				} else {
					if ctx > 0 && (slot0 !in m.ple_state.slot_id_hist || m.ple_state.slot_id_hist[slot0].len != ctx) {
						m.ple_state.slot_id_hist[slot0] = []i64{len: ctx, init: ple.eos_token_id}
					}
					m.ple_state.scratch_hist.clear()
					for c := 0; c < ctx; c++ {
						m.ple_state.scratch_hist << m.ple_state.slot_id_hist[slot0][c]
					}
					for tok in batch.token_ids {
						m.ple_state.scratch_hist << if tok >= 10_000_000 {
							mm_tok
						} else {
							i64(tok)
						}
					}
					all_row_ids = ple.compute_ngram_row_ids(m.ple_state.scratch_hist)
					if ctx > 0 {
						for c := 0; c < ctx; c++ {
							m.ple_state.slot_id_hist[slot0][c] = m.ple_state.scratch_hist[rows + c]
						}
						m.slot_bank.sync_ple_slot_hist_to_gpu(slot0)
					}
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
			// Record the real device-resident PLE rows touched by this step so the
			// table's VRAM-hot map tracks resident rows (used by fetch/shard paths).
			if use_gpu_direct && m.ple_state.gpu_table_ready && m.ple_state.table_bf16_dev != unsafe { nil }
				&& all_row_ids.len >= rows * ple.num_heads && ple.head_dim > 0 && ple.total_rows > 0 {
				row_bytes := ple.head_dim * 2
				for gid in all_row_ids {
					if gid >= 0 && gid < i64(ple.total_rows) {
						row_ptr := unsafe { voidptr(u64(m.ple_state.table_bf16_dev) + u64(gid) * u64(row_bytes)) }
						ple.promote_to_vram_hot(u32(gid), row_ptr)
					}
				}
			}
			mut raw_bf16_staged := false
			mut ple_dma_slot := 0
			if use_gpu_direct {
				need_emb := u64(rows) * u64(ple_dim) * 2
				half_cap := m.ple_state.ple_host_cap / 2
				if !skip_lm_head && need_emb <= half_cap {
					ple_dma_slot = m.ple_state.ple_dma_next_slot & 1
					if m.ple_state.ple_dma_slot_in_flight[ple_dma_slot] {
						if m.ple_state.ple_dma_slot_ev[ple_dma_slot] != unsafe { nil } {
							rc_evs := cuda.event_synchronize(m.ple_state.ple_dma_slot_ev[ple_dma_slot])
							if rc_evs != 0 {
								return error('qwen4_forward_ple.v: event_synchronize(ple_dma_slot_ev[${ple_dma_slot}]) failed: rc=${rc_evs}')
							}
						} else {
							cuda.stream_synchronize(m.streams.dma)
						}
						m.ple_state.ple_dma_slot_in_flight[ple_dma_slot] = false
						m.ple_state.ple_dma_in_flight = m.ple_state.ple_dma_slot_in_flight[0] || m.ple_state.ple_dma_slot_in_flight[1]
					}
					ple_host_slot = if ple_dma_slot == 0 {
						m.ple_state.ple_host_pinned
					} else {
						unsafe { voidptr(u64(m.ple_state.ple_host_pinned) + half_cap) }
					}
				} else {
					if m.ple_state.ple_dma_slot_in_flight[0] || m.ple_state.ple_dma_slot_in_flight[1] || m.ple_state.ple_dma_in_flight {
						cuda.stream_synchronize(m.streams.dma)
						m.ple_state.ple_dma_slot_in_flight[0] = false
						m.ple_state.ple_dma_slot_in_flight[1] = false
						m.ple_state.ple_dma_in_flight = false
					}
					ple_dma_slot = 0
					ple_host_slot = m.ple_state.ple_host_pinned
				}
			}
			if use_gpu_direct && ple.file_open && ple.raw_bf16 && all_row_ids.len >= rows * ple.num_heads && ple_dim > 0 {
				need_emb := u64(rows) * u64(ple_dim) * 2
				if m.ple_state.emb_bf16_dev == unsafe { nil } || m.ple_state.emb_bf16_cap < need_emb {
					if m.ple_state.emb_bf16_dev != unsafe { nil } {
						cuda.stream_synchronize(m.streams.dma)
						cuda.stream_synchronize(m.streams.compute)
						m.ple_state.ple_dma_slot_in_flight[0] = false
						m.ple_state.ple_dma_slot_in_flight[1] = false
						m.ple_state.ple_dma_in_flight = false
						m.graph_runner.invalidate_captured()
						cuda.free_device(m.ple_state.emb_bf16_dev)
						m.ple_state.emb_bf16_dev = unsafe { nil }
						m.ple_state.emb_bf16_cap = 0
					}
					cap_b := if need_emb < min_ple_bytes {
						min_ple_bytes
					} else if need_emb < u64(64 * 1024) {
						u64(64 * 1024)
					} else {
						need_emb
					}
					new_emb_bf16 := m.arenas.malloc_device_reclaim(cap_b)!
					m.ple_state.emb_bf16_dev = new_emb_bf16
					m.ple_state.emb_bf16_cap = cap_b
				}
				can_async_ple := (rows >= 17 || (rows >= 2 && (batch.is_prefill || !batch.use_cuda_graph)))
					&& !batch.dry_run && ple.mmap_ptr != unsafe { nil }
					&& ple.rows_per_shard > 0 && ple.shards.len > 0 && ple.head_dim > 0
					&& ple.row_bytes >= ple.head_dim * 2
				if can_async_ple {
					// Stage raw BF16 synchronously into pinned host buffer (zero per-step pthread churn);
					// execute_ple_injection issues DMA+cast right before PLE injection
					// (or right before CUDA graph capture/launch when can_graph is true).
					total_ids := rows * ple.num_heads
					copy_bytes := ple.head_dim * 2
					mmap_base := u64(ple.mmap_ptr)
					shards_ptr := unsafe { &loader_ple.PleShardLoc(ple.shards.data) }
					m.ple_state.pending_prefill_rids = all_row_ids.clone()
					rids_ptr := unsafe { &i64(m.ple_state.pending_prefill_rids.data) }
					dst_bf16 := unsafe { &u16(ple_host_slot) }
					m.ple_state.pending_prefill_threads.clear()
					ple_stage_raw_bf16_fast_worker(mmap_base, ple.mmap_len, ple.data_offset,
						ple.rows_per_shard, ple.total_rows, u64(ple.row_bytes), shards_ptr,
						ple.shards.len, rids_ptr, dst_bf16, 0, total_ids, copy_bytes)
					m.ple_state.pending_prefill_host = ple_host_slot
					m.ple_state.pending_prefill_dma_slot = ple_dma_slot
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
						mmap_base := u64(ple.mmap_ptr)
						shards_ptr := unsafe { &loader_ple.PleShardLoc(ple.shards.data) }
						rids_ptr := unsafe { &i64(all_row_ids.data) }
						dst_bf16 := unsafe { &u16(ple_host_slot) }
						ple_stage_raw_bf16_fast_worker(mmap_base, ple.mmap_len, ple.data_offset,
							ple.rows_per_shard, ple.total_rows, u64(ple.row_bytes), shards_ptr,
							ple.shards.len, rids_ptr, dst_bf16, 0, total_ids, copy_bytes)
					} else if m.arenas.ple_clock_cache != unsafe { nil } && ple.raw_bf16 && ple.shards.len == 1 {
						m.stage_ple_rows_via_clock_cache(all_row_ids, ple.total_rows,
							ple.head_dim * 2, unsafe { &u16(ple_host_slot) })!
					} else {
						ple.ple_stage_raw_bf16_range(all_row_ids, unsafe { &u16(ple_host_slot) })!
					}
					ple.disk_reads += u64(rows) * u64(ple.num_heads)
					if rows <= 16 && !batch.is_prefill && batch.use_cuda_graph && batch.image_spans.len == 0 && !batch.dry_run && passes == 1 {
						cuda.memcpy_async(m.ple_state.emb_bf16_dev, ple_host_slot, need_emb, cuda.cuda_memcpy_host_to_device, m.streams.compute)
						ple_cast_deferred = true
					} else {
						if m.ple_state.cast_done_armed && m.ple_state.cast_done_ev != unsafe { nil } {
							rc_we := cuda.stream_wait_event(m.streams.dma, m.ple_state.cast_done_ev)
							m.ple_state.cast_done_armed = false
							if rc_we != 0 {
								return error('qwen4_forward.v: stream_wait_event(ple cast_done_ev) failed: rc=${rc_we}')
							}
						}
						rc_dma := cuda.memcpy_async(m.ple_state.emb_bf16_dev, ple_host_slot, need_emb, cuda.cuda_memcpy_host_to_device, m.streams.dma)
						if rc_dma != 0 {
							return error('qwen4_forward_ple.v: ple memcpy_async failed: rc=${rc_dma}')
						}
						if m.ple_state.ple_dma_slot_ev[ple_dma_slot] != unsafe { nil } {
							rc_dev := cuda.event_record(m.ple_state.ple_dma_slot_ev[ple_dma_slot], m.streams.dma)
							if rc_dev != 0 {
								return error('qwen4_forward_ple.v: event_record(ple_dma_slot_ev[${ple_dma_slot}]) failed: rc=${rc_dev}')
							}
						}
						m.ple_state.ple_dma_slot_in_flight[ple_dma_slot] = true
						m.ple_state.ple_dma_in_flight = true
						m.ple_state.ple_dma_next_slot = (ple_dma_slot + 1) & 1
						m.streams.record_dma_wait_compute()
						rc_cast_ple := cuda.cast_bf16_to_f16(m.ple_state.emb_bf16_dev, m.ple_state.emb_f16_dev, i64(rows) * i64(ple_dim), m.streams.compute)
						if rc_cast_ple != 0 {
							return error('ple cast_bf16_to_f16 failed: rc=${rc_cast_ple}')
						}
						if m.ple_state.cast_done_ev != unsafe { nil } {
							rc_er := cuda.event_record(m.ple_state.cast_done_ev, m.streams.compute)
							if rc_er != 0 {
								return error('qwen4_forward.v: event_record(ple cast_done_ev) failed: rc=${rc_er}')
							}
							m.ple_state.cast_done_armed = true
						}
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
				ple_decode_range(ple_ref, rids_ptr, dst_f16, dst_f32, 0, rows, ple_dim)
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
			if ple.markov_active && ple.file_open && !batch.is_prefill && rows <= 16 {
				for idx, tok in batch.token_ids {
					if idx > 0 {
						ple.update_markov(batch.token_ids[idx - 1], tok)
					}
					_ = ple.prefetch_next(tok, m.ple_row_bytes)
				}
			}
		} else {
			empty_u8 := []u8{}
			for idx, tok in batch.token_ids {
				if ple.file_open {
					_ = ple.fetch_token_row(tok, m.ple_row_bytes) or { empty_u8 }
					if idx > 0 {
						ple.update_markov(batch.token_ids[idx - 1], tok)
					}
					_ = ple.prefetch_next(tok, m.ple_row_bytes)
				}
			}
		}
	}
	return PleStageOut{
		ple_emb:                 ple_emb
		ple_dim_cur:             ple_dim_cur
		ple_cast_deferred:       ple_cast_deferred
		ple_gpu_gather_deferred: ple_gpu_gather_deferred
	}
}

fn (mut m Qwen4ExpModel) stage_ple_rows_via_clock_cache(all_row_ids []i64, total_rows i64, copy_bytes int, dst_bf16 &u16) ! {
	if m.arenas.ple_clock_cache == unsafe { nil } {
		return error('stage_ple_rows_via_clock_cache: ple_clock_cache is nil')
	}
	if dst_bf16 == unsafe { nil } || copy_bytes <= 0 || m.arenas.ple_clock_cache.row_bytes < copy_bytes {
		return error('stage_ple_rows_via_clock_cache: invalid dst or copy_bytes=${copy_bytes}')
	}
	mut row_buf := []u8{len: m.arenas.ple_clock_cache.row_bytes}
	copy_u64 := u64(copy_bytes)
	for idx, gid in all_row_ids {
		dst_ptr := unsafe { voidptr(u64(dst_bf16) + u64(idx) * copy_u64) }
		if gid >= 0 && gid < total_rows {
			_ = m.arenas.ple_clock_cache.get_or_load_row(u64(gid), mut row_buf)!
			unsafe {
				sys.c_memcpy(dst_ptr, row_buf.data, u64(copy_bytes))
			}
		} else {
			unsafe {
				sys.c_memset(dst_ptr, 0, u64(copy_bytes))
			}
		}
	}
}

fn ple_stage_raw_bf16_fast_worker(mmap_base u64, mmap_len u64, data_offset u64, rows_per_shard i64, total_rows i64, row_bytes u64, shards_ptr &loader_ple.PleShardLoc, num_shards int, row_ids &i64, dst_bf16 &u16, start_idx int, end_idx int, copy_bytes int) {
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
							sys.c_memcpy(dst_ptr, voidptr(mmap_base + abs_off), u64(copy_bytes))
						}
						continue
					}
				}
			}
		}
		unsafe {
			sys.c_memset(dst_ptr, 0, u64(copy_bytes))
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
	dma_slot := m.ple_state.pending_prefill_dma_slot & 1
	need_emb := m.ple_state.pending_prefill_bytes
	n_elems := m.ple_state.pending_prefill_elems
	is_raw_bf16 := m.ple_state.pending_prefill_raw_bf16
	m.ple_state.pending_prefill_active = false
	if is_raw_bf16 {
		if m.ple_state.cast_done_armed && m.ple_state.cast_done_ev != unsafe { nil } {
			rc_we := cuda.stream_wait_event(m.streams.dma, m.ple_state.cast_done_ev)
			m.ple_state.cast_done_armed = false
			if rc_we != 0 {
				return error('qwen4_forward.v: stream_wait_event(ple cast_done_ev) failed: rc=${rc_we}')
			}
		}
		rc_dma := cuda.memcpy_async(m.ple_state.emb_bf16_dev, host_slot, need_emb, cuda.cuda_memcpy_host_to_device, m.streams.dma)
		if rc_dma != 0 {
			return error('qwen4_forward.v: ple memcpy_async failed: rc=${rc_dma}')
		}
		if m.ple_state.ple_dma_slot_ev[dma_slot] != unsafe { nil } {
			rc_dev := cuda.event_record(m.ple_state.ple_dma_slot_ev[dma_slot], m.streams.dma)
			if rc_dev != 0 {
				return error('qwen4_forward.v: event_record(ple_dma_slot_ev[${dma_slot}]) failed: rc=${rc_dev}')
			}
		}
		m.ple_state.ple_dma_slot_in_flight[dma_slot] = true
		m.ple_state.ple_dma_in_flight = true
		m.ple_state.ple_dma_next_slot = (dma_slot + 1) & 1
		m.streams.record_dma_wait_compute()
		rc_cast_ple := cuda.cast_bf16_to_f16(m.ple_state.emb_bf16_dev, m.ple_state.emb_f16_dev, n_elems, m.streams.compute)
		if rc_cast_ple != 0 {
			return error('ple cast_bf16_to_f16 failed: rc=${rc_cast_ple}')
		}
		if m.ple_state.cast_done_ev != unsafe { nil } {
			rc_er := cuda.event_record(m.ple_state.cast_done_ev, m.streams.compute)
			if rc_er != 0 {
				return error('qwen4_forward.v: event_record(ple cast_done_ev) failed: rc=${rc_er}')
			}
			m.ple_state.cast_done_armed = true
		}
	} else {
		cuda.memcpy_async(m.ple_state.emb_f16_dev, host_slot, need_emb, cuda.cuda_memcpy_host_to_device, m.streams.compute)
	}
}
