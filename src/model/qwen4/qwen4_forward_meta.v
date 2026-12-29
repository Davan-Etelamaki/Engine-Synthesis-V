module qwen4

import contracts
import cuda
import model.qwen4.infra

struct StepMetaOut {
	meta_coalesced bool
	embed_deferred bool
}

fn (mut m Qwen4ExpModel) stage_step_metadata_and_embed(batch &infra.ForwardBatch, bsz int, rows int, hidden_dim int, vocab_size int, hc_mult int, num_kv_heads int, head_dim int, passes int, slot0 int, ps_key int, is_dense_arch bool, is_tree_verify bool, can_graph bool, use_rope_positions bool, photon_active bool, seq_host []i32, bt_host []i32, slot_host []i32, orig_d_tok &i32, orig_d_pos &i32, orig_d_seq &i32, orig_d_bt &i32, orig_d_slots &i32, mut entry &cuda.GraphBucketEntry, mut trace []string) !StepMetaOut {
	mut meta_coalesced := false
	mut embed_deferred := false
	if !batch.dry_run && cuda.is_cuda_enabled() {
		pos_n := if batch.positions.len > 0 { batch.positions.len } else { rows }
		loglen_n := if m.gdn_bufs.d_log_len != unsafe { nil } && m.gdn_bufs.host_log_len.len > 0 {
			m.gdn_bufs.host_log_len.len
		} else {
			0
		}
		can_fixed_coalesce := rows <= 256 && pos_n <= 256 && seq_host.len <= 256 && slot_host.len <= 256 && loglen_n <= 256
			&& u64(1280 + bt_host.len) * 4 <= u64(2 * 1024 * 1024)
			&& orig_d_tok != unsafe { nil } && orig_d_pos != unsafe { nil }
			&& orig_d_seq != unsafe { nil } && orig_d_bt != unsafe { nil } && orig_d_slots != unsafe { nil }
		tok_off := 0
		pos_off := if can_fixed_coalesce { 256 } else { tok_off + rows }
		seq_off := if can_fixed_coalesce { 512 } else { pos_off + pos_n }
		slot_off := if can_fixed_coalesce { 768 } else { seq_off + seq_host.len }
		loglen_off := if can_fixed_coalesce { 1024 } else { slot_off + slot_host.len }
		bt_off := if can_fixed_coalesce { 1280 } else { loglen_off + loglen_n }
		mut reuse_bt_slots := false
		bt_dst_ptr := if can_fixed_coalesce {
			u64(orig_d_pos) + u64(bt_off) * 4
		} else if orig_d_bt != unsafe { nil } {
			u64(orig_d_bt)
		} else {
			u64(entry.desc.d_block_table)
		}
		if !batch.is_prefill && bt_host.len > 0 {
			mut slot_h := u64(14695981039346656037)
			for v in slot_host {
				slot_h = (slot_h ^ u64(u32(v))) * u64(1099511628211)
			}
			mut fast_bt_reuse := false
			if bsz >= 1 && seq_host.len >= bsz && ps_key > 0 {
				prev_match := if orig_d_bt != unsafe { nil } {
					m.kv_bufs.last_md_bsz == bsz && m.kv_bufs.last_slot_hash == slot_h
						&& m.kv_bufs.last_bt_dst_ptr == bt_dst_ptr
				} else if entry.desc.d_block_table != unsafe { nil } {
					entry.last_md_bsz == bsz && entry.last_slot_hash == slot_h
						&& entry.last_bt_dst_ptr == bt_dst_ptr
				} else {
					false
				}
				if prev_match {
					mut all_intra_page := true
					for i := 0; i < bsz; i++ {
						sl := int(seq_host[i])
						rem := sl % ps_key
						if sl <= 0 || rem == 0 || rem + batch.extra_tokens >= ps_key {
							all_intra_page = false
							break
						}
					}
					fast_bt_reuse = all_intra_page
				}
			}
			if fast_bt_reuse {
				reuse_bt_slots = true
			} else {
				eff_max_pages := if bsz > 0 { bt_host.len / bsz } else { bt_host.len }
				mut bt_h := (u64(14695981039346656037) ^ u64(u32(eff_max_pages))) * u64(1099511628211)
				bt_h = (bt_h ^ u64(u32(bt_host.len))) * u64(1099511628211)
				if bsz > 0 && eff_max_pages > 0 {
					for b := 0; b < bsz; b++ {
						sl := if b < seq_host.len { int(seq_host[b]) } else { 0 }
						mut active_pages := if sl >= 0 {
							(sl + batch.extra_tokens + ps_key - 1) / ps_key + 1
						} else {
							eff_max_pages
						}
						if active_pages > eff_max_pages {
							active_pages = eff_max_pages
						}
						bt_h = (bt_h ^ u64(u32(active_pages))) * u64(1099511628211)
						row_base := b * eff_max_pages
						for p := 0; p < active_pages; p++ {
							bt_h = (bt_h ^ u64(u32(bt_host[row_base + p]))) * u64(1099511628211)
						}
					}
				} else {
					for v in bt_host {
						bt_h = (bt_h ^ u64(u32(v))) * u64(1099511628211)
					}
				}
				if orig_d_bt != unsafe { nil } {
					if m.kv_bufs.last_md_bsz == bsz && m.kv_bufs.last_bt_hash == bt_h
						&& m.kv_bufs.last_slot_hash == slot_h && m.kv_bufs.last_bt_dst_ptr == bt_dst_ptr {
						reuse_bt_slots = true
					} else {
						m.kv_bufs.last_bt_hash = bt_h
						m.kv_bufs.last_slot_hash = slot_h
						m.kv_bufs.last_md_bsz = bsz
						m.kv_bufs.last_bt_dst_ptr = bt_dst_ptr
					}
				} else if entry.desc.d_block_table != unsafe { nil } {
					if entry.last_md_bsz == bsz && entry.last_bt_hash == bt_h
						&& entry.last_slot_hash == slot_h && entry.last_bt_dst_ptr == bt_dst_ptr {
						reuse_bt_slots = true
					} else {
						entry.last_bt_hash = bt_h
						entry.last_slot_hash = slot_h
						entry.last_md_bsz = bsz
						entry.last_bt_dst_ptr = bt_dst_ptr
					}
				}
			}
		} else {
			m.kv_bufs.last_md_bsz = 0
			m.kv_bufs.last_bt_dst_ptr = 0
			entry.last_md_bsz = 0
			entry.last_bt_dst_ptr = 0
		}
		need_meta_bytes := if can_fixed_coalesce && reuse_bt_slots {
			if loglen_n == 0 {
				u64(slot_off + slot_host.len) * 4
			} else {
				u64(loglen_off + loglen_n) * 4
			}
		} else {
			u64(bt_off + bt_host.len) * 4
		}
		meta_base, meta_half := m.arenas.acquire_step_meta_pinned(need_meta_bytes)!
		mut meta_i32 := unsafe { &i32(meta_base) }
		for i := 0; i < rows; i++ {
			unsafe { meta_i32[tok_off + i] = i32(batch.token_ids[i]) }
		}
		if batch.positions.len > 0 {
			for i := 0; i < pos_n; i++ {
				unsafe { meta_i32[pos_off + i] = batch.positions[i] }
			}
		} else {
			for i := 0; i < pos_n; i++ {
				unsafe { meta_i32[pos_off + i] = i32(i) }
			}
		}
		for i := 0; i < seq_host.len; i++ {
			unsafe { meta_i32[seq_off + i] = seq_host[i] }
		}
		for i := 0; i < slot_host.len; i++ {
			unsafe { meta_i32[slot_off + i] = slot_host[i] }
		}
		for i := 0; i < loglen_n; i++ {
			unsafe { meta_i32[loglen_off + i] = i32(m.gdn_bufs.host_log_len[i]) }
		}
		if !(can_fixed_coalesce && reuse_bt_slots) {
			for i := 0; i < bt_host.len; i++ {
				unsafe { meta_i32[bt_off + i] = bt_host[i] }
			}
		}
		tok_ptr, pos_ptr, seq_ptr := unsafe { voidptr(&meta_i32[tok_off]) }, unsafe { voidptr(&meta_i32[pos_off]) }, unsafe { voidptr(&meta_i32[seq_off]) }
		bt_ptr, slot_ptr, loglen_ptr := unsafe { voidptr(&meta_i32[bt_off]) }, unsafe { voidptr(&meta_i32[slot_off]) }, unsafe { voidptr(&meta_i32[loglen_off]) }
		entry.desc.active_rows = i32(bsz)
		entry.desc.extra_tokens = i32(batch.extra_tokens)
		if can_fixed_coalesce && need_meta_bytes > 0 {
			cuda.memcpy_async(voidptr(orig_d_pos), meta_base, need_meta_bytes, cuda.cuda_memcpy_host_to_device, m.streams.compute)
			base_u64 := u64(orig_d_pos)
			m.act.d_token_ids = unsafe { &i32(base_u64 + u64(tok_off) * 4) }
			m.kv_bufs.d_positions = unsafe { &i32(base_u64 + u64(pos_off) * 4) }
			m.kv_bufs.d_seqlens = unsafe { &i32(base_u64 + u64(seq_off) * 4) }
			m.kv_bufs.d_slots = unsafe { &i32(base_u64 + u64(slot_off) * 4) }
			if loglen_n > 0 {
				m.gdn_bufs.d_log_len = unsafe { &i32(base_u64 + u64(loglen_off) * 4) }
			}
			m.kv_bufs.d_block_table = unsafe { &i32(base_u64 + u64(bt_off) * 4) }
			meta_coalesced = true
		}
		if m.act.d_token_ids != unsafe { nil } {
			if !meta_coalesced {
				cuda.memcpy_async(voidptr(m.act.d_token_ids), tok_ptr, u64(rows) * 4, cuda.cuda_memcpy_host_to_device, m.streams.compute)
			}
			if m.act.embed_w != unsafe { nil } && m.act.hidden != unsafe { nil } {
				if can_graph && rows <= 16 && passes == 1 && batch.image_spans.len == 0 {
					embed_deferred = true
				} else {
					rc_emb := cuda.embed_lookup_f16(m.act.d_token_ids, m.act.embed_w, m.act.hidden, i32(rows), i32(hidden_dim), i32(vocab_size), m.streams.compute)
					if rc_emb != 0 {
						return error('embed_lookup_f16 failed: rc=${rc_emb} (rows=${rows}, bsz=${bsz}, start_pos=${seq_host[0]}, rope_pos=${use_rope_positions}, photon=${photon_active})')
					}
					if batch.image_spans.len > 0 {
						if bsz > 1 {
							return error('image_spans rejected for bsz=${bsz} > 1 (single-sequence multimodal only)')
						}
						if batch.positions.len > 0 {
							if batch.positions.len < rows {
								return error('image_spans positions len ${batch.positions.len} < rows ${rows}')
							}
							p0 := int(batch.positions[0])
							for pi := 1; pi < rows; pi++ {
								if int(batch.positions[pi]) != p0 + pi {
									return error('image_spans requires contiguous positions: pos[${pi}]=${batch.positions[pi]} != ${p0 + pi}')
								}
							}
						}
						batch_start_pos := if batch.positions.len > 0 {
							int(batch.positions[0])
						} else {
							0
						}
						batch_end_pos := batch_start_pos + rows
						mut copied_any_img := false
						for span in batch.image_spans {
							span_end := span.start_pos + span.num_tokens
							ov_start := if span.start_pos > batch_start_pos {
								span.start_pos
							} else {
								batch_start_pos
							}
							ov_end := if span_end < batch_end_pos {
								span_end
							} else {
								batch_end_pos
							}
							if ov_end > ov_start {
								ov_toks := ov_end - ov_start
								src_tok_off := ov_start - span.start_pos
								dst_tok_off := ov_start - batch_start_pos
								need_elems := (src_tok_off + ov_toks) * hidden_dim
								if span.embeds_f16.len < need_elems {
									return error('image span embeds_f16 too short: have ${span.embeds_f16.len}, need ${need_elems}')
								}
								src_lo := src_tok_off * hidden_dim
								src_hi := src_lo + ov_toks * hidden_dim
								for ei := src_lo; ei < src_hi; ei++ {
									bits := span.embeds_f16[ei]
									if (bits & 0x7C00) == 0x7C00 {
										return error('image span embeds_f16 contains non-finite FP16 value at index ${ei} (bits=0x${bits.hex()})')
									}
								}
								copy_bytes := u64(ov_toks) * u64(hidden_dim) * 2
								dst_ptr := unsafe { voidptr(u64(m.act.hidden) + u64(dst_tok_off) * u64(hidden_dim) * 2) }
								src_ptr := unsafe { voidptr(&span.embeds_f16[src_lo]) }
								rc_img := cuda.memcpy_async(dst_ptr, src_ptr, copy_bytes, cuda.cuda_memcpy_host_to_device, m.streams.compute)
								if rc_img != 0 {
									return error('image span memcpy_async failed: rc=${rc_img}')
								}
								copied_any_img = true
							}
						}
						if copied_any_img {
							cuda.stream_synchronize(m.streams.compute)
							m.arenas.mark_compute_stream_synced()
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
			if !reuse_bt_slots {
				if m.kv_bufs.d_block_table != unsafe { nil } && bt_host.len > 0 {
					max_bt_bytes := u64(8 * 1024 * 1024)
					req_bt_bytes := u64(bt_host.len) * 4
					if req_bt_bytes > max_bt_bytes {
						return error('d_block_table overflow: ${req_bt_bytes} B exceeds 8 MiB band (bsz=${bsz}, bt_len=${bt_host.len})')
					}
					cuda.memcpy_async(voidptr(m.kv_bufs.d_block_table), bt_ptr, req_bt_bytes, cuda.cuda_memcpy_host_to_device, m.streams.compute)
				} else if entry.desc.d_block_table != unsafe { nil } && bt_host.len > 0 {
					max_bt := int(entry.desc.bucket_rows) * int(entry.desc.max_seq_pages)
					bt_copy := if bt_host.len < max_bt { bt_host.len } else { max_bt }
					if bt_copy > 0 {
						cuda.memcpy_async(voidptr(entry.desc.d_block_table), bt_ptr, u64(bt_copy) * 4, cuda.cuda_memcpy_host_to_device, m.streams.compute)
					}
				}
			}
		}
		if bsz == 1 && m.cfg.page_size > 0 && bt_host.len > 0 {
			m.arenas.set_mtp_max_kv_slots(int(slot0), bt_host.len * m.cfg.page_size)
		} else if bsz > 1 && m.cfg.page_size > 0 && entry.desc.max_seq_pages > 0 {
			for b := 0; b < bsz; b++ {
				sid := if b < slot_host.len { int(slot_host[b]) } else { b }
				m.arenas.set_mtp_max_kv_slots(sid, int(entry.desc.max_seq_pages) * m.cfg.page_size)
			}
		}
		if !meta_coalesced {
			if !reuse_bt_slots {
				if m.kv_bufs.d_slots != unsafe { nil } && slot_host.len > 0 {
					cuda.memcpy_async(voidptr(m.kv_bufs.d_slots), slot_ptr, u64(slot_host.len) * 4, cuda.cuda_memcpy_host_to_device, m.streams.compute)
				} else if entry.desc.d_row_ids != unsafe { nil } && slot_host.len > 0 {
					cuda.memcpy_async(voidptr(entry.desc.d_row_ids), slot_ptr, u64(slot_host.len) * 4, cuda.cuda_memcpy_host_to_device, m.streams.compute)
				}
			}
			if m.gdn_bufs.d_log_len != unsafe { nil } && loglen_n > 0 {
				cuda.memcpy_async(voidptr(m.gdn_bufs.d_log_len), loglen_ptr, u64(loglen_n) * 4, cuda.cuda_memcpy_host_to_device, m.streams.compute)
			}
		}
		if batch.is_prefill {
			m.arenas.release_step_meta_pinned(meta_half)
		}
		if is_tree_verify {
			mut new_parent := unsafe { nil }
			mut new_mask := unsafe { nil }
			mut tree_committed := false
			defer {
				if !tree_committed {
					m.graph_runner.invalidate_captured()
					if new_mask != unsafe { nil } {
						cuda.free_device(new_mask)
					}
					if new_parent != unsafe { nil } {
						cuda.free_device(new_parent)
					}
				}
			}
			if m.gdn_bufs.d_parent_idx == unsafe { nil } {
				new_parent = cuda.malloc_device(64)!
			}
			if m.gdn_bufs.d_tree_mask == unsafe { nil } {
				new_mask = cuda.malloc_device(64)!
			}
			if new_parent != unsafe { nil } {
				m.gdn_bufs.d_parent_idx = unsafe { &i32(new_parent) }
			}
			if new_mask != unsafe { nil } {
				m.gdn_bufs.d_tree_mask = unsafe { &u16(new_mask) }
			}
			tree_committed = true
			m.arenas.stage_aux_h2d_async(voidptr(m.gdn_bufs.d_parent_idx), batch.tree_parent_idx.data, u64(rows) * 4)!
			if batch.tree_mask.len == rows {
				m.arenas.stage_aux_h2d_async(voidptr(m.gdn_bufs.d_tree_mask), batch.tree_mask.data, u64(rows) * 2)!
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
				m.arenas.stage_aux_h2d_async(voidptr(m.gdn_bufs.d_tree_mask), mask_host.data, u64(rows) * 2)!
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
							if m.cfg.sealkv_enabled && m.kv_bufs.page_fp16_slot != unsafe { nil } {
								for r_i := 0; r_i < m.kv_bufs.fp16_ring.len; r_i++ {
									if m.kv_bufs.fp16_ring[r_i] == phys {
										m.kv_bufs.fp16_ring[r_i] = -1
									}
								}
								slab_mod := if m.kv_bufs.fp16_slab.len > 0 {
									m.kv_bufs.fp16_slab.len
								} else {
									1024
								}
								m.write_fp16_slot(phys, -1, m.kv_bufs.fp16_slab_pos)
								m.kv_bufs.fp16_slab_pos = (m.kv_bufs.fp16_slab_pos + 1) % slab_mod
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
		if m.cfg.sealkv_enabled && m.kv_bufs.page_fp16_slot != unsafe { nil } && m.kv_bufs.fp16_ring.len >= 3
			&& m.cfg.page_size > 0 && m.cfg.page_size <= 256 {
			m.kv_bufs.mirror_pending = false
			m.kv_bufs.mirror_pending_pages.clear()
			m.kv_bufs.mirror_pending_phys.clear()
			m.kv_bufs.mirror_pending_slots.clear()
			mut stage := m.kv_bufs.fp16_slab_pos
			if batch.is_prefill || rows > m.cfg.page_size * bsz {
				// Pin Page-0 sink into dedicated slot (sid*3 + 0) when starting at pos 0,
				// and release the prefilling slot(s)' open-tail FP16 pages (sid*3 + 1..2)
				// without sealing stale pages from previously finished requests.
				seq_stride_pre := if bsz == 1 {
					bt_host.len
				} else if entry.desc.max_seq_pages > 0 {
					int(entry.desc.max_seq_pages)
				} else {
					bt_host.len / bsz
				}
				for b := 0; b < bsz; b++ {
					sid := if b < slot_host.len { int(slot_host[b]) } else { b }
					if sid < 0 || sid * 3 + 2 >= m.kv_bufs.fp16_ring.len {
						continue
					}
					start_pos_b := if b < seq_host.len { int(seq_host[b]) } else { 0 }
					sink_slot := sid * 3
					row_base := b * seq_stride_pre
					if start_pos_b == 0 && seq_stride_pre > 0 && row_base < bt_host.len && bt_host[row_base] >= 0 {
						phys_p0 := int(bt_host[row_base])
						old_sink := m.kv_bufs.fp16_ring[sink_slot]
						if old_sink >= 0 && old_sink != phys_p0 {
							mut alt_slot := -1
							for r_i := 0; r_i < m.kv_bufs.fp16_ring.len; r_i++ {
								if r_i != sink_slot && m.kv_bufs.fp16_ring[r_i] == old_sink {
									alt_slot = r_i
									break
								}
							}
							m.write_fp16_slot(old_sink, alt_slot, stage)
							stage += 1
						}
						if old_sink != phys_p0 {
							m.write_fp16_slot(phys_p0, sink_slot, stage)
							stage += 1
							m.kv_bufs.fp16_ring[sink_slot] = phys_p0
						}
					} else if start_pos_b == 0 {
						old_sink := m.kv_bufs.fp16_ring[sink_slot]
						if old_sink >= 0 {
							mut alt_slot := -1
							for r_i := 0; r_i < m.kv_bufs.fp16_ring.len; r_i++ {
								if r_i != sink_slot && m.kv_bufs.fp16_ring[r_i] == old_sink {
									alt_slot = r_i
									break
								}
							}
							m.write_fp16_slot(old_sink, alt_slot, stage)
							stage += 1
							m.kv_bufs.fp16_ring[sink_slot] = -1
						}
					}
					for off := 1; off < 3; off++ {
						ridx := sid * 3 + off
						old_phys := m.kv_bufs.fp16_ring[ridx]
						if old_phys >= 0 {
							if start_pos_b > 0 && i32(old_phys) in bt_host {
								m.seal_fp16_page(old_phys, num_kv_heads, head_dim)!
							}
							mut alt_slot := -1
							for r_i := 0; r_i < m.kv_bufs.fp16_ring.len; r_i++ {
								if r_i != ridx && m.kv_bufs.fp16_ring[r_i] == old_phys {
									alt_slot = r_i
									break
								}
							}
							m.write_fp16_slot(old_phys, alt_slot, stage)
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
						if sid < 0 || sid * 3 + 2 >= m.kv_bufs.fp16_ring.len {
							continue
						}
						row_base := b * seq_stride
						if row_base >= bt_host.len {
							break
						}
						row_end := if row_base + seq_stride < bt_host.len {
							row_base + seq_stride
						} else {
							bt_host.len
						}
						ps := if m.cfg.page_size > 0 { m.cfg.page_size } else { 16 }
						mut p_last := if b < seq_host.len && seq_host[b] >= 0 {
							int(seq_host[b]) / ps
						} else {
							-1
						}
						mut phys_last := -1
						if p_last >= 0 && row_base + p_last < row_end && bt_host[row_base + p_last] >= 0 {
							phys_last = int(bt_host[row_base + p_last])
						} else {
							p_last = -1
							for q := row_end - 1; q >= row_base; q -= 1 {
								if bt_host[q] >= 0 {
									p_last = q - row_base
									phys_last = int(bt_host[q])
									break
								}
							}
						}
						if phys_last < 0 {
							continue
						}
						if row_base < bt_host.len && bt_host[row_base] >= 0 {
							phys_p0 := int(bt_host[row_base])
							sink_slot := sid * 3
							old_sink := m.kv_bufs.fp16_ring[sink_slot]
							if old_sink != phys_p0 {
								if old_sink >= 0 {
									mut alt_slot := -1
									for r_i := 0; r_i < m.kv_bufs.fp16_ring.len; r_i++ {
										if r_i != sink_slot && m.kv_bufs.fp16_ring[r_i] == old_sink {
											alt_slot = r_i
											break
										}
									}
									m.write_fp16_slot(old_sink, alt_slot, stage)
									stage += 1
								}
								m.write_fp16_slot(phys_p0, sink_slot, stage)
								stage += 1
								m.kv_bufs.fp16_ring[sink_slot] = phys_p0
								m.kv_bufs.mirror_pending = true
								m.kv_bufs.mirror_page = 0
								m.kv_bufs.mirror_phys = phys_p0
								m.kv_bufs.mirror_slot = sink_slot
								m.kv_bufs.mirror_pending_pages << 0
								m.kv_bufs.mirror_pending_phys << phys_p0
								m.kv_bufs.mirror_pending_slots << sink_slot
							}
						}
						if p_last <= 0 {
							continue
						}
						ring_base := sid * 3 + 1
						tail_slot := ring_base + (p_last & 1)
						if m.kv_bufs.fp16_ring[tail_slot] != phys_last {
							old_phys := m.kv_bufs.fp16_ring[tail_slot]
							if old_phys >= 0 {
								if p_last >= 2 && row_base + p_last - 2 < row_end
									&& int(bt_host[row_base + p_last - 2]) == old_phys {
									m.seal_fp16_page(old_phys, num_kv_heads, head_dim)!
								}
								mut alt_slot := -1
								for r_i := 0; r_i < m.kv_bufs.fp16_ring.len; r_i++ {
									if r_i != tail_slot && m.kv_bufs.fp16_ring[r_i] == old_phys {
										alt_slot = r_i
										break
									}
								}
								m.write_fp16_slot(old_phys, alt_slot, stage)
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
							mut alt_slot := -1
							for r_i := 0; r_i < m.kv_bufs.fp16_ring.len; r_i++ {
								if r_i != other_slot && m.kv_bufs.fp16_ring[r_i] == old_other {
									alt_slot = r_i
									break
								}
							}
							m.write_fp16_slot(old_other, alt_slot, stage)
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
	return StepMetaOut{
		meta_coalesced: meta_coalesced
		embed_deferred: embed_deferred
	}
}

// compute_mrope_sections partitions rotary_dim / 2 frequency pairs across (T, H, W).
// loader.ModelConfig does not currently expose an explicit mrope_section field, so this
// returns the balanced fallback partition summing to half_rot.
pub fn compute_mrope_sections(rotary_dim int) (int, int, int) {
	half_rot := rotary_dim / 2
	if half_rot <= 0 {
		return 0, 0, 0
	}
	sec_t := (half_rot + 2) / 3
	sec_h := (half_rot + 1) / 3
	sec_w := half_rot - sec_t - sec_h
	return sec_t, sec_h, sec_w
}

pub fn compute_mrope_3d_positions(rows int, positions []i32, image_spans []contracts.ImageEmbedSpan) ([]i32, []i32, []i32, int) {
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

fn (mut m Qwen4ExpModel) prepare_mrope_3d_positions(batch &infra.ForwardBatch, rows int) ! {
	if batch.image_spans.len == 0 || rows <= 0 || batch.dry_run {
		m.kv_bufs.mrope_active = false
		return
	}
	pos_t, pos_h, pos_w, _ := compute_mrope_3d_positions(rows, batch.positions, batch.image_spans)
	need_bytes := u64(rows) * 4
	if m.kv_bufs.mrope_pos_t == unsafe { nil } || m.kv_bufs.mrope_pos_h == unsafe { nil } || m.kv_bufs.mrope_pos_w == unsafe { nil } || m.kv_bufs.mrope_cap < need_bytes {
		if m.kv_bufs.mrope_pos_t != unsafe { nil } || m.kv_bufs.mrope_pos_h != unsafe { nil } || m.kv_bufs.mrope_pos_w != unsafe { nil } {
			cuda.stream_synchronize(m.streams.compute)
			m.graph_runner.invalidate_captured()
		}
		if m.kv_bufs.mrope_pos_t != unsafe { nil } {
			cuda.free_device(voidptr(m.kv_bufs.mrope_pos_t))
			m.kv_bufs.mrope_pos_t = unsafe { nil }
		}
		if m.kv_bufs.mrope_pos_h != unsafe { nil } {
			cuda.free_device(voidptr(m.kv_bufs.mrope_pos_h))
			m.kv_bufs.mrope_pos_h = unsafe { nil }
		}
		if m.kv_bufs.mrope_pos_w != unsafe { nil } {
			cuda.free_device(voidptr(m.kv_bufs.mrope_pos_w))
			m.kv_bufs.mrope_pos_w = unsafe { nil }
		}
		m.kv_bufs.mrope_cap = 0
		new_t := cuda.malloc_device(need_bytes)!
		new_h := cuda.malloc_device(need_bytes) or {
			cuda.free_device(new_t)
			return err
		}
		new_w := cuda.malloc_device(need_bytes) or {
			cuda.free_device(new_h)
			cuda.free_device(new_t)
			return err
		}
		m.kv_bufs.mrope_pos_t = unsafe { &i32(new_t) }
		m.kv_bufs.mrope_pos_h = unsafe { &i32(new_h) }
		m.kv_bufs.mrope_pos_w = unsafe { &i32(new_w) }
		m.kv_bufs.mrope_cap = need_bytes
	}
	cuda.memcpy_async(voidptr(m.kv_bufs.mrope_pos_t), pos_t.data, need_bytes, cuda.cuda_memcpy_host_to_device, m.streams.compute)
	cuda.memcpy_async(voidptr(m.kv_bufs.mrope_pos_h), pos_h.data, need_bytes, cuda.cuda_memcpy_host_to_device, m.streams.compute)
	cuda.memcpy_async(voidptr(m.kv_bufs.mrope_pos_w), pos_w.data, need_bytes, cuda.cuda_memcpy_host_to_device, m.streams.compute)
	m.kv_bufs.mrope_active = true
}

fn (m &Qwen4ExpModel) apply_mrope_3d_f16(rows int, num_q_heads int, num_kv_heads int, head_dim int, rotary_dim int, theta f32, orig_max int) int {
	sec_t, sec_h, sec_w := compute_mrope_sections(rotary_dim)
	if sec_t < 0 || sec_h < 0 || sec_w < 0 || sec_t + sec_h + sec_w != rotary_dim / 2 {
		return -1
	}
	return cuda.rope_mrope_3d_yarn_f16(m.act.q_buf, m.act.k_buf, m.kv_bufs.mrope_pos_t,
		m.kv_bufs.mrope_pos_h, m.kv_bufs.mrope_pos_w, rows, num_q_heads, num_kv_heads, head_dim,
		rotary_dim, sec_t, sec_h, sec_w, theta, m.yarn_fac, m.yarn_attn_factor(), 32.0, 1.0, orig_max, m.streams.compute)
}
