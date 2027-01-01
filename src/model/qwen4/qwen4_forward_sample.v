module qwen4

import contracts
import cuda
import model.adapters
import model.dflash
import model.qwen4.infra

struct SampleStepOut {
	out_toks              []i32
	out_lps               []f32
	out_cand_logits       []f32
	out_batch_cand_logits [][]f32
	leviathan_used        bool
	leviathan_accepted    int
	leviathan_bonus       i32
}

pub fn can_use_screen_greedy_fastpath(is_prefill bool, rows int, sample_rows int, temperature f32, has_penalties bool, logit_bias_len int, token_bitmask_len int, want_logprobs bool, row_samplers_len int, candidate_token_ids_len int, tap_dir_len int, screen_enabled bool, lm_head_exl3 bool, lm_head_bpw int, has_screen_bufs bool) bool {
	return !is_prefill && rows >= 1 && rows <= 16 && sample_rows == rows
		&& temperature <= 0.0 && !has_penalties && logit_bias_len == 0
		&& token_bitmask_len == 0 && !want_logprobs && row_samplers_len == 0
		&& candidate_token_ids_len == 0 && tap_dir_len == 0
		&& screen_enabled && lm_head_exl3 && lm_head_bpw > 4
		&& has_screen_bufs
}

pub fn can_use_raw_f16_sample_fastpath(is_prefill bool, rows int, bsz int, sample_rows int, temperature f32, top_k int, min_p f32, has_penalties bool, logit_bias_len int, token_bitmask_len int, want_logprobs bool, row_samplers_len int, candidate_token_ids_len int, tap_dir_len int, has_f16_bufs bool) bool {
	return !is_prefill && rows == 1 && bsz == 1 && sample_rows == 1
		&& temperature > 0.0 && top_k > 0 && top_k <= 32
		&& min_p <= 0.0 && !has_penalties && logit_bias_len == 0
		&& token_bitmask_len == 0 && !want_logprobs && row_samplers_len == 0
		&& candidate_token_ids_len == 0 && tap_dir_len == 0
		&& has_f16_bufs
}

fn should_copy_sample_logprob(full_graph_executed bool, used_fast_sample bool, has_d_out_logprob bool) bool {
	return !full_graph_executed && !used_fast_sample && has_d_out_logprob
}

fn unpack_sample_outputs(tok_ptr &i32, lp_ptr &f32, sample_rows int, copy_logprob bool, leviathan_used bool, leviathan_accepted int, verify_draft_tokens []i32, mut out_toks []i32, mut out_lps []f32) i32 {
	if leviathan_used {
		// Snapshot slot 0 before mutating out_toks/out_lps in case caller passed aliased buffers.
		bonus_tok := unsafe { tok_ptr[0] }
		bonus_lp := if copy_logprob { unsafe { lp_ptr[0] } } else { f32(0.0) }
		for si := 0; si < out_lps.len; si++ {
			out_lps[si] = f32(0.0)
		}
		for si := 0; si < leviathan_accepted && si < verify_draft_tokens.len && si < out_toks.len; si++ {
			out_toks[si] = verify_draft_tokens[si]
		}
		if leviathan_accepted < out_toks.len {
			out_toks[leviathan_accepted] = bonus_tok
		}
		if copy_logprob && leviathan_accepted < out_lps.len {
			out_lps[leviathan_accepted] = bonus_lp
		}
		return bonus_tok
	}
	for si := 0; si < sample_rows && si < out_toks.len; si++ {
		out_toks[si] = unsafe { tok_ptr[si] }
		if si < out_lps.len {
			out_lps[si] = if copy_logprob { unsafe { lp_ptr[si] } } else { f32(0.0) }
		}
	}
	return i32(0)
}

fn (mut m Qwen4ExpModel) run_lm_head_and_sample(batch &infra.ForwardBatch, bsz int, rows int, eff_rows int, sample_rows int, sample_start int, chunk_cap int, f16_chunk_cap int, hidden_dim int, vocab_size int, hc_mult int, hc_lowrank int, slot0 int, is_dense_arch bool, has_penalties bool, skip_lm_head bool, full_graph_executed bool, mut trace []string) !SampleStepOut {
	mut out_toks := []i32{len: sample_rows, init: i32(0)}
	mut out_lps := []f32{len: sample_rows, init: f32(0.0)}
	mut out_cand_logits := []f32{}
	mut out_batch_cand_logits := [][]f32{}
	mut leviathan_used := false
	mut leviathan_accepted := 0
	mut leviathan_bonus := i32(0)
	mut host_dma_in_flight := false
	defer {
		if host_dma_in_flight && cuda.is_cuda_enabled() {
			rc_hd := cuda.stream_synchronize(m.streams.compute)
			if rc_hd != 0 {
				eprintln('[qwen4] WARN: run_lm_head_and_sample exit stream_synchronize failed: rc=${rc_hd}')
			}
			host_dma_in_flight = false
		}
	}
	if batch.dry_run {
		if batch.candidate_token_ids.len > 0 {
			n_dry_rows := if rows == bsz && bsz > 1 { sample_rows } else { 1 }
			out_cand_logits = []f32{len: batch.candidate_token_ids.len, init: f32(0.0)}
			out_batch_cand_logits = [][]f32{len: n_dry_rows, init: []f32{len: batch.candidate_token_ids.len, init: f32(0.0)}}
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
			&& m.arenas.ensure_screen_batch_buffers(sample_rows, 64) {
			head_src_scr := unsafe { voidptr(u64(m.act.hidden) + u64(sample_start) * u64(hidden_dim) * 2) }
			m.screen_lm_head_topk_batch(head_src_scr, sample_rows, 64, m.arenas.ptrs.d_screen_ids, m.arenas.ptrs.d_screen_logits)!
		}
		$if es_stage_prof ? {
			m.prof_begin(.lm_head)
		}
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
			can_screen_greedy := can_use_screen_greedy_fastpath(batch.is_prefill, rows, sample_rows,
				batch.temperature, has_penalties, batch.logit_bias.len, batch.token_bitmask.len,
				batch.want_logprobs, batch.row_samplers.len, batch.candidate_token_ids.len,
				(if m.obs_active() { 1 } else { 0 }), m.cfg.lm_head_screen_enabled, m.act.lm_head_exl3,
				m.act.lm_head_bpw,
				m.act.lm_head_screen_hi != unsafe { nil } && m.act.lm_head_screen_sc != unsafe { nil })
			can_raw_f16_sample := can_use_raw_f16_sample_fastpath(batch.is_prefill, rows, bsz,
				sample_rows, batch.temperature, batch.top_k, batch.min_p, has_penalties,
				batch.logit_bias.len, batch.token_bitmask.len, batch.want_logprobs,
				batch.row_samplers.len, batch.candidate_token_ids.len, (if m.obs_active() { 1 } else { 0 }),
				m.act.lm_head_w != unsafe { nil } && m.act.logits_f16 != unsafe { nil })
			can_f16_argmax_greedy := batch.temperature <= 0.0 && !has_penalties && batch.token_bitmask.len == 0
				&& batch.logit_bias.len == 0 && !batch.want_logprobs && batch.row_samplers.len == 0
				&& batch.candidate_token_ids.len == 0 && !m.obs_active() && vocab_size >= 4096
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
				rc_lm := m.run_linear(head_in, &lm_lin, m.act.logits_f16, 1, hidden_dim, vocab_size)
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
					rc_lm := m.run_linear(c_head_in, &lm_lin, m.act.logits_f16, c_rows, hidden_dim, vocab_size)
					if rc_lm != 0 {
						return error('lm_head linear (f16_argmax) failed: rc=${rc_lm}')
					}
					rc_arg := cuda.argmax_f16_rows(m.act.logits_f16, c_out_tok, i32(c_rows), i32(vocab_size), m.streams.compute)
					if rc_arg != 0 {
						return error('argmax_f16_rows (f16_argmax) failed: rc=${rc_arg}')
					}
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
						if m.arenas.bias.cap < lb_valid_mc {
							if m.arenas.bias.ids_pinned != unsafe { nil } {
								rc_bi_sy := cuda.stream_synchronize(m.streams.compute)
								if rc_bi_sy != 0 {
									return error('stream_synchronize(logit_bias chunked grow) failed: rc=${rc_bi_sy}')
								}
								m.graph_runner.invalidate_captured()
								cuda.free_host_pinned(m.arenas.bias.ids_pinned)
								cuda.free_host_pinned(m.arenas.bias.deltas_pinned)
								cuda.free_device(voidptr(m.arenas.bias.d_ids))
								cuda.free_device(voidptr(m.arenas.bias.d_deltas))
								m.arenas.bias.ids_pinned = unsafe { nil }
								m.arenas.bias.deltas_pinned = unsafe { nil }
								m.arenas.bias.d_ids = unsafe { nil }
								m.arenas.bias.d_deltas = unsafe { nil }
								m.arenas.bias.cap = 0
							}
							new_cap := if lb_valid_mc < 256 { 256 } else { lb_valid_mc }
							new_ids_p := cuda.malloc_host_pinned(u64(new_cap) * 4)!
							new_deltas_p := cuda.malloc_host_pinned(u64(new_cap) * 4) or {
								cuda.free_host_pinned(new_ids_p)
								return err
							}
							new_d_ids := cuda.malloc_device(u64(new_cap) * 4) or {
								cuda.free_host_pinned(new_deltas_p)
								cuda.free_host_pinned(new_ids_p)
								return err
							}
							new_d_deltas := cuda.malloc_device(u64(new_cap) * 4) or {
								cuda.free_device(new_d_ids)
								cuda.free_host_pinned(new_deltas_p)
								cuda.free_host_pinned(new_ids_p)
								return err
							}
							m.arenas.bias.ids_pinned = new_ids_p
							m.arenas.bias.deltas_pinned = new_deltas_p
							m.arenas.bias.d_ids = unsafe { &i32(new_d_ids) }
							m.arenas.bias.d_deltas = unsafe { &f32(new_d_deltas) }
							m.arenas.bias.cap = new_cap
						}
						mut p_ids := unsafe { &i32(m.arenas.bias.ids_pinned) }
						mut p_deltas := unsafe { &f32(m.arenas.bias.deltas_pinned) }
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
						host_dma_in_flight = true
						rc_lb_ids := cuda.memcpy_async(voidptr(m.arenas.bias.d_ids), m.arenas.bias.ids_pinned, u64(lb_valid_mc) * 4, cuda.cuda_memcpy_host_to_device, m.streams.compute)
						if rc_lb_ids != 0 {
							return error('memcpy_async(logit_bias ids chunked) failed: rc=${rc_lb_ids}')
						}
						rc_lb_deltas := cuda.memcpy_async(voidptr(m.arenas.bias.d_deltas), m.arenas.bias.deltas_pinned, u64(lb_valid_mc) * 4, cuda.cuda_memcpy_host_to_device, m.streams.compute)
						if rc_lb_deltas != 0 {
							return error('memcpy_async(logit_bias deltas chunked) failed: rc=${rc_lb_deltas}')
						}
					}
				}
				eff_seed_mc := if batch.temperature <= 0.0 { u64(0) } else { batch.rng_seed }
				can_chunked_lev := m.cfg.spec_leviathan_enabled && !batch.is_prefill && bsz == 1 && batch.temperature > 0.0
					&& batch.verify_draft_tokens.len > 0
					&& sample_rows == batch.verify_draft_tokens.len + 1
					&& !batch.want_logprobs
					&& !has_penalties && batch.row_samplers.len == 0
					&& batch.candidate_token_ids.len == 0 && cuda.is_cuda_enabled()
					&& m.act.lm_head_w != unsafe { nil } && m.act.logits_f16 != unsafe { nil }
				if can_chunked_lev {
					max_lev := if chunk_cap < 32 { chunk_cap } else { 32 }
					if m.arenas.ptrs.d_lev_draft == unsafe { nil } || m.arenas.ptrs.lev_draft_cap < max_lev {
						if m.arenas.ptrs.d_lev_draft != unsafe { nil } {
							cuda.stream_synchronize(m.streams.compute)
							m.graph_runner.invalidate_captured()
							cuda.free_device(voidptr(m.arenas.ptrs.d_lev_draft))
							m.arenas.ptrs.d_lev_draft = unsafe { nil }
							m.arenas.ptrs.lev_draft_cap = 0
						}
						cap_d := if max_lev < 32 { 32 } else { max_lev }
						new_lev := m.arenas.malloc_device_reclaim(u64(cap_d) * 4)!
						m.arenas.ptrs.d_lev_draft = unsafe { &i32(new_lev) }
						m.arenas.ptrs.lev_draft_cap = cap_d
					}
					if m.arenas.ptrs.d_lev_acc == unsafe { nil } {
						m.arenas.ptrs.d_lev_acc = unsafe { &i32(m.arenas.malloc_device_reclaim(16)!) }
					}
					total_draft := batch.verify_draft_tokens.len
					mut total_acc := 0
					mut off := 0
					mut rejected := false
					mut final_bonus_ready := false
					mut lev_f16_bonus_ready := false
					mut final_bonus_row := 0
					for off < total_draft {
						c_dlen := if total_draft - off < max_lev {
							total_draft - off
						} else {
							max_lev
						}
						include_bonus := (off + c_dlen == total_draft) && (c_dlen + 1 <= chunk_cap)
						c_rows := if include_bonus { c_dlen + 1 } else { c_dlen }
						c_head_in := unsafe { voidptr(u64(head_in) + u64(off) * u64(hidden_dim) * 2) }
						rc_lm := m.run_linear(c_head_in, &lm_lin_mc, m.act.logits_f16, c_rows, hidden_dim, vocab_size)
						if rc_lm != 0 {
							return error('lm_head linear (chunked lev) failed: rc=${rc_lm}')
						}
						rc_cast := cuda.cast_f16_to_f32(m.act.logits_f16, m.act.logits, i32(c_rows * vocab_size), m.streams.compute)
						if rc_cast != 0 {
							return error('cast_f16_to_f32 (chunked lev) failed: rc=${rc_cast}')
						}
						if batch.token_bitmask.len > 0 {
							bm_words := (vocab_size + 31) >> 5
							bm_rows := if bm_words > 0 {
								batch.token_bitmask.len / bm_words
							} else {
								0
							}
							if off < bm_rows && bm_words > 0 {
								rem_bm := bm_rows - off
								eff_bm := if rem_bm < c_rows { rem_bm } else { c_rows }
								bm_bytes := u64(eff_bm * bm_words) * 4
								if m.arenas.ptrs.d_bitmask == unsafe { nil } || m.arenas.ptrs.d_bitmask_cap < bm_bytes {
									if m.arenas.ptrs.d_bitmask != unsafe { nil } {
										cuda.stream_synchronize(m.streams.compute)
										m.graph_runner.invalidate_captured()
										cuda.free_device(voidptr(m.arenas.ptrs.d_bitmask))
										m.arenas.ptrs.d_bitmask = unsafe { nil }
										m.arenas.ptrs.d_bitmask_cap = 0
									}
									m.arenas.ptrs.d_bitmask = unsafe { &u32(m.arenas.malloc_device_reclaim(bm_bytes)!) }
									m.arenas.ptrs.d_bitmask_cap = bm_bytes
								}
								bm_src := unsafe { voidptr(&batch.token_bitmask[off * bm_words]) }
								m.arenas.stage_aux_h2d_async(voidptr(m.arenas.ptrs.d_bitmask), bm_src, bm_bytes)!
								rc_bm := cuda.apply_token_bitmask_f32(m.act.logits, m.arenas.ptrs.d_bitmask, i32(vocab_size), i32(eff_bm), m.streams.compute)
								if rc_bm != 0 {
									return error('apply_token_bitmask_f32 (chunked lev) failed: rc=${rc_bm}')
								}
							}
						}
						if lb_valid_mc > 0 {
							for sr := 0; sr < c_rows; sr++ {
								row_logits := unsafe { &f32(u64(m.act.logits) + u64(sr) * u64(vocab_size) * 4) }
								rc_lb := cuda.apply_logit_bias_f32(row_logits, m.arenas.bias.d_ids, m.arenas.bias.d_deltas, lb_valid_mc, vocab_size, m.streams.compute)
								if rc_lb != 0 {
									return error('apply_logit_bias_f32 (chunked lev) failed: rc=${rc_lb}')
								}
							}
						}
						if batch.min_p > 0.0 {
							inv_temp := if batch.temperature > 1e-6 {
								f32(1.0) / batch.temperature
							} else {
								f32(1.0)
							}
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
						m.arenas.stage_aux_h2d_async(voidptr(m.arenas.ptrs.d_lev_draft), draft_src, u64(c_dlen) * 4)!
						// Require off == 0 and include_bonus so d_lev_probs stays aligned and row c_dlen is in bounds.
						lev_f16_ok := m.cfg.kv_codec == 'lev_f16' && off == 0 && include_bonus
							&& m.act.logits_f16 != unsafe { nil }
							&& m.arenas.ptrs.d_lev_probs != unsafe { nil }
							&& m.arenas.ptrs.d_lev_bonus != unsafe { nil }
							&& batch.top_k <= 0 && batch.top_p >= 1.0 && batch.min_p <= 0.0
							&& batch.token_bitmask.len == 0 && batch.logit_bias.len == 0
						rc_lv := if lev_f16_ok {
							cuda.spec_leviathan_verify_f16(m.arenas.ptrs.d_lev_acc, m.arenas.ptrs.d_lev_bonus, m.act.logits_f16, m.arenas.ptrs.d_lev_draft, m.arenas.ptrs.d_lev_probs, c_dlen, vocab_size, batch.temperature, batch.top_p, batch.top_k, eff_seed_mc ^ u64(off), m.streams.compute)
						} else {
							cuda.spec_leviathan_accept_f32(m.arenas.ptrs.d_lev_acc, m.act.logits, m.arenas.ptrs.d_lev_draft, i32(c_dlen), i32(vocab_size), batch.temperature, eff_seed_mc ^ u64(off), m.streams.compute)
						}
						if rc_lv != 0 {
							op_lv := if lev_f16_ok { 'spec_leviathan_verify_f16' } else { 'spec_leviathan_accept_f32' }
							return error('${op_lv} (chunked) failed: rc=${rc_lv}')
						}
						if m.arenas.ptrs.lev_acc_pinned == unsafe { nil } {
							m.arenas.ptrs.lev_acc_pinned = cuda.malloc_host_pinned(16)!
						}
						acc_host_ptr := unsafe { &i32(m.arenas.ptrs.lev_acc_pinned) }
						unsafe {
							*acc_host_ptr = 0
						}
						host_dma_in_flight = true
						rc_la_cp := cuda.memcpy_async(m.arenas.ptrs.lev_acc_pinned, voidptr(m.arenas.ptrs.d_lev_acc), 4, cuda.cuda_memcpy_device_to_host, m.streams.compute)
						if rc_la_cp != 0 {
							return error('memcpy_async(leviathan_accept chunked) failed: rc=${rc_la_cp}')
						}
						rc_la_sy := cuda.stream_synchronize(m.streams.compute)
						if rc_la_sy != 0 {
							return error('stream_synchronize(leviathan_accept chunked) failed: rc=${rc_la_sy}')
						}
						host_dma_in_flight = false
						m.arenas.mark_compute_stream_synced()
						mut acc_n := int(unsafe { *acc_host_ptr })
						if acc_n < 0 {
							acc_n = 0
						} else if acc_n > c_dlen {
							acc_n = c_dlen
						}
						total_acc += acc_n
						if acc_n < c_dlen {
							if lev_f16_ok {
								rc_bc := cuda.memcpy_async(m.act.d_out_tokens, voidptr(m.arenas.ptrs.d_lev_bonus), 4, cuda.cuda_memcpy_device_to_device, m.streams.compute)
								if rc_bc != 0 {
									return error('memcpy_async(chunked_lev_bonus) failed: rc=${rc_bc}')
								}
							} else {
								bonus_logits := unsafe { &f32(u64(m.act.logits) + u64(acc_n) * u64(vocab_size) * 4) }
								bonus_seed := eff_seed_mc ^ u64(0x9E3779B97F4A7C15)
								rc_bs := cuda.sample_top_k_p(bonus_logits, unsafe { nil }, unsafe { nil }, m.act.d_out_tokens, m.act.d_out_logprob, 1, i32(vocab_size), 0, batch.temperature, 0, f32(1.0), f32(1.0), f32(0.0), f32(0.0), bonus_seed, m.streams.compute)
								if rc_bs != 0 {
									return error('sample_top_k_p(chunked_lev_bonus) failed: rc=${rc_bs}')
								}
							}
							rejected = true
							break
						}
						if include_bonus {
							final_bonus_ready = true
							lev_f16_bonus_ready = lev_f16_ok
							final_bonus_row = c_dlen
						}
						off += c_dlen
					}
					if !rejected {
						if final_bonus_ready {
							if lev_f16_bonus_ready {
								rc_bc := cuda.memcpy_async(m.act.d_out_tokens, voidptr(m.arenas.ptrs.d_lev_bonus), 4, cuda.cuda_memcpy_device_to_device, m.streams.compute)
								if rc_bc != 0 {
									return error('memcpy_async(chunked_lev_final_bonus) failed: rc=${rc_bc}')
								}
							} else {
								bonus_logits := unsafe { &f32(u64(m.act.logits) + u64(final_bonus_row) * u64(vocab_size) * 4) }
								bonus_seed := eff_seed_mc ^ u64(0x9E3779B97F4A7C15)
								rc_bs := cuda.sample_top_k_p(bonus_logits, unsafe { nil }, unsafe { nil }, m.act.d_out_tokens, m.act.d_out_logprob, 1, i32(vocab_size), 0, batch.temperature, 0, f32(1.0), f32(1.0), f32(0.0), f32(0.0), bonus_seed, m.streams.compute)
								if rc_bs != 0 {
									return error('sample_top_k_p(chunked_lev_final_bonus) failed: rc=${rc_bs}')
								}
							}
						} else {
							b_head_in := unsafe { voidptr(u64(head_in) + u64(total_draft) * u64(hidden_dim) * 2) }
							rc_lm := m.run_linear(b_head_in, &lm_lin_mc, m.act.logits_f16, 1, hidden_dim, vocab_size)
							if rc_lm != 0 {
								return error('lm_head linear (chunked lev bonus) failed: rc=${rc_lm}')
							}
							rc_cast := cuda.cast_f16_to_f32(m.act.logits_f16, m.act.logits, i32(vocab_size), m.streams.compute)
							if rc_cast != 0 {
								return error('cast_f16_to_f32 (chunked lev bonus) failed: rc=${rc_cast}')
							}
							if batch.token_bitmask.len > 0 {
								bm_words := (vocab_size + 31) >> 5
								bm_rows := if bm_words > 0 {
									batch.token_bitmask.len / bm_words
								} else {
									0
								}
								if total_draft < bm_rows && bm_words > 0 {
									bm_bytes := u64(bm_words) * 4
									if m.arenas.ptrs.d_bitmask == unsafe { nil } || m.arenas.ptrs.d_bitmask_cap < bm_bytes {
										if m.arenas.ptrs.d_bitmask != unsafe { nil } {
											cuda.stream_synchronize(m.streams.compute)
											m.graph_runner.invalidate_captured()
											cuda.free_device(voidptr(m.arenas.ptrs.d_bitmask))
											m.arenas.ptrs.d_bitmask = unsafe { nil }
											m.arenas.ptrs.d_bitmask_cap = 0
										}
										m.arenas.ptrs.d_bitmask = unsafe { &u32(m.arenas.malloc_device_reclaim(bm_bytes)!) }
										m.arenas.ptrs.d_bitmask_cap = bm_bytes
									}
									bm_src := unsafe { voidptr(&batch.token_bitmask[total_draft * bm_words]) }
									m.arenas.stage_aux_h2d_async(voidptr(m.arenas.ptrs.d_bitmask), bm_src, bm_bytes)!
									rc_bm := cuda.apply_token_bitmask_f32(m.act.logits, m.arenas.ptrs.d_bitmask, i32(vocab_size), 1, m.streams.compute)
									if rc_bm != 0 {
										return error('apply_token_bitmask_f32 (chunked lev bonus) failed: rc=${rc_bm}')
									}
								}
							}
							if lb_valid_mc > 0 {
								rc_lb := cuda.apply_logit_bias_f32(m.act.logits, m.arenas.bias.d_ids, m.arenas.bias.d_deltas, lb_valid_mc, vocab_size, m.streams.compute)
								if rc_lb != 0 {
									return error('apply_logit_bias_f32 (chunked lev bonus) failed: rc=${rc_lb}')
								}
							}
							if batch.min_p > 0.0 {
								inv_temp := if batch.temperature > 1e-6 {
									f32(1.0) / batch.temperature
								} else {
									f32(1.0)
								}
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
					for off := 0; off < sample_rows; off += chunk_cap {
						c_rows := if off + chunk_cap <= sample_rows {
							chunk_cap
						} else {
							sample_rows - off
						}
						c_head_in := unsafe { voidptr(u64(head_in) + u64(off) * u64(hidden_dim) * 2) }
						if m.act.lm_head_w != unsafe { nil } && m.act.logits_f16 != unsafe { nil } {
							rc_lm := m.run_linear(c_head_in, &lm_lin_mc, m.act.logits_f16, c_rows, hidden_dim, vocab_size)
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
							bm_rows := if bm_words > 0 {
								batch.token_bitmask.len / bm_words
							} else {
								0
							}
							if off < bm_rows && bm_words > 0 {
								rem_bm := bm_rows - off
								eff_bm := if rem_bm < c_rows { rem_bm } else { c_rows }
								bm_bytes := u64(eff_bm * bm_words) * 4
								if m.arenas.ptrs.d_bitmask == unsafe { nil } || m.arenas.ptrs.d_bitmask_cap < bm_bytes {
									if m.arenas.ptrs.d_bitmask != unsafe { nil } {
										cuda.stream_synchronize(m.streams.compute)
										m.graph_runner.invalidate_captured()
										cuda.free_device(voidptr(m.arenas.ptrs.d_bitmask))
										m.arenas.ptrs.d_bitmask = unsafe { nil }
										m.arenas.ptrs.d_bitmask_cap = 0
									}
									m.arenas.ptrs.d_bitmask = unsafe { &u32(m.arenas.malloc_device_reclaim(bm_bytes)!) }
									m.arenas.ptrs.d_bitmask_cap = bm_bytes
								}
								bm_src := unsafe { voidptr(&batch.token_bitmask[off * bm_words]) }
								m.arenas.stage_aux_h2d_async(voidptr(m.arenas.ptrs.d_bitmask), bm_src, bm_bytes)!
								rc_bm := cuda.apply_token_bitmask_f32(m.act.logits, m.arenas.ptrs.d_bitmask, i32(vocab_size), i32(eff_bm), m.streams.compute)
								if rc_bm != 0 {
									return error('apply_token_bitmask_f32 (chunked) failed: rc=${rc_bm}')
								}
							}
						}
						if lb_valid_mc > 0 && cuda.is_cuda_enabled() && m.act.logits != unsafe { nil } {
							for sr := 0; sr < c_rows; sr++ {
								row_logits := unsafe { &f32(u64(m.act.logits) + u64(sr) * u64(vocab_size) * 4) }
								rc_lb := cuda.apply_logit_bias_f32(row_logits, m.arenas.bias.d_ids, m.arenas.bias.d_deltas, lb_valid_mc, vocab_size, m.streams.compute)
								if rc_lb != 0 {
									return error('apply_logit_bias_f32 (chunked) failed: rc=${rc_lb}')
								}
							}
						}
						c_out_tok := unsafe { &i32(u64(m.act.d_out_tokens) + u64(off) * 4) }
						c_out_lp := if m.act.d_out_logprob != unsafe { nil } {
							unsafe { &f32(u64(m.act.d_out_logprob) + u64(off) * 4) }
						} else {
							unsafe { &f32(nil) }
						}
						c_seed := if batch.temperature <= 0.0 {
							u64(0)
						} else {
							eff_seed_mc ^ u64(off)
						}
						m.sample_prepared_logits_rows(batch, sample_rows, off, c_rows, vocab_size,
							has_penalties, c_seed, c_out_tok, c_out_lp, 'chunked')!
					}
				}
			} else if !used_fast_sample {
				if m.act.lm_head_w == unsafe { nil } || m.act.logits_f16 == unsafe { nil } {
					return error('run_lm_head_and_sample: lm_head_w or logits_f16 is nil (lm_head_w_nil=${m.act.lm_head_w == unsafe { nil }}, logits_f16_nil=${m.act.logits_f16 == unsafe { nil }})')
				}
				{
					lm_lin := m.lm_head_linear()
					rc_lm := m.run_linear(head_in, &lm_lin, m.act.logits_f16, sample_rows, hidden_dim, vocab_size)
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
						if m.arenas.ptrs.d_bitmask == unsafe { nil } || m.arenas.ptrs.d_bitmask_cap < bm_bytes {
							if m.arenas.ptrs.d_bitmask != unsafe { nil } {
								cuda.stream_synchronize(m.streams.compute)
								m.graph_runner.invalidate_captured()
								cuda.free_device(voidptr(m.arenas.ptrs.d_bitmask))
								m.arenas.ptrs.d_bitmask = unsafe { nil }
								m.arenas.ptrs.d_bitmask_cap = 0
							}
							m.arenas.ptrs.d_bitmask = unsafe { &u32(m.arenas.malloc_device_reclaim(bm_bytes)!) }
							m.arenas.ptrs.d_bitmask_cap = bm_bytes
						}
						m.arenas.stage_aux_h2d_async(voidptr(m.arenas.ptrs.d_bitmask), batch.token_bitmask.data, bm_bytes)!
						rc_bm := cuda.apply_token_bitmask_f32(m.act.logits, m.arenas.ptrs.d_bitmask, i32(vocab_size), i32(eff_bm_rows), m.streams.compute)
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
						if m.arenas.bias.cap < valid_n {
							if m.arenas.bias.ids_pinned != unsafe { nil } {
								rc_bi_sy := cuda.stream_synchronize(m.streams.compute)
								if rc_bi_sy != 0 {
									return error('stream_synchronize(logit_bias grow) failed: rc=${rc_bi_sy}')
								}
								m.graph_runner.invalidate_captured()
								cuda.free_host_pinned(m.arenas.bias.ids_pinned)
								cuda.free_host_pinned(m.arenas.bias.deltas_pinned)
								cuda.free_device(voidptr(m.arenas.bias.d_ids))
								cuda.free_device(voidptr(m.arenas.bias.d_deltas))
								m.arenas.bias.ids_pinned = unsafe { nil }
								m.arenas.bias.deltas_pinned = unsafe { nil }
								m.arenas.bias.d_ids = unsafe { nil }
								m.arenas.bias.d_deltas = unsafe { nil }
								m.arenas.bias.cap = 0
							}
							new_cap := if valid_n < 256 { 256 } else { valid_n }
							new_ids_p := cuda.malloc_host_pinned(u64(new_cap) * 4)!
							new_deltas_p := cuda.malloc_host_pinned(u64(new_cap) * 4) or {
								cuda.free_host_pinned(new_ids_p)
								return err
							}
							new_d_ids := cuda.malloc_device(u64(new_cap) * 4) or {
								cuda.free_host_pinned(new_deltas_p)
								cuda.free_host_pinned(new_ids_p)
								return err
							}
							new_d_deltas := cuda.malloc_device(u64(new_cap) * 4) or {
								cuda.free_device(new_d_ids)
								cuda.free_host_pinned(new_deltas_p)
								cuda.free_host_pinned(new_ids_p)
								return err
							}
							m.arenas.bias.ids_pinned = new_ids_p
							m.arenas.bias.deltas_pinned = new_deltas_p
							m.arenas.bias.d_ids = unsafe { &i32(new_d_ids) }
							m.arenas.bias.d_deltas = unsafe { &f32(new_d_deltas) }
							m.arenas.bias.cap = new_cap
						}
						mut p_ids := unsafe { &i32(m.arenas.bias.ids_pinned) }
						mut p_deltas := unsafe { &f32(m.arenas.bias.deltas_pinned) }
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
						host_dma_in_flight = true
						rc_lb_ids := cuda.memcpy_async(voidptr(m.arenas.bias.d_ids), m.arenas.bias.ids_pinned, u64(valid_n) * 4, cuda.cuda_memcpy_host_to_device, m.streams.compute)
						if rc_lb_ids != 0 {
							return error('memcpy_async(logit_bias ids) failed: rc=${rc_lb_ids}')
						}
						rc_lb_deltas := cuda.memcpy_async(voidptr(m.arenas.bias.d_deltas), m.arenas.bias.deltas_pinned, u64(valid_n) * 4, cuda.cuda_memcpy_host_to_device, m.streams.compute)
						if rc_lb_deltas != 0 {
							return error('memcpy_async(logit_bias deltas) failed: rc=${rc_lb_deltas}')
						}
						for sr := 0; sr < sample_rows; sr++ {
							row_logits := unsafe { &f32(u64(m.act.logits) + u64(sr) * u64(vocab_size) * 4) }
							rc_lb := cuda.apply_logit_bias_f32(row_logits, m.arenas.bias.d_ids, m.arenas.bias.d_deltas, valid_n, vocab_size, m.streams.compute)
							if rc_lb != 0 {
								return error('apply_logit_bias_f32 failed: rc=${rc_lb}')
							}
						}
					}
				}
				if batch.row_samplers.len == sample_rows && sample_rows > 1 {
					m.sample_prepared_logits_rows(batch, sample_rows, 0, sample_rows, vocab_size,
						has_penalties, batch.rng_seed, m.act.d_out_tokens, m.act.d_out_logprob, 'full')!
				} else {
					can_leviathan_shape := m.cfg.spec_leviathan_enabled && !batch.is_prefill && bsz == 1 && batch.temperature > 0.0
						&& batch.verify_draft_tokens.len > 0
						&& sample_rows == batch.verify_draft_tokens.len + 1
						&& !batch.want_logprobs
						&& batch.token_bitmask.len == 0 && batch.logit_bias.len == 0
						&& cuda.is_cuda_enabled()
					if can_leviathan_shape {
						mut d_hist_ptr := unsafe { &i32(nil) }
						mut d_hist_lens_ptr := unsafe { &i32(nil) }
						mut hist_stride := i32(0)
						mut pen_applied := false
						if has_penalties {
							is_verify_rows := true
							row_stride := pack_history_with_draft_prefix(batch.history_tokens,
								batch.verify_draft_tokens, is_verify_rows, 0, sample_rows,
								mut m.arenas.ptrs.host_hist_scratch, mut m.arenas.ptrs.host_lens_scratch)
							if row_stride > 0 {
								hist_stride = i32(row_stride)
								need_hist_b := u64(sample_rows) * u64(row_stride) * 4
								need_lens_b := u64(sample_rows) * 4
								m.ensure_penalty_bufs(need_hist_b, need_lens_b)!
								m.arenas.stage_aux_h2d_async(voidptr(m.arenas.ptrs.d_history), m.arenas.ptrs.host_hist_scratch.data, need_hist_b)!
								m.arenas.stage_aux_h2d_async(voidptr(m.arenas.ptrs.d_hist_lens), m.arenas.ptrs.host_lens_scratch.data, need_lens_b)!
								d_hist_ptr = m.arenas.ptrs.d_history
								d_hist_lens_ptr = m.arenas.ptrs.d_hist_lens
							}
						}
						split_pen := has_penalties && (batch.rep_penalty > 0.0 && batch.rep_penalty != 1.0)
							&& (batch.freq_penalty != 0.0 || batch.pres_penalty != 0.0)
						if split_pen && d_hist_ptr != unsafe { nil } && m.act.logits != unsafe { nil } {
							rc_pen1 := cuda.apply_penalties_f32(m.act.logits, d_hist_ptr, d_hist_lens_ptr, i32(sample_rows), i32(vocab_size), hist_stride, batch.rep_penalty, f32(0.0), f32(0.0), m.streams.compute)
							if rc_pen1 != 0 {
								return error('apply_penalties_f32(rep) failed: rc=${rc_pen1}')
							}
							m.stage_and_apply_penalties_offset(m.act.logits, batch.gen_history_tokens, batch.verify_draft_tokens, true, 0, sample_rows, vocab_size, f32(1.0), batch.freq_penalty, batch.pres_penalty)!
							pen_applied = true
						} else if has_penalties && d_hist_ptr != unsafe { nil } && m.act.logits != unsafe { nil } {
							rc_pen := cuda.apply_penalties_f32(m.act.logits, d_hist_ptr, d_hist_lens_ptr, i32(sample_rows), i32(vocab_size), hist_stride, batch.rep_penalty, batch.freq_penalty, batch.pres_penalty, m.streams.compute)
							if rc_pen != 0 {
								return error('apply_penalties_f32 failed: rc=${rc_pen}')
							}
							pen_applied = true
						}
						if batch.temperature > 0.0 && batch.min_p > 0.0 && m.act.logits != unsafe { nil } {
							inv_temp := if batch.temperature > 1e-6 {
								f32(1.0) / batch.temperature
							} else {
								f32(1.0)
							}
							rc_mp := cuda.min_p_filter_f32(m.act.logits, i32(vocab_size), i32(sample_rows), batch.min_p, inv_temp, m.streams.compute)
							if rc_mp != 0 {
								return error('min_p_filter_f32 failed: rc=${rc_mp}')
							}
						}
						eff_seed := batch.rng_seed
						if !has_penalties || pen_applied {
							d_len := batch.verify_draft_tokens.len
							lev_step_cap := 32
							need_lev_buf := if d_len < lev_step_cap { d_len } else { lev_step_cap }
							if m.arenas.ptrs.d_lev_draft == unsafe { nil } || m.arenas.ptrs.lev_draft_cap < need_lev_buf {
								if m.arenas.ptrs.d_lev_draft != unsafe { nil } {
									cuda.stream_synchronize(m.streams.compute)
									m.graph_runner.invalidate_captured()
									cuda.free_device(voidptr(m.arenas.ptrs.d_lev_draft))
									m.arenas.ptrs.d_lev_draft = unsafe { nil }
									m.arenas.ptrs.lev_draft_cap = 0
								}
								cap_d := if need_lev_buf < 32 { 32 } else { need_lev_buf }
								new_lev := m.arenas.malloc_device_reclaim(u64(cap_d) * 4)!
								m.arenas.ptrs.d_lev_draft = unsafe { &i32(new_lev) }
								m.arenas.ptrs.lev_draft_cap = cap_d
							}
							if m.arenas.ptrs.d_lev_acc == unsafe { nil } {
								m.arenas.ptrs.d_lev_acc = unsafe { &i32(m.arenas.malloc_device_reclaim(16)!) }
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
								c_dlen := if d_len - lev_off < lev_step_cap {
									d_len - lev_off
								} else {
									lev_step_cap
								}
								row_logits := unsafe { &f32(u64(m.act.logits) + u64(lev_off) * u64(vocab_size) * 4) }
								draft_src := unsafe { voidptr(&batch.verify_draft_tokens[lev_off]) }
								m.arenas.stage_aux_h2d_async(voidptr(m.arenas.ptrs.d_lev_draft), draft_src, u64(c_dlen) * 4)!
								step_seed := if lev_off == 0 {
									eff_seed
								} else {
									eff_seed ^ u64(lev_off)
								}
								rc_lv := cuda.spec_leviathan_accept_f32(m.arenas.ptrs.d_lev_acc, row_logits, m.arenas.ptrs.d_lev_draft, i32(c_dlen), i32(vocab_size), batch.temperature, step_seed, m.streams.compute)
								if rc_lv != 0 {
									return error('spec_leviathan_accept_f32 failed: rc=${rc_lv}')
								}
								if m.arenas.ptrs.lev_acc_pinned == unsafe { nil } {
									m.arenas.ptrs.lev_acc_pinned = cuda.malloc_host_pinned(16)!
								}
								acc_host_ptr := unsafe { &i32(m.arenas.ptrs.lev_acc_pinned) }
								unsafe {
									*acc_host_ptr = 0
								}
								host_dma_in_flight = true
								rc_lev_cp := cuda.memcpy_async(m.arenas.ptrs.lev_acc_pinned, voidptr(m.arenas.ptrs.d_lev_acc), 4, cuda.cuda_memcpy_device_to_host, m.streams.compute)
								if rc_lev_cp != 0 {
									return error('memcpy_async(leviathan_accept) failed: rc=${rc_lev_cp}')
								}
								rc_lev_sync := cuda.stream_synchronize(m.streams.compute)
								if rc_lev_sync != 0 {
									return error('stream_synchronize(leviathan_accept) failed: rc=${rc_lev_sync}')
								}
								host_dma_in_flight = false
								m.arenas.mark_compute_stream_synced()
								mut step_acc := int(unsafe { *acc_host_ptr })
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
							eff_rep := if pen_applied { f32(1.0) } else { batch.rep_penalty }
							eff_freq := if pen_applied { f32(0.0) } else { batch.freq_penalty }
							eff_pres := if pen_applied { f32(0.0) } else { batch.pres_penalty }
							rc_samp := cuda.sample_top_k_p(m.act.logits, d_hist_ptr, d_hist_lens_ptr, m.act.d_out_tokens, m.act.d_out_logprob, i32(sample_rows), i32(vocab_size), hist_stride, batch.temperature, i32(batch.top_k), batch.top_p, eff_rep, eff_freq, eff_pres, eff_seed, m.streams.compute)
							if rc_samp != 0 {
								return error('sample_top_k_p failed: rc=${rc_samp}')
							}
						}
					} else if sample_rows == 2 && batch.temperature <= 0.0 && !has_penalties
						&& batch.token_bitmask.len == 0 && batch.logit_bias.len == 0
						&& !batch.want_logprobs && batch.row_samplers.len == 0
						&& batch.candidate_token_ids.len == 0 && !m.obs_active()
						&& vocab_size > 0 && m.act.logits != unsafe { nil }
						&& m.act.d_out_tokens != unsafe { nil } && cuda.is_cuda_enabled() {
						// FP32 row-major logits stride = vocab_size * 4 bytes (full non-chunked buffer: sample_rows <= chunk_cap).
						logits0 := unsafe { &f32(m.act.logits) }
						logits1 := unsafe { &f32(u64(m.act.logits) + u64(vocab_size) * 4) }
						rc_da := cuda.common_dual_argmax_f32(logits0, logits1, i32(vocab_size),
							m.act.d_out_tokens, m.streams.compute)
						if rc_da != 0 {
							return error('common_dual_argmax_f32 failed: rc=${rc_da}')
						}
						used_fast_sample = true
					} else {
						eff_seed := if batch.temperature <= 0.0 { u64(0) } else { batch.rng_seed }
						m.sample_prepared_logits_rows(batch, sample_rows, 0, sample_rows, vocab_size,
							has_penalties, eff_seed, m.act.d_out_tokens, m.act.d_out_logprob, 'full')!
					}
				}
			}
		} else if !m.logit_probe_done && !m.act.lm_head_exl3 {
			m.probe_logits(m.act.logits, i32(vocab_size))
		}
		d2h_bytes := u64(sample_rows) * 8
		d2h_rows := if leviathan_used { 1 } else { sample_rows }
		copy_logprob := should_copy_sample_logprob(full_graph_executed, used_fast_sample, m.act.d_out_logprob != unsafe { nil })
		if batch.want_logprobs && !copy_logprob {
			return error('run_lm_head_and_sample: logprobs requested but unavailable (full_graph=${full_graph_executed}, fast_sample=${used_fast_sample}, d_out_logprob_nil=${m.act.d_out_logprob == unsafe { nil }})')
		}
		if d2h_bytes > 0 && cuda.is_cuda_enabled() {
			if m.arenas.pinned.sample_out_pinned == unsafe { nil } || m.arenas.pinned.sample_out_cap < d2h_bytes {
				if m.arenas.pinned.sample_out_pinned != unsafe { nil } {
					rc_so_sy := cuda.stream_synchronize(m.streams.compute)
					if rc_so_sy != 0 {
						return error('stream_synchronize(sample_out_pinned grow) failed: rc=${rc_so_sy}')
					}
					cuda.free_host_pinned(m.arenas.pinned.sample_out_pinned)
					m.arenas.pinned.sample_out_pinned = unsafe { nil }
					m.arenas.pinned.sample_out_cap = 0
				}
				cap_b := if d2h_bytes < u64(64) { u64(64) } else { d2h_bytes }
				new_sout := cuda.malloc_host_pinned(cap_b)!
				m.arenas.pinned.sample_out_pinned = new_sout
				m.arenas.pinned.sample_out_cap = cap_b
			}
			tok_dst := m.arenas.pinned.sample_out_pinned
			lp_dst := unsafe { voidptr(u64(m.arenas.pinned.sample_out_pinned) + u64(sample_rows) * 4) }
			host_dma_in_flight = true
			rc_tok_cp := cuda.memcpy_async(tok_dst, m.act.d_out_tokens, u64(d2h_rows) * 4, cuda.cuda_memcpy_device_to_host, m.streams.compute)
			if rc_tok_cp != 0 {
				return error('memcpy_async(sample_out tokens) failed: rc=${rc_tok_cp}')
			}
			if copy_logprob {
				rc_lp_cp := cuda.memcpy_async(lp_dst, m.act.d_out_logprob, u64(d2h_rows) * 4, cuda.cuda_memcpy_device_to_host, m.streams.compute)
				if rc_lp_cp != 0 {
					return error('memcpy_async(sample_out logprobs) failed: rc=${rc_lp_cp}')
				}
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
				rc_cand_cp := cuda.memcpy_async(cand_host_f16.data, src_ptr, u64(n_f16) * 2, cuda.cuda_memcpy_device_to_host, m.streams.compute)
				if rc_cand_cp != 0 {
					return error('memcpy_async(sample_out candidates) failed: rc=${rc_cand_cp}')
				}
			}
			if m.arenas.pinned.sample_sync_ev == unsafe { nil } {
				m.arenas.pinned.sample_sync_ev = cuda.event_create()
			}
			rc_ev_sync := cuda.event_poll_sync(m.arenas.pinned.sample_sync_ev, m.streams.compute)
			if rc_ev_sync != 0 {
				return error('event_poll_sync(sample_out) failed: rc=${rc_ev_sync}')
			}
			host_dma_in_flight = false
			m.arenas.mark_compute_stream_synced()
			// Compute waited on dma via record_dma_wait_compute, so prior PLE DMA is complete.
			m.ple_state.ple_dma_slot_in_flight[0] = false
			m.ple_state.ple_dma_slot_in_flight[1] = false
			m.ple_state.ple_dma_in_flight = false
			pinned_toks := unsafe { &i32(tok_dst) }
			pinned_lps := unsafe { &f32(lp_dst) }
			leviathan_bonus = unpack_sample_outputs(pinned_toks, pinned_lps, sample_rows,
				copy_logprob, leviathan_used, leviathan_accepted, batch.verify_draft_tokens,
				mut out_toks, mut out_lps)
			if want_cands {
				out_batch_cand_logits = [][]f32{len: n_cand_rows, init: []f32{len: batch.candidate_token_ids.len}}
				for r := 0; r < n_cand_rows; r++ {
					row_off := r * vocab_size
					for ci, tid in batch.candidate_token_ids {
						idx := int(tid)
						if idx >= 0 && idx < vocab_size {
							out_batch_cand_logits[r][ci] = adapters.f16_u16_to_f32(cand_host_f16[row_off + idx])
						} else {
							out_batch_cand_logits[r][ci] = f32(-1e30)
						}
					}
				}
				if out_batch_cand_logits.len > 0 {
					if m.cfg.cjk_head_block {
						for r := 0; r < out_batch_cand_logits.len; r++ {
							_ = dflash.apply_cached_cjk_head_block_candidates_row(mut out_batch_cand_logits[r], batch.candidate_token_ids, batch.row_prompt_has_cjk, r)
						}
					}
					out_cand_logits = out_batch_cand_logits[0].clone()
				}
			}
		} else {
			m.streams.dma_d2h_sync(out_toks.data, m.act.d_out_tokens, u64(d2h_rows) * 4)
			if copy_logprob {
				m.streams.dma_d2h_sync(out_lps.data, m.act.d_out_logprob, u64(d2h_rows) * 4)
			}
			leviathan_bonus = unpack_sample_outputs(unsafe { &i32(out_toks.data) },
				unsafe { &f32(out_lps.data) }, sample_rows, copy_logprob, leviathan_used,
				leviathan_accepted, batch.verify_draft_tokens, mut out_toks, mut out_lps)
			if batch.candidate_token_ids.len > 0 && m.act.logits_f16 != unsafe { nil } && vocab_size > 0 {
				is_multi_cand := rows == bsz && bsz > 1
				n_cand_rows := if is_multi_cand { sample_rows } else { 1 }
				src_row_start := if is_multi_cand { 0 } else { sample_rows - 1 }
				n_f16 := n_cand_rows * vocab_size
				mut cand_host_f16 := []u16{len: n_f16}
				src_ptr := unsafe { voidptr(u64(m.act.logits_f16) + u64(src_row_start) * u64(vocab_size) * 2) }
				m.streams.dma_d2h_sync(cand_host_f16.data, src_ptr, u64(n_f16) * 2)
				out_batch_cand_logits = [][]f32{len: n_cand_rows, init: []f32{len: batch.candidate_token_ids.len}}
				for r := 0; r < n_cand_rows; r++ {
					row_off := r * vocab_size
					for ci, tid in batch.candidate_token_ids {
						idx := int(tid)
						if idx >= 0 && idx < vocab_size {
							out_batch_cand_logits[r][ci] = adapters.f16_u16_to_f32(cand_host_f16[row_off + idx])
						} else {
							out_batch_cand_logits[r][ci] = f32(-1e30)
						}
					}
				}
				if out_batch_cand_logits.len > 0 {
					if m.cfg.cjk_head_block {
						for r := 0; r < out_batch_cand_logits.len; r++ {
							_ = dflash.apply_cached_cjk_head_block_candidates_row(mut out_batch_cand_logits[r], batch.candidate_token_ids, batch.row_prompt_has_cjk, r)
						}
					}
					out_cand_logits = out_batch_cand_logits[0].clone()
				}
			}
		}
		$if es_stage_prof ? {
			m.prof_end(.lm_head)
		}
		for si, ot in out_toks {
			if ot < 0 {
				return error('qwen4_forward_sample: invalid argmax sentinel token ${ot} (all-NaN logits at row ${si})')
			}
		}
		if !batch.dry_run && m.cfg.draft_lm_32k_enabled && m.mtp_head.active && bsz == 1 && m.mtp_rt != unsafe { nil } {
			mut saw_supp := false
			for ot in out_toks {
				if ot >= 32768 {
					if !saw_supp {
						m.sync_to_arenas()
						saw_supp = true
					}
					m.mtp_rt.record_slot_supp_tokens(int(slot0), [u32(ot)])
				}
			}
			if saw_supp {
				m.sync_from_arenas()
			}
		}
	}
	return SampleStepOut{
		out_toks:              out_toks
		out_lps:               out_lps
		out_cand_logits:       out_cand_logits
		out_batch_cand_logits: out_batch_cand_logits
		leviathan_used:        leviathan_used
		leviathan_accepted:    leviathan_accepted
		leviathan_bonus:       leviathan_bonus
	}
}

fn (mut m Qwen4ExpModel) ensure_penalty_bufs(need_hist_b u64, need_lens_b u64) ! {
	if need_hist_b > 0 && (m.arenas.ptrs.d_history == unsafe { nil } || m.arenas.ptrs.d_history_cap < need_hist_b) {
		if m.arenas.ptrs.d_history != unsafe { nil } {
			cuda.stream_synchronize(m.streams.compute)
			m.graph_runner.invalidate_captured()
			cuda.free_device(voidptr(m.arenas.ptrs.d_history))
			m.arenas.ptrs.d_history = unsafe { nil }
			m.arenas.ptrs.d_history_cap = 0
		}
		cap_h := if need_hist_b < u64(16384) { u64(16384) } else { need_hist_b }
		m.arenas.ptrs.d_history = unsafe { &i32(m.arenas.malloc_device_reclaim(cap_h)!) }
		m.arenas.ptrs.d_history_cap = cap_h
	}
	if need_lens_b > 0 && (m.arenas.ptrs.d_hist_lens == unsafe { nil } || m.arenas.ptrs.d_hist_lens_cap < need_lens_b) {
		if m.arenas.ptrs.d_hist_lens != unsafe { nil } {
			cuda.stream_synchronize(m.streams.compute)
			m.graph_runner.invalidate_captured()
			cuda.free_device(voidptr(m.arenas.ptrs.d_hist_lens))
			m.arenas.ptrs.d_hist_lens = unsafe { nil }
			m.arenas.ptrs.d_hist_lens_cap = 0
		}
		cap_l := if need_lens_b < u64(256) { u64(256) } else { need_lens_b }
		m.arenas.ptrs.d_hist_lens = unsafe { &i32(m.arenas.malloc_device_reclaim(cap_l)!) }
		m.arenas.ptrs.d_hist_lens_cap = cap_l
	}
}

fn (mut m Qwen4ExpModel) sample_prepared_logits_rows(batch &infra.ForwardBatch, sample_rows int, row_start int, c_rows int, vocab_size int, has_penalties bool, eff_seed u64, out_tokens &i32, out_logprob &f32, tag string) ! {
	if batch.row_samplers.len == sample_rows && sample_rows > 1 {
		rs_slice := batch.row_samplers[row_start..row_start + c_rows]
		if m.cfg.batch_homogeneous_sampler_enabled && can_use_batch_homog_sampler(rs_slice) {
			rs0 := rs_slice[0]
			b_has_pen := ((rs0.rep_penalty > 0.0 && rs0.rep_penalty != 1.0)
				|| rs0.freq_penalty != 0.0 || rs0.pres_penalty != 0.0)
				&& cuda.is_cuda_enabled()
			if b_has_pen && m.act.logits != unsafe { nil } {
				row_stride := pack_row_sampler_histories(rs_slice, false, mut m.arenas.ptrs.host_hist_scratch, mut m.arenas.ptrs.host_lens_scratch)
				if row_stride > 0 {
					need_h := u64(c_rows) * u64(row_stride) * 4
					need_l := u64(c_rows) * 4
					m.ensure_penalty_bufs(need_h, need_l)!
					m.arenas.stage_aux_h2d_async(voidptr(m.arenas.ptrs.d_history), m.arenas.ptrs.host_hist_scratch.data, need_h)!
					m.arenas.stage_aux_h2d_async(voidptr(m.arenas.ptrs.d_hist_lens), m.arenas.ptrs.host_lens_scratch.data, need_l)!
					b_split_pen := (rs0.rep_penalty > 0.0 && rs0.rep_penalty != 1.0)
						&& (rs0.freq_penalty != 0.0 || rs0.pres_penalty != 0.0)
					if b_split_pen {
						rc_p1 := cuda.apply_penalties_f32(m.act.logits, m.arenas.ptrs.d_history, m.arenas.ptrs.d_hist_lens, i32(c_rows), i32(vocab_size), i32(row_stride), rs0.rep_penalty, f32(0.0), f32(0.0), m.streams.compute)
						if rc_p1 != 0 {
							return error('apply_penalties_f32(${tag},batch_homog,rep) failed: rc=${rc_p1}')
						}
						gen_stride := pack_row_sampler_histories(rs_slice, true, mut m.arenas.ptrs.host_hist_scratch, mut m.arenas.ptrs.host_lens_scratch)
						if gen_stride > 0 {
							need_gh := u64(c_rows) * u64(gen_stride) * 4
							m.ensure_penalty_bufs(need_gh, need_l)!
							m.arenas.stage_aux_h2d_async(voidptr(m.arenas.ptrs.d_history), m.arenas.ptrs.host_hist_scratch.data, need_gh)!
							m.arenas.stage_aux_h2d_async(voidptr(m.arenas.ptrs.d_hist_lens), m.arenas.ptrs.host_lens_scratch.data, need_l)!
							rc_p2 := cuda.apply_penalties_f32(m.act.logits, m.arenas.ptrs.d_history, m.arenas.ptrs.d_hist_lens, i32(c_rows), i32(vocab_size), i32(gen_stride), f32(1.0), rs0.freq_penalty, rs0.pres_penalty, m.streams.compute)
							if rc_p2 != 0 {
								return error('apply_penalties_f32(${tag},batch_homog,gen) failed: rc=${rc_p2}')
							}
						}
					} else {
						rc_pen := cuda.apply_penalties_f32(m.act.logits, m.arenas.ptrs.d_history, m.arenas.ptrs.d_hist_lens, i32(c_rows), i32(vocab_size), i32(row_stride), rs0.rep_penalty, rs0.freq_penalty, rs0.pres_penalty, m.streams.compute)
						if rc_pen != 0 {
							return error('apply_penalties_f32(${tag},batch_homog) failed: rc=${rc_pen}')
						}
					}
				}
			}
			if rs0.temperature > 0.0 && rs0.min_p > 0.0 && m.act.logits != unsafe { nil } {
				inv_t := if rs0.temperature > 1e-6 {
					f32(1.0) / rs0.temperature
				} else {
					f32(1.0)
				}
				rc_mp := cuda.min_p_filter_f32(m.act.logits, i32(vocab_size), i32(c_rows), rs0.min_p, inv_t, m.streams.compute)
				if rc_mp != 0 {
					return error('min_p_filter_f32(${tag},batch_homog) failed: rc=${rc_mp}')
				}
			}
			b_seed := if rs0.temperature <= 0.0 { u64(0) } else { rs0.rng_seed }
			rc_bs := cuda.sample_top_k_p(m.act.logits, unsafe { &i32(nil) }, unsafe { &i32(nil) }, out_tokens, out_logprob, i32(c_rows), i32(vocab_size), 0, rs0.temperature, i32(rs0.top_k), rs0.top_p, f32(1.0), f32(0.0), f32(0.0), b_seed, m.streams.compute)
			if rc_bs != 0 {
				return error('sample_top_k_p(${tag},batch_homog) failed: rc=${rc_bs}')
			}
		} else {
			empty_i32 := []i32{}
			for sr := 0; sr < c_rows; sr++ {
				rs := rs_slice[sr]
				global_sr := row_start + sr
				row_logits := unsafe { &f32(u64(m.act.logits) + u64(sr) * u64(vocab_size) * 4) }
				row_out_tok := unsafe { &i32(u64(out_tokens) + u64(sr) * 4) }
				row_out_lp := if out_logprob != unsafe { nil } {
					unsafe { &f32(u64(out_logprob) + u64(sr) * 4) }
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
					m.ensure_penalty_bufs(need_h, 4)!
					m.ensure_host_penalty_scratch(h_len)
					for hi := 0; hi < h_len; hi++ {
						m.arenas.ptrs.host_hist_scratch[hi] = i32(rs.history_tokens[h_start + hi])
					}
					m.arenas.ptrs.host_lens_scratch[0] = i32(h_len)
					m.arenas.stage_aux_h2d_async(voidptr(m.arenas.ptrs.d_history), m.arenas.ptrs.host_hist_scratch.data, need_h)!
					m.arenas.stage_aux_h2d_async(voidptr(m.arenas.ptrs.d_hist_lens), m.arenas.ptrs.host_lens_scratch.data, 4)!
					r_hist_ptr = m.arenas.ptrs.d_history
					r_lens_ptr = m.arenas.ptrs.d_hist_lens
				}
				mut r_pen_applied := false
				r_split_pen := r_has_pen && (rs.rep_penalty > 0.0 && rs.rep_penalty != 1.0)
					&& (rs.freq_penalty != 0.0 || rs.pres_penalty != 0.0)
				if r_split_pen && r_hist_ptr != unsafe { nil } {
					rc_pen1 := cuda.apply_penalties_f32(row_logits, r_hist_ptr, r_lens_ptr, 1, i32(vocab_size), r_hist_stride, rs.rep_penalty, f32(0.0), f32(0.0), m.streams.compute)
					if rc_pen1 != 0 {
						return error('apply_penalties_f32(${tag},row=${global_sr},rep) failed: rc=${rc_pen1}')
					}
					if rs.gen_history_tokens.len > 0 {
						m.stage_and_apply_penalties_offset(row_logits, rs.gen_history_tokens, empty_i32, false, 0, 1, vocab_size, f32(1.0), rs.freq_penalty, rs.pres_penalty)!
					}
					r_pen_applied = true
				} else if r_has_pen && rs.temperature > 0.0 && rs.min_p > 0.0 && r_hist_ptr != unsafe { nil } {
					rc_pen := cuda.apply_penalties_f32(row_logits, r_hist_ptr, r_lens_ptr, 1, i32(vocab_size), r_hist_stride, rs.rep_penalty, rs.freq_penalty, rs.pres_penalty, m.streams.compute)
					if rc_pen != 0 {
						return error('apply_penalties_f32(${tag},row=${global_sr}) failed: rc=${rc_pen}')
					}
					r_pen_applied = true
				}
				if rs.temperature > 0.0 && rs.min_p > 0.0 {
					inv_t := if rs.temperature > 1e-6 {
						f32(1.0) / rs.temperature
					} else {
						f32(1.0)
					}
					rc_mp := cuda.min_p_filter_f32(row_logits, i32(vocab_size), 1, rs.min_p, inv_t, m.streams.compute)
					if rc_mp != 0 {
						return error('min_p_filter_f32(${tag},row=${global_sr}) failed: rc=${rc_mp}')
					}
				}
				r_seed := if rs.temperature <= 0.0 { u64(0) } else { rs.rng_seed }
				eff_r_rep := if r_pen_applied { f32(1.0) } else { rs.rep_penalty }
				eff_r_freq := if r_pen_applied { f32(0.0) } else { rs.freq_penalty }
				eff_r_pres := if r_pen_applied { f32(0.0) } else { rs.pres_penalty }
				rc_rs := cuda.sample_top_k_p(row_logits, r_hist_ptr, r_lens_ptr, row_out_tok, row_out_lp, 1, i32(vocab_size), r_hist_stride, rs.temperature, i32(rs.top_k), rs.top_p, eff_r_rep, eff_r_freq, eff_r_pres, r_seed, m.streams.compute)
				if rc_rs != 0 {
					return error('sample_top_k_p(${tag},row=${global_sr}) failed: rc=${rc_rs}')
				}
			}
		}
		return
	}
	is_verify_rows := batch.verify_draft_tokens.len > 0 && sample_rows == batch.verify_draft_tokens.len + 1
	mut d_hist_ptr := unsafe { &i32(nil) }
	mut d_hist_lens_ptr := unsafe { &i32(nil) }
	mut hist_stride := i32(0)
	if has_penalties && cuda.is_cuda_enabled() {
		row_stride := pack_history_with_draft_prefix(batch.history_tokens, batch.verify_draft_tokens,
			is_verify_rows, row_start, c_rows, mut m.arenas.ptrs.host_hist_scratch, mut m.arenas.ptrs.host_lens_scratch)
		if row_stride > 0 {
			hist_stride = i32(row_stride)
			need_hist_b := u64(c_rows) * u64(row_stride) * 4
			need_lens_b := u64(c_rows) * 4
			m.ensure_penalty_bufs(need_hist_b, need_lens_b)!
			m.arenas.stage_aux_h2d_async(voidptr(m.arenas.ptrs.d_history), m.arenas.ptrs.host_hist_scratch.data, need_hist_b)!
			m.arenas.stage_aux_h2d_async(voidptr(m.arenas.ptrs.d_hist_lens), m.arenas.ptrs.host_lens_scratch.data, need_lens_b)!
			d_hist_ptr = m.arenas.ptrs.d_history
			d_hist_lens_ptr = m.arenas.ptrs.d_hist_lens
		}
	}
	mut pen_applied := false
	split_pen := has_penalties && (batch.rep_penalty > 0.0 && batch.rep_penalty != 1.0)
		&& (batch.freq_penalty != 0.0 || batch.pres_penalty != 0.0)
	if split_pen && d_hist_ptr != unsafe { nil } && m.act.logits != unsafe { nil } {
		rc_pen1 := cuda.apply_penalties_f32(m.act.logits, d_hist_ptr, d_hist_lens_ptr, i32(c_rows), i32(vocab_size), hist_stride, batch.rep_penalty, f32(0.0), f32(0.0), m.streams.compute)
		if rc_pen1 != 0 {
			return error('apply_penalties_f32(${tag},rep) failed: rc=${rc_pen1}')
		}
		if batch.gen_history_tokens.len > 0 || is_verify_rows {
			m.stage_and_apply_penalties_offset(m.act.logits, batch.gen_history_tokens, batch.verify_draft_tokens, is_verify_rows, row_start, c_rows, vocab_size, f32(1.0), batch.freq_penalty, batch.pres_penalty)!
		}
		pen_applied = true
	} else if has_penalties && batch.temperature > 0.0 && batch.min_p > 0.0
		&& d_hist_ptr != unsafe { nil } && m.act.logits != unsafe { nil } {
		rc_pen := cuda.apply_penalties_f32(m.act.logits, d_hist_ptr, d_hist_lens_ptr, i32(c_rows), i32(vocab_size), hist_stride, batch.rep_penalty, batch.freq_penalty, batch.pres_penalty, m.streams.compute)
		if rc_pen != 0 {
			return error('apply_penalties_f32(${tag}) failed: rc=${rc_pen}')
		}
		pen_applied = true
	}
	if batch.temperature > 0.0 && batch.min_p > 0.0 && m.act.logits != unsafe { nil } {
		inv_temp := if batch.temperature > 1e-6 {
			f32(1.0) / batch.temperature
		} else {
			f32(1.0)
		}
		rc_mp := cuda.min_p_filter_f32(m.act.logits, i32(vocab_size), i32(c_rows), batch.min_p, inv_temp, m.streams.compute)
		if rc_mp != 0 {
			return error('min_p_filter_f32(${tag}) failed: rc=${rc_mp}')
		}
	}
	eff_rep := if pen_applied { f32(1.0) } else { batch.rep_penalty }
	eff_freq := if pen_applied { f32(0.0) } else { batch.freq_penalty }
	eff_pres := if pen_applied { f32(0.0) } else { batch.pres_penalty }
	rc_samp := cuda.sample_top_k_p(m.act.logits, d_hist_ptr, d_hist_lens_ptr, out_tokens, out_logprob, i32(c_rows), i32(vocab_size), hist_stride, batch.temperature, i32(batch.top_k), batch.top_p, eff_rep, eff_freq, eff_pres, eff_seed, m.streams.compute)
	if rc_samp != 0 {
		return error('sample_top_k_p(${tag}) failed: rc=${rc_samp}')
	}
}

pub fn pack_history_with_draft_prefix(hist []u32, draft_toks []i32, is_verify_rows bool, row_start int, n_rows int, mut h_buf []i32, mut l_buf []i32) int {
	if n_rows <= 0 {
		return 0
	}
	mut max_len := 0
	for i := 0; i < n_rows; i++ {
		sr := row_start + i
		draft_cnt := if is_verify_rows {
			if sr < draft_toks.len { sr } else { draft_toks.len }
		} else {
			0
		}
		total_len := hist.len + draft_cnt
		clamped := if total_len > 4096 { 4096 } else { total_len }
		if clamped > max_len {
			max_len = clamped
		}
	}
	if max_len <= 0 {
		return 0
	}
	need_h := n_rows * max_len
	if h_buf.len < need_h {
		h_buf = []i32{len: need_h}
	}
	if l_buf.len < n_rows {
		l_buf = []i32{len: n_rows}
	}
	for i := 0; i < n_rows; i++ {
		sr := row_start + i
		draft_cnt := if is_verify_rows {
			if sr < draft_toks.len { sr } else { draft_toks.len }
		} else {
			0
		}
		total_len := hist.len + draft_cnt
		row_len := if total_len > max_len { max_len } else { total_len }
		take_draft := if draft_cnt > row_len { row_len } else { draft_cnt }
		take_hist := row_len - take_draft
		h_start := hist.len - take_hist
		buf_off := i * max_len
		for hi := 0; hi < take_hist; hi++ {
			h_buf[buf_off + hi] = i32(hist[h_start + hi])
		}
		d_start := draft_cnt - take_draft
		for di := 0; di < take_draft; di++ {
			h_buf[buf_off + take_hist + di] = draft_toks[d_start + di]
		}
		l_buf[i] = i32(row_len)
	}
	return max_len
}

fn (mut m Qwen4ExpModel) stage_and_apply_penalties_offset(logits &f32, hist []u32, draft_toks []i32, is_verify_rows bool, row_start int, n_rows int, vocab_size int, rep_pen f32, freq_pen f32, pres_pen f32) ! {
	row_stride := pack_history_with_draft_prefix(hist, draft_toks, is_verify_rows, row_start,
		n_rows, mut m.arenas.ptrs.host_hist_scratch, mut m.arenas.ptrs.host_lens_scratch)
	if row_stride <= 0 || n_rows <= 0 {
		return
	}
	need_hist_b := u64(n_rows) * u64(row_stride) * 4
	need_lens_b := u64(n_rows) * 4
	m.ensure_penalty_bufs(need_hist_b, need_lens_b)!
	m.arenas.stage_aux_h2d_async(voidptr(m.arenas.ptrs.d_history), m.arenas.ptrs.host_hist_scratch.data, need_hist_b)!
	m.arenas.stage_aux_h2d_async(voidptr(m.arenas.ptrs.d_hist_lens), m.arenas.ptrs.host_lens_scratch.data, need_lens_b)!
	rc_pen := cuda.apply_penalties_f32(logits, m.arenas.ptrs.d_history, m.arenas.ptrs.d_hist_lens, i32(n_rows), i32(vocab_size), i32(row_stride), rep_pen, freq_pen, pres_pen, m.streams.compute)
	if rc_pen != 0 {
		return error('apply_penalties_f32(split) failed: rc=${rc_pen}')
	}
}

pub fn row_samplers_are_homogeneous(rows []contracts.RowSamplerSpec) bool {
	if rows.len == 0 {
		return false
	}
	r0 := rows[0]
	for i := 1; i < rows.len; i++ {
		ri := rows[i]
		if ri.temperature != r0.temperature || ri.top_k != r0.top_k || ri.top_p != r0.top_p
			|| ri.min_p != r0.min_p || ri.rep_penalty != r0.rep_penalty
			|| ri.freq_penalty != r0.freq_penalty || ri.pres_penalty != r0.pres_penalty
			|| ri.rng_seed != r0.rng_seed {
			return false
		}
	}
	return true
}

// can_use_batch_homog_sampler gates the single-launch batched sampler fast path.
// Stochastic batches (temperature > 0) must use the per-row path because the CUDA
// kernel XORs rng_seed with the batch row index, breaking bsz=1 vs bsz>=2 seed parity
// even when rng_seed == 0.
pub fn can_use_batch_homog_sampler(rows []contracts.RowSamplerSpec) bool {
	if rows.len <= 1 || !row_samplers_are_homogeneous(rows) {
		return false
	}
	r0 := rows[0]
	return r0.temperature <= 0.0
}

pub fn pack_row_sampler_histories(rows []contracts.RowSamplerSpec, use_gen bool, mut h_buf []i32, mut l_buf []i32) int {
	if rows.len == 0 {
		return 0
	}
	mut max_len := 0
	for i := 0; i < rows.len; i++ {
		src_len := if use_gen { rows[i].gen_history_tokens.len } else { rows[i].history_tokens.len }
		clamped := if src_len > 4096 { 4096 } else { src_len }
		if clamped > max_len {
			max_len = clamped
		}
	}
	if max_len <= 0 {
		return 0
	}
	need_h := rows.len * max_len
	if h_buf.len < need_h {
		h_buf = []i32{len: need_h}
	}
	if l_buf.len < rows.len {
		l_buf = []i32{len: rows.len}
	}
	for sr := 0; sr < rows.len; sr++ {
		src := if use_gen { rows[sr].gen_history_tokens } else { rows[sr].history_tokens }
		h_len := if src.len > max_len { max_len } else { src.len }
		h_start := src.len - h_len
		row_off := sr * max_len
		for hi := 0; hi < h_len; hi++ {
			h_buf[row_off + hi] = i32(src[h_start + hi])
		}
		l_buf[sr] = i32(h_len)
	}
	return max_len
}

fn (mut m Qwen4ExpModel) ensure_host_penalty_scratch(h_len int) {
	if m.arenas.ptrs.host_hist_scratch.len < h_len {
		m.arenas.ptrs.host_hist_scratch = []i32{len: h_len}
	}
	if m.arenas.ptrs.host_lens_scratch.len < 1 {
		m.arenas.ptrs.host_lens_scratch = []i32{len: 1}
	}
}
