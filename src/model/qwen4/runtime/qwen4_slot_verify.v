module runtime

import cuda
import draft.control
import draft.methods
import math
import model.adapters
import model.dflash
import model.qwen4.infra
import sys

pub fn should_use_nvfp4_paged_prefill_gqa_tc(is_prefill bool, use_wide_fa2 bool, start_pos int, bsz int, head_dim int, num_q_heads int, num_kv_heads int, has_bt bool, cuda_on bool) bool {
	return (is_prefill || use_wide_fa2) && start_pos > 0 && bsz == 1 && head_dim <= 256
		&& num_kv_heads > 0 && (num_q_heads % num_kv_heads) == 0 && (num_q_heads / num_kv_heads) <= 8
		&& has_bt && cuda_on
}

pub fn can_use_cuda_graph_for_rows(rows int, bsz int, bucket int, is_tree_verify bool, dry_run bool, has_images bool, prof_active bool, async_attn bool, use_cuda_graph bool, is_prefill bool, ple_loaded bool, ple_gpu_ready bool, has_candidates bool) bool {
	return !dry_run && !has_images && (!is_tree_verify || rows <= 16) && !prof_active && !async_attn
		&& use_cuda_graph && !is_prefill && bucket > 0 && (!ple_loaded || ple_gpu_ready)
		&& !has_candidates && ((rows == bsz && rows >= 1 && rows <= bucket && rows <= 256)
		|| (bsz == 1 && rows > 1 && rows <= bucket && rows <= 16)
		|| (bsz >= 2 && bsz <= 8 && rows > bsz && rows <= bucket && rows <= 64))
}

pub fn should_use_cuda_graph_for_dflash_tree_verify(rows int, dry_run bool) bool {
	return !dry_run && rows > 1 && rows <= 16
}

pub fn coupled_probs_from_logits(logits []f32, temp f32) []f64 {
	if logits.len == 0 {
		return []f64{}
	}
	inv_t := if temp > 0.0 { 1.0 / f64(temp) } else { 1.0 }
	mut max_l := f64(logits[0]) * inv_t
	for i := 1; i < logits.len; i++ {
		v := f64(logits[i]) * inv_t
		if v > max_l {
			max_l = v
		}
	}
	mut probs := []f64{len: logits.len}
	mut sum := f64(0.0)
	for i := 0; i < logits.len; i++ {
		p := math.exp(f64(logits[i]) * inv_t - max_l)
		probs[i] = p
		sum += p
	}
	if sum <= 0.0 {
		return []f64{}
	}
	for i := 0; i < probs.len; i++ {
		probs[i] /= sum
	}
	return probs
}

pub fn resolve_coupled_tree_verify_step(toks []u32, parents []i32, next_tokens []i32, candidate_logits []f32, vocab_size int, answer_temp f32, base_pos int) ([]i32, []u32, u32, bool) {
	if answer_temp > 0.0 && toks.len > 0 && vocab_size > 0
		&& u64(candidate_logits.len) == u64(toks.len) * u64(vocab_size) {
		mut target_probs := [][]f64{len: toks.len}
		mut all_valid := true
		for i := 0; i < toks.len; i++ {
			row_start := i * vocab_size
			row_probs := coupled_probs_from_logits(candidate_logits[row_start..row_start + vocab_size],
				answer_temp)
			if row_probs.len != vocab_size {
				all_valid = false
				break
			}
			target_probs[i] = row_probs
		}
		if all_valid {
			cv := methods.verify_tree_coupled_non_greedy(toks, parents, target_probs, [][]f64{},
				answer_temp, u64(base_pos + 1), u64(base_pos))
			return cv.path, cv.accepted, cv.bonus, true
		}
	}
	if answer_temp > 0.0 {
		eprintln('[slot_verify] WARN: verify_dflash_tree_step falling back to greedy verify (candidate_logits.len=${candidate_logits.len}, expected ${toks.len}*${vocab_size})')
	}
	path, accepted, bonus := verify_tree_greedy(toks, parents, next_tokens)
	return path, accepted, bonus, false
}

pub fn graph_bucket_slot_key(bsz int, rows int, ple_loaded bool, slot0 int) int {
	_ = ple_loaded
	return if bsz == 1 && rows > 1 && slot0 != 0 { slot0 } else { 0 }
}

pub fn build_verify_tree_from_parents(root_tok u32, draft_toks []u32, draft_parents []i32, base_pos int) ([]u32, []i32, []i32, []u16) {
	if draft_parents.len == 0 || draft_parents.len != draft_toks.len {
		alt_d1 := if draft_toks.len > 1 { draft_toks[1] } else { u32(0) }
		return build_compact_verify_tree(root_tok, draft_toks, alt_d1, base_pos)
	}
	n_draft := if draft_toks.len > 15 { 15 } else { draft_toks.len }
	n_nodes := 1 + n_draft
	mut toks := []u32{cap: n_nodes}
	mut pos := []i32{cap: n_nodes}
	mut parents := []i32{cap: n_nodes}
	toks << root_tok
	pos << i32(base_pos)
	parents << i32(-1)
	for i := 0; i < n_draft; i++ {
		r := i + 1
		p := if draft_parents[i] >= 0 && int(draft_parents[i]) < r {
			int(draft_parents[i])
		} else {
			0
		}
		toks << draft_toks[i]
		parents << i32(p)
		pos << pos[p] + 1
	}
	mut masks := []u16{len: n_nodes}
	for r := 0; r < n_nodes; r++ {
		mut bits := u16(1 << r)
		mut p := int(parents[r])
		for hops := 0; hops < n_nodes && p >= 0 && p < n_nodes; hops++ {
			bits |= u16(1 << p)
			p = int(parents[p])
		}
		masks[r] = bits
	}
	return toks, pos, parents, masks
}

fn (mut sb Qwen4SlotBank) build_dflash_lm_head_fn(slot_ids []i32) fn (voidptr, voidptr, int) ! {
	mut m := sb.arenas
	hidden_dim := m.manifest.cfg.hidden_size
	vocab_size := m.manifest.cfg.vocab_size
	// Only use draft_lm_32k_f16 if it covers the full vocabulary; never blind DFlash2 to 86.8% of vocab.
	use_draft_32k := sb.mtp_rt.ensure_draft_lm32k(hidden_dim, vocab_size)
		&& m.mtp_head.draft_lm32k_w_i8 != unsafe { nil }
		&& m.mtp_head.draft_lm32k_sc_f16 != unsafe { nil }
		&& m.mtp_head.draft_lm32k_ids != unsafe { nil }
		&& m.mtp_head.draft_lm32k_n >= vocab_size
		&& (sb.dflash.logits_f16_buf != unsafe { nil } || !sb.dflash.scratch_ready)
	if use_draft_32k {
		draft_w_i8 := m.mtp_head.draft_lm32k_w_i8
		draft_sc_f16 := m.mtp_head.draft_lm32k_sc_f16
		draft_n := m.mtp_head.draft_lm32k_n
		stream := m.streams.compute
		sb.dflash.banded_lm_active = false
		sb.dflash.set_draft_vocab_map(draft_n, m.mtp_head.draft_lm32k_ids)
		return fn [draft_w_i8, draft_sc_f16, hidden_dim, draft_n, stream] (x_in voidptr, out_f16 voidptr, n_rows int) ! {
			rc := cuda.dflash2_draft_lm_head_32k_f16(x_in, draft_w_i8, draft_sc_f16, out_f16,
				i32(n_rows), i32(hidden_dim), i32(draft_n), stream)
			if rc != 0 {
				return error('dflash draft_lm_head_32k_f16 failed: rc=${rc}')
			}
		}
	}
	sb.dflash.set_draft_vocab_map(0, unsafe { nil })
	use_banded := m.cfg.dflash_banded_lm_enabled && m.act.lm_head_exl3 && vocab_size == 248320
		&& !use_draft_32k && sb.dflash.is_banded_lm_active(slot_ids)
	if use_banded {
		sb.dflash.banded_lm_active = true
		trellis := m.act.lm_head_w
		suh := m.act.lm_head_suh
		svh := m.act.lm_head_svh
		work_x := m.act.work_x
		bpw := i32(m.act.lm_head_bpw)
		cb := i32(m.act.lm_head_cb)
		stream := m.streams.compute
		return fn [trellis, suh, svh, work_x, hidden_dim, vocab_size, bpw, cb, stream] (x_in voidptr, out_f16 voidptr, n_rows int) ! {
			cuda.gemv_exl3_had_banded(x_in, trellis, suh, svh, work_x, out_f16, i32(n_rows),
				i32(hidden_dim), i32(vocab_size), i32(dflash.dflash_banded_band0_end),
				i32(dflash.dflash_banded_band1_start), i32(dflash.dflash_banded_band1_end), bpw, cb, 1, stream)!
		}
	}
	sb.dflash.banded_lm_active = false
	lm_lin := infra.LinearTensor{
		w:         m.act.lm_head_w
		sc:        m.act.lm_head_sc
		suh:       m.act.lm_head_suh
		svh:       m.act.lm_head_svh
		is_exl3:   m.act.lm_head_exl3
		bpw:       m.act.lm_head_bpw
		cb:        m.act.lm_head_cb
		global_sc: m.act.lm_head_gsc
	}
	m_ref := unsafe { &Qwen4Arenas(m) }
	return fn [m_ref, lm_lin, hidden_dim, vocab_size] (x_in voidptr, out_f16 voidptr, n_rows int) ! {
		rc := m_ref.run_linear(x_in, &lm_lin, out_f16, n_rows, hidden_dim, vocab_size)
		if rc != 0 {
			return error('dflash lm_head run_linear failed: rc=${rc}')
		}
	}
}

pub fn (mut sb Qwen4SlotBank) set_dflash2_presence_penalty(gen_tokens []u32, pres_penalty f32) {
	mut m := sb.arenas
	if !sb.dflash_ready_cb() {
		return
	}
	if !m.cfg.dflash_pres_penalty_enabled || pres_penalty == 0.0 || gen_tokens.len == 0 {
		sb.dflash.stage_presence_penalty([]i32{}, f32(0.0), m.streams.compute)
		return
	}
	mut seen := map[u32]bool{}
	mut uniq := []i32{cap: if gen_tokens.len < 4096 { gen_tokens.len } else { 4096 }}
	start := if gen_tokens.len > 4096 { gen_tokens.len - 4096 } else { 0 }
	for i := start; i < gen_tokens.len; i++ {
		t := gen_tokens[i]
		if t !in seen {
			seen[t] = true
			uniq << i32(t)
			if uniq.len >= 4096 {
				break
			}
		}
	}
	sb.dflash.stage_presence_penalty(uniq, pres_penalty, m.streams.compute)
}

pub fn (mut sb Qwen4SlotBank) propose_dflash2_block(root_tokens []i32, slot_ids []i32, ctx_lens []i32, base_pos []i32) !dflash.DFlashChainResult {
	mut m := sb.arenas
	if !sb.dflash_ready_cb() {
		return error('propose_dflash2_block: drafter not GPU-ready')
	}
	sb.dflash.block2_enabled = m.cfg.dflash_block2_enabled
	sb.dflash.block2_thresh = m.cfg.dflash_block2_thresh
	sb.dflash.confidence_thresh = m.cfg.dflash_confidence_thresh
	sb.dflash.tree_row_cost = m.cfg.dflash_tree_row_cost
	sb.dflash.target_layer_offset = m.cfg.dflash_target_layer_offset
	sb.dflash.set_mlp_fp8_enabled(m.cfg.dflash_mlp_fp8)
	lm_head_fn := sb.build_dflash_lm_head_fn(slot_ids)
	return sb.dflash.forward_draft_block(root_tokens, slot_ids, ctx_lens, base_pos, m.act.embed_w,
		lm_head_fn, root_tokens.len, m.streams.compute)
}

pub fn (mut sb Qwen4SlotBank) propose_dflash2_append_and_block(root_token i32, slot_id i32, ring_pos i32, n_new int, ctx_len i32, base_pos i32) !dflash.DFlashChainResult {
	mut m := sb.arenas
	if !sb.dflash_ready_cb() {
		return error('propose_dflash2_append_and_block: drafter not GPU-ready')
	}
	sb.dflash.block2_enabled = m.cfg.dflash_block2_enabled
	sb.dflash.block2_thresh = m.cfg.dflash_block2_thresh
	sb.dflash.confidence_thresh = m.cfg.dflash_confidence_thresh
	sb.dflash.tree_row_cost = m.cfg.dflash_tree_row_cost
	sb.dflash.target_layer_offset = m.cfg.dflash_target_layer_offset
	sb.dflash.set_mlp_fp8_enabled(m.cfg.dflash_mlp_fp8)
	lm_head_fn := sb.build_dflash_lm_head_fn([slot_id])
	return sb.dflash.forward_append_and_draft_block(root_token, slot_id, ring_pos, n_new, ctx_len,
		base_pos, m.act.embed_w, lm_head_fn, m.streams.compute)
}

pub fn (mut sb Qwen4SlotBank) propose_dflash2_tree(root_token i32, slot_id i32, ctx_len i32, base_pos i32, max_nodes int, branch_factor int) !dflash.DFlashTreeResult {
	mut m := sb.arenas
	if !sb.dflash_ready_cb() {
		return error('propose_dflash2_tree: drafter not GPU-ready')
	}
	sb.dflash.confidence_thresh = m.cfg.dflash_confidence_thresh
	sb.dflash.tree_row_cost = m.cfg.dflash_tree_row_cost
	sb.dflash.target_layer_offset = m.cfg.dflash_target_layer_offset
	sb.dflash.set_mlp_fp8_enabled(m.cfg.dflash_mlp_fp8)
	lm_head_fn := sb.build_dflash_lm_head_fn([slot_id])
	eff_bf := if branch_factor > 0 { branch_factor } else { 4 }
	return sb.dflash.forward_draft_tree(root_token, slot_id, ctx_len, base_pos, m.act.embed_w,
		lm_head_fn, max_nodes, eff_bf, m.streams.compute)
}

pub fn (mut sb Qwen4SlotBank) verify_dflash_tree_step(slot int, root_tok u32, draft_toks []u32, draft_parents []i32, base_pos int, block_table []i32, dry_run bool) !([]u32, u32, []i32) {
	mut tie_sc := control.new_spec_controller(1, false, false)
	return sb.verify_dflash_tree_step_with_tie_guard(slot, root_tok, draft_toks, draft_parents,
		base_pos, block_table, dry_run, mut tie_sc)
}

pub fn (mut sb Qwen4SlotBank) verify_dflash_tree_step_with_tie_guard(slot int, root_tok u32, draft_toks []u32, draft_parents []i32, base_pos int, block_table []i32, dry_run bool, mut sc control.SpeculationController) !([]u32, u32, []i32) {
	mut m := sb.arenas
	if !m.cfg.spec_tree_enabled || draft_toks.len < 2 {
		return []u32{}, u32(0), []i32{}
	}
	if draft_parents.len == 0 {
		return sb.mtp_rt.verify_mtp_tree_step(slot, root_tok, draft_toks, draft_toks[1], base_pos, block_table, dry_run)
	}
	toks, pos, parents, masks := build_verify_tree_from_parents(root_tok, draft_toks, draft_parents, base_pos)
	sb.snapshot_ple_slot(slot)
	res := sb.forward_step_cb(&infra.ForwardBatch{
		token_ids:       toks
		positions:       pos
		seq_lens:        [i32(base_pos)]
		block_table:     block_table
		slot_ids:        [i32(slot)]
		extra_tokens:    toks.len
		sample_last_n:   toks.len
		is_prefill:      false
		staged_gdn:      m.cfg.gdn_staged
		temperature:     0.0
		top_k:           1
		top_p:           1.0
		rep_penalty:     1.0
		dry_run:         dry_run
		use_cuda_graph:  should_use_cuda_graph_for_dflash_tree_verify(toks.len, dry_run)
		dflash_active:   sb.dflash_ready_cb()
		tree_parent_idx: parents
		tree_mask:       masks
	})!
	mut path, mut accepted, mut bonus, used_coupled := resolve_coupled_tree_verify_step(toks,
		parents, res.next_tokens, res.candidate_logits, m.manifest.cfg.vocab_size,
		m.cfg.answer_temp, base_pos)
	if m.cfg.answer_temp > 0.0 && !used_coupled {
		eprintln('[slot_verify] INFO: tree verify used greedy fallback at base_pos=${base_pos}')
	}
	mut committed_on_fallback := false
	if !used_coupled && (res.candidate_logits.len > 0 || (sc.tie_guard_enabled && sc.tie_eps > 0.0)) {
		mut sb_ref := unsafe { &Qwen4SlotBank(sb) }
		guard := sc.verify_greedy_tie_chain(res.candidate_logits, m.manifest.cfg.vocab_size, path,
			accepted, bonus, fn [mut sb_ref, slot, base_pos, toks, pos, block_table, dry_run, path] (step int, row int) !i32 {
			if row < 0 || row >= toks.len || row >= pos.len {
				return error('verify_dflash_tree_step tie_guard: row ${row} out of bounds')
			}
			// Commit validated prefix before running the single-row sequential target step.
			sb_ref.commit_tree_verify_state_slot(slot, base_pos, path[..step])!
			seq_res := sb_ref.forward_step_cb(&infra.ForwardBatch{
				token_ids:      [toks[row]]
				positions:      [pos[row]]
				seq_lens:       [pos[row]]
				block_table:    block_table
				slot_ids:       [i32(slot)]
				extra_tokens:   1
				sample_last_n:  1
				is_prefill:     false
				staged_gdn:     sb_ref.arenas.cfg.gdn_staged
				temperature:    0.0
				top_k:          1
				top_p:          1.0
				rep_penalty:    1.0
				dry_run:        dry_run
				use_cuda_graph: false
			})!
			if seq_res.next_tokens.len == 0 {
				return error('verify_dflash_tree_step tie_guard: empty sequential target output at row ${row}')
			}
			return seq_res.next_tokens[0]
		})!
		if guard.fell_back {
			eprintln('[slot_verify] WARN: tie_guard fallback step=${guard.stopped_step} row=${guard.stopped_row} delta=${guard.check.delta} nonfinite=${guard.check.is_nonfinite} fallbacks=${sc.tie_fallbacks}')
			path = guard.path
			accepted = guard.accepted
			bonus = guard.bonus
			committed_on_fallback = true
		}
	}
	if !committed_on_fallback {
		sb.commit_tree_verify_state_slot(slot, base_pos, path)!
	}
	if !dry_run && sb.dflash_ready_cb() && path.len > 0 {
		tap_cap := dflash.dflash_effective_tap_cap(sb.dflash.tap_cap_rows)
		if sb.dflash.tap_buf != unsafe { nil } && toks.len <= tap_cap {
			n_taps := if sb.dflash.cfg.target_layer_ids.len > 0 {
				sb.dflash.cfg.target_layer_ids.len
			} else {
				5
			}
			row_bytes := u64(n_taps) * u64(sb.dflash.cfg.hidden_size) * 2
			for i := 1; i < path.len; i++ {
				src_r := int(path[i])
				if src_r != i && src_r > 0 && src_r < tap_cap {
					dst_ptr := unsafe { voidptr(u64(sb.dflash.tap_buf) + u64(i) * row_bytes) }
					src_ptr := unsafe { voidptr(u64(sb.dflash.tap_buf) + u64(src_r) * row_bytes) }
					rc_tap := cuda.memcpy_async(dst_ptr, src_ptr, row_bytes, cuda.cuda_memcpy_device_to_device, m.streams.compute)
					if rc_tap != 0 {
						return error('dflash tap compact memcpy_async failed (i=${i}, src=${src_r}): rc=${rc_tap}')
					}
				}
			}
			sb.append_dflash2_context_kv([i32(slot)], [i32(base_pos)], path.len)!
		}
	}
	return accepted, bonus, path
}

pub fn (mut sb Qwen4SlotBank) commit_ple_verify_slot(slot int, keep_n int, accepted_row int, accepted_toks []u32) ! {
	sb.commit_ple_verify_slot_offset(slot, keep_n, accepted_row, 0, accepted_toks)!
}

pub fn (mut sb Qwen4SlotBank) commit_ple_verify_slot_offset(slot int, keep_n int, accepted_row int, row_offset int, accepted_toks []u32) ! {
	mut m := sb.arenas
	// Verify commit boundary: reset SGF delta state for the committed slot
	// (also for nemochonk before its early return) so a partial speculative
	// accept cannot leave sgf_last_pos ahead of the next chunk start.
	if slot >= 0 {
		sb.clear_sgf_slot_cb(slot)
	}
	if m.active_arch.family == .nemochonk || slot < 0 {
		return
	}
	sb.ensure_ple_slot_arrays(slot)
	if !m.device_arena.dry_run && cuda.is_cuda_enabled() {
		if m.ple_state.loaded && m.ple_state.conv_state_dev != unsafe { nil }
			&& m.ple_state.saved_slot_conv_valid[slot] && m.ple_state.stage_conv_state_dev[slot] != unsafe { nil } {
			dilation := if m.manifest.cfg.ngram_size > 0 { m.manifest.cfg.ngram_size } else { 3 }
			k_sz := if m.manifest.cfg.ple_conv_kernel_size > 0 {
				m.manifest.cfg.ple_conv_kernel_size
			} else {
				4
			}
			win := if k_sz > 1 { (k_sz - 1) * dilation } else { 0 }
			hc_mult := if m.manifest.cfg.hc_count > 0 { m.manifest.cfg.hc_count } else { 4 }
			hidden_dim := if m.manifest.cfg.hidden_size > 0 {
				m.manifest.cfg.hidden_size
			} else {
				2048
			}
			slot_bytes := sb.ple_slot_conv_bytes()
			max_slots := if m.ple_state.conv_state_slots > 0 {
				m.ple_state.conv_state_slots
			} else {
				m.cfg.max_batch_size
			}
			if win > 0 && slot < max_slots {
				dst_slot := unsafe { voidptr(u64(m.ple_state.conv_state_dev) + u64(slot) * slot_bytes) }
				rc_ple := if row_offset > 0 {
					cuda.ple_commit_verify_offset_f32(dst_slot, m.ple_state.stage_conv_state_dev[slot], i32(keep_n), i32(win), i32(hc_mult * hidden_dim), i32(row_offset), m.streams.compute)
				} else {
					cuda.ple_commit_verify_f32(dst_slot, m.ple_state.stage_conv_state_dev[slot], i32(keep_n), i32(win), i32(hc_mult * hidden_dim), m.streams.compute)
				}
				if rc_ple != 0 {
					return error('commit_ple_verify_slot ple_commit_verify_f32 failed: rc=${rc_ple}')
				}
			}
		}
	}
	if mut ple := m.ple {
		if ple.metadata_loaded {
			ctx := ple.ngram_size - 1
			if ctx > 0 {
				mm_tok := i64(m.manifest.cfg.image_token_id)
				n_keep := if keep_n < accepted_toks.len { keep_n } else { accepted_toks.len }
				if n_keep > 0 {
					prev := if m.ple_state.saved_slot_has_hist[slot] {
						m.ple_state.saved_slot_hist[slot]
					} else {
						[]i64{len: ctx, init: ple.eos_token_id}
					}
					mut hist := []i64{len: ctx + n_keep}
					for c := 0; c < ctx; c++ {
						hist[c] = if c < prev.len { prev[c] } else { ple.eos_token_id }
					}
					for t := 0; t < n_keep; t++ {
						tok := accepted_toks[t]
						hist[ctx + t] = if tok >= 10_000_000 { mm_tok } else { i64(tok) }
					}
					m.ple_state.slot_id_hist[slot] = hist[n_keep..n_keep + ctx].clone()
				} else if m.ple_state.saved_slot_has_hist[slot] {
					m.ple_state.slot_id_hist[slot] = m.ple_state.saved_slot_hist[slot].clone()
				} else {
					m.ple_state.slot_id_hist.delete(slot)
				}
				sb.sync_ple_slot_hist_to_gpu(slot)
			}
		}
	}
	base_row := if row_offset > 0 { row_offset } else { 0 }
	m.hc_slots.last_offset = if accepted_row >= 0 { base_row + accepted_row } else { base_row }
	sb.join_proj_keep_aux()
}

pub enum TreeGdnCommitMode {
	none
	proj_keep
	deltalog
	verify_ckpt_linear
	unsupported_fail
}

pub fn select_tree_gdn_commit_mode(gdn_layers int, eff_keep int, proj_keep_ready bool, deltalog_active bool, verify_ckpt_ready bool, accept_path []i32) TreeGdnCommitMode {
	if eff_keep <= 0 || gdn_layers <= 0 {
		return .none
	}
	if proj_keep_ready {
		return .proj_keep
	}
	if deltalog_active {
		return .deltalog
	}
	if verify_ckpt_ready && eff_keep <= infra.gdn_max_verify_steps && accept_path.len >= eff_keep {
		mut is_linear := true
		for i := 0; i < eff_keep; i++ {
			if int(accept_path[i]) != i {
				is_linear = false
				break
			}
		}
		if is_linear {
			return .verify_ckpt_linear
		}
	}
	return .unsupported_fail
}

fn (mut sb Qwen4SlotBank) commit_gdn_verify_ring_step(slot int, keep_n int, caller string) ! {
	mut m := sb.arenas
	n_gdn := m.manifest.cfg.gdn_layer_count()
	if n_gdn <= 0 {
		return
	}
	cs, ss := m.gdn_strides()
	conv_elems := i64(cs / 2)
	ssm_elems := i64(if m.cfg.gdn_state_f16 { ss / 2 } else { ss / 4 })
	step_conv_stride := i64(n_gdn) * conv_elems
	step_ssm_stride := i64(n_gdn) * ssm_elems
	step_idx := i32(keep_n - 1)
	slots := if m.cfg.max_batch_size > 0 { m.cfg.max_batch_size } else { 1 }
	if slot < 0 || slot >= slots {
		return error('${caller}: slot ${slot} out of bounds 0..${slots - 1}')
	}
	rc := if m.cfg.gdn_state_f16 {
		cuda.gdn_commit_step_all_f16state(m.gdn_bufs.base_conv_state, m.gdn_bufs.base_ssm_state, m.gdn_bufs.verify_conv_ring, m.gdn_bufs.verify_ssm_ring, step_idx, i32(slot), i32(slots), step_conv_stride, step_ssm_stride, conv_elems, ssm_elems, i32(n_gdn), m.streams.compute)
	} else {
		cuda.gdn_commit_step_all(m.gdn_bufs.base_conv_state, m.gdn_bufs.base_ssm_state, m.gdn_bufs.verify_conv_ring, m.gdn_bufs.verify_ssm_ring, step_idx, i32(slot), i32(slots), step_conv_stride, step_ssm_stride, conv_elems, ssm_elems, i32(n_gdn), m.streams.compute)
	}
	if rc != 0 {
		return error('${caller} gdn_commit_step_all failed: rc=${rc}')
	}
}

pub fn (mut sb Qwen4SlotBank) commit_verify_state_slot(slot int, keep_n int, accepted_row int, accepted_toks []u32) ! {
	mut m := sb.arenas
	if slot < 0 {
		return
	}
	// Canonical verify commit path for both families: reset SGF delta state
	// for this slot before the family-specific commit.
	sb.clear_sgf_slot_cb(slot)
	if m.active_arch.family == .nemochonk {
		stage_len, _ := sb.nc_hooks.stage_valid_lens()
		if !m.device_arena.dry_run && cuda.is_cuda_enabled() && sb.nc_hooks.is_loaded() && slot < sb.nc_hooks.max_slots()
			&& slot < stage_len && sb.nc_hooks.is_slot_staged(slot) {
			sb.nc_hooks.commit_verify_slot(slot, keep_n, sb.nc_hooks.saved_dsa_kv_len(slot))!
		}
		return
	}
	sb.ensure_ple_slot_arrays(slot)
	if !m.device_arena.dry_run && cuda.is_cuda_enabled() {
		if m.gdn_bufs.deltalog_verify_active {
			m.gdn_bufs.deltalog_verify_active = false
			for m.gdn_bufs.host_log_len.len <= slot {
				m.gdn_bufs.host_log_len << 0
			}
			m.gdn_bufs.host_log_len[slot] += keep_n
		} else if keep_n >= 1 && keep_n <= infra.gdn_max_verify_steps && m.gdn_bufs.verify_ckpt_active
			&& m.gdn_bufs.verify_conv_ring != unsafe { nil } && m.gdn_bufs.verify_ssm_ring != unsafe { nil }
			&& m.gdn_bufs.base_conv_state != unsafe { nil } && m.gdn_bufs.base_ssm_state != unsafe { nil } {
			sb.commit_gdn_verify_ring_step(slot, keep_n, 'commit_verify_state_slot')!
		} else if keep_n > infra.gdn_max_verify_steps || (keep_n >= 1 && !m.gdn_bufs.verify_ckpt_active) {
			slots := if m.cfg.max_batch_size > 0 { m.cfg.max_batch_size } else { 1 }
			if slot >= slots {
				return error('commit_verify_state_slot: slot ${slot} out of bounds 0..${slots - 1}')
			}
			if m.kv_bufs.d_slots != unsafe { nil } {
				slot_arr := [i32(slot)]
				m.stage_aux_h2d_async(voidptr(m.kv_bufs.d_slots), slot_arr.data, 4)!
				m.kv_bufs.last_md_bsz = 0
			}
			sb.commit_gdn_stage(1, false)!
		}
		if m.cfg.kv_codec == 'gdn_unwrite' {
			rank := accepted_row - keep_n
			if rank <= 0 {
				return error('commit_verify_state_slot: gdn_unwrite cannot derive rejected rank from keep_n=${keep_n}, accepted_row=${accepted_row} (callers pass 0-indexed accepted_row=keep_n-1; expected total written rows > keep_n)')
			}
			if m.gdn_bufs.base_ssm_state != unsafe { nil } && m.act.k_buf != unsafe { nil } {
				vh := if m.manifest.cfg.linear_num_value_heads > 0 {
					m.manifest.cfg.linear_num_value_heads
				} else {
					48
				}
				kh := if m.manifest.cfg.linear_num_key_heads > 0 {
					m.manifest.cfg.linear_num_key_heads
				} else {
					16
				}
				dk := if m.manifest.cfg.linear_key_head_dim > 0 {
					m.manifest.cfg.linear_key_head_dim
				} else {
					128
				}
				dv := if m.manifest.cfg.linear_value_head_dim > 0 {
					m.manifest.cfg.linear_value_head_dim
				} else {
					128
				}
				if m.ensure_gdn_unwrite_buffers(vh, dk, dv, rank) {
					rc_tr := cuda.gdn_unwrite_track_delta_f16(m.ptrs.d_gdn_unwrite_u, m.act.k_buf, f32(0.95), f32(0.5), vh, kh, dk, rank, m.streams.compute)
					if rc_tr != 0 {
						return error('commit_verify_state_slot gdn_unwrite_track_delta_f16 failed: rc=${rc_tr}')
					}
					rc_ap := cuda.gdn_unwrite_apply_f16(m.gdn_bufs.base_ssm_state, m.ptrs.d_gdn_unwrite_u, m.ptrs.d_gdn_unwrite_v, vh, dk, dv, rank, m.streams.compute)
					if rc_ap != 0 {
						return error('commit_verify_state_slot gdn_unwrite_apply_f16 failed: rc=${rc_ap}')
					}
				}
			}
		}
		if m.ple_state.loaded && m.ple_state.conv_state_dev != unsafe { nil }
			&& m.ple_state.saved_slot_conv_valid[slot] && m.ple_state.stage_conv_state_dev[slot] != unsafe { nil } {
			dilation := if m.manifest.cfg.ngram_size > 0 { m.manifest.cfg.ngram_size } else { 3 }
			k_sz := if m.manifest.cfg.ple_conv_kernel_size > 0 {
				m.manifest.cfg.ple_conv_kernel_size
			} else {
				4
			}
			win := if k_sz > 1 { (k_sz - 1) * dilation } else { 0 }
			hc_mult := if m.manifest.cfg.hc_count > 0 { m.manifest.cfg.hc_count } else { 4 }
			hidden_dim := if m.manifest.cfg.hidden_size > 0 {
				m.manifest.cfg.hidden_size
			} else {
				2048
			}
			slot_bytes := sb.ple_slot_conv_bytes()
			max_slots := if m.ple_state.conv_state_slots > 0 {
				m.ple_state.conv_state_slots
			} else {
				m.cfg.max_batch_size
			}
			if win > 0 && slot < max_slots {
				dst_slot := unsafe { voidptr(u64(m.ple_state.conv_state_dev) + u64(slot) * slot_bytes) }
				rc_ple := cuda.ple_commit_verify_f32(dst_slot, m.ple_state.stage_conv_state_dev[slot], i32(keep_n), i32(win), i32(hc_mult * hidden_dim), m.streams.compute)
				if rc_ple != 0 {
					return error('commit_verify_state_slot ple_commit_verify_f32 failed: rc=${rc_ple}')
				}
			}
		}
	}
	if mut ple := m.ple {
		if ple.metadata_loaded {
			ctx := ple.ngram_size - 1
			if ctx > 0 {
				mm_tok := i64(m.manifest.cfg.image_token_id)
				n_keep := if keep_n < accepted_toks.len { keep_n } else { accepted_toks.len }
				if n_keep > 0 {
					prev := if m.ple_state.saved_slot_has_hist[slot] {
						m.ple_state.saved_slot_hist[slot]
					} else {
						[]i64{len: ctx, init: ple.eos_token_id}
					}
					mut hist := []i64{len: ctx + n_keep}
					for c := 0; c < ctx; c++ {
						hist[c] = if c < prev.len { prev[c] } else { ple.eos_token_id }
					}
					for t := 0; t < n_keep; t++ {
						tok := accepted_toks[t]
						hist[ctx + t] = if tok >= 10_000_000 { mm_tok } else { i64(tok) }
					}
					m.ple_state.slot_id_hist[slot] = hist[n_keep..n_keep + ctx].clone()
				} else if m.ple_state.saved_slot_has_hist[slot] {
					m.ple_state.slot_id_hist[slot] = m.ple_state.saved_slot_hist[slot].clone()
				} else {
					m.ple_state.slot_id_hist.delete(slot)
				}
				sb.sync_ple_slot_hist_to_gpu(slot)
			}
		}
	}
	m.hc_slots.last_offset = if accepted_row >= 0 { accepted_row } else { 0 }
}

pub fn (mut sb Qwen4SlotBank) commit_tree_verify_state_slot(slot int, base_kv int, accept_path []i32) ! {
	mut m := sb.arenas
	// Tree verify commit boundary: reset the slot's SGF delta state so a
	// partial branch accept cannot leave sgf_last_pos ahead of the next chunk.
	if slot >= 0 {
		sb.clear_sgf_slot_cb(slot)
	}
	if m.active_arch.family == .nemochonk || slot < 0 {
		return
	}
	sb.ensure_ple_slot_arrays(slot)
	eff_keep := if accept_path.len > 16 { 16 } else { accept_path.len }
	if !m.device_arena.dry_run && cuda.is_cuda_enabled() {
		proj_keep_ready := m.gdn_bufs.proj_keep_active && m.gdn_bufs.proj_keep_base != unsafe { nil }
		verify_ckpt_ready := m.gdn_bufs.verify_ckpt_active
			&& m.gdn_bufs.verify_conv_ring != unsafe { nil }
			&& m.gdn_bufs.verify_ssm_ring != unsafe { nil }
			&& m.gdn_bufs.base_conv_state != unsafe { nil }
			&& m.gdn_bufs.base_ssm_state != unsafe { nil }
		gdn_mode := select_tree_gdn_commit_mode(m.manifest.cfg.gdn_layer_count(), eff_keep,
			proj_keep_ready, m.gdn_bufs.deltalog_verify_active, verify_ckpt_ready, accept_path)
		if gdn_mode == .unsupported_fail {
			return error('commit_tree_verify_state_slot: no GDN commit path available for slot ${slot} (eff_keep=${eff_keep}, proj_keep_active=${m.gdn_bufs.proj_keep_active}, deltalog_verify_active=${m.gdn_bufs.deltalog_verify_active}, verify_ckpt_active=${m.gdn_bufs.verify_ckpt_active})')
		}
		if eff_keep > 0 {
			if m.gdn_bufs.d_accept_path == unsafe { nil } {
				m.gdn_bufs.d_accept_path = unsafe { &i32(cuda.malloc_device(64)!) }
			}
			m.stage_aux_h2d_async(voidptr(m.gdn_bufs.d_accept_path), accept_path.data, u64(eff_keep) * 4)!
			if m.kv_bufs.d_block_table != unsafe { nil } && m.kv_bufs.k_nvfp4 != unsafe { nil } {
				num_kv_heads := if m.manifest.cfg.num_key_value_heads > 0 {
					m.manifest.cfg.num_key_value_heads
				} else {
					4
				}
				head_dim := if m.manifest.cfg.head_dim > 0 { m.manifest.cfg.head_dim } else { 128 }
				l_sk_base := if m.cfg.sealkv_enabled {
					m.kv_bufs.sealkv_fp16
				} else {
					unsafe { nil }
				}
				sk_slot := if l_sk_base != unsafe { nil } {
					m.kv_bufs.page_fp16_slot
				} else {
					unsafe { &i32(nil) }
				}
				rc_kc := cuda.kv_compact_accepted_path(m.kv_bufs.k_nvfp4, m.kv_bufs.k_scales_e4m3,
					m.kv_bufs.v_nvfp4, m.kv_bufs.v_scales_e4m3,
					l_sk_base, sk_slot, m.kv_bufs.d_block_table, m.gdn_bufs.d_accept_path,
					i32(base_kv), i32(eff_keep), i32(m.kv_bufs.kv_num_layers),
					i64(m.kv_bufs.layer_k_stride), i64(m.kv_bufs.layer_ks_stride),
					i64(m.kv_bufs.layer_v_stride), i64(m.kv_bufs.layer_vs_stride),
					i64(m.kv_bufs.layer_sk_stride), i32(m.graph_runner.max_seq_pages),
					i32(num_kv_heads), i32(head_dim), i32(m.cfg.page_size), m.streams.compute)
				if rc_kc != 0 {
					return error('commit_tree_verify_state_slot kv_compact_accepted_path failed: rc=${rc_kc}')
				}
			}
		}
		match gdn_mode {
			.proj_keep {
				m.gdn_bufs.deltalog_verify_active = false
				sb.commit_tree_verify_slot(slot, accept_path[0..eff_keep])!
			}
			.deltalog {
				m.gdn_bufs.deltalog_verify_active = false
				for m.gdn_bufs.host_log_len.len <= slot {
					m.gdn_bufs.host_log_len << 0
				}
				if eff_keep > 0 {
					last_node := int(accept_path[eff_keep - 1])
					if last_node != eff_keep - 1 {
						m.gdn_bufs.host_log_len[slot] += last_node + 1
						sb.flush_gdn_deltalog(slot)!
					} else {
						m.gdn_bufs.host_log_len[slot] += eff_keep
					}
				}
			}
			.verify_ckpt_linear {
				sb.commit_gdn_verify_ring_step(slot, eff_keep, 'commit_tree_verify_state_slot')!
			}
			.none {
				if m.gdn_bufs.deltalog_verify_active {
					m.gdn_bufs.deltalog_verify_active = false
				}
			}
			.unsupported_fail {}
		}
		if m.ple_state.loaded && m.ple_state.conv_state_dev != unsafe { nil }
			&& m.ple_state.saved_slot_conv_valid[slot] && m.ple_state.stage_conv_state_dev[slot] != unsafe { nil } {
			dilation := if m.manifest.cfg.ngram_size > 0 { m.manifest.cfg.ngram_size } else { 3 }
			k_sz := if m.manifest.cfg.ple_conv_kernel_size > 0 {
				m.manifest.cfg.ple_conv_kernel_size
			} else {
				4
			}
			win := if k_sz > 1 { (k_sz - 1) * dilation } else { 0 }
			hc_mult := if m.manifest.cfg.hc_count > 0 { m.manifest.cfg.hc_count } else { 4 }
			hidden_dim := if m.manifest.cfg.hidden_size > 0 {
				m.manifest.cfg.hidden_size
			} else {
				2048
			}
			slot_bytes := sb.ple_slot_conv_bytes()
			max_slots := if m.ple_state.conv_state_slots > 0 {
				m.ple_state.conv_state_slots
			} else {
				m.cfg.max_batch_size
			}
			if win > 0 && slot < max_slots {
				dst_slot := unsafe { voidptr(u64(m.ple_state.conv_state_dev) + u64(slot) * slot_bytes) }
				d_path_ptr := if eff_keep > 0 {
					m.gdn_bufs.d_accept_path
				} else {
					unsafe { &i32(nil) }
				}
				rc_ple := cuda.ple_commit_verify_path_f32(dst_slot, m.ple_state.stage_conv_state_dev[slot], d_path_ptr, i32(eff_keep), i32(win), i32(hc_mult * hidden_dim), m.streams.compute)
				if rc_ple != 0 {
					return error('commit_tree_verify_state_slot ple_commit_verify_path_f32 failed: rc=${rc_ple}')
				}
			}
		}
	}
	if mut ple := m.ple {
		if ple.metadata_loaded {
			ctx := ple.ngram_size - 1
			if ctx > 0 {
				mm_tok := i64(m.manifest.cfg.image_token_id)
				if eff_keep > 0 && m.ple_state.last_tree_toks.len > 0 {
					prev := if m.ple_state.saved_slot_has_hist[slot] {
						m.ple_state.saved_slot_hist[slot]
					} else {
						m.ple_state.slot_id_hist[slot] or { []i64{len: ctx, init: ple.eos_token_id} }
					}
					mut hist := []i64{cap: ctx + eff_keep}
					for c := 0; c < ctx; c++ {
						hist << if c < prev.len { prev[c] } else { ple.eos_token_id }
					}
					mut appended := 0
					for t := 0; t < eff_keep; t++ {
						pidx := int(accept_path[t])
						if pidx >= 0 && pidx < m.ple_state.last_tree_toks.len {
							tok := m.ple_state.last_tree_toks[pidx]
							hist << if tok >= 10_000_000 { mm_tok } else { i64(tok) }
							appended++
						}
					}
					if appended > 0 {
						m.ple_state.slot_id_hist[slot] = hist[appended..appended + ctx].clone()
					}
				} else if m.ple_state.saved_slot_has_hist[slot] {
					m.ple_state.slot_id_hist[slot] = m.ple_state.saved_slot_hist[slot].clone()
				}
				sb.sync_ple_slot_hist_to_gpu(slot)
			}
		}
	}
	m.hc_slots.last_offset = if eff_keep > 0 { int(accept_path[eff_keep - 1]) } else { 0 }
}

fn gdn_milestone_bf16_enabled(gdn_state_f16 bool, kv_codec string, ss u64) bool {
	return !gdn_state_f16 && kv_codec == 'gdn_bf16' && ss > 0 && (ss & 3) == 0
}

fn gdn_milestone_ssm_store_bytes(gdn_state_f16 bool, kv_codec string, ss u64) u64 {
	return if gdn_milestone_bf16_enabled(gdn_state_f16, kv_codec, ss) { ss / 2 } else { ss }
}

pub fn (sb &Qwen4SlotBank) gdn_milestone_bytes() (u64, u64) {
	m := sb.arenas
	if m.active_arch.family == .nemochonk {
		return sb.nc_gdp_milestone_bytes_cb(), 0
	}
	n_gdn := u64(m.manifest.cfg.gdn_layer_count())
	cs, ss := m.gdn_strides()
	ss_store := gdn_milestone_ssm_store_bytes(m.cfg.gdn_state_f16, m.cfg.kv_codec, ss)
	gdn_bytes := n_gdn * (cs + ss_store)
	ple_bytes := sb.ple_slot_conv_bytes()
	return gdn_bytes, ple_bytes
}

fn (sb &Qwen4SlotBank) collect_slot_milestone_d2h(slot int, gdn_dst voidptr, ple_dst voidptr) ([]voidptr, []voidptr, []u64) {
	m := sb.arenas
	n_gdn := m.manifest.cfg.gdn_layer_count()
	slots := if m.cfg.max_batch_size > 0 { m.cfg.max_batch_size } else { 1 }
	cap_n := if n_gdn > 0 { n_gdn * 2 + 1 } else { 1 }
	mut dsts := []voidptr{cap: cap_n}
	mut srcs := []voidptr{cap: cap_n}
	mut sizes := []u64{cap: cap_n}
	if n_gdn > 0 && slot < slots && gdn_dst != unsafe { nil }
		&& m.gdn_bufs.base_conv_state != unsafe { nil } && m.gdn_bufs.base_ssm_state != unsafe { nil } {
		cs, ss := m.gdn_strides()
		use_bf16 := gdn_milestone_bf16_enabled(m.cfg.gdn_state_f16, m.cfg.kv_codec, ss)
		ss_store := gdn_milestone_ssm_store_bytes(m.cfg.gdn_state_f16, m.cfg.kv_codec, ss)
		mut dst_off := u64(0)
		for li := 0; li < n_gdn; li++ {
			idx := u64(li) * u64(slots) + u64(slot)
			if cs > 0 {
				dsts << unsafe { voidptr(u64(gdn_dst) + dst_off) }
				srcs << unsafe { voidptr(u64(m.gdn_bufs.base_conv_state) + idx * cs) }
				sizes << cs
				dst_off += cs
			}
			if ss_store > 0 {
				dsts << unsafe { voidptr(u64(gdn_dst) + dst_off) }
				if use_bf16 && m.ptrs.d_gdn_bf16_state != unsafe { nil } {
					srcs << unsafe { voidptr(u64(m.ptrs.d_gdn_bf16_state) + u64(li) * ss_store) }
				} else {
					srcs << unsafe { voidptr(u64(m.gdn_bufs.base_ssm_state) + idx * ss) }
				}
				sizes << ss_store
				dst_off += ss_store
			}
		}
	}
	ple_bytes := sb.ple_slot_conv_bytes()
	if ple_bytes > 0 && ple_dst != unsafe { nil } && m.ple_state.conv_state_dev != unsafe { nil } {
		max_slots := if m.ple_state.conv_state_slots > 0 {
			m.ple_state.conv_state_slots
		} else {
			slots
		}
		if slot < max_slots {
			dsts << ple_dst
			srcs << unsafe { voidptr(u64(m.ple_state.conv_state_dev) + u64(slot) * ple_bytes) }
			sizes << ple_bytes
		}
	}
	return dsts, srcs, sizes
}

fn (sb &Qwen4SlotBank) pack_gdn_milestone_bytes_to_f32(gdn_buf voidptr, n_gdn int, cs u64, ss u64) ![]f32 {
	if gdn_buf == unsafe { nil } || n_gdn <= 0 {
		return error('pack_gdn_milestone_bytes_to_f32: invalid buffer or n_gdn=${n_gdn}')
	}
	if (cs & u64(1)) != 0 || (ss & u64(3)) != 0 {
		return error('pack_gdn_milestone_bytes_to_f32: unaligned strides cs=${cs} ss=${ss}')
	}
	conv_elems := cs / u64(2)
	ssm_elems := ss / u64(4)
	elems_per_layer := conv_elems + ssm_elems
	if elems_per_layer == 0 || u64(n_gdn) > u64(max_int) / elems_per_layer {
		return error('pack_gdn_milestone_bytes_to_f32: element count overflow')
	}
	mut out := []f32{len: int(u64(n_gdn) * elems_per_layer)}
	mut src_off := u64(0)
	mut dst_idx := 0
	for li := 0; li < n_gdn; li++ {
		_ = li
		for c := u64(0); c < conv_elems; c++ {
			ptr := unsafe { &u16(u64(gdn_buf) + src_off) }
			out[dst_idx] = adapters.f16_bits_to_f32(unsafe { *ptr })
			src_off += 2
			dst_idx++
		}
		for s := u64(0); s < ssm_elems; s++ {
			ptr := unsafe { &f32(u64(gdn_buf) + src_off) }
			out[dst_idx] = unsafe { *ptr }
			src_off += 4
			dst_idx++
		}
	}
	return out
}

pub fn (sb &Qwen4SlotBank) unpack_gdn_milestone_f32_to_bytes(src []f32, n_gdn int, cs u64, ss u64) ![]u8 {
	if n_gdn <= 0 || (cs & u64(1)) != 0 || (ss & u64(3)) != 0 {
		return error('unpack_gdn_milestone_f32_to_bytes: invalid dims n_gdn=${n_gdn} cs=${cs} ss=${ss}')
	}
	conv_elems := cs / u64(2)
	ssm_elems := ss / u64(4)
	elems_per_layer := conv_elems + ssm_elems
	if elems_per_layer == 0 || u64(n_gdn) > u64(max_int) / elems_per_layer {
		return error('unpack_gdn_milestone_f32_to_bytes: element count overflow')
	}
	expected_elems := int(u64(n_gdn) * elems_per_layer)
	if src.len != expected_elems {
		return error('unpack_gdn_milestone_f32_to_bytes: src len ${src.len} != expected ${expected_elems}')
	}
	bytes_per_layer := cs + ss
	if u64(n_gdn) > u64(max_int) / bytes_per_layer {
		return error('unpack_gdn_milestone_f32_to_bytes: byte count overflow')
	}
	mut out := []u8{len: int(u64(n_gdn) * bytes_per_layer)}
	mut src_idx := 0
	mut dst_off := u64(0)
	for li := 0; li < n_gdn; li++ {
		_ = li
		for c := u64(0); c < conv_elems; c++ {
			bits := adapters.f32_to_f16_bits(src[src_idx])
			out[int(dst_off)] = u8(bits & u16(0xff))
			out[int(dst_off + 1)] = u8((bits >> 8) & u16(0xff))
			src_idx++
			dst_off += 2
		}
		if ss > 0 {
			unsafe {
				sys.c_memcpy(voidptr(u64(out.data) + dst_off), &src[src_idx], ss)
			}
			src_idx += int(ssm_elems)
			dst_off += ss
		}
	}
	return out
}

pub fn (mut sb Qwen4SlotBank) snapshot_slot_milestone(slot int, gdn_dst voidptr, ple_dst voidptr) !([]i64, int) {
	mut m := sb.arenas
	if m.active_arch.family == .nemochonk {
		_ = ple_dst
		return sb.nc_snapshot_milestone_cb(slot, gdn_dst)!
	}
	if slot < 0 {
		return error('snapshot_slot_milestone: invalid slot ${slot}')
	}
	if m.cfg.kv_codec == 'gdn_fold_bg' && m.cfg.aux_stream_overlap && m.streams.aux != unsafe { nil } {
		if m.gdn_milestone_uva != unsafe { nil } && slot < m.gdn_milestone_uva.max_slots
			&& gdn_dst != unsafe { nil } {
			return error('snapshot_slot_milestone: gdn_milestone_uva does not support gdn_fold_bg async mode')
		}
		hist, coarse_len := sb.defer_milestone_snapshot_async(slot, gdn_dst, ple_dst)!
		if !m.device_arena.dry_run && cuda.is_cuda_enabled() {
			rc_sync := cuda.stream_synchronize(m.streams.dma)
			if rc_sync != 0 {
				return error('snapshot_slot_milestone dma stream_synchronize failed: rc=${rc_sync}')
			}
		}
		return hist, coarse_len
	}
	sb.flush_gdn_deltalog(slot)!
	sb.dequant_slot_gdn_from_i8(slot)!
	if !m.device_arena.dry_run && cuda.is_cuda_enabled() {
		n_gdn := m.manifest.cfg.gdn_layer_count()
		slots := if m.cfg.max_batch_size > 0 { m.cfg.max_batch_size } else { 1 }
		_, ss := m.gdn_strides()
		if n_gdn > 0 && slot < slots && gdn_dst != unsafe { nil }
			&& m.gdn_bufs.base_ssm_state != unsafe { nil }
			&& gdn_milestone_bf16_enabled(m.cfg.gdn_state_f16, m.cfg.kv_codec, ss) {
			ss_store := ss / 2
			slot_bf16_bytes := u64(n_gdn) * ss_store
			if !m.ensure_gdn_bf16_buffer(slot_bf16_bytes) {
				return error('snapshot_slot_milestone: failed to allocate gdn_bf16 buffer (${slot_bf16_bytes} bytes)')
			}
			for li := 0; li < n_gdn; li++ {
				idx := u64(li) * u64(slots) + u64(slot)
				src_ssm := unsafe { voidptr(u64(m.gdn_bufs.base_ssm_state) + idx * ss) }
				dst_bf16 := unsafe { voidptr(u64(m.ptrs.d_gdn_bf16_state) + u64(li) * ss_store) }
				rc_pk := cuda.gdn_state_pack_bf16(src_ssm, dst_bf16, i64(ss / 4), m.streams.compute)
				if rc_pk != 0 {
					return error('snapshot_slot_milestone layer ${li} gdn_state_pack_bf16 failed: rc=${rc_pk}')
				}
			}
		}
		dsts, srcs, sizes := sb.collect_slot_milestone_d2h(slot, gdn_dst, ple_dst)
		if dsts.len > 0 {
			rc := cuda.memcpy_batch_async(unsafe { &dsts[0] }, unsafe { &srcs[0] },
				unsafe { &sizes[0] }, dsts.len, cuda.cuda_memcpy_device_to_host,
				voidptr(m.streams.compute))
			if rc != 0 {
				return error('snapshot_slot_milestone batch d2h failed (count=${dsts.len}): rc=${rc}')
			}
		}
		rc_sync := cuda.stream_synchronize(m.streams.compute)
		if rc_sync != 0 {
			return error('snapshot_slot_milestone stream_synchronize failed: rc=${rc_sync}')
		}
	}
	hist := if slot in m.ple_state.slot_id_hist {
		m.ple_state.slot_id_hist[slot].clone()
	} else {
		[]i64{}
	}
	if m.gdn_milestone_uva != unsafe { nil } && slot < m.gdn_milestone_uva.max_slots
		&& gdn_dst != unsafe { nil } {
		n_gdn := m.manifest.cfg.gdn_layer_count()
		cs, ss := m.gdn_strides()
		if m.cfg.gdn_state_f16 || gdn_milestone_bf16_enabled(m.cfg.gdn_state_f16, m.cfg.kv_codec, ss) {
			return error('snapshot_slot_milestone: gdn_milestone_uva requires FP32 SSM state')
		}
		flat := sb.pack_gdn_milestone_bytes_to_f32(gdn_dst, n_gdn, cs, ss)!
		m.gdn_milestone_uva.store_milestone(slot, hist.len, flat)!
	}
	coarse_len := sb.photon_coarse_len_for(slot)
	return hist, coarse_len
}

pub fn (mut sb Qwen4SlotBank) defer_milestone_snapshot_async(slot int, gdn_dst voidptr, ple_dst voidptr) !([]i64, int) {
	mut m := sb.arenas
	if slot < 0 {
		return error('defer_milestone_snapshot_async: invalid slot ${slot}')
	}
	sb.flush_gdn_deltalog(slot)!
	sb.dequant_slot_gdn_from_i8(slot)!
	if !m.device_arena.dry_run && cuda.is_cuda_enabled() {
		dsts, srcs, sizes := sb.collect_slot_milestone_d2h(slot, gdn_dst, ple_dst)
		if m.cfg.kv_codec == 'gdn_fold_bg' && m.cfg.aux_stream_overlap && m.streams.aux != unsafe { nil }
			&& gdn_dst != unsafe { nil } && m.gdn_bufs.base_ssm_state != unsafe { nil } && m.gdn_bufs.base_ssm_bytes > 0 {
			rc_fg := cuda.gdn_fold_bg_copy(gdn_dst, m.gdn_bufs.base_ssm_state, m.gdn_bufs.base_ssm_bytes, 4, voidptr(m.streams.aux))
			if rc_fg != 0 {
				return error('defer_milestone_snapshot_async gdn_fold_bg_copy failed: rc=${rc_fg}')
			}
			rc_rec := cuda.event_record(m.streams.aux_join_ev, m.streams.aux)
			if rc_rec != 0 {
				return error('defer_milestone_snapshot_async event_record(aux_join_ev) failed: rc=${rc_rec}')
			}
			rc_wait := cuda.stream_wait_event(m.streams.dma, m.streams.aux_join_ev)
			if rc_wait != 0 {
				return error('defer_milestone_snapshot_async stream_wait_event(dma) failed: rc=${rc_wait}')
			}
		}
		if dsts.len > 0 {
			rc := cuda.memcpy_batch_async(unsafe { &dsts[0] }, unsafe { &srcs[0] },
				unsafe { &sizes[0] }, dsts.len, cuda.cuda_memcpy_device_to_host,
				voidptr(m.streams.dma))
			if rc != 0 {
				return error('defer_milestone_snapshot_async batch d2h failed (count=${dsts.len}): rc=${rc}')
			}
		}
	}
	hist := if slot in m.ple_state.slot_id_hist {
		m.ple_state.slot_id_hist[slot].clone()
	} else {
		[]i64{}
	}
	coarse_len := sb.photon_coarse_len_for(slot)
	return hist, coarse_len
}

pub fn (mut sb Qwen4SlotBank) restore_slot_milestone(slot int, gdn_src voidptr, ple_src voidptr, hist []i64, photon_coarse_len int) ! {
	mut m := sb.arenas
	// Prefix restore moves the slot back to a saved sequence position; a stale
	// SGF last-pos would produce a wrong (often negative) delta on the next chunk.
	if slot >= 0 {
		sb.clear_sgf_slot_cb(slot)
	}
	if m.active_arch.family == .nemochonk {
		_ = ple_src
		sb.nc_restore_milestone_cb(slot, gdn_src, hist, photon_coarse_len)!
		return
	}
	if slot < 0 {
		return error('restore_slot_milestone: invalid slot ${slot}')
	}
	want_sr := m.cfg.suffix_replay_enabled && m.cfg.kv_codec == 'gdn_suffix_replay' && hist.len > 0
	sr_n_gdn := m.manifest.cfg.gdn_layer_count()
	sr_slots := if m.cfg.max_batch_size > 0 { m.cfg.max_batch_size } else { 1 }
	sr_kh := if m.manifest.cfg.linear_num_key_heads > 0 { m.manifest.cfg.linear_num_key_heads } else { 16 }
	sr_vh := if m.manifest.cfg.linear_num_value_heads > 0 { m.manifest.cfg.linear_num_value_heads } else { 48 }
	sr_dk := if m.manifest.cfg.linear_key_head_dim > 0 { m.manifest.cfg.linear_key_head_dim } else { 128 }
	sr_dv := if m.manifest.cfg.linear_value_head_dim > 0 { m.manifest.cfg.linear_value_head_dim } else { 128 }
	mut sr_n_anchors := 0
	if want_sr {
		if !m.cfg.gdn_state_f16 {
			return error('restore_slot_milestone: kv_codec=gdn_suffix_replay requires gdn_state_f16=true')
		}
		if sr_n_gdn <= 0 || slot >= sr_slots || sr_kh <= 0 || sr_vh <= 0 || (sr_vh % sr_kh) != 0
			|| sr_dk <= 0 || sr_dk > 128 || sr_dv <= 0 || sr_dv > 128 {
			return error('restore_slot_milestone: invalid gdn_suffix_replay dims slot=${slot}/${sr_slots} layers=${sr_n_gdn} kh=${sr_kh} vh=${sr_vh} dk=${sr_dk} dv=${sr_dv}')
		}
		_, sr_ss := m.gdn_strides()
		exp_ss := sr_checked_mul_u64(sr_checked_mul_u64(u64(sr_vh), u64(sr_dk))!, u64(sr_dv) * 2)!
		if sr_ss != exp_ss {
			return error('restore_slot_milestone: gdn_suffix_replay ssm stride mismatch ${sr_ss} != ${exp_ss}')
		}
		if m.gdn_bufs.base_ssm_state == unsafe { nil }
			|| m.gdn_bufs.d_sr_k == unsafe { nil } || m.gdn_bufs.d_sr_v == unsafe { nil }
			|| m.gdn_bufs.d_sr_alpha == unsafe { nil } || m.gdn_bufs.d_sr_beta == unsafe { nil } {
			return error('restore_slot_milestone: gdn_suffix_replay anchor or SSM device buffers missing for slot=${slot}')
		}
		if m.gdn_bufs.sr_layers != sr_n_gdn || m.gdn_bufs.sr_slots != sr_slots
			|| m.gdn_bufs.sr_kh != sr_kh || m.gdn_bufs.sr_vh != sr_vh
			|| m.gdn_bufs.sr_dk != sr_dk || m.gdn_bufs.sr_dv != sr_dv {
			return error('restore_slot_milestone: gdn_suffix_replay shape mismatch for slot=${slot}')
		}
		if slot >= m.gdn_bufs.sr_slot_anchors.len || m.gdn_bufs.sr_slot_anchors[slot] <= 0
			|| m.gdn_bufs.sr_slot_anchors[slot] > m.gdn_bufs.sr_cap_anchors
			|| m.gdn_bufs.sr_layer_anchors.len != sr_n_gdn * sr_slots {
			return error('restore_slot_milestone: gdn_suffix_replay missing recorded anchors for slot=${slot}')
		}
		sr_n_anchors = m.gdn_bufs.sr_slot_anchors[slot]
		for li := 0; li < sr_n_gdn; li++ {
			l_cnt := m.gdn_bufs.sr_layer_anchors[li * sr_slots + slot]
			if l_cnt != sr_n_anchors {
				return error('restore_slot_milestone: gdn_suffix_replay anchor count mismatch layer=${li} slot=${slot} (${l_cnt} != ${sr_n_anchors})')
			}
		}
	}
	mut uva_gdn_buf := []u8{}
	mut has_uva_gdn := false
	if gdn_src == unsafe { nil } && m.gdn_milestone_uva != unsafe { nil }
		&& slot < m.gdn_milestone_uva.max_slots {
		n_gdn := m.manifest.cfg.gdn_layer_count()
		cs, ss := m.gdn_strides()
		if m.cfg.gdn_state_f16 || gdn_milestone_bf16_enabled(m.cfg.gdn_state_f16, m.cfg.kv_codec, ss) {
			return error('restore_slot_milestone: gdn_milestone_uva requires FP32 SSM state')
		}
		_, restored_f32 := m.gdn_milestone_uva.load_milestone(slot)!
		uva_gdn_buf = sb.unpack_gdn_milestone_f32_to_bytes(restored_f32, n_gdn, cs, ss)!
		has_uva_gdn = true
	}
	eff_gdn_src := if has_uva_gdn { voidptr(uva_gdn_buf.data) } else { gdn_src }
	if !m.device_arena.dry_run && cuda.is_cuda_enabled() {
		n_gdn := m.manifest.cfg.gdn_layer_count()
		slots := if m.cfg.max_batch_size > 0 { m.cfg.max_batch_size } else { 1 }
		cap_n := if n_gdn > 0 { n_gdn * 2 + 1 } else { 1 }
		mut dsts := []voidptr{cap: cap_n}
		mut srcs := []voidptr{cap: cap_n}
		mut sizes := []u64{cap: cap_n}
		mut use_bf16 := false
		mut bf16_ss := u64(0)
		if n_gdn > 0 && slot < slots && eff_gdn_src != unsafe { nil }
			&& m.gdn_bufs.base_conv_state != unsafe { nil } && m.gdn_bufs.base_ssm_state != unsafe { nil } {
			cs, ss := m.gdn_strides()
			use_bf16 = gdn_milestone_bf16_enabled(m.cfg.gdn_state_f16, m.cfg.kv_codec, ss)
			bf16_ss = ss
			ss_store := gdn_milestone_ssm_store_bytes(m.cfg.gdn_state_f16, m.cfg.kv_codec, ss)
			if use_bf16 {
				slot_bf16_bytes := u64(n_gdn) * ss_store
				if !m.ensure_gdn_bf16_buffer(slot_bf16_bytes) {
					return error('restore_slot_milestone: failed to allocate gdn_bf16 buffer (${slot_bf16_bytes} bytes)')
				}
			}
			mut src_off := u64(0)
			for li := 0; li < n_gdn; li++ {
				idx := u64(li) * u64(slots) + u64(slot)
				if cs > 0 {
					dsts << unsafe { voidptr(u64(m.gdn_bufs.base_conv_state) + idx * cs) }
					srcs << unsafe { voidptr(u64(eff_gdn_src) + src_off) }
					sizes << cs
					src_off += cs
				}
				if ss_store > 0 {
					if use_bf16 {
						dsts << unsafe { voidptr(u64(m.ptrs.d_gdn_bf16_state) + u64(li) * ss_store) }
					} else {
						dsts << unsafe { voidptr(u64(m.gdn_bufs.base_ssm_state) + idx * ss) }
					}
					srcs << unsafe { voidptr(u64(eff_gdn_src) + src_off) }
					sizes << ss_store
					src_off += ss_store
				}
			}
		}
		ple_bytes := sb.ple_slot_conv_bytes()
		if ple_bytes > 0 && ple_src != unsafe { nil } && m.ple_state.conv_state_dev != unsafe { nil } {
			max_slots := if m.ple_state.conv_state_slots > 0 {
				m.ple_state.conv_state_slots
			} else {
				slots
			}
			if slot < max_slots {
				dsts << unsafe { voidptr(u64(m.ple_state.conv_state_dev) + u64(slot) * ple_bytes) }
				srcs << ple_src
				sizes << ple_bytes
			}
		}
		if dsts.len > 0 {
			rc := cuda.memcpy_batch_async(unsafe { &dsts[0] }, unsafe { &srcs[0] },
				unsafe { &sizes[0] }, dsts.len, cuda.cuda_memcpy_host_to_device,
				voidptr(m.streams.compute))
			if rc != 0 {
				return error('restore_slot_milestone batch h2d failed (count=${dsts.len}): rc=${rc}')
			}
		}
		if use_bf16 && bf16_ss > 0 {
			ss_store := bf16_ss / 2
			for li := 0; li < n_gdn; li++ {
				idx := u64(li) * u64(slots) + u64(slot)
				src_bf16 := unsafe { voidptr(u64(m.ptrs.d_gdn_bf16_state) + u64(li) * ss_store) }
				dst_ssm := unsafe { voidptr(u64(m.gdn_bufs.base_ssm_state) + idx * bf16_ss) }
				rc_up := cuda.gdn_state_unpack_bf16(src_bf16, dst_ssm, i64(bf16_ss / 4), m.streams.compute)
				if rc_up != 0 {
					return error('restore_slot_milestone layer ${li} gdn_state_unpack_bf16 failed: rc=${rc_up}')
				}
			}
		}
		if want_sr {
			_, sr_ss := m.gdn_strides()
			k_ls, v_ls, ab_ls := sr_slot_strides(m.gdn_bufs.sr_cap_anchors, sr_kh, sr_vh, sr_dk, sr_dv)!
			for li := 0; li < sr_n_gdn; li++ {
				idx := u64(li) * u64(sr_slots) + u64(slot)
				dst_slot_ssm := unsafe { voidptr(u64(m.gdn_bufs.base_ssm_state) + idx * sr_ss) }
				d_sr_k_slot := unsafe { voidptr(u64(m.gdn_bufs.d_sr_k) + idx * k_ls) }
				d_sr_v_slot := unsafe { voidptr(u64(m.gdn_bufs.d_sr_v) + idx * v_ls) }
				d_sr_alpha_slot := unsafe { voidptr(u64(m.gdn_bufs.d_sr_alpha) + idx * ab_ls) }
				d_sr_beta_slot := unsafe { voidptr(u64(m.gdn_bufs.d_sr_beta) + idx * ab_ls) }
				rc_sr := cuda.gdn_suffix_replay_f16(d_sr_k_slot, d_sr_k_slot, d_sr_v_slot, unsafe { &f32(d_sr_alpha_slot) }, unsafe { &f32(d_sr_beta_slot) }, dst_slot_ssm, sr_n_anchors, sr_vh, sr_kh, sr_dk, sr_dv, m.streams.compute)
				if rc_sr != 0 {
					return error('restore_slot_milestone layer=${li} slot=${slot} gdn_suffix_replay_f16 failed: rc=${rc_sr}')
				}
			}
		}
		rc_sync := cuda.stream_synchronize(m.streams.compute)
		if rc_sync != 0 {
			return error('restore_slot_milestone stream_synchronize failed: rc=${rc_sync}')
		}
	}
	if hist.len > 0 {
		m.ple_state.slot_id_hist[slot] = hist.clone()
	} else {
		m.ple_state.slot_id_hist.delete(slot)
	}
	sb.sync_ple_slot_hist_to_gpu(slot)
	if slot < m.gdn_bufs.host_log_len.len {
		m.gdn_bufs.host_log_len[slot] = 0
	}
	if slot < m.gdn_bufs.slot_gdn_is_i8.len {
		m.gdn_bufs.slot_gdn_is_i8[slot] = false
	}
	if !m.device_arena.dry_run && cuda.is_cuda_enabled() && m.gdn_bufs.d_log_len != unsafe { nil }
		&& slot < m.gdn_bufs.deltalog_slots {
		cuda.memset_async(unsafe { voidptr(u64(m.gdn_bufs.d_log_len) + u64(slot) * 4) }, 0, 4, m.streams.compute)
	}
	// Never reuse photon_k_coarse or qsa_k_pooled from a previous request that occupied this slot:
	// the Radix-restored prefix did not populate those slot-indexed buffers, so leaving them enabled
	// would score queries against stale keys from another request/image.
	_ = photon_coarse_len
	prev_cl := sb.photon_coarse_len_for(slot)
	sb.set_photon_coarse_len(slot, 0)
	if prev_cl != 0 {
		m.graph_runner.invalidate_captured()
	}
	for m.kv_bufs.qsa_pooled_valid.len <= slot {
		m.kv_bufs.qsa_pooled_valid << true
	}
	m.kv_bufs.qsa_pooled_valid[slot] = false
	sb.mtp_rt.reset_dflash2_kv(slot)
}

pub fn (sb &Qwen4SlotBank) trace_layers() {
	m := sb.arenas
	mut gdn_n := 0
	mut attn_n := 0
	for l in m.layers {
		if l.kind == .gated_delta_net {
			gdn_n++
		} else {
			attn_n++
		}
	}
	total_gib := f64(m.arena.cursor) / f64(u64(1) << 30)
	println('[trace] Qwen4ExpModel layers=${m.layers.len} (gdn=${gdn_n}, qsa_attn=${attn_n}) yarn=${sb.yarn_fac}x loop_passes=${m.cfg.loop_passes}')
	for r in m.arena.regions {
		off_m := f64(r.offset) / f64(u64(1) << 20)
		sz_m := f64(r.size) / f64(u64(1) << 20)
		println('[trace]   arena ${r.name:-28s} off=${off_m:8.1f} MiB  size=${sz_m:8.1f} MiB')
	}
	println('[trace] total_arena=${total_gib:.2f} GiB / ${f64(m.arena.total_budget) / f64(u64(1) << 30):.2f} GiB')
}

pub fn (mut sb Qwen4SlotBank) sync_ple_slot_hist_to_gpu(slot int) {
	mut m := sb.arenas
	if m.device_arena.dry_run || !cuda.is_cuda_enabled() || !m.ple_state.gpu_table_ready
		|| m.ple_state.d_slot_tok_hist == unsafe { nil } || slot < 0 {
		return
	}
	ple := m.ple or { return }
	ctx := ple.ngram_size - 1
	if ctx <= 0 {
		return
	}
	max_slots := if m.cfg.max_batch_size > 0 { m.cfg.max_batch_size } else { 1 }
	if slot >= max_slots {
		return
	}
	mut h32 := []i32{len: ctx, init: i32(ple.eos_token_id)}
	if hist := m.ple_state.slot_id_hist[slot] {
		for c := 0; c < ctx && c < hist.len; c++ {
			h32[c] = i32(hist[c])
		}
	}
	dst := unsafe { voidptr(u64(m.ple_state.d_slot_tok_hist) + u64(slot) * u64(ctx) * 4) }
	cuda.memcpy_async(dst, h32.data, u64(ctx) * 4, cuda.cuda_memcpy_host_to_device, m.streams.compute)
}
