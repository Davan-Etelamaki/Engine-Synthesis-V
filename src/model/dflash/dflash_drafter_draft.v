module dflash

import cuda
import draft.control
import draft.methods
import sys
import time

pub fn (mut d DFlashDrafter) set_draft_vocab_map(short_vocab int, vocab_map &i32) {
	eff_short := if short_vocab > 0 && vocab_map != unsafe { nil } { short_vocab } else { 0 }
	for i in 0 .. dflash_max_batch {
		for bi in 0 .. 2 {
			if d.graph_chain_ready[i][bi] && d.graph_chain_short_vocab[i][bi] != eff_short {
				if d.graph_chain[i][bi] != unsafe { nil } || d.graph_exec_chain[i][bi] != unsafe { nil } {
					cuda.graph_destroy_pair(d.graph_chain[i][bi], d.graph_exec_chain[i][bi])
				}
				d.graph_chain[i][bi], d.graph_exec_chain[i][bi], d.graph_chain_ready[i][bi], d.graph_chain_warmed[i][bi] = unsafe { nil }, unsafe { nil }, false, false
			}
		}
	}
	for i in 0 .. 8 {
		for bi in 0 .. 2 {
			if d.graph_fused_chain_ok[i][bi] && d.graph_fused_chain_short_vocab[i][bi] != eff_short {
				if d.graph_fused_chain[i][bi] != unsafe { nil } || d.graph_exec_fused_chain[i][bi] != unsafe { nil } {
					cuda.graph_destroy_pair(d.graph_fused_chain[i][bi], d.graph_exec_fused_chain[i][bi])
				}
				d.graph_fused_chain[i][bi], d.graph_exec_fused_chain[i][bi], d.graph_fused_chain_ok[i][bi], d.graph_fused_chain_warmed[i][bi] = unsafe { nil }, unsafe { nil }, false, false
				d.graph_fused_chain_prewarmed[bi] = false
			}
		}
	}
	for bi in 0 .. 2 {
		if d.graph_tree_ready[bi] && d.graph_tree_short_vocab[bi] != eff_short {
			if d.graph_tree[bi] != unsafe { nil } || d.graph_exec_tree[bi] != unsafe { nil } { cuda.graph_destroy_pair(d.graph_tree[bi], d.graph_exec_tree[bi]) }
			d.graph_tree[bi], d.graph_exec_tree[bi], d.graph_tree_ready[bi], d.graph_tree_warmed[bi] = unsafe { nil }, unsafe { nil }, false, false
		}
	}
	d.draft_short_vocab = eff_short
	d.draft_vocab_map = if eff_short > 0 { vocab_map } else { unsafe { nil } }
}

pub fn (mut d DFlashDrafter) set_mlp_fp8_enabled(en bool) {
	for i in 0 .. dflash_max_batch {
		for bi in 0 .. 2 {
			if d.graph_chain_ready[i][bi]
				&& (d.graph_chain_mlp_fp8[i][bi] != en || d.graph_chain_mlp_enc[i][bi] != d.mlp_fp8_encoding) {
				if d.graph_chain[i][bi] != unsafe { nil } || d.graph_exec_chain[i][bi] != unsafe { nil } {
					cuda.graph_destroy_pair(d.graph_chain[i][bi], d.graph_exec_chain[i][bi])
				}
				d.graph_chain[i][bi], d.graph_exec_chain[i][bi], d.graph_chain_ready[i][bi], d.graph_chain_warmed[i][bi] = unsafe { nil }, unsafe { nil }, false, false
			}
		}
	}
	for i in 0 .. 8 {
		for bi in 0 .. 2 {
			if d.graph_fused_chain_ok[i][bi]
				&& (d.graph_fused_chain_mlp_fp8[i][bi] != en || d.graph_fused_chain_mlp_enc[i][bi] != d.mlp_fp8_encoding) {
				if d.graph_fused_chain[i][bi] != unsafe { nil } || d.graph_exec_fused_chain[i][bi] != unsafe { nil } {
					cuda.graph_destroy_pair(d.graph_fused_chain[i][bi], d.graph_exec_fused_chain[i][bi])
				}
				d.graph_fused_chain[i][bi], d.graph_exec_fused_chain[i][bi], d.graph_fused_chain_ok[i][bi], d.graph_fused_chain_warmed[i][bi] = unsafe { nil }, unsafe { nil }, false, false
				d.graph_fused_chain_prewarmed[bi] = false
			}
		}
	}
	for bi in 0 .. 2 {
		if d.graph_tree_ready[bi]
			&& (d.graph_tree_mlp_fp8[bi] != en || d.graph_tree_mlp_enc[bi] != d.mlp_fp8_encoding) {
			if d.graph_tree[bi] != unsafe { nil } || d.graph_exec_tree[bi] != unsafe { nil } { cuda.graph_destroy_pair(d.graph_tree[bi], d.graph_exec_tree[bi]) }
			d.graph_tree[bi], d.graph_exec_tree[bi], d.graph_tree_ready[bi], d.graph_tree_warmed[bi] = unsafe { nil }, unsafe { nil }, false, false
		}
	}
	d.mlp_fp8_enabled = en
}

pub fn (mut d DFlashDrafter) set_mlp_fp8_encoding(enc DFlashMlpFP8Encoding) ! {
	if d.mlp_fp8_weights_quantized && d.mlp_fp8_weight_encoding != enc {
		return error('dflash: MLP fp8 encoding cannot change from ${d.mlp_fp8_weight_encoding} to ${enc} after weights were quantized')
	}
	if d.mlp_fp8_encoding != enc {
		for i in 0 .. dflash_max_batch {
			for bi in 0 .. 2 {
				if d.graph_chain_ready[i][bi] && d.graph_chain_mlp_enc[i][bi] != enc {
					if d.graph_chain[i][bi] != unsafe { nil } || d.graph_exec_chain[i][bi] != unsafe { nil } {
						cuda.graph_destroy_pair(d.graph_chain[i][bi], d.graph_exec_chain[i][bi])
					}
					d.graph_chain[i][bi], d.graph_exec_chain[i][bi], d.graph_chain_ready[i][bi], d.graph_chain_warmed[i][bi] = unsafe { nil }, unsafe { nil }, false, false
				}
			}
		}
		for i in 0 .. 8 {
			for bi in 0 .. 2 {
				if d.graph_fused_chain_ok[i][bi] && d.graph_fused_chain_mlp_enc[i][bi] != enc {
					if d.graph_fused_chain[i][bi] != unsafe { nil } || d.graph_exec_fused_chain[i][bi] != unsafe { nil } {
						cuda.graph_destroy_pair(d.graph_fused_chain[i][bi], d.graph_exec_fused_chain[i][bi])
					}
					d.graph_fused_chain[i][bi], d.graph_exec_fused_chain[i][bi], d.graph_fused_chain_ok[i][bi], d.graph_fused_chain_warmed[i][bi] = unsafe { nil }, unsafe { nil }, false, false
					d.graph_fused_chain_prewarmed[bi] = false
				}
			}
		}
		for bi in 0 .. 2 {
			if d.graph_tree_ready[bi] && d.graph_tree_mlp_enc[bi] != enc {
				if d.graph_tree[bi] != unsafe { nil } || d.graph_exec_tree[bi] != unsafe { nil } {
					cuda.graph_destroy_pair(d.graph_tree[bi], d.graph_exec_tree[bi])
				}
				d.graph_tree[bi], d.graph_exec_tree[bi], d.graph_tree_ready[bi], d.graph_tree_warmed[bi] = unsafe { nil }, unsafe { nil }, false, false
			}
		}
	}
	d.mlp_fp8_encoding = enc
	d.mlp_fp8_encoding_resolved = true
}

fn (mut d DFlashDrafter) run_or_capture_graph(is_tree bool, bsz int, stream cuda.Stream, body fn () !) ! {
	slot := bsz - 1
	bi := if d.banded_lm_active { 1 } else { 0 }
	ready := if is_tree { d.graph_tree_ready[bi] } else { d.graph_chain_ready[slot][bi] }
	exec := if is_tree { d.graph_exec_tree[bi] } else { d.graph_exec_chain[slot][bi] }
	warmed := if is_tree { d.graph_tree_warmed[bi] } else { d.graph_chain_warmed[slot][bi] }
	tag := if is_tree { 'tree(b=${bi})' } else { 'bsz=${bsz}(b=${bi})' }
	if ready && exec != unsafe { nil } {
		rc := cuda.graph_launch(exec, stream)
		if rc != 0 { return error('dflash2 ${tag} cudaGraphLaunch failed: rc=${rc}') }
		return
	}
	if !warmed {
		body()!
		if is_tree { d.graph_tree_warmed[bi] = true } else { d.graph_chain_warmed[slot][bi] = true }
		return
	}
	rc_sync := cuda.stream_synchronize(stream)
	if rc_sync != 0 {
		return error('dflash_drafter: run_or_capture_graph(${tag}) stream_synchronize failed: rc=${rc_sync}')
	}
	rc_bc := cuda.stream_begin_capture(stream)
	if rc_bc != 0 {
		eprintln('[dflash] ${tag} CUDA graph begin_capture failed: rc=${rc_bc}; falling back to eager')
		if is_tree { d.graph_tree_failed[bi] = true } else { d.graph_chain_failed[slot][bi] = true }
		body()!
		return
	}
	mut cap_err := ''
	body() or { cap_err = err.msg() }
	mut gr, mut ex := cuda.Graph(unsafe { nil }), cuda.GraphExec(unsafe { nil })
	rc_ec := cuda.stream_end_capture_and_instantiate(stream, &gr, &ex)
	if cap_err.len > 0 || rc_ec != 0 || ex == unsafe { nil } {
		if gr != unsafe { nil } || ex != unsafe { nil } { cuda.graph_destroy_pair(gr, ex) }
		eprintln('[dflash] ${tag} CUDA graph capture failed (rc_ec=${rc_ec}, err=${cap_err}); falling back to eager')
		if is_tree { d.graph_tree_failed[bi] = true } else { d.graph_chain_failed[slot][bi] = true }
		body()!
		return
	}
	if is_tree {
		d.graph_tree[bi], d.graph_exec_tree[bi], d.graph_tree_ready[bi], d.graph_tree_short_vocab[bi], d.graph_tree_mlp_fp8[bi], d.graph_tree_mlp_enc[bi], d.graph_tree_pres_pen[bi] = gr, ex, true, d.draft_short_vocab, d.mlp_fp8_enabled, d.mlp_fp8_encoding, !d.pres_penalty_cleared
	} else {
		d.graph_chain[slot][bi], d.graph_exec_chain[slot][bi], d.graph_chain_ready[slot][bi], d.graph_chain_short_vocab[slot][bi], d.graph_chain_mlp_fp8[slot][bi], d.graph_chain_mlp_enc[slot][bi], d.graph_chain_pres_pen[slot][bi] = gr, ex, true, d.draft_short_vocab, d.mlp_fp8_enabled, d.mlp_fp8_encoding, !d.pres_penalty_cleared
	}
	rc_gl := cuda.graph_launch(ex, stream)
	if rc_gl != 0 { return error('dflash2 ${tag} cudaGraphLaunch(first) failed: rc=${rc_gl}') }
}

pub fn dflash_should_apply_presence_penalty(pres_pen_active bool, has_pres_bufs bool) bool {
	return pres_pen_active && has_pres_bufs
}

pub fn (mut d DFlashDrafter) invalidate_pres_pen_graphs(pres_pen_active bool) {
	for i in 0 .. dflash_max_batch {
		for bi in 0 .. 2 {
			if d.graph_chain_ready[i][bi] && d.graph_chain_pres_pen[i][bi] != pres_pen_active {
				if d.graph_chain[i][bi] != unsafe { nil } || d.graph_exec_chain[i][bi] != unsafe { nil } {
					cuda.graph_destroy_pair(d.graph_chain[i][bi], d.graph_exec_chain[i][bi])
				}
				d.graph_chain[i][bi], d.graph_exec_chain[i][bi], d.graph_chain_ready[i][bi], d.graph_chain_warmed[i][bi] = unsafe { nil }, unsafe { nil }, false, false
				d.graph_chain_pres_pen[i][bi] = false
			}
		}
	}
	for i in 0 .. 8 {
		for bi in 0 .. 2 {
			if d.graph_fused_chain_ok[i][bi] && d.graph_fused_chain_pres_pen[i][bi] != pres_pen_active {
				if d.graph_fused_chain[i][bi] != unsafe { nil } || d.graph_exec_fused_chain[i][bi] != unsafe { nil } {
					cuda.graph_destroy_pair(d.graph_fused_chain[i][bi], d.graph_exec_fused_chain[i][bi])
				}
				d.graph_fused_chain[i][bi], d.graph_exec_fused_chain[i][bi], d.graph_fused_chain_ok[i][bi], d.graph_fused_chain_warmed[i][bi] = unsafe { nil }, unsafe { nil }, false, false
				d.graph_fused_chain_pres_pen[i][bi] = false
				d.graph_fused_chain_prewarmed[bi] = false
			}
		}
	}
	for bi in 0 .. 2 {
		if d.graph_tree_ready[bi] && d.graph_tree_pres_pen[bi] != pres_pen_active {
			if d.graph_tree[bi] != unsafe { nil } || d.graph_exec_tree[bi] != unsafe { nil } {
				cuda.graph_destroy_pair(d.graph_tree[bi], d.graph_exec_tree[bi])
			}
			d.graph_tree[bi], d.graph_exec_tree[bi], d.graph_tree_ready[bi], d.graph_tree_warmed[bi] = unsafe { nil }, unsafe { nil }, false, false
			d.graph_tree_pres_pen[bi] = false
		}
	}
}

pub fn (mut d DFlashDrafter) stage_presence_penalty(unique_toks []i32, penalty f32, stream cuda.Stream) {
	if !d.scratch_ready || d.d_pres_ids == unsafe { nil } || d.d_pres_count == unsafe { nil }
		|| d.d_pres_penalty == unsafe { nil } || d.h_pres_pack == unsafe { nil }
		|| d.h_pres_ids == unsafe { nil } || d.h_pres_count == unsafe { nil }
		|| d.h_pres_penalty == unsafe { nil } {
		return
	}
	mut n := if penalty != 0.0 { unique_toks.len } else { 0 }
	if n > 4096 {
		n = 4096
	}
	if n == 0 && d.pres_penalty_cleared {
		return
	}
	if n > 0 {
		unsafe { sys.c_memcpy(voidptr(d.h_pres_ids), unique_toks.data, u64(n) * 4) }
		rc_ids := cuda.memcpy_async(voidptr(d.d_pres_ids), voidptr(d.h_pres_ids), u64(n) * 4,
			cuda.cuda_memcpy_host_to_device, stream)
		if rc_ids != 0 {
			eprintln('[dflash_drafter] stage_presence_penalty d_pres_ids memcpy_async failed: rc=${rc_ids}')
		}
	}
	unsafe {
		*d.h_pres_count = i32(n)
		*d.h_pres_penalty = if n > 0 { penalty } else { f32(0.0) }
	}
	rc_cnt := cuda.memcpy_async(voidptr(d.d_pres_count), voidptr(d.h_pres_count), 4,
		cuda.cuda_memcpy_host_to_device, stream)
	if rc_cnt != 0 {
		eprintln('[dflash_drafter] stage_presence_penalty d_pres_count memcpy_async failed: rc=${rc_cnt}')
	}
	rc_pen := cuda.memcpy_async(voidptr(d.d_pres_penalty), voidptr(d.h_pres_penalty), 4,
		cuda.cuda_memcpy_host_to_device, stream)
	if rc_pen != 0 {
		eprintln('[dflash_drafter] stage_presence_penalty d_pres_penalty memcpy_async failed: rc=${rc_pen}')
	}
	d.pres_penalty_cleared = (n == 0)
	d.invalidate_pres_pen_graphs(n > 0)
}

fn (mut d DFlashDrafter) run_backbone_and_select_f16(bsz int, embed_w voidptr, lm_head_fn fn (voidptr, voidptr, int) !, skip_root bool, stream cuda.Stream) ! {
	d.run_backbone_gpu(bsz, embed_w, lm_head_fn, skip_root, false, stream)!
	has_root_row := if skip_root { 0 } else { 1 }
	use_short_vocab := d.draft_short_vocab > 0 && d.draft_vocab_map != unsafe { nil }
	eff_vocab := if use_short_vocab {
		d.draft_short_vocab
	} else if d.banded_lm_active {
		dflash_banded_eff_vocab
	} else {
		d.cfg.vocab_size
	}
	has_pres_bufs := d.d_pres_ids != unsafe { nil } && d.d_pres_count != unsafe { nil } && d.d_pres_penalty != unsafe { nil }
	if dflash_should_apply_presence_penalty(!d.pres_penalty_cleared, has_pres_bufs) {
		n_logit_rows := if skip_root && bsz == 1 && d.cfg.block_size > 1 { d.cfg.block_size - 1 } else { bsz * d.cfg.block_size }
		short_v := if use_short_vocab { d.draft_short_vocab } else if d.banded_lm_active { dflash_banded_eff_vocab } else { 0 }
		rc_pp := cuda.dflash2_apply_presence_penalty_f16(d.logits_f16_buf, d.d_pres_ids, d.d_pres_count, d.d_pres_penalty, i32(n_logit_rows), i32(eff_vocab), i32(short_v), stream)
		if rc_pp != 0 {
			return error('dflash2_apply_presence_penalty_f16 failed: rc=${rc_pp}')
		}
	}
	rc_sel := if use_short_vocab || d.banded_lm_active {
		vmap := if use_short_vocab { d.draft_vocab_map } else { unsafe { nil } }
		cuda.dflash2_select_chain_f16_mapped(d.logits_f16_buf, d.sel_hidden_buf, d.sel_pred_cb,
			d.sel_succ_cb, d.d_root_tokens, vmap, d.d_out_tokens, d.d_out_probs,
			d.d_out_sum_sq, bsz, d.cfg.block_size, eff_vocab, d.cfg.vocab_size,
			d.cfg.selector_rank, d.cfg.selector_top_k, has_root_row, d.d_sel_scratch, stream)
	} else {
		cuda.dflash2_select_chain_f16(d.logits_f16_buf, d.sel_hidden_buf, d.sel_pred_cb,
			d.sel_succ_cb, d.d_root_tokens, d.d_out_tokens, d.d_out_probs, d.d_out_sum_sq, bsz,
			d.cfg.block_size, d.cfg.vocab_size, d.cfg.selector_rank, d.cfg.selector_top_k,
			has_root_row, d.d_sel_scratch, stream)
	}
	if rc_sel != 0 {
		return error('dflash2_select_chain_f16 failed: rc=${rc_sel}')
	}
}

fn (mut d DFlashDrafter) run_single_draft_block_gpu(root_tokens []i32, slot_ids []i32, eff_ctx_lens []i32, base_pos []i32, embed_w voidptr, lm_head_fn fn (voidptr, voidptr, int) !, bsz int, stream cuda.Stream) !([][]u32, [][]f32, [][]f32) {
	if d.h_in_pack == unsafe { nil } || d.d_in_pack == unsafe { nil } {
		return error('forward_draft_block: pinned host input buffer not allocated')
	}
	stride := d.scratch_bsz
	unsafe {
		for b in 0 .. bsz {
			d.h_in_pack[b] = root_tokens[b]
			d.h_in_pack[stride + b] = slot_ids[b]
			d.h_in_pack[stride * 2 + b] = eff_ctx_lens[b]
			d.h_in_pack[stride * 3 + b] = base_pos[b]
		}
	}
	rc_h2d := cuda.memcpy_async(voidptr(d.d_in_pack), voidptr(d.h_in_pack), u64(stride) * 16,
		cuda.cuda_memcpy_host_to_device, stream)
	if rc_h2d != 0 {
		return error('dflash_drafter: run_single_draft_block_gpu d_in_pack H2D memcpy_async failed: rc=${rc_h2d}')
	}

	skip_root := bsz == 1 && d.cfg.block_size > 1
	use_f32_fallback := d.logits_f16_buf == unsafe { nil }
	bi := if d.banded_lm_active { 1 } else { 0 }
	can_graph := bsz >= 1 && bsz <= dflash_max_batch && cuda.is_cuda_enabled() && !d.graph_chain_failed[bsz - 1][bi] && !use_f32_fallback
	if can_graph {
		mut d_ref := unsafe { &DFlashDrafter(d) }
		d.run_or_capture_graph(false, bsz, stream, fn [mut d_ref, bsz, embed_w, lm_head_fn, skip_root, stream] () ! {
			d_ref.run_backbone_and_select_f16(bsz, embed_w, lm_head_fn, skip_root, stream)!
		})!
	} else if use_f32_fallback {
		d.run_backbone_gpu(bsz, embed_w, lm_head_fn, false, true, stream)!
		rc_sel := cuda.dflash2_select_chain_bf16(d.logits_f32_buf, d.sel_hidden_buf,
			d.sel_pred_cb, d.sel_succ_cb, d.d_root_tokens, d.d_out_tokens, d.d_out_probs,
			d.d_out_sum_sq, bsz, d.cfg.block_size, d.cfg.vocab_size, d.cfg.selector_rank,
			d.cfg.selector_top_k, stream)
		if rc_sel != 0 { return error('dflash2_select_chain failed: rc=${rc_sel}') }
	} else {
		d.run_backbone_and_select_f16(bsz, embed_w, lm_head_fn, skip_root, stream)!
	}
	bs := d.cfg.block_size
	n_draft := if bs > 1 { bs - 1 } else { 1 }
	if d.h_out_pack == unsafe { nil } || d.d_out_pack == unsafe { nil }
		|| d.h_out_tokens == unsafe { nil } || d.h_out_probs == unsafe { nil }
		|| d.h_out_sum_sq == unsafe { nil } {
		return error('forward_draft_block: pinned host output buffers not allocated')
	}
	rc_d2h := cuda.memcpy_async(d.h_out_pack, d.d_out_pack, u64(d.out_pack_stride) * 12,
		cuda.cuda_memcpy_device_to_host, stream)
	if rc_d2h != 0 {
		return error('dflash_drafter: run_single_draft_block_gpu h_out_pack D2H memcpy_async failed: rc=${rc_d2h}')
	}
	rc_sync := cuda.stream_synchronize(stream)
	if rc_sync != 0 {
		return error('forward_draft_block stream_synchronize failed: rc=${rc_sync}')
	}

	mut out_toks := [][]u32{len: bsz, init: []u32{len: n_draft}}
	mut out_probs := [][]f32{len: bsz, init: []f32{len: n_draft}}
	mut out_sq := [][]f32{len: bsz, init: []f32{len: n_draft}}
	for b in 0 .. bsz {
		for i in 0 .. n_draft {
			idx := b * n_draft + i
			unsafe {
				raw_tok := u32(d.h_out_tokens[idx])
				out_toks[b][i] = if d.banded_lm_active {
					dflash_remap_banded_token(raw_tok)
				} else {
					raw_tok
				}
				out_probs[b][i] = d.h_out_probs[idx]
				out_sq[b][i] = d.h_out_sum_sq[idx]
			}
		}
	}
	return out_toks, out_probs, out_sq
}

pub fn (mut d DFlashDrafter) prewarm_fused_chain_graphs(embed_w voidptr, lm_head_fn fn (voidptr, voidptr, int) !, bi int, stream cuda.Stream) {
	if bi < 0 || bi > 1 || !d.active || !d.gpu_ready || !d.scratch_ready || !cuda.is_cuda_enabled()
		|| d.logits_f16_buf == unsafe { nil } || d.h_in_pack == unsafe { nil }
		|| d.d_in_pack == unsafe { nil } || d.h_out_pack == unsafe { nil }
		|| d.d_out_pack == unsafe { nil } {
		return
	}
	d.graph_fused_chain_prewarmed[bi] = true
	stride := d.scratch_bsz
	unsafe {
		d.h_in_pack[0] = 0
		d.h_in_pack[stride] = -1
		d.h_in_pack[stride * 2] = 0
		d.h_in_pack[stride * 3] = 0
		d.h_in_pack[stride * 4] = 0
	}
	rc_h2d := cuda.memcpy_async(voidptr(d.d_in_pack), voidptr(d.h_in_pack), u64(stride) * 20,
		cuda.cuda_memcpy_host_to_device, stream)
	if rc_h2d != 0 {
		eprintln('[dflash_drafter] prewarm_fused_chain_graphs(b=${bi}) d_in_pack H2D memcpy_async failed: rc=${rc_h2d}')
		return
	}
	skip_root := d.cfg.block_size > 1
	for eff_new in 1 .. 9 {
		idx := eff_new - 1
		if d.graph_fused_chain_ok[idx][bi] || d.graph_fused_chain_failed[idx][bi] {
			continue
		}
		if !d.graph_fused_chain_warmed[idx][bi] {
			mut warm_ok := true
			d.append_context_kv_eager(d.d_slot_ids, d.d_ring_pos, 1, eff_new, stream) or {
				warm_ok = false
			}
			if warm_ok {
				d.run_backbone_and_select_f16(1, embed_w, lm_head_fn, skip_root, stream) or {
					warm_ok = false
				}
			}
			if !warm_ok {
				d.graph_fused_chain_failed[idx][bi] = true
				continue
			}
			rc_d2h := cuda.memcpy_async(d.h_out_pack, d.d_out_pack, u64(d.out_pack_stride) * 12,
				cuda.cuda_memcpy_device_to_host, stream)
			if rc_d2h != 0 {
				eprintln('[dflash_drafter] prewarm_fused_chain_graphs(n=${eff_new},b=${bi}) warmup D2H memcpy_async failed: rc=${rc_d2h}')
				d.graph_fused_chain_failed[idx][bi] = true
				continue
			}
			d.graph_fused_chain_warmed[idx][bi] = true
		}
		rc_sync := cuda.stream_synchronize(stream)
		if rc_sync != 0 {
			eprintln('[dflash_drafter] prewarm_fused_chain_graphs(n=${eff_new},b=${bi}) stream_synchronize failed: rc=${rc_sync}')
			d.graph_fused_chain_failed[idx][bi] = true
			continue
		}
		rc_bc := cuda.stream_begin_capture(stream)
		if rc_bc != 0 {
			d.graph_fused_chain_failed[idx][bi] = true
			continue
		}
		mut cap_err := ''
		d.append_context_kv_eager(d.d_slot_ids, d.d_ring_pos, 1, eff_new, stream) or {
			cap_err = err.msg()
		}
		if cap_err.len == 0 {
			d.run_backbone_and_select_f16(1, embed_w, lm_head_fn, skip_root, stream) or {
				cap_err = err.msg()
			}
		}
		if cap_err.len == 0 {
			rc_d2h := cuda.memcpy_async(d.h_out_pack, d.d_out_pack, u64(d.out_pack_stride) * 12,
				cuda.cuda_memcpy_device_to_host, stream)
			if rc_d2h != 0 {
				cap_err = 'dflash_drafter: prewarm_fused_chain_graphs(n=${eff_new},b=${bi}) capture D2H memcpy_async failed: rc=${rc_d2h}'
				eprintln('[dflash_drafter] ${cap_err}')
			}
		}
		mut gr, mut ex := cuda.Graph(unsafe { nil }), cuda.GraphExec(unsafe { nil })
		rc_ec := cuda.stream_end_capture_and_instantiate(stream, &gr, &ex)
		if cap_err.len > 0 || rc_ec != 0 || ex == unsafe { nil } {
			if gr != unsafe { nil } || ex != unsafe { nil } {
				cuda.graph_destroy_pair(gr, ex)
			}
			d.graph_fused_chain_failed[idx][bi] = true
		} else {
			d.graph_fused_chain[idx][bi] = gr
			d.graph_exec_fused_chain[idx][bi] = ex
			d.graph_fused_chain_ok[idx][bi] = true
			d.graph_fused_chain_short_vocab[idx][bi] = d.draft_short_vocab
			d.graph_fused_chain_mlp_fp8[idx][bi] = d.mlp_fp8_enabled
			d.graph_fused_chain_mlp_enc[idx][bi] = d.mlp_fp8_encoding
			d.graph_fused_chain_pres_pen[idx][bi] = !d.pres_penalty_cleared
		}
	}
	rc_sync_end := cuda.stream_synchronize(stream)
	if rc_sync_end != 0 {
		eprintln('[dflash_drafter] prewarm_fused_chain_graphs(b=${bi}) final stream_synchronize failed: rc=${rc_sync_end}')
	}
}

pub fn (mut d DFlashDrafter) forward_append_and_draft_block(root_token i32, slot_id i32, ring_pos i32, n_new int, ctx_len i32, base_pos i32, embed_w voidptr, lm_head_fn fn (voidptr, voidptr, int) !, stream cuda.Stream) !DFlashChainResult {
	if !d.active || !d.gpu_ready {
		return error('forward_append_and_draft_block: drafter not GPU-ready')
	}
	if !d.scratch_ready || d.scratch_bsz < 1 {
		d.ensure_runtime_buffers(dflash_max_batch, dflash_max_batch)!
	}
	cap := dflash_effective_tap_cap(d.tap_cap_rows)
	eff_new := if n_new > cap { cap } else { n_new }
	if eff_new < 1 || eff_new > 8 {
		return error('forward_append_and_draft_block: eff_new=${eff_new} out of fused range 1..8')
	}
	if d.h_in_pack == unsafe { nil } || d.d_in_pack == unsafe { nil } || d.h_out_pack == unsafe { nil }
		|| d.d_out_pack == unsafe { nil } {
		return error('forward_append_and_draft_block: pinned host/device buffers not allocated')
	}
	bi := if d.banded_lm_active { 1 } else { 0 }
	use_f32_fallback := d.logits_f16_buf == unsafe { nil }
	if cuda.is_cuda_enabled() && !use_f32_fallback && !d.graph_fused_chain_prewarmed[bi] {
		d.prewarm_fused_chain_graphs(embed_w, lm_head_fn, bi, stream)
	}
	t0 := time.sys_mono_now()
	d.note_ring_append(int(slot_id), int(ring_pos), eff_new)
	eff_ctx := i32(d.effective_ctx_len(int(slot_id), int(ctx_len), int(base_pos)))
	stride := d.scratch_bsz
	unsafe {
		d.h_in_pack[0] = root_token
		d.h_in_pack[stride] = slot_id
		d.h_in_pack[stride * 2] = eff_ctx
		d.h_in_pack[stride * 3] = base_pos
		d.h_in_pack[stride * 4] = ring_pos
	}
	rc_h2d := cuda.memcpy_async(voidptr(d.d_in_pack), voidptr(d.h_in_pack), u64(stride) * 20,
		cuda.cuda_memcpy_host_to_device, stream)
	if rc_h2d != 0 {
		return error('dflash_drafter: forward_append_and_draft_block d_in_pack H2D memcpy_async failed: rc=${rc_h2d}')
	}

	skip_root := d.cfg.block_size > 1
	idx := eff_new - 1
	can_graph := cuda.is_cuda_enabled() && !d.graph_fused_chain_failed[idx][bi] && !use_f32_fallback
	if can_graph {
		if d.graph_fused_chain_ok[idx][bi] && d.graph_exec_fused_chain[idx][bi] != unsafe { nil } {
			rc := cuda.graph_launch(d.graph_exec_fused_chain[idx][bi], stream)
			if rc != 0 {
				return error('dflash2 fused_chain(n=${eff_new},b=${bi}) cudaGraphLaunch failed: rc=${rc}')
			}
		} else if !d.graph_fused_chain_warmed[idx][bi] {
			d.append_context_kv_eager(d.d_slot_ids, d.d_ring_pos, 1, eff_new, stream)!
			d.run_backbone_and_select_f16(1, embed_w, lm_head_fn, skip_root, stream)!
			rc_d2h := cuda.memcpy_async(d.h_out_pack, d.d_out_pack, u64(d.out_pack_stride) * 12,
				cuda.cuda_memcpy_device_to_host, stream)
			if rc_d2h != 0 {
				return error('dflash_drafter: forward_append_and_draft_block warmup D2H memcpy_async failed: rc=${rc_d2h}')
			}
			d.graph_fused_chain_warmed[idx][bi] = true
		} else {
			rc_pre_sync := cuda.stream_synchronize(stream)
			if rc_pre_sync != 0 {
				return error('dflash_drafter: forward_append_and_draft_block stream_synchronize failed: rc=${rc_pre_sync}')
			}
			rc_bc := cuda.stream_begin_capture(stream)
			if rc_bc != 0 {
				eprintln('[dflash] fused_chain(n=${eff_new},b=${bi}) CUDA graph begin_capture failed: rc=${rc_bc}; falling back to eager')
				d.graph_fused_chain_failed[idx][bi] = true
				d.append_context_kv_eager(d.d_slot_ids, d.d_ring_pos, 1, eff_new, stream)!
				d.run_backbone_and_select_f16(1, embed_w, lm_head_fn, skip_root, stream)!
				rc_d2h := cuda.memcpy_async(d.h_out_pack, d.d_out_pack, u64(d.out_pack_stride) * 12,
					cuda.cuda_memcpy_device_to_host, stream)
				if rc_d2h != 0 {
					return error('dflash_drafter: forward_append_and_draft_block fallback D2H memcpy_async failed: rc=${rc_d2h}')
				}
			} else {
				mut cap_err := ''
				d.append_context_kv_eager(d.d_slot_ids, d.d_ring_pos, 1, eff_new, stream) or {
					cap_err = err.msg()
				}
				if cap_err.len == 0 {
					d.run_backbone_and_select_f16(1, embed_w, lm_head_fn, skip_root, stream) or {
						cap_err = err.msg()
					}
				}
				if cap_err.len == 0 {
					rc_d2h := cuda.memcpy_async(d.h_out_pack, d.d_out_pack, u64(d.out_pack_stride) * 12,
						cuda.cuda_memcpy_device_to_host, stream)
					if rc_d2h != 0 {
						cap_err = 'dflash_drafter: forward_append_and_draft_block capture D2H memcpy_async failed: rc=${rc_d2h}'
					}
				}
				mut gr, mut ex := cuda.Graph(unsafe { nil }), cuda.GraphExec(unsafe { nil })
				rc_ec := cuda.stream_end_capture_and_instantiate(stream, &gr, &ex)
				if cap_err.len > 0 || rc_ec != 0 || ex == unsafe { nil } {
					if gr != unsafe { nil } || ex != unsafe { nil } {
						cuda.graph_destroy_pair(gr, ex)
					}
					eprintln('[dflash] fused_chain(n=${eff_new},b=${bi}) CUDA graph capture failed (rc_ec=${rc_ec}, err=${cap_err}); falling back to eager')
					d.graph_fused_chain_failed[idx][bi] = true
					d.append_context_kv_eager(d.d_slot_ids, d.d_ring_pos, 1, eff_new, stream)!
					d.run_backbone_and_select_f16(1, embed_w, lm_head_fn, skip_root, stream)!
					rc_d2h := cuda.memcpy_async(d.h_out_pack, d.d_out_pack, u64(d.out_pack_stride) * 12,
						cuda.cuda_memcpy_device_to_host, stream)
					if rc_d2h != 0 {
						return error('dflash_drafter: forward_append_and_draft_block eager-fallback D2H memcpy_async failed: rc=${rc_d2h}')
					}
				} else {
					d.graph_fused_chain[idx][bi] = gr
					d.graph_exec_fused_chain[idx][bi] = ex
					d.graph_fused_chain_ok[idx][bi] = true
					d.graph_fused_chain_short_vocab[idx][bi] = d.draft_short_vocab
					d.graph_fused_chain_mlp_fp8[idx][bi] = d.mlp_fp8_enabled
					d.graph_fused_chain_mlp_enc[idx][bi] = d.mlp_fp8_encoding
					d.graph_fused_chain_pres_pen[idx][bi] = !d.pres_penalty_cleared
					rc_gl := cuda.graph_launch(ex, stream)
					if rc_gl != 0 {
						return error('dflash2 fused_chain(n=${eff_new},b=${bi}) cudaGraphLaunch(first) failed: rc=${rc_gl}')
					}
				}
			}
		}
	} else {
		d.append_context_kv_eager(d.d_slot_ids, d.d_ring_pos, 1, eff_new, stream)!
		if use_f32_fallback {
			d.run_backbone_gpu(1, embed_w, lm_head_fn, false, true, stream)!
			rc_sel := cuda.dflash2_select_chain_bf16(d.logits_f32_buf, d.sel_hidden_buf,
				d.sel_pred_cb, d.sel_succ_cb, d.d_root_tokens, d.d_out_tokens, d.d_out_probs,
				d.d_out_sum_sq, 1, d.cfg.block_size, d.cfg.vocab_size, d.cfg.selector_rank,
				d.cfg.selector_top_k, stream)
			if rc_sel != 0 { return error('dflash2_select_chain failed: rc=${rc_sel}') }
		} else {
			d.run_backbone_and_select_f16(1, embed_w, lm_head_fn, skip_root, stream)!
		}
		rc_d2h := cuda.memcpy_async(d.h_out_pack, d.d_out_pack, u64(d.out_pack_stride) * 12,
			cuda.cuda_memcpy_device_to_host, stream)
		if rc_d2h != 0 {
			return error('dflash_drafter: forward_append_and_draft_block D2H memcpy_async failed: rc=${rc_d2h}')
		}
	}
	if d.draft_sync_ev == unsafe { nil } {
		d.draft_sync_ev = cuda.event_create()
	}
	rc_sync := cuda.event_poll_sync(d.draft_sync_ev, stream)
	if rc_sync != 0 {
		return error('forward_append_and_draft_block event_poll_sync failed: rc=${rc_sync}')
	}
	d.ctx_kv_appends += u64(eff_new)

	bs := d.cfg.block_size
	n_draft := if bs > 1 { bs - 1 } else { 1 }
	mut bt := []u32{cap: n_draft}
	mut bp := []f32{cap: n_draft}
	mut bq := []f32{cap: n_draft}
	for i in 0 .. n_draft {
		unsafe {
			raw_tok := u32(d.h_out_tokens[i])
			bt << if d.banded_lm_active { dflash_remap_banded_token(raw_tok) } else { raw_tok }
			bp << d.h_out_probs[i]
			bq << d.h_out_sum_sq[i]
		}
	}
	mut out_toks := [bt]
	mut out_probs := [bp]
	mut out_sq := [bq]
	if d.block2_enabled && out_toks[0].len >= 7 && dflash_should_chain_block2(out_probs[0], d.block2_thresh) {
		root2 := [i32(out_toks[0][out_toks[0].len - 1])]
		base_pos2 := [i32(base_pos + i32(out_toks[0].len))]
		if b2_toks, b2_probs, b2_sq := d.run_single_draft_block_gpu(root2, [slot_id], [eff_ctx],
			base_pos2, embed_w, lm_head_fn, 1, stream) {
			if b2_toks.len == 1 && b2_toks[0].len > 0 {
				out_toks[0] << b2_toks[0]
				out_probs[0] << b2_probs[0]
				out_sq[0] << b2_sq[0]
				d.total_block2_chains++
			}
		}
	}
	us := f64(time.sys_mono_now() - t0) / 1000.0
	d.total_draft_us += us
	d.total_drafts++
	return DFlashChainResult{
		tokens: out_toks
		probs:  out_probs
		sum_sq: out_sq
	}
}

pub fn (mut d DFlashDrafter) forward_draft_block(root_tokens []i32, slot_ids []i32, ctx_lens []i32, base_pos []i32, embed_w voidptr, lm_head_fn fn (voidptr, voidptr, int) !, bsz int, stream cuda.Stream) !DFlashChainResult {
	if !d.active || !d.gpu_ready {
		return error('forward_draft_block: drafter not GPU-ready')
	}
	if bsz < 1 || bsz > dflash_max_batch {
		return error('forward_draft_block: bsz=${bsz} out of range 1..${dflash_max_batch}')
	}
	if root_tokens.len < bsz || slot_ids.len < bsz || ctx_lens.len < bsz || base_pos.len < bsz {
		return error('forward_draft_block: input arrays shorter than bsz=${bsz}')
	}
	if !d.scratch_ready || d.scratch_bsz < bsz {
		d.ensure_runtime_buffers(dflash_max_batch, dflash_max_batch)!
	}
	t0 := time.sys_mono_now()
	mut eff_ctx_lens := []i32{len: bsz}
	for b in 0 .. bsz {
		if ctx_lens[b] == 0 && slot_ids[b] >= 0 {
			d.reset_dflash2_slot(int(slot_ids[b]))
		}
		eff_ctx_lens[b] = i32(d.effective_ctx_len(int(slot_ids[b]), int(ctx_lens[b]), int(base_pos[b])))
	}
	mut out_toks, mut out_probs, mut out_sq := d.run_single_draft_block_gpu(root_tokens, slot_ids,
		eff_ctx_lens, base_pos, embed_w, lm_head_fn, bsz, stream)!
	if d.block2_enabled && bsz == 1 && out_toks.len == 1 && out_toks[0].len >= 7
		&& dflash_should_chain_block2(out_probs[0], d.block2_thresh) {
		root2 := [i32(out_toks[0][out_toks[0].len - 1])]
		base_pos2 := [i32(base_pos[0] + i32(out_toks[0].len))]
		if b2_toks, b2_probs, b2_sq := d.run_single_draft_block_gpu(root2, slot_ids, eff_ctx_lens,
			base_pos2, embed_w, lm_head_fn, 1, stream) {
			if b2_toks.len == 1 && b2_toks[0].len > 0 {
				out_toks[0] << b2_toks[0]
				out_probs[0] << b2_probs[0]
				out_sq[0] << b2_sq[0]
				d.total_block2_chains++
			}
		}
	}
	us := f64(time.sys_mono_now() - t0) / 1000.0
	d.total_draft_us += us
	d.total_drafts += u64(bsz)
	return DFlashChainResult{
		tokens: out_toks
		probs:  out_probs
		sum_sq: out_sq
	}
}

pub fn dflash_tree_bucket(n int) int {
	if n <= 0 {
		return dflash_tree_buckets[0]
	}
	return select_dflash_decode_query_bucket(dflash_tree_buckets[0], n, dflash_tree_buckets) or {
		dflash_tree_buckets[dflash_tree_buckets.len - 1]
	}
}

pub fn choose_tree_count(joint_probs []f32, row_cost f32) int {
	if joint_probs.len < 3 {
		return joint_probs.len
	}
	cost := if row_cost < 0.0 { f32(0.0) } else { row_cost }
	mut best_k := dflash_tree_buckets[0]
	mut best_ev := f32(-1.0)
	mut cum_p := f32(0.0)
	mut idx := 0
	for b in dflash_tree_buckets {
		if b > joint_probs.len {
			break
		}
		for idx < b {
			p := joint_probs[idx]
			cum_p += if p < 0.0 { f32(0.0) } else if p > 1.0 { f32(1.0) } else { p }
			idx++
		}
		ev := cum_p / (f32(1.0) + cost * f32(b - 1))
		if ev > best_ev {
			best_ev = ev
			best_k = b
		}
	}
	return best_k
}

pub fn clamp_dflash_tree_count(pruned int, min_spine int, max_n int) int {
	if pruned < min_spine {
		return min_spine
	}
	if pruned > max_n {
		return max_n
	}
	return pruned
}

pub fn (mut d DFlashDrafter) forward_draft_tree(root_token i32, slot_id i32, ctx_len i32, base_pos i32, embed_w voidptr, lm_head_fn fn (voidptr, voidptr, int) !, max_nodes int, branch_factor int, stream cuda.Stream) !DFlashTreeResult {
	if !d.active || !d.gpu_ready {
		return error('forward_draft_tree: drafter not GPU-ready')
	}
	if !d.scratch_ready {
		d.ensure_runtime_buffers(dflash_max_batch, dflash_max_batch)!
	}
	t0 := time.sys_mono_now()
	eff_max := if max_nodes > 0 && max_nodes <= 15 { max_nodes } else { 15 }
	eff_bf := if branch_factor > 0 { branch_factor } else { 4 }
	if d.h_in_pack == unsafe { nil } || d.d_in_pack == unsafe { nil } {
		return error('forward_draft_tree: pinned host input buffer not allocated')
	}
	stride := d.scratch_bsz
	eff_ctx := i32(d.effective_ctx_len(int(slot_id), int(ctx_len), int(base_pos)))
	unsafe {
		d.h_in_pack[0] = root_token
		d.h_in_pack[stride] = slot_id
		d.h_in_pack[stride * 2] = eff_ctx
		d.h_in_pack[stride * 3] = base_pos
	}
	rc_h2d := cuda.memcpy_async(voidptr(d.d_in_pack), voidptr(d.h_in_pack), u64(stride) * 16,
		cuda.cuda_memcpy_host_to_device, stream)
	if rc_h2d != 0 {
		return error('dflash_drafter: forward_draft_tree d_in_pack H2D memcpy_async failed: rc=${rc_h2d}')
	}

	use_f16 := d.logits_f16_buf != unsafe { nil }
	skip_root := use_f16 && d.cfg.block_size > 1
	use_short_vocab := d.draft_short_vocab > 0 && d.draft_vocab_map != unsafe { nil }
	eff_vocab := if use_short_vocab {
		d.draft_short_vocab
	} else if d.banded_lm_active {
		dflash_banded_eff_vocab
	} else {
		d.cfg.vocab_size
	}
	vmap := if use_short_vocab { d.draft_vocab_map } else { unsafe { nil } }
	short_v := if use_short_vocab { d.draft_short_vocab } else if d.banded_lm_active { dflash_banded_eff_vocab } else { 0 }
	has_root_row := if skip_root { 0 } else { 1 }
	bi := if d.banded_lm_active { 1 } else { 0 }
	if d.graph_tree_ready[bi] && (d.graph_tree_max_nodes[bi] != eff_max || d.graph_tree_bf[bi] != eff_bf) {
		if d.graph_tree[bi] != unsafe { nil } || d.graph_exec_tree[bi] != unsafe { nil } {
			cuda.graph_destroy_pair(d.graph_tree[bi], d.graph_exec_tree[bi])
		}
		d.graph_tree[bi], d.graph_exec_tree[bi], d.graph_tree_ready[bi], d.graph_tree_warmed[bi] = unsafe { nil }, unsafe { nil }, false, false
	}
	if cuda.is_cuda_enabled() && !d.graph_tree_failed[bi] && use_f16 {
		// Capture only the backbone + presence penalty (no by-value root_token);
		// launch tree selection outside the graph so root_token is always live.
		mut d_ref := unsafe { &DFlashDrafter(d) }
		d.run_or_capture_graph(true, 1, stream, fn [mut d_ref, embed_w, lm_head_fn, skip_root, eff_vocab, short_v, stream] () ! {
			d_ref.run_backbone_gpu(1, embed_w, lm_head_fn, skip_root, false, stream)!
			has_pres_bufs := d_ref.d_pres_ids != unsafe { nil } && d_ref.d_pres_count != unsafe { nil } && d_ref.d_pres_penalty != unsafe { nil }
			if dflash_should_apply_presence_penalty(!d_ref.pres_penalty_cleared, has_pres_bufs) {
				n_logit_rows := if skip_root && d_ref.cfg.block_size > 1 { d_ref.cfg.block_size - 1 } else { d_ref.cfg.block_size }
				rc_pp := cuda.dflash2_apply_presence_penalty_f16(d_ref.logits_f16_buf, d_ref.d_pres_ids, d_ref.d_pres_count, d_ref.d_pres_penalty, i32(n_logit_rows), i32(eff_vocab), i32(short_v), stream)
				if rc_pp != 0 {
					return error('dflash2_apply_presence_penalty_f16 failed: rc=${rc_pp}')
				}
			}
		})!
		rc_tree := cuda.dflash2_select_tree_f16_mapped(d.logits_f16_buf, d.sel_hidden_buf,
			d.sel_pred_cb, d.sel_succ_cb, root_token, vmap, d.d_tree_tokens,
			d.d_tree_parents, d.d_tree_scores, d.d_tree_count, d.cfg.block_size,
			eff_vocab, d.cfg.vocab_size, d.cfg.selector_rank, d.cfg.selector_top_k,
			eff_max, eff_bf, has_root_row, d.d_sel_scratch, stream)
		if rc_tree != 0 {
			return error('dflash2_select_tree failed: rc=${rc_tree}')
		}
		rc_d2h := cuda.memcpy_async(d.h_tree_pack, d.d_tree_pack, 49 * 4,
			cuda.cuda_memcpy_device_to_host, stream)
		if rc_d2h != 0 {
			return error('dflash_drafter: forward_draft_tree h_tree_pack D2H memcpy_async failed: rc=${rc_d2h}')
		}
		d.graph_tree_max_nodes[bi] = eff_max
		d.graph_tree_bf[bi] = eff_bf
	} else {
		d.run_backbone_gpu(1, embed_w, lm_head_fn, skip_root, !use_f16, stream)!
		has_pres_bufs := d.d_pres_ids != unsafe { nil } && d.d_pres_count != unsafe { nil } && d.d_pres_penalty != unsafe { nil }
		if use_f16 && dflash_should_apply_presence_penalty(!d.pres_penalty_cleared, has_pres_bufs) {
			n_logit_rows := if skip_root && d.cfg.block_size > 1 { d.cfg.block_size - 1 } else { d.cfg.block_size }
			rc_pp := cuda.dflash2_apply_presence_penalty_f16(d.logits_f16_buf, d.d_pres_ids, d.d_pres_count, d.d_pres_penalty, i32(n_logit_rows), i32(eff_vocab), i32(short_v), stream)
			if rc_pp != 0 {
				return error('dflash2_apply_presence_penalty_f16 failed: rc=${rc_pp}')
			}
		}
		rc_tree := if use_f16 {
			cuda.dflash2_select_tree_f16_mapped(d.logits_f16_buf, d.sel_hidden_buf, d.sel_pred_cb,
				d.sel_succ_cb, root_token, vmap, d.d_tree_tokens, d.d_tree_parents, d.d_tree_scores,
				d.d_tree_count, d.cfg.block_size, eff_vocab, d.cfg.vocab_size, d.cfg.selector_rank,
				d.cfg.selector_top_k, eff_max, eff_bf, has_root_row, d.d_sel_scratch, stream)
		} else {
			cuda.dflash2_select_tree_bf16(d.logits_f32_buf, d.sel_hidden_buf, d.sel_pred_cb,
				d.sel_succ_cb, root_token, d.d_tree_tokens, d.d_tree_parents, d.d_tree_scores,
				d.d_tree_count, d.cfg.block_size, d.cfg.vocab_size, d.cfg.selector_rank,
				d.cfg.selector_top_k, eff_max, eff_bf, stream)
		}
		if rc_tree != 0 {
			return error('dflash2_select_tree failed: rc=${rc_tree}')
		}
		rc_d2h := cuda.memcpy_async(d.h_tree_pack, d.d_tree_pack, 49 * 4,
			cuda.cuda_memcpy_device_to_host, stream)
		if rc_d2h != 0 {
			return error('dflash_drafter: forward_draft_tree h_tree_pack D2H memcpy_async failed: rc=${rc_d2h}')
		}
	}
	rc_sync := cuda.stream_synchronize(stream)
	if rc_sync != 0 {
		return error('forward_draft_tree stream_synchronize failed: rc=${rc_sync}')
	}

	mut n := unsafe { d.h_tree_count[0] }
	if n < 0 { n = 0 }
	if n > eff_max { n = eff_max }
	min_spine := if d.cfg.block_size < n { d.cfg.block_size } else { n }
	mut toks := []u32{len: n, init: unsafe {
		raw_tok := u32(d.h_tree_tokens[index])
		if d.banded_lm_active { dflash_remap_banded_token(raw_tok) } else { raw_tok }
	}}
	if n > 0 {
		toks[0] = u32(root_token)
	}
	mut parents := []i32{len: n, init: unsafe { d.h_tree_parents[index] }}
	mut scores := []f32{len: n, init: unsafe { d.h_tree_scores[index] }}
	if n >= 3 {
		plan := control.staircut_admit_merged_tree(toks[..min_spine], scores[..min_spine], toks[min_spine..], parents[min_spine..], scores[min_spine..], []u32{}, f32(0.0), &d.prob_deciles, d.tree_row_cost, n)
		pruned := if plan.tokens.len >= min_spine { plan.tokens.len } else { choose_tree_count(scores[..n], d.tree_row_cost) }
		n = clamp_dflash_tree_count(pruned, min_spine, n)
		toks = toks[..n]
		parents = parents[..n]
		scores = scores[..n]
	}
	us := f64(time.sys_mono_now() - t0) / 1000.0
	d.total_draft_us += us
	d.total_drafts++
	return DFlashTreeResult{
		tokens:  toks
		parents: parents
		scores:  scores
		bucket:  dflash_tree_bucket(n)
	}
}

pub fn should_dispatch_dflash_tree_verify(spec_tree_enabled bool, kv_codec string, is_dry bool, is_prefill bool, draft_len int, parents_len int, loop_passes int, want_logprobs bool, logit_bias_len int, has_grammar bool, temp f32, eff_temp f32, rep_pen f32, pres_pen f32, freq_pen f32, has_think_ctrl bool, in_thinking bool, think_budget int, think_used int, batch_len int) bool {
	if !spec_tree_enabled || is_dry || is_prefill || batch_len <= 0 { return false }
	if kv_codec != 'tree_verify' && kv_codec != 'nvfp4' { return false }
	if draft_len < 2 || draft_len > 15 || parents_len != draft_len { return false }
	if loop_passes != 1 || want_logprobs || logit_bias_len > 0 || has_grammar { return false }
	if rep_pen != 1.0 || pres_pen != 0.0 || freq_pen != 0.0 || !methods.supports_coupled_tree_verify(temp, eff_temp) { return false }
	if temp > 0.0 || eff_temp > 0.0 {
		return false
	}
	if has_think_ctrl && in_thinking && think_budget > 0 && (think_budget - think_used) <= 16 { return false }
	return true
}

pub fn truncate_tree_accepted_on_stop(acc []u32, bonus u32, stop_ids []u32) ([]u32, u32, bool) {
	for k, tok in acc {
		if tok in stop_ids { return acc[..k].clone(), tok, true }
	}
	return acc, bonus, bonus in stop_ids
}

pub fn (mut d DFlashDrafter) propose_block(candidate_tokens []u32, draft_probs []f32, sum_sq_probs []f32) ([]u32, []f32) {
	if !d.loaded || !d.active || candidate_tokens.len == 0 {
		return []u32{}, []f32{}
	}
	max_len := if d.cfg.block_size > 0 && candidate_tokens.len > d.cfg.block_size {
		d.cfg.block_size
	} else {
		candidate_tokens.len
	}
	toks := candidate_tokens[..max_len]
	if draft_probs.len == 0 {
		// Real per-step draft probabilities were not computed (e.g. argmax-only draft steps);
		// return candidates capped only by block_size without invoking causal_confidence_trim.
		return toks.clone(), []f32{}
	}
	probs := if draft_probs.len >= max_len { draft_probs[..max_len] } else { draft_probs }
	sq := if sum_sq_probs.len >= max_len { sum_sq_probs[..max_len] } else { sum_sq_probs }
	return d.trim_draft(toks, probs, sq)
}

pub fn (mut d DFlashDrafter) close() {
	d.invalidate_captured_graphs_before_free()
	d.free_runtime_buffers()
	if cuda.is_cuda_enabled() {
		for _, ptr in d.weight_ptrs {
			if ptr != unsafe { nil } {
				cuda.free_device(ptr)
			}
		}
		for _, ptr in d.pinned_ptrs {
			if ptr != unsafe { nil } {
				cuda.free_host_pinned(ptr)
			}
		}
		for lw in d.layers {
			if lw.gate_proj_fp8 != unsafe { nil } { cuda.free_device(voidptr(lw.gate_proj_fp8)) }
			if lw.gate_proj_sc != unsafe { nil } { cuda.free_device(voidptr(lw.gate_proj_sc)) }
			if lw.up_proj_fp8 != unsafe { nil } { cuda.free_device(voidptr(lw.up_proj_fp8)) }
			if lw.up_proj_sc != unsafe { nil } { cuda.free_device(voidptr(lw.up_proj_sc)) }
			if lw.down_proj_fp8 != unsafe { nil } { cuda.free_device(voidptr(lw.down_proj_fp8)) }
			if lw.down_proj_sc != unsafe { nil } { cuda.free_device(voidptr(lw.down_proj_sc)) }
		}
	}
	d.weight_ptrs.clear()
	d.pinned_ptrs.clear()
	d.layers.clear()
	d.fc_w = unsafe { nil }
	d.hidden_norm_w = unsafe { nil }
	d.norm_w = unsafe { nil }
	d.sel_proj_w = unsafe { nil }
	d.sel_pred_cb = unsafe { nil }
	d.sel_succ_cb = unsafe { nil }
	d.embed_w = unsafe { nil }
	d.gpu_ready = false
}

pub fn ev_rowcost_trim(draft_tokens []u32, draft_probs []f32, row_cost f32, thresh f32) ([]u32, []f32) {
	_ = thresh
	if draft_tokens.len == 0 {
		return []u32{}, []f32{}
	}
	mut n := draft_tokens.len
	if draft_probs.len < n {
		n = draft_probs.len
	}
	if n == 0 {
		p0 := if draft_probs.len > 0 { [draft_probs[0]] } else { [f32(1.0)] }
		return [draft_tokens[0]], p0
	}
	rc := if row_cost > 0 { row_cost } else { f32(0.055) }
	mut cum_prod := f32(1.0)
	mut ev := f32(1.0)
	mut best_k := if n >= 2 { 2 } else { 1 }
	mut best_score := f32(-1.0)
	for i := 0; i < n; i++ {
		cum_prod *= draft_probs[i]
		ev += cum_prod
		k := i + 1
		if k < best_k {
			continue
		}
		score := ev / (f32(1.0) + rc * f32(k))
		if score >= best_score {
			best_score = score
			best_k = k
		}
	}
	return draft_tokens[..best_k].clone(), draft_probs[..best_k].clone()
}

pub fn causal_confidence_trim(draft_tokens []u32, draft_probs []f32, sum_sq_probs []f32, thresh f32) ([]u32, []f32) {
	if sum_sq_probs.len == 0 {
		return ev_rowcost_trim(draft_tokens, draft_probs, f32(0.055), thresh)
	}
	if draft_tokens.len == 0 {
		return []u32{}, []f32{}
	}
	mut n := draft_tokens.len
	if draft_probs.len < n {
		n = draft_probs.len
	}
	if sum_sq_probs.len < n {
		n = sum_sq_probs.len
	}
	if n == 0 {
		p0 := if draft_probs.len > 0 { [draft_probs[0]] } else { [f32(1.0)] }
		return [draft_tokens[0]], p0
	}
	mut cum_prod := f32(1.0)
	mut keep := 0
	for i := 0; i < n; i++ {
		if cum_prod * sum_sq_probs[i] >= thresh {
			keep = i + 1
		} else {
			break
		}
		cum_prod *= draft_probs[i]
	}
	if keep < 1 {
		keep = 1
	}
	return draft_tokens[..keep].clone(), draft_probs[..keep].clone()
}

pub fn (mut d DFlashDrafter) trim_draft(draft_tokens []u32, draft_probs []f32, sum_sq_probs []f32) ([]u32, []f32) {
	kept_toks, kept_probs := causal_confidence_trim(draft_tokens, draft_probs, sum_sq_probs,
		d.confidence_thresh)
	d.total_drafts++
	if draft_tokens.len > kept_toks.len {
		d.trimmed_tokens += u64(draft_tokens.len - kept_toks.len)
	}
	return kept_toks, kept_probs
}

// select_dflash_decode_query_bucket selects the smallest graph bucket in decode_query_lens
// covering max(active_len, conv_block_size) for dynamic DFlash2 draft trimming (A1-#52).
pub fn select_dflash_decode_query_bucket(conv_block_size int, active_len int, decode_query_lens []int) !int {
	if conv_block_size <= 0 || active_len <= 0 || decode_query_lens.len == 0 {
		return error('select_dflash_decode_query_bucket: invalid args (conv=${conv_block_size}, active=${active_len}, buckets=${decode_query_lens.len})')
	}
	need := if active_len > conv_block_size { active_len } else { conv_block_size }
	mut prev := 0
	for b in decode_query_lens {
		if b <= prev {
			return error('select_dflash_decode_query_bucket: buckets must be strictly positive and ascending')
		}
		prev = b
	}
	for b in decode_query_lens {
		if b >= need {
			return b
		}
	}
	return decode_query_lens[decode_query_lens.len - 1]
}
