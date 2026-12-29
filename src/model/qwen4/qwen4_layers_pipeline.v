module qwen4

import cuda
import kv.alloc
import math
import model.adapters
import model.qwen4.infra

// kv_resident_pages_for_layer returns the subset of requested physical KV page
// ids that are genuinely resident in the target layer's device KV planes.
// Residency is derived from the live KV plane pointers and per-layer stride page
// capacities, never from the request list itself, so an out-of-range or
// unbacked page is reported as non-resident (and fails closed at the prefetch
// decision instead of being rubber-stamped resident).
fn (m &Qwen4ExpModel) kv_resident_pages_for_layer(kv_idx int, req_pages []int) []int {
	mut out := []int{}
	if m.kv_bufs.k_nvfp4 == unsafe { nil } || m.kv_bufs.k_scales_e4m3 == unsafe { nil }
		|| m.kv_bufs.k_mean_fp16 == unsafe { nil } || m.kv_bufs.v_nvfp4 == unsafe { nil }
		|| m.kv_bufs.v_scales_e4m3 == unsafe { nil } {
		return out
	}
	n_layers, k_b, ks_b, km_b, v_b, vs_b, total_bytes := m.kv_page_byte_layout()
	if n_layers <= 0 || total_bytes == 0 || kv_idx < 0 || kv_idx >= n_layers {
		return out
	}
	if k_b == 0 || ks_b == 0 || km_b == 0 || v_b == 0 || vs_b == 0 {
		return out
	}
	mut cap_pages := int(m.kv_bufs.layer_k_stride / k_b)
	c_ks := int(m.kv_bufs.layer_ks_stride / ks_b)
	if c_ks < cap_pages {
		cap_pages = c_ks
	}
	c_km := int(m.kv_bufs.layer_km_stride / km_b)
	if c_km < cap_pages {
		cap_pages = c_km
	}
	c_v := int(m.kv_bufs.layer_v_stride / v_b)
	if c_v < cap_pages {
		cap_pages = c_v
	}
	c_vs := int(m.kv_bufs.layer_vs_stride / vs_b)
	if c_vs < cap_pages {
		cap_pages = c_vs
	}
	if cap_pages <= 0 {
		return out
	}
	mut seen := map[int]bool{}
	for p in req_pages {
		if p >= 0 && p < cap_pages && p !in seen {
			seen[p] = true
			out << p
		}
	}
	return out
}

// check_inter_layer_prefetch runs the inter-layer KV prefetch decision between
// layer i's o_proj and its MLP. next_blocks comes from the live block table for
// the next full-attention layer; resident_next_blocks is derived from that target
// layer's actual device KV plane residency (never copied from the request list).
// A non-resident request fails closed because no host-paged KV tier is attached
// to Qwen4ExpModel; when every page is resident the controller skips via its
// hysteresis band and no transfer is claimed.
fn (mut m Qwen4ExpModel) check_inter_layer_prefetch(layer_pos int, next_qsa_kv_idx int, block_table []i32) ! {
	if layer_pos < 0 || layer_pos + 1 >= m.layers.len {
		return
	}
	if m.layers[layer_pos + 1].kind != .qsa_full_attention || block_table.len == 0 {
		return
	}
	lookahead_depth := m.arenas.prefetch_ctrl.recommended_prefetch_depth()
	mut next_blocks := []int{cap: lookahead_depth}
	mut seen := map[int]bool{}
	for bi := 0; bi < block_table.len && next_blocks.len < lookahead_depth; bi++ {
		pid := int(block_table[bi])
		if pid < 0 || pid in seen {
			continue
		}
		seen[pid] = true
		next_blocks << pid
	}
	if next_blocks.len == 0 {
		return
	}
	resident_next_blocks := m.kv_resident_pages_for_layer(next_qsa_kv_idx, next_blocks)
	plan := m.arenas.prefetch_ctrl.begin_oproj_prefetch(layer_pos, m.layers.len, next_blocks, resident_next_blocks)
	if plan.should_prefetch {
		return error('layer ${m.layers[layer_pos].idx} inter-layer prefetch requested ${plan.blocks_to_fetch.len} non-resident KV blocks (target layer ${plan.target_layer}) with no host-paged KV tier attached')
	}
}

fn (mut m Qwen4ExpModel) execute_layer_pipeline(batch &infra.ForwardBatch, bsz int, rows int, hidden_dim int, num_q_heads int, num_kv_heads int, head_dim int, rotary_dim int, inter_dim int, num_experts int, top_k int, ple_dim int, ple_emb []f32, deltalog_verify_active bool, desc_ptr &cuda.EsGraphDesc, mut trace []string) !(int, int, int, int) {
	mut gdn_n := 0
	mut qsa_n := 0
	mut moe_n := 0
	mut gr_n := 0
	mut qsa_layer_idx := 0
	eps := if m.manifest.cfg.rms_norm_eps > 0 { m.manifest.cfg.rms_norm_eps } else { f32(1e-6) }
	orig_max := if m.manifest.cfg.original_max_position_embeddings > 0 {
		m.manifest.cfg.original_max_position_embeddings
	} else if m.manifest.cfg.max_position_embeddings > 0 {
		m.manifest.cfg.max_position_embeddings
	} else {
		32768
	}
	theta := if m.manifest.cfg.rope_theta > 1.0 {
		m.manifest.cfg.rope_theta
	} else {
		f32(1000000.0)
	}
	sm_scale := f32(1.0 / math.sqrt(f64(head_dim)))
	is_dense_arch := m.manifest.cfg.linear_num_value_heads == 0 && m.manifest.cfg.model_type in [
		'qwen3',
		'qwen2',
		'llama',
	]
	hc_mult := if m.manifest.cfg.hc_count > 0 { m.manifest.cfg.hc_count } else { 4 }
	hc_lowrank := if m.manifest.cfg.hc_lowrank > 0 { m.manifest.cfg.hc_lowrank } else { 320 }
	moe_inter_dim := if m.manifest.cfg.moe_intermediate_size > 0 {
		m.manifest.cfg.moe_intermediate_size
	} else {
		inter_dim
	}
	shared_inter_dim := if m.manifest.cfg.shared_expert_intermediate_size > 0 {
		m.manifest.cfg.shared_expert_intermediate_size
	} else {
		moe_inter_dim
	}
	gdn_k_heads := if m.manifest.cfg.linear_num_key_heads > 0 {
		m.manifest.cfg.linear_num_key_heads
	} else {
		16
	}
	gdn_v_heads := if m.manifest.cfg.linear_num_value_heads > 0 {
		m.manifest.cfg.linear_num_value_heads
	} else {
		48
	}
	gdn_k_dim := if m.manifest.cfg.linear_key_head_dim > 0 {
		m.manifest.cfg.linear_key_head_dim
	} else {
		128
	}
	gdn_v_dim := if m.manifest.cfg.linear_value_head_dim > 0 {
		m.manifest.cfg.linear_value_head_dim
	} else {
		128
	}
	gdn_is_sig := if m.manifest.cfg.output_gate_type == 'sigmoid' { i32(1) } else { i32(0) }
	gdn_total := m.manifest.cfg.gdn_layer_count() // ABI v2: layer-term modulus for state strides
	gdn_group := if gdn_k_heads > 0 && gdn_v_heads % gdn_k_heads == 0 {
		gdn_v_heads / gdn_k_heads
	} else {
		-1
	}

	slot0 := if batch.slot_ids.len > 0 { int(batch.slot_ids[0]) } else { 0 }
	start_pos0 := if batch.positions.len > 0 { int(batch.positions[0]) } else { 0 }
	if m.arenas != unsafe { nil } && !m.arenas.prefetch_ready {
		m.arenas.prefetch_ctrl = alloc.new_inter_layer_prefetch_controller(alloc.InterLayerPrefetchConfig{})
		m.arenas.prefetch_ready = true
	}
	mut cur_rows := rows
	uniprefill_eligible := !batch.dry_run && cuda.is_cuda_enabled() && batch.is_prefill && bsz == 1
		&& m.cfg.uniprefill_keep_ratio < f32(0.999) && rows >= 1024 && start_pos0 == 0
	is_tree_verify := !batch.dry_run && !batch.is_prefill && bsz == 1
		&& batch.tree_parent_idx.len == rows && rows > 1 && rows <= 16
	mut prenorm_ready := false
	mut prenorm_prefill_ready := false
	mut attn_mix_ready := false
	defer {
		if m.async_attn.aux_in_flight {
			m.streams.join_aux()
			m.async_attn.aux_in_flight = false
		}
	}
	if !batch.dry_run && m.mhc_state.sinkhorn_iters > 0 {
		mhc_stats := m.mhc_state.apply_stream_projection(mut m.loop_adapter.mixer, &m.hc_slots, m.streams, cur_rows, hidden_dim, hc_mult)!
		if cur_rows > 0 && hidden_dim > 0 && !mhc_stats.applied {
			return error('layer pipeline: mHC Sinkhorn projection did not apply (iterations=${mhc_stats.iterations})')
		}
	}
	if !batch.dry_run && m.depth_attn_state.enabled {
		m.depth_attn_state.reset(infra.is_dense_arch_manifest(m.manifest.cfg.model_type, m.manifest.cfg.linear_num_value_heads), &m.hc_slots, &m.act, cur_rows, hidden_dim, hc_mult)
	}
	allow_hc_int4_r1 := true
	for i, l in m.layers {
		if !batch.dry_run && m.loop_adapter.num_passes > 1 {
			lstage := adapters.layer_stage(l.idx, m.layers.len)
			if m.loop_state.force_coda_only {
				if lstage != .coda {
					if l.kind == .qsa_full_attention {
						qsa_layer_idx++
					}
					continue
				}
			} else if (lstage == .prelude && m.loop_state.current_pass > 0)
				|| (lstage == .coda && m.loop_state.current_pass + 1 < m.loop_adapter.num_passes) {
				if l.kind == .qsa_full_attention {
					qsa_layer_idx++
				}
				continue
			}
		}
		cur_extra := if cur_rows < rows { cur_rows } else { batch.extra_tokens }
		lw := if i < m.layer_weights.len {
			m.layer_weights[i]
		} else {
			infra.LayerRuntimeWeights{ idx: i, kind: l.kind }
		}
		unit_bias := if !is_dense_arch && l.kind == .qsa_full_attention { i32(1) } else { i32(0) }

		if !batch.dry_run && m.obs_active() && l.has_hc_mix && !is_dense_arch && m.hc_slots.streams_f32 != unsafe { nil } {
			m.tap_stage('L${l.idx}:hc.streams_pre_ple', m.hc_slots.streams_f32, cur_rows, hc_mult * hidden_dim, true)!
		}
		if l.has_ple {
			prenorm_ready = false
			prenorm_prefill_ready = false
			attn_mix_ready = false
			if batch.dry_run {
				trace << 'L${l.idx}:ple_inject(rows=${cur_rows},ngram=${m.manifest.cfg.ngram_size})'
			} else {
				$if es_stage_prof ? {
					m.prof_begin(.ple)
				}
				ple_staged_verify := !batch.is_prefill && cur_rows > bsz && batch.staged_gdn && m.cfg.gdn_staged
				ple_parent_ptr := if is_tree_verify {
					m.gdn_bufs.d_parent_idx
				} else {
					unsafe { &i32(nil) }
				}
				m.execute_ple_injection(&lw, batch.slot_ids, cur_rows, hidden_dim, hc_mult, ple_dim, ple_emb, ple_staged_verify, ple_parent_ptr)!
				$if es_stage_prof ? {
					m.prof_end(.ple)
				}
				if m.obs_active() && l.has_hc_mix && !is_dense_arch && lw.attn_hc_norm_w != unsafe { nil } && m.hc_slots.streams_f32 != unsafe { nil } && m.act.residual != unsafe { nil } {
					rc_tp := cuda.hc_collapse_f16(m.hc_slots.streams_f32, lw.attn_hc_norm_w, lw.attn_hc_down_w, lw.attn_hc_up_w, eps, m.act.residual, i32(cur_rows), i32(hidden_dim), i32(hc_mult), i32(hc_lowrank), m.streams.compute)
					if rc_tp != 0 {
						return error('layer ${l.idx} tap ple collapse failed: rc=${rc_tp}')
					}
					m.tap_stage('L${l.idx}:ple_injected', m.act.residual, cur_rows, hidden_dim, false)!
				}
			}
		}

		if !batch.dry_run && m.obs_active() && l.has_hc_mix && !is_dense_arch && m.hc_slots.streams_f32 != unsafe { nil } {
			m.tap_stage('L${l.idx}:hc.streams_in', m.hc_slots.streams_f32, cur_rows, hc_mult * hidden_dim, true)!
		}
		if l.has_hc_mix && !is_dense_arch {
			if batch.dry_run {
				trace << 'L${l.idx}:gr_mix_f32(attn,hc_mult=${hc_mult},lowrank=${hc_lowrank})'
			} else if attn_mix_ready {
				attn_mix_ready = false
				prenorm_ready = false
				prenorm_prefill_ready = false
				m.tap_stage('L${l.idx}:hc.normed_attn', m.act.normed, cur_rows, hidden_dim, false)!
			} else if m.hc_slots.streams_f32 != unsafe { nil } && lw.attn_hc_norm_w != unsafe { nil } && lw.attn_hc_down_w != unsafe { nil } && lw.attn_hc_up_w != unsafe { nil } && lw.attn_hc_inject_w != unsafe { nil } {
				$if es_stage_prof ? {
					m.prof_begin(.gr_mix)
				}
				rc_gm := if m.cfg.power_mode == 'cluster_gr' && cur_rows == 1 && !m.cfg.gr_coop_enabled && m.act.residual != unsafe { nil } {
					cuda.gr_cluster_norm_down_f16(m.act.normed, voidptr(m.hc_slots.streams_f32), lw.attn_hc_norm_w, lw.attn_hc_down_w, cur_rows, hc_mult, hidden_dim, eps, voidptr(m.streams.compute))
				} else if m.cfg.hc_int8 && cur_rows <= 16 && lw.attn_hc_down_i8 != unsafe { nil } && lw.attn_hc_up_i8 != unsafe { nil } && lw.attn_hc_inject_i8 != unsafe { nil } {
					if prenorm_ready {
						cuda.gr_mix_int8_prenorm_f32(m.hc_slots.streams_f32, lw.attn_hc_norm_w, lw.attn_hc_down_i8, lw.attn_hc_down_sc, lw.attn_hc_up_i8, lw.attn_hc_up_sc, lw.attn_hc_inject_i8, lw.attn_hc_inject_sc, eps, m.hc_slots.post_a_f32, m.act.normed, m.hc_slots.dots_f32, i32(cur_rows), i32(hidden_dim), i32(hc_mult), i32(hc_lowrank), m.streams.compute)
					} else {
						cuda.gr_mix_int8_f32(m.hc_slots.streams_f32, lw.attn_hc_norm_w, lw.attn_hc_down_i8, lw.attn_hc_down_sc, lw.attn_hc_up_i8, lw.attn_hc_up_sc, lw.attn_hc_inject_i8, lw.attn_hc_inject_sc, eps, m.hc_slots.post_a_f32, m.act.normed, m.hc_slots.dots_f32, i32(cur_rows), i32(hidden_dim), i32(hc_mult), i32(hc_lowrank), m.streams.compute)
					}
				} else if prenorm_prefill_ready && cur_rows > 15 {
					cuda.gr_mix_prenorm_f32(m.hc_slots.streams_f32, lw.attn_hc_norm_w, lw.attn_hc_down_w, lw.attn_hc_up_w, lw.attn_hc_inject_w, eps, m.hc_slots.post_a_f32, m.act.normed, m.hc_slots.dots_f32, i32(cur_rows), i32(hidden_dim), i32(hc_mult), i32(hc_lowrank), m.streams.compute)
				} else {
					cuda.gr_mix_f32(m.hc_slots.streams_f32, lw.attn_hc_norm_w, lw.attn_hc_down_w, lw.attn_hc_up_w, lw.attn_hc_inject_w, eps, m.hc_slots.post_a_f32, m.act.normed, m.hc_slots.dots_f32, i32(cur_rows), i32(hidden_dim), i32(hc_mult), i32(hc_lowrank), m.streams.compute)
				}
				prenorm_ready = false
				prenorm_prefill_ready = false
				if rc_gm != 0 {
					return error('layer ${l.idx} attn gr_mix_f32 failed: rc=${rc_gm}')
				}
				$if es_stage_prof ? {
					m.prof_end(.gr_mix)
				}
				m.tap_stage('L${l.idx}:hc.normed_attn', m.act.normed, cur_rows, hidden_dim, false)!
			}
		} else {
			prenorm_ready = false
			prenorm_prefill_ready = false
			attn_mix_ready = false
			if batch.dry_run {
				trace << 'L${l.idx}:es_rmsnorm_f16(rows=${cur_rows},dim=${hidden_dim},unit_offset=${unit_bias})'
			} else if m.act.hidden != unsafe { nil } && m.act.normed != unsafe { nil } && lw.in_norm_w != unsafe { nil } {
				rc := cuda.rmsnorm_f16(m.act.hidden, lw.in_norm_w, unsafe { nil }, m.act.normed, i32(cur_rows), i32(hidden_dim), eps, 0, unit_bias, m.streams.compute)
				if rc != 0 {
					return error('layer ${l.idx} rmsnorm failed: rc=${rc}')
				}
			}
		}

		if !batch.dry_run {
			m.tap_stage('L${l.idx}:in_norm', m.act.normed, cur_rows, hidden_dim, false)!
		}
		if l.kind == .gated_delta_net {
			gdn_n++
			// Normal decode (rows==1) and prefill update base->base in-place.
			// Speculative verify (rows>1, !is_prefill, staged_gdn) writes stage
			// without corrupting base; caller commits or replays accepted tokens.
			staged_mode := if !batch.is_prefill && cur_rows > 1 && batch.staged_gdn && m.cfg.gdn_staged {
				i32(1)
			} else {
				i32(0)
			}
			if batch.dry_run {
				trace << 'L${l.idx}:es_gdn_step_v2(bsz=${bsz},staged=${staged_mode})+gdn_gated_rmsnorm_f16'
			} else if lw.gdn_qkvz != unsafe { nil } && lw.gdn_conv_w != unsafe { nil } && m.act.attn_out != unsafe { nil } {
				qkv_dim := 2 * gdn_k_heads * gdn_k_dim + gdn_v_heads * gdn_v_dim
				z_dim := gdn_v_heads * gdn_v_dim
				$if es_stage_prof ? {
					m.prof_begin(.gdn_proj)
				}
				if m.gdn_bufs.a_log_f32 == unsafe { nil } || m.gdn_bufs.dt_bias_f32 == unsafe { nil } {
					return error('layer ${l.idx}: gdn f32 param bands absent (ABI v2 requires widened A_log/dt_bias)')
				}
				can_dual_ab := cur_rows <= 64 && lw.gdn_a_lin.w != unsafe { nil } && !lw.gdn_a_lin.is_exl3 && lw.gdn_a_lin.sc == unsafe { nil }
					&& lw.gdn_b_lin.w != unsafe { nil } && !lw.gdn_b_lin.is_exl3 && lw.gdn_b_lin.sc == unsafe { nil }
				if can_dual_ab && cur_rows >= 1 && cur_rows <= 16 && lw.gdn_lin.is_exl3 && lw.gdn_z_lin.w != unsafe { nil } && lw.gdn_z_lin.is_exl3 && lw.gdn_lin.cb == lw.gdn_z_lin.cb {
					rc_dual_ab := cuda.gemv_exl3_had_dual_ab(m.act.normed,
						lw.gdn_lin.w, lw.gdn_lin.suh, lw.gdn_lin.svh, m.act.q_buf, i32(qkv_dim), i32(lw.gdn_lin.bpw),
						lw.gdn_z_lin.w, lw.gdn_z_lin.suh, lw.gdn_z_lin.svh, m.act.gate_buf, i32(z_dim), i32(lw.gdn_z_lin.bpw),
						lw.gdn_a_lin.w, m.act.gdn_a_buf, i32(gdn_v_heads),
						lw.gdn_b_lin.w, m.act.gdn_b_buf, i32(gdn_v_heads),
						i32(cur_rows), i32(hidden_dim), i32(lw.gdn_lin.cb), m.streams.compute)
					if rc_dual_ab != 0 {
						return error('layer ${l.idx} gdn_qkv+z+a+b gemv_exl3_had_dual_ab failed: rc=${rc_dual_ab}')
					}
				} else {
					use_aux_ab := m.cfg.aux_stream_overlap && !batch.is_prefill && can_dual_ab && cur_rows >= 1 && m.streams.aux != unsafe { nil } && !m.async_attn.aux_in_flight
					mut aux_ab_forked := false
					defer {
						if aux_ab_forked {
							m.streams.join_aux()
						}
					}
					if use_aux_ab {
						m.streams.fork_aux()
						aux_ab_forked = true
						rc_ab := cuda.gemv_dense_dual(m.act.normed, lw.gdn_a_lin.w, m.act.gdn_a_buf, i32(gdn_v_heads), lw.gdn_b_lin.w, m.act.gdn_b_buf, i32(gdn_v_heads), i32(cur_rows), i32(hidden_dim), m.streams.aux)
						if rc_ab != 0 {
							return error('layer ${l.idx} gdn_a+b gemv_dense_dual(aux) failed: rc=${rc_ab}')
						}
					}
					if cur_rows <= 63 && lw.gdn_lin.is_exl3 && lw.gdn_z_lin.w != unsafe { nil } && lw.gdn_z_lin.is_exl3 && lw.gdn_lin.cb == lw.gdn_z_lin.cb {
						rc_dual := cuda.gemv_exl3_had_dual(m.act.normed,
							lw.gdn_lin.w, lw.gdn_lin.suh, lw.gdn_lin.svh, m.act.q_buf, i32(qkv_dim), i32(lw.gdn_lin.bpw),
							lw.gdn_z_lin.w, lw.gdn_z_lin.suh, lw.gdn_z_lin.svh, m.act.gate_buf, i32(z_dim), i32(lw.gdn_z_lin.bpw),
							i32(cur_rows), i32(hidden_dim), i32(lw.gdn_lin.cb), m.streams.compute)
						if rc_dual != 0 {
							return error('layer ${l.idx} gdn_qkv+z gemv_exl3_had_dual failed: rc=${rc_dual}')
						}
					} else {
						rc_gdn_proj := m.run_linear(m.act.normed, &lw.gdn_lin, m.act.q_buf, cur_rows, hidden_dim, qkv_dim)
						if rc_gdn_proj != 0 {
							return error('layer ${l.idx} gdn_qkv_proj failed: rc=${rc_gdn_proj}')
						}
						if lw.gdn_z_lin.w != unsafe { nil } {
							rc_z := m.run_linear(m.act.normed, &lw.gdn_z_lin, m.act.gate_buf, cur_rows, hidden_dim, z_dim)
							if rc_z != 0 {
								return error('layer ${l.idx} gdn_z_proj failed: rc=${rc_z}')
							}
						}
					}
					if use_aux_ab {
						aux_ab_forked = false
						m.streams.join_aux()
					} else if can_dual_ab {
						rc_ab := cuda.gemv_dense_dual(m.act.normed, lw.gdn_a_lin.w, m.act.gdn_a_buf, i32(gdn_v_heads), lw.gdn_b_lin.w, m.act.gdn_b_buf, i32(gdn_v_heads), i32(cur_rows), i32(hidden_dim), m.streams.compute)
						if rc_ab != 0 {
							return error('layer ${l.idx} gdn_a+b gemv_dense_dual failed: rc=${rc_ab}')
						}
					} else {
						rc_a := m.run_linear(m.act.normed, &lw.gdn_a_lin, m.act.gdn_a_buf, cur_rows, hidden_dim, gdn_v_heads)
						if rc_a != 0 {
							return error('layer ${l.idx} gdn_a_proj failed: rc=${rc_a}')
						}
						rc_b := m.run_linear(m.act.normed, &lw.gdn_b_lin, m.act.gdn_b_buf, cur_rows, hidden_dim, gdn_v_heads)
						if rc_b != 0 {
							return error('layer ${l.idx} gdn_b_proj failed: rc=${rc_b}')
						}
					}
				}
				$if es_stage_prof ? {
					m.prof_end(.gdn_proj)
				}
				if m.lora_stack.active && m.lora_stack.adapters.len > 0 {
					rc_lqkv := m.lora_stack.apply_module('model.layers.${l.idx}.linear_attn.in_proj_qkv', m.act.q_buf, m.act.normed, cur_rows, hidden_dim, qkv_dim, voidptr(m.streams.compute))
					if rc_lqkv != 0 {
						return error('layer ${l.idx} lora linear_attn.in_proj_qkv failed: rc=${rc_lqkv}')
					}
				}
				// Boot #4 G-T1 input-side seam (LA preferred path): tap the exact
				// tensors fed to the v2 step kernel so gold reconstructs gdn_out
				// host-side from boot #4's own bins (selector L*:*, eager-only).
				m.tap_stage('L${l.idx}:gdn_qkv', m.act.q_buf, cur_rows, qkv_dim, false)!
				m.tap_stage('L${l.idx}:gdn_a', m.act.gdn_a_buf, cur_rows, gdn_v_heads, false)!
				m.tap_stage('L${l.idx}:gdn_b', m.act.gdn_b_buf, cur_rows, gdn_v_heads, false)!
				if lw.gdn_z_lin.w != unsafe { nil } {
					m.tap_stage('L${l.idx}:gdn_z', m.act.gate_buf, cur_rows, z_dim, false)!
				}
				// conv1d weights are load-time constants (qkv_dim x GDN_K=4, f16,
				// row-major per kernel indexing) — one receipt per selected layer.
				m.tap_stage('L${l.idx}:gdn_conv_w', lw.gdn_conv_w, qkv_dim, 4, false)!
				if lw.gdn_conv_b != unsafe { nil } {
					m.tap_stage('L${l.idx}:gdn_conv_b', lw.gdn_conv_b, qkv_dim, 1, false)!
				}
				$if es_stage_prof ? {
					m.prof_begin(.gdn_recur)
				}
				eff_dl_win := if m.cfg.gdn_deltalog_window > 0 {
					m.cfg.gdn_deltalog_window
				} else if deltalog_verify_active {
					m.gdn_bufs.deltalog_window
				} else {
					0
				}
				fp8s_bufs_ready := m.gdn_fp8s_active()
					&& m.gdn_bufs.base_ssm_fp8s != unsafe { nil } && m.gdn_bufs.base_ssm_fp8s_scales != unsafe { nil }
					&& m.gdn_bufs.stage_ssm_fp8s != unsafe { nil } && m.gdn_bufs.stage_ssm_fp8s_scales != unsafe { nil }
				slot0_is_fp8s := slot0 >= 0 && slot0 < m.gdn_bufs.slot_gdn_is_fp8s.len && m.gdn_bufs.slot_gdn_is_fp8s[slot0]
				fp8s_block_non_fp8s := fp8s_bufs_ready || slot0_is_fp8s
				use_deltalog := !fp8s_block_non_fp8s && !batch.is_prefill && bsz == 1 && cur_rows > 1 && (is_tree_verify || (batch.staged_gdn && cur_rows > bsz && cur_rows > infra.gdn_max_verify_steps))
					&& (deltalog_verify_active || (eff_dl_win > 0 && cur_rows <= eff_dl_win))
					&& m.gdn_bufs.deltalog_k != unsafe { nil }
					&& m.gdn_bufs.deltalog_window >= cur_rows
				use_verify_ckpt := !fp8s_block_non_fp8s && !use_deltalog && staged_mode == 1 && bsz == 1 && cur_rows <= infra.gdn_max_verify_steps
					&& m.gdn_bufs.verify_conv_ring != unsafe { nil } && m.gdn_bufs.verify_ssm_ring != unsafe { nil }
					&& slot0 >= 0 && slot0 < m.cfg.max_batch_size
				use_proj_keep := !fp8s_block_non_fp8s && !use_deltalog && !use_verify_ckpt && !batch.is_prefill
					&& ((bsz == 1 && cur_rows > 1) || (bsz > 1 && bsz <= 8 && cur_extra > 1 && cur_rows == bsz * cur_extra))
					&& staged_mode == 1 && cur_rows > 1 && cur_rows <= infra.gdn_proj_keep_max_rows
					&& m.gdn_bufs.proj_keep_active && m.gdn_bufs.proj_keep_base != unsafe { nil }
					&& m.gdn_bufs.proj_keep_cap_rows >= cur_rows
					&& m.gdn_bufs.stage_conv_state != unsafe { nil } && m.gdn_bufs.stage_ssm_state != unsafe { nil }
				gdn_idx := gdn_n - 1
				use_gdn_ef := m.cfg.gdn_state_ef_enabled && m.cfg.gdn_state_f16
					&& m.gdn_bufs.base_ssm_err_i4 != unsafe { nil }
					&& m.gdn_bufs.stage_ssm_err_i4 != unsafe { nil }
				use_gdn_int8 := !batch.is_prefill && cur_rows == bsz && !(batch.dflash_active && m.dflash_ready()) && m.cfg.gdn_state_int8
					&& !use_deltalog && !use_verify_ckpt
					&& m.gdn_bufs.base_ssm_i8 != unsafe { nil } && m.gdn_bufs.base_ssm_scales != unsafe { nil }
					&& gdn_k_dim == gdn_v_dim && (gdn_v_dim & 63) == 0
					&& (!use_gdn_ef || gdn_idx >= 1)
				use_gdn_fp8s := fp8s_bufs_ready && (!is_tree_verify || slot0_is_fp8s) && !use_deltalog && !use_verify_ckpt && !use_proj_keep
				use_gdn_kh_direct := batch.is_prefill && gdn_k_dim == 128 && gdn_v_dim == 128
					&& gdn_v_heads == 32 && gdn_k_heads == 16 && !use_gdn_fp8s && !use_deltalog
				use_tree_strahler := is_tree_verify && !fp8s_block_non_fp8s && m.gdn_bufs.d_parent_idx != unsafe { nil }
					&& m.gdn_bufs.proj_keep_base != unsafe { nil } && m.gdn_bufs.proj_keep_cap_rows >= cur_rows
				can_gdn_fused_norm_had_base := !batch.is_prefill && cur_rows == bsz && bsz >= 1 && bsz <= 8 && bsz * gdn_v_heads <= 512
					&& !use_deltalog && !use_verify_ckpt
					&& lw.gdn_out_lin.is_exl3 && lw.gdn_out_lin.suh != unsafe { nil }
					&& lw.gdn_norm_w != unsafe { nil } && lw.gdn_z_lin.w != unsafe { nil }
					&& gdn_v_dim == 128 && gdn_k_dim == 128 && m.act.up_buf != unsafe { nil }
					&& !m.obs_active()
				can_gdn_fused_norm_had := can_gdn_fused_norm_had_base && !use_gdn_fp8s
				use_gdn_fused_norm_had := can_gdn_fused_norm_had && m.cfg.gdn_state_f16 && !use_gdn_int8
				can_gdn_verify_ckpt_fused_norm_had := use_verify_ckpt && m.cfg.gdn_state_f16
					&& cur_rows >= 1 && cur_rows <= 8 && cur_rows * gdn_v_heads <= 512
					&& lw.gdn_out_lin.is_exl3 && lw.gdn_out_lin.suh != unsafe { nil }
					&& lw.gdn_norm_w != unsafe { nil } && lw.gdn_z_lin.w != unsafe { nil }
					&& gdn_v_dim == 128 && gdn_k_dim == 128 && m.act.up_buf != unsafe { nil }
					&& !m.obs_active()
				can_gdn_deltalog_fused_norm_had := use_deltalog && m.cfg.gdn_state_f16
					&& lw.gdn_out_lin.is_exl3 && lw.gdn_out_lin.suh != unsafe { nil }
					&& lw.gdn_norm_w != unsafe { nil } && lw.gdn_z_lin.w != unsafe { nil }
					&& gdn_v_dim == 128 && m.act.up_buf != unsafe { nil }
					&& !m.obs_active()
				mut gdn_fused_norm_done := false
				dl_parent_ptr := if is_tree_verify {
					m.gdn_bufs.d_parent_idx
				} else {
					unsafe { &i32(nil) }
				}
				if m.cfg.suffix_replay_enabled && m.cfg.kv_codec == 'gdn_suffix_replay'
					&& m.cfg.gdn_state_f16 && staged_mode == 0 && !use_tree_strahler
					&& !use_gdn_fp8s && !use_gdn_int8 && !use_deltalog && !use_verify_ckpt
					&& !use_proj_keep && m.slot_bank != unsafe { nil } {
					m.sync_to_arenas()
					m.slot_bank.record_suffix_replay_from_layer(gdn_idx, l.idx, batch.slot_ids, bsz,
						cur_rows, gdn_k_heads, gdn_v_heads, gdn_k_dim, gdn_v_dim, lw.gdn_conv_w,
						lw.gdn_conv_b)!
					m.sync_from_arenas()
				}
				rc := if use_tree_strahler {
					li_pk := u64(gdn_idx)
					keep_qkv_li := unsafe { voidptr(u64(m.gdn_bufs.proj_keep_qkv) + li_pk * m.gdn_bufs.proj_keep_qkv_stride) }
					keep_a_li := unsafe { voidptr(u64(m.gdn_bufs.proj_keep_a) + li_pk * m.gdn_bufs.proj_keep_ab_stride) }
					keep_b_li := unsafe { voidptr(u64(m.gdn_bufs.proj_keep_b) + li_pk * m.gdn_bufs.proj_keep_ab_stride) }
					conv_hist_li := unsafe { voidptr(u64(m.gdn_bufs.proj_keep_conv_hist) + li_pk * m.gdn_bufs.proj_keep_conv_stride) }
					a_log_li := unsafe { voidptr(u64(m.gdn_bufs.a_log_f32) + u64(l.idx) * 256) }
					dt_bias_li := unsafe { voidptr(u64(m.gdn_bufs.dt_bias_f32) + u64(l.idx) * 256) }
					state_is_f16 := if m.cfg.gdn_state_f16 { i32(1) } else { i32(0) }
					cuda.gdn_tree_verify_strahler_v2(m.act.q_buf, lw.gdn_conv_w, lw.gdn_conv_b, m.gdn_bufs.base_conv_state, m.gdn_bufs.base_ssm_state, m.act.gdn_a_buf, m.act.gdn_b_buf, a_log_li, dt_bias_li, m.gdn_bufs.d_parent_idx, m.kv_bufs.d_slots, i32(slot0), keep_qkv_li, keep_a_li, keep_b_li, conv_hist_li, m.act.attn_out, i32(cur_rows), i32(gdn_k_heads), i32(gdn_k_dim), i32(gdn_v_heads), i32(gdn_v_dim), i32(gdn_total), i32(m.cfg.max_batch_size), i32(gdn_group), i32(gdn_idx), state_is_f16, m.streams.compute)
				} else if use_gdn_fp8s {
					fp32_mask_gdn := m.gdn_fp32_mask()
					fp8s_layer_is_fp32 := gdn_idx < 64 && (((fp32_mask_gdn >> u64(gdn_idx)) & 1) != 0)
					if can_gdn_fused_norm_had_base && m.cfg.gdn_state_fp8s_mode == 1 && !fp8s_layer_is_fp32 {
						gdn_fused_norm_done = true
						cuda.gdn_step_v2_fp8s_state_fused_norm_had(m.act.q_buf, lw.gdn_conv_w, lw.gdn_conv_b, m.gdn_bufs.base_conv_state, m.gdn_bufs.base_ssm_fp8s, m.gdn_bufs.base_ssm_fp8s_scales, m.gdn_bufs.stage_conv_state, m.gdn_bufs.stage_ssm_fp8s, m.gdn_bufs.stage_ssm_fp8s_scales, m.act.gdn_a_buf, m.act.gdn_b_buf, unsafe { voidptr(u64(m.gdn_bufs.a_log_f32) + u64(l.idx) * 256) }, unsafe { voidptr(u64(m.gdn_bufs.dt_bias_f32) + u64(l.idx) * 256) }, m.kv_bufs.d_slots, m.act.attn_out, m.act.gate_buf, lw.gdn_norm_w, lw.gdn_out_lin.suh, m.act.up_buf, eps, gdn_is_sig, i32(bsz), i32(cur_extra), i32(gdn_k_heads), i32(gdn_k_dim), i32(gdn_v_heads), i32(gdn_v_dim), i32(gdn_total), i32(m.cfg.max_batch_size), i32(gdn_group), i32(gdn_idx), staged_mode, i32(m.cfg.gdn_state_fp8s_mode), fp32_mask_gdn, m.streams.compute)
					} else {
						cuda.gdn_step_v2_fp8s_state(m.act.q_buf, lw.gdn_conv_w, lw.gdn_conv_b, m.gdn_bufs.base_conv_state, m.gdn_bufs.base_ssm_fp8s, m.gdn_bufs.base_ssm_fp8s_scales, m.gdn_bufs.stage_conv_state, m.gdn_bufs.stage_ssm_fp8s, m.gdn_bufs.stage_ssm_fp8s_scales, m.act.gdn_a_buf, m.act.gdn_b_buf, unsafe { voidptr(u64(m.gdn_bufs.a_log_f32) + u64(l.idx) * 256) }, unsafe { voidptr(u64(m.gdn_bufs.dt_bias_f32) + u64(l.idx) * 256) }, m.kv_bufs.d_slots, m.act.attn_out, i32(bsz), i32(cur_extra), i32(gdn_k_heads), i32(gdn_k_dim), i32(gdn_v_heads), i32(gdn_v_dim), i32(gdn_total), i32(m.cfg.max_batch_size), i32(gdn_group), i32(gdn_idx), staged_mode, i32(m.cfg.gdn_state_fp8s_mode), fp32_mask_gdn, m.streams.compute)
					}
				} else if use_gdn_kh_direct {
					state_is_f16 := if m.cfg.gdn_state_f16 { i32(1) } else { i32(0) }
					cuda.gdn_prefill_kh_direct_v2(m.act.q_buf, lw.gdn_conv_w, lw.gdn_conv_b, m.gdn_bufs.base_conv_state, m.gdn_bufs.base_ssm_state, m.gdn_bufs.stage_conv_state, m.gdn_bufs.stage_ssm_state, m.act.gdn_a_buf, m.act.gdn_b_buf, unsafe { voidptr(u64(m.gdn_bufs.a_log_f32) + u64(l.idx) * 256) }, unsafe { voidptr(u64(m.gdn_bufs.dt_bias_f32) + u64(l.idx) * 256) }, m.kv_bufs.d_slots, m.act.attn_out, i32(bsz), i32(cur_extra), i32(gdn_k_heads), i32(gdn_k_dim), i32(gdn_v_heads), i32(gdn_v_dim), i32(gdn_total), i32(m.cfg.max_batch_size), i32(gdn_group), i32(gdn_idx), staged_mode, state_is_f16, m.streams.compute)
				} else if use_deltalog {
					if can_gdn_deltalog_fused_norm_had {
						gdn_fused_norm_done = true
						dl_y_scratch := if bsz * cur_extra * gdn_v_heads <= 512 {
							unsafe { nil }
						} else {
							m.act.attn_out
						}
						cuda.gdn_deltalog_step_f16state_fused_norm_had(m.act.q_buf, m.act.gdn_a_buf, m.act.gdn_b_buf, lw.gdn_conv_w, lw.gdn_conv_b, unsafe { voidptr(u64(m.gdn_bufs.a_log_f32) + u64(l.idx) * 256) }, unsafe { voidptr(u64(m.gdn_bufs.dt_bias_f32) + u64(l.idx) * 256) }, m.gdn_bufs.base_conv_state, m.gdn_bufs.base_ssm_state, m.gdn_bufs.deltalog_conv_ring, m.gdn_bufs.deltalog_k, m.gdn_bufs.deltalog_delta, m.gdn_bufs.deltalog_g, m.gdn_bufs.d_log_len, m.kv_bufs.d_slots, dl_parent_ptr, dl_y_scratch, m.act.gate_buf, lw.gdn_norm_w, lw.gdn_out_lin.suh, m.act.up_buf, eps, gdn_is_sig, i32(bsz), i32(cur_extra), i32(gdn_k_heads), i32(gdn_v_heads), i32(gdn_k_dim), i32(gdn_v_dim), i32(m.cfg.max_batch_size), i32(m.gdn_bufs.deltalog_window), i32(gdn_idx), m.streams.compute)
					} else if m.cfg.gdn_state_f16 {
						cuda.gdn_deltalog_step_f16state(m.act.q_buf, m.act.gdn_a_buf, m.act.gdn_b_buf, lw.gdn_conv_w, lw.gdn_conv_b, unsafe { voidptr(u64(m.gdn_bufs.a_log_f32) + u64(l.idx) * 256) }, unsafe { voidptr(u64(m.gdn_bufs.dt_bias_f32) + u64(l.idx) * 256) }, m.gdn_bufs.base_conv_state, m.gdn_bufs.base_ssm_state, m.gdn_bufs.deltalog_conv_ring, m.gdn_bufs.deltalog_k, m.gdn_bufs.deltalog_delta, m.gdn_bufs.deltalog_g, m.gdn_bufs.d_log_len, m.kv_bufs.d_slots, dl_parent_ptr, m.act.attn_out, i32(bsz), i32(cur_extra), i32(gdn_k_heads), i32(gdn_v_heads), i32(gdn_k_dim), i32(gdn_v_dim), i32(m.cfg.max_batch_size), i32(m.gdn_bufs.deltalog_window), i32(gdn_idx), m.streams.compute)
					} else {
						cuda.gdn_deltalog_step_f32(m.act.q_buf, m.act.gdn_a_buf, m.act.gdn_b_buf, lw.gdn_conv_w, lw.gdn_conv_b, unsafe { voidptr(u64(m.gdn_bufs.a_log_f32) + u64(l.idx) * 256) }, unsafe { voidptr(u64(m.gdn_bufs.dt_bias_f32) + u64(l.idx) * 256) }, m.gdn_bufs.base_conv_state, m.gdn_bufs.base_ssm_state, m.gdn_bufs.deltalog_conv_ring, m.gdn_bufs.deltalog_k, m.gdn_bufs.deltalog_delta, m.gdn_bufs.deltalog_g, m.gdn_bufs.d_log_len, m.kv_bufs.d_slots, dl_parent_ptr, m.act.attn_out, i32(bsz), i32(cur_extra), i32(gdn_k_heads), i32(gdn_v_heads), i32(gdn_k_dim), i32(gdn_v_dim), i32(m.cfg.max_batch_size), i32(m.gdn_bufs.deltalog_window), i32(gdn_idx), m.streams.compute)
					}
				} else if use_gdn_int8 && use_gdn_ef {
					if can_gdn_fused_norm_had {
						gdn_fused_norm_done = true
						cuda.gdn_step_v2_int8state_fused_norm_had(m.act.q_buf, lw.gdn_conv_w, lw.gdn_conv_b, m.gdn_bufs.base_conv_state, m.gdn_bufs.base_ssm_i8, m.gdn_bufs.base_ssm_scales, m.gdn_bufs.base_ssm_err_i4, m.gdn_bufs.stage_conv_state, m.gdn_bufs.stage_ssm_i8, m.gdn_bufs.stage_ssm_scales, m.gdn_bufs.stage_ssm_err_i4, m.act.gdn_a_buf, m.act.gdn_b_buf, unsafe { voidptr(u64(m.gdn_bufs.a_log_f32) + u64(l.idx) * 256) }, unsafe { voidptr(u64(m.gdn_bufs.dt_bias_f32) + u64(l.idx) * 256) }, m.kv_bufs.d_slots, m.act.attn_out, m.act.gate_buf, lw.gdn_norm_w, lw.gdn_out_lin.suh, m.act.up_buf, eps, gdn_is_sig, i32(bsz), i32(cur_extra), i32(gdn_k_heads), i32(gdn_k_dim), i32(gdn_v_heads), i32(gdn_v_dim), i32(gdn_total), i32(m.cfg.max_batch_size), i32(gdn_group), i32(gdn_idx), staged_mode, m.streams.compute)
					} else {
						cuda.gdn_v2_decode_int8_ef_f16(m.act.q_buf, lw.gdn_conv_w, lw.gdn_conv_b, m.gdn_bufs.base_conv_state, m.gdn_bufs.base_ssm_i8, m.gdn_bufs.base_ssm_scales, m.gdn_bufs.base_ssm_err_i4, m.gdn_bufs.stage_conv_state, m.gdn_bufs.stage_ssm_i8, m.gdn_bufs.stage_ssm_scales, m.gdn_bufs.stage_ssm_err_i4, m.act.gdn_a_buf, m.act.gdn_b_buf, unsafe { voidptr(u64(m.gdn_bufs.a_log_f32) + u64(l.idx) * 256) }, unsafe { voidptr(u64(m.gdn_bufs.dt_bias_f32) + u64(l.idx) * 256) }, m.kv_bufs.d_slots, m.act.attn_out, i32(bsz), i32(cur_extra), i32(gdn_k_heads), i32(gdn_k_dim), i32(gdn_v_heads), i32(gdn_v_dim), i32(gdn_total), i32(m.cfg.max_batch_size), i32(gdn_group), i32(gdn_idx), staged_mode, m.streams.compute)
					}
				} else if use_gdn_int8 {
					if can_gdn_fused_norm_had {
						gdn_fused_norm_done = true
						cuda.gdn_step_v2_int8state_fused_norm_had(m.act.q_buf, lw.gdn_conv_w, lw.gdn_conv_b, m.gdn_bufs.base_conv_state, m.gdn_bufs.base_ssm_i8, m.gdn_bufs.base_ssm_scales, unsafe { nil }, m.gdn_bufs.stage_conv_state, m.gdn_bufs.stage_ssm_i8, m.gdn_bufs.stage_ssm_scales, unsafe { nil }, m.act.gdn_a_buf, m.act.gdn_b_buf, unsafe { voidptr(u64(m.gdn_bufs.a_log_f32) + u64(l.idx) * 256) }, unsafe { voidptr(u64(m.gdn_bufs.dt_bias_f32) + u64(l.idx) * 256) }, m.kv_bufs.d_slots, m.act.attn_out, m.act.gate_buf, lw.gdn_norm_w, lw.gdn_out_lin.suh, m.act.up_buf, eps, gdn_is_sig, i32(bsz), i32(cur_extra), i32(gdn_k_heads), i32(gdn_k_dim), i32(gdn_v_heads), i32(gdn_v_dim), i32(gdn_total), i32(m.cfg.max_batch_size), i32(gdn_group), i32(gdn_idx), staged_mode, m.streams.compute)
					} else {
						cuda.gdn_step_v2_int8state(m.act.q_buf, lw.gdn_conv_w, lw.gdn_conv_b, m.gdn_bufs.base_conv_state, m.gdn_bufs.base_ssm_i8, m.gdn_bufs.base_ssm_scales, m.gdn_bufs.stage_conv_state, m.gdn_bufs.stage_ssm_i8, m.gdn_bufs.stage_ssm_scales, m.act.gdn_a_buf, m.act.gdn_b_buf, unsafe { voidptr(u64(m.gdn_bufs.a_log_f32) + u64(l.idx) * 256) }, unsafe { voidptr(u64(m.gdn_bufs.dt_bias_f32) + u64(l.idx) * 256) }, m.kv_bufs.d_slots, m.act.attn_out, i32(bsz), i32(cur_extra), i32(gdn_k_heads), i32(gdn_k_dim), i32(gdn_v_heads), i32(gdn_v_dim), i32(gdn_total), i32(m.cfg.max_batch_size), i32(gdn_group), i32(gdn_idx), staged_mode, m.streams.compute)
					}
				} else if use_gdn_fused_norm_had {
					gdn_fused_norm_done = true
					cuda.gdn_step_v2_f16state_fused_norm_had(m.act.q_buf, lw.gdn_conv_w, lw.gdn_conv_b, m.gdn_bufs.base_conv_state, m.gdn_bufs.base_ssm_state, m.gdn_bufs.stage_conv_state, m.gdn_bufs.stage_ssm_state, m.act.gdn_a_buf, m.act.gdn_b_buf, unsafe { voidptr(u64(m.gdn_bufs.a_log_f32) + u64(l.idx) * 256) }, unsafe { voidptr(u64(m.gdn_bufs.dt_bias_f32) + u64(l.idx) * 256) }, m.kv_bufs.d_slots, m.act.attn_out, m.act.gate_buf, lw.gdn_norm_w, lw.gdn_out_lin.suh, m.act.up_buf, eps, gdn_is_sig, i32(bsz), i32(cur_extra), i32(gdn_k_heads), i32(gdn_k_dim), i32(gdn_v_heads), i32(gdn_v_dim), i32(gdn_total), i32(m.cfg.max_batch_size), i32(gdn_group), i32(gdn_n - 1), staged_mode, m.streams.compute)
				} else if use_verify_ckpt {
					cs_v, ss_v := m.arenas.gdn_strides()
					conv_elems := i64(cs_v / 2)
					ssm_elems := i64(if m.cfg.gdn_state_f16 { ss_v / 2 } else { ss_v / 4 })
					step_conv_stride := i64(gdn_total) * conv_elems
					step_ssm_stride := i64(gdn_total) * ssm_elems
					li_u64 := u64(gdn_n - 1)
					slot_u64 := u64(slot0)
					base_conv_li := unsafe { voidptr(u64(m.gdn_bufs.base_conv_state) + (li_u64 * u64(m.cfg.max_batch_size) + slot_u64) * cs_v) }
					base_ssm_li := unsafe { voidptr(u64(m.gdn_bufs.base_ssm_state) + (li_u64 * u64(m.cfg.max_batch_size) + slot_u64) * ss_v) }
					verify_conv_li := unsafe { voidptr(u64(m.gdn_bufs.verify_conv_ring) + li_u64 * cs_v) }
					verify_ssm_li := unsafe { voidptr(u64(m.gdn_bufs.verify_ssm_ring) + li_u64 * ss_v) }
					if can_gdn_verify_ckpt_fused_norm_had {
						gdn_fused_norm_done = true
						cuda.gdn_step_v2_f16state_ckpt_fused_norm_had(m.act.q_buf, lw.gdn_conv_w, lw.gdn_conv_b, base_conv_li, base_ssm_li, verify_conv_li, verify_ssm_li, m.act.gdn_a_buf, m.act.gdn_b_buf, unsafe { voidptr(u64(m.gdn_bufs.a_log_f32) + u64(l.idx) * 256) }, unsafe { voidptr(u64(m.gdn_bufs.dt_bias_f32) + u64(l.idx) * 256) }, unsafe { &i32(nil) }, m.act.attn_out, m.act.gate_buf, lw.gdn_norm_w, lw.gdn_out_lin.suh, m.act.up_buf, eps, gdn_is_sig, i32(1), i32(cur_extra), i32(gdn_k_heads), i32(gdn_k_dim), i32(gdn_v_heads), i32(gdn_v_dim), i32(1), i32(1), i32(gdn_group), i32(0), i32(1), step_conv_stride, step_ssm_stride, m.streams.compute)
					} else if m.cfg.gdn_state_f16 {
						cuda.gdn_step_v2_f16state_ckpt(m.act.q_buf, lw.gdn_conv_w, lw.gdn_conv_b, base_conv_li, base_ssm_li, verify_conv_li, verify_ssm_li, m.act.gdn_a_buf, m.act.gdn_b_buf, unsafe { voidptr(u64(m.gdn_bufs.a_log_f32) + u64(l.idx) * 256) }, unsafe { voidptr(u64(m.gdn_bufs.dt_bias_f32) + u64(l.idx) * 256) }, unsafe { &i32(nil) }, m.act.attn_out, i32(1), i32(cur_extra), i32(gdn_k_heads), i32(gdn_k_dim), i32(gdn_v_heads), i32(gdn_v_dim), i32(1), i32(1), i32(gdn_group), i32(0), i32(1), step_conv_stride, step_ssm_stride, m.streams.compute)
					} else {
						cuda.gdn_step_v2_ckpt(m.act.q_buf, lw.gdn_conv_w, lw.gdn_conv_b, base_conv_li, base_ssm_li, verify_conv_li, verify_ssm_li, m.act.gdn_a_buf, m.act.gdn_b_buf, unsafe { voidptr(u64(m.gdn_bufs.a_log_f32) + u64(l.idx) * 256) }, unsafe { voidptr(u64(m.gdn_bufs.dt_bias_f32) + u64(l.idx) * 256) }, unsafe { &i32(nil) }, m.act.attn_out, i32(1), i32(cur_extra), i32(gdn_k_heads), i32(gdn_k_dim), i32(gdn_v_heads), i32(gdn_v_dim), i32(1), i32(1), i32(gdn_group), i32(0), i32(1), step_conv_stride, step_ssm_stride, m.streams.compute)
					}
				} else if use_proj_keep {
					li_pk := u64(gdn_idx)
					keep_qkv_li := unsafe { voidptr(u64(m.gdn_bufs.proj_keep_qkv) + li_pk * m.gdn_bufs.proj_keep_qkv_stride) }
					keep_a_li := unsafe { voidptr(u64(m.gdn_bufs.proj_keep_a) + li_pk * m.gdn_bufs.proj_keep_ab_stride) }
					keep_b_li := unsafe { voidptr(u64(m.gdn_bufs.proj_keep_b) + li_pk * m.gdn_bufs.proj_keep_ab_stride) }
					conv_hist_li := unsafe { voidptr(u64(m.gdn_bufs.proj_keep_conv_hist) + li_pk * m.gdn_bufs.proj_keep_conv_stride) }
					a_log_li := unsafe { voidptr(u64(m.gdn_bufs.a_log_f32) + u64(l.idx) * 256) }
					dt_bias_li := unsafe { voidptr(u64(m.gdn_bufs.dt_bias_f32) + u64(l.idx) * 256) }
					state_is_f16 := if m.cfg.gdn_state_f16 { i32(1) } else { i32(0) }
					if m.obs_active() {
						rc_cap := if bsz == 1 {
							cuda.gdn_proj_keep_capture_v2(m.act.q_buf, m.act.gdn_a_buf, m.act.gdn_b_buf, m.gdn_bufs.base_conv_state, keep_qkv_li, keep_a_li, keep_b_li, conv_hist_li, m.kv_bufs.d_slots, i32(slot0), i32(cur_rows), i32(gdn_k_heads), i32(gdn_k_dim), i32(gdn_v_heads), i32(gdn_v_dim), i32(gdn_total), i32(m.cfg.max_batch_size), i32(gdn_idx), m.streams.compute)
						} else {
							cuda.gdn_proj_keep_capture_batch_v2(m.act.q_buf, m.act.gdn_a_buf, m.act.gdn_b_buf, m.gdn_bufs.base_conv_state, keep_qkv_li, keep_a_li, keep_b_li, conv_hist_li, m.kv_bufs.d_slots, i32(slot0), i32(bsz), i32(cur_extra), i32(gdn_k_heads), i32(gdn_k_dim), i32(gdn_v_heads), i32(gdn_v_dim), i32(gdn_total), i32(m.cfg.max_batch_size), i32(gdn_idx), m.streams.compute)
						}
						if rc_cap != 0 {
							return error('layer ${l.idx} gdn_proj_keep_capture_v2 failed: rc=${rc_cap}')
						}
						if m.cfg.gdn_state_f16 {
							cuda.gdn_step_v2_f16state(m.act.q_buf, lw.gdn_conv_w, lw.gdn_conv_b, m.gdn_bufs.base_conv_state, m.gdn_bufs.base_ssm_state, m.gdn_bufs.stage_conv_state, m.gdn_bufs.stage_ssm_state, m.act.gdn_a_buf, m.act.gdn_b_buf, a_log_li, dt_bias_li, m.kv_bufs.d_slots, m.act.attn_out, i32(bsz), i32(cur_extra), i32(gdn_k_heads), i32(gdn_k_dim), i32(gdn_v_heads), i32(gdn_v_dim), i32(gdn_total), i32(m.cfg.max_batch_size), i32(gdn_group), i32(gdn_idx), staged_mode, m.streams.compute)
						} else {
							cuda.gdn_step_v2(m.act.q_buf, lw.gdn_conv_w, lw.gdn_conv_b, m.gdn_bufs.base_conv_state, m.gdn_bufs.base_ssm_state, m.gdn_bufs.stage_conv_state, m.gdn_bufs.stage_ssm_state, m.act.gdn_a_buf, m.act.gdn_b_buf, a_log_li, dt_bias_li, m.kv_bufs.d_slots, m.act.attn_out, i32(bsz), i32(cur_extra), i32(gdn_k_heads), i32(gdn_k_dim), i32(gdn_v_heads), i32(gdn_v_dim), i32(gdn_total), i32(m.cfg.max_batch_size), i32(gdn_group), i32(gdn_idx), staged_mode, m.streams.compute)
						}
					} else if bsz == 1 {
						cuda.gdn_step_proj_keep_v2(m.act.q_buf, lw.gdn_conv_w, lw.gdn_conv_b, m.gdn_bufs.base_conv_state, m.gdn_bufs.base_ssm_state, m.gdn_bufs.stage_conv_state, m.gdn_bufs.stage_ssm_state, keep_qkv_li, keep_a_li, keep_b_li, conv_hist_li, m.act.gdn_a_buf, m.act.gdn_b_buf, a_log_li, dt_bias_li, m.kv_bufs.d_slots, m.act.attn_out, i32(cur_rows), i32(gdn_k_heads), i32(gdn_k_dim), i32(gdn_v_heads), i32(gdn_v_dim), i32(gdn_total), i32(m.cfg.max_batch_size), i32(gdn_group), i32(gdn_idx), state_is_f16, m.streams.compute)
					} else {
						cuda.gdn_step_proj_keep_batch_v2(m.act.q_buf, lw.gdn_conv_w, lw.gdn_conv_b, m.gdn_bufs.base_conv_state, m.gdn_bufs.base_ssm_state, m.gdn_bufs.stage_conv_state, m.gdn_bufs.stage_ssm_state, keep_qkv_li, keep_a_li, keep_b_li, conv_hist_li, m.act.gdn_a_buf, m.act.gdn_b_buf, a_log_li, dt_bias_li, m.kv_bufs.d_slots, m.act.attn_out, i32(bsz), i32(cur_extra), i32(gdn_k_heads), i32(gdn_k_dim), i32(gdn_v_heads), i32(gdn_v_dim), i32(gdn_total), i32(m.cfg.max_batch_size), i32(gdn_group), i32(gdn_idx), state_is_f16, m.streams.compute)
					}
				} else if m.cfg.gdn_state_f16 {
					cuda.gdn_step_v2_f16state(m.act.q_buf, lw.gdn_conv_w, lw.gdn_conv_b, m.gdn_bufs.base_conv_state, m.gdn_bufs.base_ssm_state, m.gdn_bufs.stage_conv_state, m.gdn_bufs.stage_ssm_state, m.act.gdn_a_buf, m.act.gdn_b_buf, unsafe { voidptr(u64(m.gdn_bufs.a_log_f32) + u64(l.idx) * 256) }, unsafe { voidptr(u64(m.gdn_bufs.dt_bias_f32) + u64(l.idx) * 256) }, m.kv_bufs.d_slots, m.act.attn_out, i32(bsz), i32(cur_extra), i32(gdn_k_heads), i32(gdn_k_dim), i32(gdn_v_heads), i32(gdn_v_dim), i32(gdn_total), i32(m.cfg.max_batch_size), i32(gdn_group), i32(gdn_n - 1), staged_mode, m.streams.compute)
				} else {
					cuda.gdn_step_v2(m.act.q_buf, lw.gdn_conv_w, lw.gdn_conv_b, m.gdn_bufs.base_conv_state, m.gdn_bufs.base_ssm_state, m.gdn_bufs.stage_conv_state, m.gdn_bufs.stage_ssm_state, m.act.gdn_a_buf, m.act.gdn_b_buf, unsafe { voidptr(u64(m.gdn_bufs.a_log_f32) + u64(l.idx) * 256) }, unsafe { voidptr(u64(m.gdn_bufs.dt_bias_f32) + u64(l.idx) * 256) }, m.kv_bufs.d_slots, m.act.attn_out, i32(bsz), i32(cur_extra), i32(gdn_k_heads), i32(gdn_k_dim), i32(gdn_v_heads), i32(gdn_v_dim), i32(gdn_total), i32(m.cfg.max_batch_size), i32(gdn_group), i32(gdn_n - 1), staged_mode, m.streams.compute)
				}
				if rc != 0 {
					return error('layer ${l.idx} gdn_step_v2 failed: rc=${rc}')
				}
				if !batch.dry_run {
					// Raw v2 kernel output (pre z-gate/norm/out_proj): isolates
					// kernel numerics from the consumer chain in the frontier scan.
					m.tap_stage('L${l.idx}:gdn_raw', m.act.attn_out, cur_rows, z_dim, false)!
				}
				mut o_in := m.act.attn_out
				mut gdn_pre_rotated := false
				if gdn_fused_norm_done {
					o_in = m.act.up_buf
					gdn_pre_rotated = true
				} else if lw.gdn_norm_w != unsafe { nil } && lw.gdn_z_lin.w != unsafe { nil } {
					if gdn_v_dim == 128 && lw.gdn_out_lin.w != unsafe { nil } && lw.gdn_out_lin.is_exl3 && lw.gdn_out_lin.suh != unsafe { nil } {
						rc_gn := cuda.gdn_gated_rmsnorm_suh_had_v2_f16(m.act.attn_out, m.act.gate_buf, lw.gdn_norm_w, lw.gdn_out_lin.suh, m.act.up_buf, i32(cur_rows), i32(gdn_v_heads), i32(gdn_v_dim), eps, gdn_is_sig, m.streams.compute)
						if rc_gn != 0 {
							return error('layer ${l.idx} gdn_gated_rmsnorm_suh_had_v2_f16 failed: rc=${rc_gn}')
						}
						o_in = m.act.up_buf
						gdn_pre_rotated = true
					} else {
						rc_gn := cuda.gdn_gated_rmsnorm_f16(m.act.attn_out, lw.gdn_norm_w, m.act.gate_buf, m.act.up_buf, i32(cur_rows), i32(gdn_v_heads), i32(gdn_v_dim), eps, 0, gdn_is_sig, m.streams.compute)
						if rc_gn != 0 {
							return error('layer ${l.idx} gdn_gated_rmsnorm_f16 failed: rc=${rc_gn}')
						}
						o_in = m.act.up_buf
					}
				}
				$if es_stage_prof ? {
					m.prof_swap(.gdn_recur, .gdn_proj)
				}
				if lw.gdn_out_lin.w != unsafe { nil } {
					rc_go := if gdn_pre_rotated {
						cuda.gemv_exl3_had(o_in, lw.gdn_out_lin.w, unsafe { nil }, lw.gdn_out_lin.svh, unsafe { nil }, m.act.normed, i32(cur_rows), i32(z_dim), i32(hidden_dim), i32(lw.gdn_out_lin.bpw), i32(lw.gdn_out_lin.cb), m.streams.compute)
					} else {
						m.run_linear(o_in, &lw.gdn_out_lin, m.act.normed, cur_rows, z_dim, hidden_dim)
					}
					if rc_go != 0 {
						return error('layer ${l.idx} gdn out_proj failed: rc=${rc_go}')
					}
					if m.lora_stack.active && m.lora_stack.adapters.len > 0 {
						rc_lgo := m.lora_stack.apply_module('model.layers.${l.idx}.linear_attn.out_proj', m.act.normed, o_in, cur_rows, z_dim, hidden_dim, voidptr(m.streams.compute))
						if rc_lgo != 0 {
							return error('layer ${l.idx} lora linear_attn.out_proj failed: rc=${rc_lgo}')
						}
					}
					$if es_stage_prof ? {
						m.prof_end(.gdn_proj)
					}
				}
			}
		} else {
			qsa_n++
			if batch.dry_run {
				trace << 'L${l.idx}:es_rope_yarn_f16(rotary=${rotary_dim},yarn=${m.yarn_fac})+es_qsa_stage_and_pool+es_qsa_topk+es_nvfp4_paged_attn'
			} else {
				mut kv_len := if batch.seq_lens.len > 0 { int(batch.seq_lens[0]) } else { cur_rows }
				if !batch.is_prefill && bsz > 1 && batch.seq_lens.len > 1 {
					limit := if bsz < batch.seq_lens.len { bsz } else { batch.seq_lens.len }
					for b := 1; b < limit; b++ {
						sl := int(batch.seq_lens[b])
						if sl < kv_len {
							kv_len = sl
						}
					}
				}
				start_pos := if batch.positions.len > 0 { int(batch.positions[0]) } else { 0 }
				use_indexed_kv := cur_rows < rows
				uniprefill_probe := uniprefill_eligible && qsa_n == 3
				tree_mask_ptr := if is_tree_verify {
					m.gdn_bufs.d_tree_mask
				} else {
					unsafe { &u16(nil) }
				}
				m.run_qsa_attention_step(&lw, 'layer ${l.idx}', l.has_qsa, qsa_layer_idx, qsa_n, slot0, bsz, cur_rows, cur_extra, kv_len, start_pos, hidden_dim, num_q_heads, num_kv_heads, head_dim, rotary_dim, eps, theta, orig_max, sm_scale, unit_bias, batch.is_prefill, use_indexed_kv, uniprefill_probe, tree_mask_ptr, desc_ptr, m.act.normed, batch.slot_ids, batch.positions)!
			}
			qsa_layer_idx++
		}

		if !batch.dry_run {
			if l.kind == .gated_delta_net {
				m.tap_stage('L${l.idx}:gdn_out', m.act.normed, cur_rows, hidden_dim, false)!
			} else {
				m.tap_stage('L${l.idx}:attn_out', m.act.normed, cur_rows, hidden_dim, false)!
			}
		}
		// Inter-layer KV prefetch decision point: called between this layer's o_proj and
		// its MLP. qsa_layer_idx is the target (next) QSA layer's device KV plane index.
		if !batch.dry_run {
			m.check_inter_layer_prefetch(i, qsa_layer_idx, batch.block_table)!
		}
		t_mlp0 := m.prof_mark()
		if l.has_hc_mix && !is_dense_arch {
			gr_n++
			can_fuse_mlp_norm := m.cfg.hc_int8 && cur_rows <= 16 && lw.mlp_hc_norm_w != unsafe { nil }
				&& lw.mlp_hc_down_i8 != unsafe { nil } && lw.mlp_hc_up_i8 != unsafe { nil } && lw.mlp_hc_inject_i8 != unsafe { nil }
			can_fuse_mlp_norm_prefill := cur_rows > 16 && lw.mlp_hc_norm_w != unsafe { nil }
				&& lw.mlp_hc_down_w != unsafe { nil } && lw.mlp_hc_up_w != unsafe { nil } && lw.mlp_hc_inject_w != unsafe { nil }
			can_coop_attn_to_mlp := !batch.is_prefill && cur_rows >= 1 && cur_rows <= 16 && m.cfg.gr_coop_enabled
				&& can_fuse_mlp_norm && !m.obs_active()
				&& m.hc_slots.streams_f32 != unsafe { nil } && m.hc_slots.post_a_f32 != unsafe { nil }
				&& lw.attn_hc_norm_w != unsafe { nil }
				&& lw.mlp_hc_down_w != unsafe { nil } && lw.mlp_hc_up_w != unsafe { nil } && lw.mlp_hc_inject_w != unsafe { nil }
			if batch.dry_run {
				trace << 'L${l.idx}:gr_apply_f32(attn)'
				trace << 'L${l.idx}:gr_mix_f32(mlp,hc_mult=${hc_mult},lowrank=${hc_lowrank})'
			} else if can_coop_attn_to_mlp {
				$if es_stage_prof ? {
					m.prof_begin(.gr_mix)
				}
				rc_coop := if lw.mlp_hc_inject_w != unsafe { nil } {
					if m.cfg.hc_int4 && cur_rows == 1 && allow_hc_int4_r1 && hidden_dim == 2560 && hc_mult == 4 && hc_lowrank == 320 && lw.mlp_hc_down_i4 != unsafe { nil } && lw.mlp_hc_up_i4 != unsafe { nil } {
						cuda.gr_apply_down_up_int4_fwht_f16inj_decode_f32(m.hc_slots.streams_f32, m.act.normed, m.hc_slots.post_a_f32, lw.mlp_hc_norm_w, lw.mlp_hc_down_i4, lw.mlp_hc_down_i4_sc, lw.mlp_hc_up_i4, lw.mlp_hc_up_i4_sc, lw.mlp_hc_inject_w, eps, m.hc_slots.post_b_f32, m.act.normed, m.hc_slots.dots_f32, i32(cur_rows), i32(hidden_dim), i32(hc_mult), i32(hc_lowrank), m.streams.compute)
					} else if m.cfg.hc_int4 && cur_rows >= 2 && cur_rows <= 16 && hidden_dim == 2560 && hc_mult == 4 && hc_lowrank == 320 && lw.mlp_hc_down_i4 != unsafe { nil } && lw.mlp_hc_up_i4 != unsafe { nil } {
						cuda.gr_apply_down_up_int4_fwht_f16inj_batch_fast_f32(m.hc_slots.streams_f32, m.act.normed, m.hc_slots.post_a_f32, lw.mlp_hc_norm_w, lw.mlp_hc_down_i4, lw.mlp_hc_down_i4_sc, lw.mlp_hc_up_i4, lw.mlp_hc_up_i4_sc, lw.mlp_hc_inject_w, eps, m.hc_slots.post_b_f32, m.act.normed, m.hc_slots.dots_f32, i32(cur_rows), i32(hidden_dim), i32(hc_mult), i32(hc_lowrank), m.streams.compute)
					} else if cur_rows >= 2 && cur_rows <= 16 && hidden_dim == 2560 && hc_mult == 4 && hc_lowrank == 320 {
						cuda.gr_apply_down_up_int8_f16inj_batch_fast_f32(m.hc_slots.streams_f32, m.act.normed, m.hc_slots.post_a_f32, lw.mlp_hc_norm_w, lw.mlp_hc_down_i8, lw.mlp_hc_down_sc, lw.mlp_hc_up_i8, lw.mlp_hc_up_sc, lw.mlp_hc_inject_w, eps, m.hc_slots.post_b_f32, m.act.normed, m.hc_slots.dots_f32, i32(cur_rows), i32(hidden_dim), i32(hc_mult), i32(hc_lowrank), m.streams.compute)
					} else {
						cuda.gr_apply_down_up_int8_f16inj_f32(m.hc_slots.streams_f32, m.act.normed, m.hc_slots.post_a_f32, lw.mlp_hc_norm_w, lw.mlp_hc_down_i8, lw.mlp_hc_down_sc, lw.mlp_hc_up_i8, lw.mlp_hc_up_sc, lw.mlp_hc_inject_w, eps, m.hc_slots.post_b_f32, m.act.normed, m.hc_slots.dots_f32, i32(cur_rows), i32(hidden_dim), i32(hc_mult), i32(hc_lowrank), m.streams.compute)
					}
				} else {
					cuda.gr_apply_down_up_int8_f32(m.hc_slots.streams_f32, m.act.normed, m.hc_slots.post_a_f32, lw.mlp_hc_norm_w, lw.mlp_hc_down_i8, lw.mlp_hc_down_sc, lw.mlp_hc_up_i8, lw.mlp_hc_up_sc, lw.mlp_hc_inject_i8, lw.mlp_hc_inject_sc, eps, m.hc_slots.post_b_f32, m.act.normed, m.hc_slots.dots_f32, i32(cur_rows), i32(hidden_dim), i32(hc_mult), i32(hc_lowrank), m.streams.compute)
				}
				if rc_coop != 0 {
					return error('layer ${l.idx} attn->mlp gr_apply_down_up_int8 failed: rc=${rc_coop}')
				}
				prenorm_ready = false
				prenorm_prefill_ready = false
				$if es_stage_prof ? {
					m.prof_end(.gr_mix)
				}
			} else {
				if m.hc_slots.streams_f32 != unsafe { nil } && m.hc_slots.post_a_f32 != unsafe { nil } && lw.attn_hc_norm_w != unsafe { nil } {
					rc_ga := if can_fuse_mlp_norm {
						cuda.gr_apply_and_norm_quant_int8_f32(m.hc_slots.streams_f32, m.act.normed, m.hc_slots.post_a_f32, lw.mlp_hc_norm_w, eps, i32(cur_rows), i32(hidden_dim), i32(hc_mult), m.streams.compute)
					} else if can_fuse_mlp_norm_prefill {
						if lw.mlp_hc_inject_w != unsafe { nil } && m.hc_slots.post_b_f32 != unsafe { nil } {
							cuda.gr_apply_and_norm_inject_prefill_f32(m.hc_slots.streams_f32, m.act.normed, m.hc_slots.post_a_f32, lw.mlp_hc_norm_w, lw.mlp_hc_inject_w, i32(0), eps, m.hc_slots.post_b_f32, i32(cur_rows), i32(hidden_dim), i32(hc_mult), m.streams.compute)
						} else {
							cuda.gr_apply_and_norm_prefill_f32(m.hc_slots.streams_f32, m.act.normed, m.hc_slots.post_a_f32, lw.mlp_hc_norm_w, eps, i32(cur_rows), i32(hidden_dim), i32(hc_mult), m.streams.compute)
						}
					} else {
						cuda.gr_apply_f32(m.hc_slots.streams_f32, m.act.normed, m.hc_slots.post_a_f32, i32(cur_rows), i32(hidden_dim), i32(hc_mult), m.streams.compute)
					}
					if rc_ga != 0 {
						return error('layer ${l.idx} attn gr_apply_f32 failed: rc=${rc_ga}')
					}
					prenorm_ready = can_fuse_mlp_norm
					prenorm_prefill_ready = can_fuse_mlp_norm_prefill
					m.tap_stage('L${l.idx}:hc.streams_after_attn', m.hc_slots.streams_f32, cur_rows, hc_mult * hidden_dim, true)!
				}
				if m.hc_slots.streams_f32 != unsafe { nil } && lw.mlp_hc_norm_w != unsafe { nil } && lw.mlp_hc_down_w != unsafe { nil } && lw.mlp_hc_up_w != unsafe { nil } && lw.mlp_hc_inject_w != unsafe { nil } {
					$if es_stage_prof ? {
						m.prof_begin(.gr_mix)
					}
					rc_gm := if m.cfg.hc_int8 && cur_rows <= 16 && lw.mlp_hc_down_i8 != unsafe { nil } && lw.mlp_hc_up_i8 != unsafe { nil } && lw.mlp_hc_inject_i8 != unsafe { nil } {
						if prenorm_ready {
							cuda.gr_mix_int8_prenorm_f32(m.hc_slots.streams_f32, lw.mlp_hc_norm_w, lw.mlp_hc_down_i8, lw.mlp_hc_down_sc, lw.mlp_hc_up_i8, lw.mlp_hc_up_sc, lw.mlp_hc_inject_i8, lw.mlp_hc_inject_sc, eps, m.hc_slots.post_b_f32, m.act.normed, m.hc_slots.dots_f32, i32(cur_rows), i32(hidden_dim), i32(hc_mult), i32(hc_lowrank), m.streams.compute)
						} else {
							cuda.gr_mix_int8_f32(m.hc_slots.streams_f32, lw.mlp_hc_norm_w, lw.mlp_hc_down_i8, lw.mlp_hc_down_sc, lw.mlp_hc_up_i8, lw.mlp_hc_up_sc, lw.mlp_hc_inject_i8, lw.mlp_hc_inject_sc, eps, m.hc_slots.post_b_f32, m.act.normed, m.hc_slots.dots_f32, i32(cur_rows), i32(hidden_dim), i32(hc_mult), i32(hc_lowrank), m.streams.compute)
						}
					} else if prenorm_prefill_ready && cur_rows > 15 {
						cuda.gr_mix_prenorm_f32(m.hc_slots.streams_f32, lw.mlp_hc_norm_w, lw.mlp_hc_down_w, lw.mlp_hc_up_w, lw.mlp_hc_inject_w, eps, m.hc_slots.post_b_f32, m.act.normed, m.hc_slots.dots_f32, i32(cur_rows), i32(hidden_dim), i32(hc_mult), i32(hc_lowrank), m.streams.compute)
					} else {
						cuda.gr_mix_f32(m.hc_slots.streams_f32, lw.mlp_hc_norm_w, lw.mlp_hc_down_w, lw.mlp_hc_up_w, lw.mlp_hc_inject_w, eps, m.hc_slots.post_b_f32, m.act.normed, m.hc_slots.dots_f32, i32(cur_rows), i32(hidden_dim), i32(hc_mult), i32(hc_lowrank), m.streams.compute)
					}
					prenorm_ready = false
					prenorm_prefill_ready = false
					if rc_gm != 0 {
						return error('layer ${l.idx} mlp gr_mix_f32 failed: rc=${rc_gm}')
					}
					$if es_stage_prof ? {
						m.prof_end(.gr_mix)
					}
					m.tap_stage('L${l.idx}:hc.normed_mlp', m.act.normed, cur_rows, hidden_dim, false)!
				}
			}
		} else if is_dense_arch && lw.o_proj != unsafe { nil } {
			if !batch.dry_run {
				rc_ra := cuda.residual_add_f16(m.act.hidden, m.act.normed, i32(cur_rows * hidden_dim), m.streams.compute)
				if rc_ra != 0 {
					return error('layer ${l.idx} attn residual_add failed: rc=${rc_ra}')
				}
			}
		}

		uniprefill_compact_here := uniprefill_eligible && l.kind == .qsa_full_attention && qsa_n == 3 && cur_rows == rows
		// Join aux async-attention stream before MLP if MLP touches shared gate/up/work_x buffers.
		// Folded-shared MoE decode (cur_rows <= 16) uses only moe_scratch/moe_out, so it overlaps with aux.
		if m.async_attn.aux_in_flight {
			moe_folded_disjoint := l.has_moe && cur_rows <= 16 && lw.shared_expert_folded
				&& lw.shared_expert_gate_w != unsafe { nil }
				&& lw.d_gate_trellis != unsafe { nil } && lw.moe_router != unsafe { nil }
			if !moe_folded_disjoint {
				m.streams.join_aux()
				m.async_attn.aux_in_flight = false
			}
		}
		if l.has_moe {
			moe_n++
			prune := if m.cfg.moe_conf_topk { m.cfg.moe_conf_thresh } else { f32(0.0) }
			mut next_norm_w := voidptr(unsafe { nil })
			mut next_norm_w_prefill := voidptr(unsafe { nil })
			mut next_inject_w_prefill := voidptr(unsafe { nil })
			mut coop_next := false
			mut coop_nlw := infra.LayerRuntimeWeights{}
			if !batch.dry_run && l.has_hc_mix && !is_dense_arch
				&& m.hc_slots.streams_f32 != unsafe { nil } && m.hc_slots.post_b_f32 != unsafe { nil } && lw.mlp_hc_norm_w != unsafe { nil } {
				if !uniprefill_compact_here && i + 1 < m.layers.len && i + 1 < m.layer_weights.len {
					nl := m.layers[i + 1]
					nlw := m.layer_weights[i + 1]
					if !nl.has_ple && nl.has_hc_mix && nlw.attn_hc_norm_w != unsafe { nil } {
						if m.cfg.hc_int8 && cur_rows <= 16 && nlw.attn_hc_down_i8 != unsafe { nil } && nlw.attn_hc_up_i8 != unsafe { nil } && nlw.attn_hc_inject_i8 != unsafe { nil } {
							if !batch.is_prefill && cur_rows >= 1 && cur_rows <= 16 && m.cfg.gr_coop_enabled && !m.obs_active()
								&& nlw.attn_hc_down_w != unsafe { nil } && nlw.attn_hc_up_w != unsafe { nil } && nlw.attn_hc_inject_w != unsafe { nil } {
								coop_next = true
								coop_nlw = nlw
							} else {
								next_norm_w = nlw.attn_hc_norm_w
							}
						} else if cur_rows > 16 && !m.obs_active() && nlw.attn_hc_down_w != unsafe { nil } && nlw.attn_hc_up_w != unsafe { nil } && nlw.attn_hc_inject_w != unsafe { nil } {
							next_norm_w_prefill = nlw.attn_hc_norm_w
							next_inject_w_prefill = nlw.attn_hc_inject_w
						}
					}
				}
			}
			if batch.dry_run {
				trace << 'L${l.idx}:moe_topk_f32+moe_experts_exl3(experts=${num_experts},topk=${top_k},prune=${prune})+shared_expert'
			} else {
				if is_dense_arch && lw.post_norm_w != unsafe { nil } {
					rc_pn := cuda.rmsnorm_f16(m.act.hidden, lw.post_norm_w, unsafe { nil }, m.act.normed, i32(cur_rows), i32(hidden_dim), eps, 0, unit_bias, m.streams.compute)
					if rc_pn != 0 {
						return error('layer ${l.idx} moe post_norm failed: rc=${rc_pn}')
					}
				}
				if batch.is_prefill && cur_rows > 2048 && m.cfg.kva_split_layer >= 0 && l.idx >= m.cfg.kva_split_layer
					&& m.act.normed != unsafe { nil } && m.act.moe_out != unsafe { nil } {
					cold_rows := cur_rows - 2048
					cold_bytes := u64(cold_rows) * u64(hidden_dim) * 2
					rc_cz := cuda.memset_async(m.act.moe_out, 0, cold_bytes, m.streams.compute)
					if rc_cz != 0 {
						return error('layer ${l.idx} kva_split memset_async(moe_out) failed: rc=${rc_cz}')
					}
					saved_normed := m.act.normed
					saved_moe_out := m.act.moe_out
					m.act.normed = unsafe { voidptr(u64(saved_normed) + cold_bytes) }
					m.act.moe_out = unsafe { voidptr(u64(saved_moe_out) + cold_bytes) }
					m.run_moe_exl3_block(&lw, 'layer ${l.idx}', 2048, bsz, hidden_dim, moe_inter_dim, shared_inter_dim, num_experts, top_k, prune, batch.is_prefill) or {
						m.act.normed = saved_normed
						m.act.moe_out = saved_moe_out
						return err
					}
					m.act.normed = saved_normed
					m.act.moe_out = saved_moe_out
				} else {
					m.run_moe_exl3_block(&lw, 'layer ${l.idx}', cur_rows, bsz, hidden_dim, moe_inter_dim, shared_inter_dim, num_experts, top_k, prune, batch.is_prefill)!
				}
				if !batch.dry_run {
					m.tap_stage('L${l.idx}:moe_out', m.act.moe_out, cur_rows, hidden_dim, false)!
				}
			}
			if l.has_hc_mix && !is_dense_arch {
				if batch.dry_run {
					trace << 'L${l.idx}:gr_apply_f32(mlp)'
				} else if m.hc_slots.streams_f32 != unsafe { nil } && m.hc_slots.post_b_f32 != unsafe { nil } && lw.mlp_hc_norm_w != unsafe { nil } {
					if coop_next {
						$if es_stage_prof ? {
							m.prof_begin(.gr_mix)
						}
						rc_coop := if coop_nlw.attn_hc_inject_w != unsafe { nil } {
							if m.cfg.hc_int4 && cur_rows == 1 && allow_hc_int4_r1 && hidden_dim == 2560 && hc_mult == 4 && hc_lowrank == 320 && coop_nlw.attn_hc_down_i4 != unsafe { nil } && coop_nlw.attn_hc_up_i4 != unsafe { nil } {
								cuda.gr_apply_down_up_int4_fwht_f16inj_decode_f32(m.hc_slots.streams_f32, m.act.moe_out, m.hc_slots.post_b_f32, coop_nlw.attn_hc_norm_w, coop_nlw.attn_hc_down_i4, coop_nlw.attn_hc_down_i4_sc, coop_nlw.attn_hc_up_i4, coop_nlw.attn_hc_up_i4_sc, coop_nlw.attn_hc_inject_w, eps, m.hc_slots.post_a_f32, m.act.normed, m.hc_slots.dots_f32, i32(cur_rows), i32(hidden_dim), i32(hc_mult), i32(hc_lowrank), m.streams.compute)
							} else if m.cfg.hc_int4 && cur_rows >= 2 && cur_rows <= 16 && hidden_dim == 2560 && hc_mult == 4 && hc_lowrank == 320 && coop_nlw.attn_hc_down_i4 != unsafe { nil } && coop_nlw.attn_hc_up_i4 != unsafe { nil } {
								cuda.gr_apply_down_up_int4_fwht_f16inj_batch_fast_f32(m.hc_slots.streams_f32, m.act.moe_out, m.hc_slots.post_b_f32, coop_nlw.attn_hc_norm_w, coop_nlw.attn_hc_down_i4, coop_nlw.attn_hc_down_i4_sc, coop_nlw.attn_hc_up_i4, coop_nlw.attn_hc_up_i4_sc, coop_nlw.attn_hc_inject_w, eps, m.hc_slots.post_a_f32, m.act.normed, m.hc_slots.dots_f32, i32(cur_rows), i32(hidden_dim), i32(hc_mult), i32(hc_lowrank), m.streams.compute)
							} else if cur_rows >= 2 && cur_rows <= 16 && hidden_dim == 2560 && hc_mult == 4 && hc_lowrank == 320 {
								cuda.gr_apply_down_up_int8_f16inj_batch_fast_f32(m.hc_slots.streams_f32, m.act.moe_out, m.hc_slots.post_b_f32, coop_nlw.attn_hc_norm_w, coop_nlw.attn_hc_down_i8, coop_nlw.attn_hc_down_sc, coop_nlw.attn_hc_up_i8, coop_nlw.attn_hc_up_sc, coop_nlw.attn_hc_inject_w, eps, m.hc_slots.post_a_f32, m.act.normed, m.hc_slots.dots_f32, i32(cur_rows), i32(hidden_dim), i32(hc_mult), i32(hc_lowrank), m.streams.compute)
							} else {
								cuda.gr_apply_down_up_int8_f16inj_f32(m.hc_slots.streams_f32, m.act.moe_out, m.hc_slots.post_b_f32, coop_nlw.attn_hc_norm_w, coop_nlw.attn_hc_down_i8, coop_nlw.attn_hc_down_sc, coop_nlw.attn_hc_up_i8, coop_nlw.attn_hc_up_sc, coop_nlw.attn_hc_inject_w, eps, m.hc_slots.post_a_f32, m.act.normed, m.hc_slots.dots_f32, i32(cur_rows), i32(hidden_dim), i32(hc_mult), i32(hc_lowrank), m.streams.compute)
							}
						} else {
							cuda.gr_apply_down_up_int8_f32(m.hc_slots.streams_f32, m.act.moe_out, m.hc_slots.post_b_f32, coop_nlw.attn_hc_norm_w, coop_nlw.attn_hc_down_i8, coop_nlw.attn_hc_down_sc, coop_nlw.attn_hc_up_i8, coop_nlw.attn_hc_up_sc, coop_nlw.attn_hc_inject_i8, coop_nlw.attn_hc_inject_sc, eps, m.hc_slots.post_a_f32, m.act.normed, m.hc_slots.dots_f32, i32(cur_rows), i32(hidden_dim), i32(hc_mult), i32(hc_lowrank), m.streams.compute)
						}
						if rc_coop != 0 {
							return error('layer ${l.idx} mlp->next_attn gr_apply_down_up_int8 failed: rc=${rc_coop}')
						}
						attn_mix_ready = true
						prenorm_ready = false
						prenorm_prefill_ready = false
						$if es_stage_prof ? {
							m.prof_end(.gr_mix)
						}
					} else {
						rc_ga := if next_norm_w != unsafe { nil } {
							cuda.gr_apply_and_norm_quant_int8_f32(m.hc_slots.streams_f32, m.act.moe_out, m.hc_slots.post_b_f32, next_norm_w, eps, i32(cur_rows), i32(hidden_dim), i32(hc_mult), m.streams.compute)
						} else if next_norm_w_prefill != unsafe { nil } {
							if next_inject_w_prefill != unsafe { nil } && m.hc_slots.post_a_f32 != unsafe { nil } {
								cuda.gr_apply_and_norm_inject_prefill_f32(m.hc_slots.streams_f32, m.act.moe_out, m.hc_slots.post_b_f32, next_norm_w_prefill, next_inject_w_prefill, i32(0), eps, m.hc_slots.post_a_f32, i32(cur_rows), i32(hidden_dim), i32(hc_mult), m.streams.compute)
							} else {
								cuda.gr_apply_and_norm_prefill_f32(m.hc_slots.streams_f32, m.act.moe_out, m.hc_slots.post_b_f32, next_norm_w_prefill, eps, i32(cur_rows), i32(hidden_dim), i32(hc_mult), m.streams.compute)
							}
						} else {
							cuda.gr_apply_f32(m.hc_slots.streams_f32, m.act.moe_out, m.hc_slots.post_b_f32, i32(cur_rows), i32(hidden_dim), i32(hc_mult), m.streams.compute)
						}
						if rc_ga != 0 {
							return error('layer ${l.idx} mlp gr_apply_f32 failed: rc=${rc_ga}')
						}
						prenorm_ready = next_norm_w != unsafe { nil }
						prenorm_prefill_ready = next_norm_w_prefill != unsafe { nil }
						m.tap_stage('L${l.idx}:hc.streams_after_mlp', m.hc_slots.streams_f32, cur_rows, hc_mult * hidden_dim, true)!
					}
				}
			}
		} else if lw.shared_gate != unsafe { nil } && lw.shared_up != unsafe { nil } && lw.shared_down != unsafe { nil } {
			if batch.dry_run {
				trace << 'L${l.idx}:es_rmsnorm_f16+mlp_swiglu(inter=${inter_dim})'
			} else if m.act.normed != unsafe { nil } && m.act.gate_buf != unsafe { nil } && m.act.up_buf != unsafe { nil } && m.act.moe_out != unsafe { nil } {
				if lw.post_norm_w != unsafe { nil } {
					rc_pn := cuda.rmsnorm_f16(m.act.hidden, lw.post_norm_w, unsafe { nil }, m.act.normed, i32(cur_rows), i32(hidden_dim), eps, 0, unit_bias, m.streams.compute)
					if rc_pn != 0 {
						return error('layer ${l.idx} post_norm failed: rc=${rc_pn}')
					}
				}
				rc_sg := m.run_linear(m.act.normed, &lw.sg_lin, m.act.gate_buf, cur_rows, hidden_dim, inter_dim)
				if rc_sg != 0 {
					return error('layer ${l.idx} gate_proj failed: rc=${rc_sg}')
				}
				if m.lora_stack.active && m.lora_stack.adapters.len > 0 {
					rc_lg := m.lora_stack.apply_module('model.layers.${l.idx}.mlp.gate_proj', m.act.gate_buf, m.act.normed, cur_rows, hidden_dim, inter_dim, voidptr(m.streams.compute))
					if rc_lg != 0 {
						return error('layer ${l.idx} lora mlp.gate_proj failed: rc=${rc_lg}')
					}
				}
				rc_su := m.run_linear(m.act.normed, &lw.su_lin, m.act.up_buf, cur_rows, hidden_dim, inter_dim)
				if rc_su != 0 {
					return error('layer ${l.idx} up_proj failed: rc=${rc_su}')
				}
				if m.lora_stack.active && m.lora_stack.adapters.len > 0 {
					rc_lu := m.lora_stack.apply_module('model.layers.${l.idx}.mlp.up_proj', m.act.up_buf, m.act.normed, cur_rows, hidden_dim, inter_dim, voidptr(m.streams.compute))
					if rc_lu != 0 {
						return error('layer ${l.idx} lora mlp.up_proj failed: rc=${rc_lu}')
					}
				}
				rc_sw := cuda.swiglu_f16(m.act.gate_buf, m.act.up_buf, m.act.moe_out, i32(cur_rows), i32(inter_dim), m.streams.compute)
				if rc_sw != 0 {
					return error('layer ${l.idx} swiglu_f16 failed: rc=${rc_sw}')
				}
				if m.ephemeral_patch.has_layer(l.idx) {
					rc_ep := m.ephemeral_patch.apply_mlp_layer(l.idx, m.act.gate_buf, m.act.up_buf, m.act.moe_out, cur_rows, inter_dim, m.streams.compute)
					if rc_ep != 0 {
						return error('layer ${l.idx} ephemeral_weight_patch failed: rc=${rc_ep}')
					}
				}
				rc_sd := m.run_linear(m.act.moe_out, &lw.sd_lin, m.act.normed, cur_rows, inter_dim, hidden_dim)
				if rc_sd != 0 {
					return error('layer ${l.idx} down_proj failed: rc=${rc_sd}')
				}
				if m.lora_stack.active && m.lora_stack.adapters.len > 0 {
					rc_ld := m.lora_stack.apply_module('model.layers.${l.idx}.mlp.down_proj', m.act.normed, m.act.moe_out, cur_rows, inter_dim, hidden_dim, voidptr(m.streams.compute))
					if rc_ld != 0 {
						return error('layer ${l.idx} lora mlp.down_proj failed: rc=${rc_ld}')
					}
				}
				rc_rm := cuda.residual_add_f16(m.act.hidden, m.act.normed, i32(cur_rows * hidden_dim), m.streams.compute)
				if rc_rm != 0 {
					return error('layer ${l.idx} mlp residual_add failed: rc=${rc_rm}')
				}
			}
		}
		// Complete the inter-layer prefetch observation for this MLP window.
		// mlp_compute_ms is the real synchronized compute window measured above and
		// dma_transfer_ms is 0 because Qwen4ExpModel has no host-paged KV tier, so the
		// decision point launched no async KV transfer. Sampling is gated on stage
		// profiling so the default hot path pays no extra stream synchronization.
		if !batch.dry_run && false {
			mlp_us := m.prof_mark() - t_mlp0
			if mlp_us > 0 {
				overlap := m.arenas.prefetch_ctrl.complete_mlp_overlap_sample(f64(mlp_us) / 1000.0, 0.0)
				if !(overlap >= 0.0) {
					return error('layer ${l.idx} inter-layer prefetch overlap sample invalid: ${overlap}')
				}
			}
		}
		if uniprefill_compact_here && m.kv_bufs.d_uniprefill_scores != unsafe { nil } && m.hc_slots.streams_f32 != unsafe { nil } {
			mut kept_rows_i32 := i32(cur_rows)
			rc_up := cuda.uniprefill_select_and_compact_f32(m.kv_bufs.d_uniprefill_scores, m.hc_slots.streams_f32, m.kv_bufs.d_positions,
				&kept_rows_i32, i32(cur_rows), i32(hidden_dim), i32(hc_mult),
				i32(64), i32(4), i32(4), m.cfg.uniprefill_keep_ratio, m.streams.compute)
			if rc_up != 0 {
				return error('layer ${l.idx} uniprefill_select_and_compact_f32 failed: rc=${rc_up}')
			}
			if int(kept_rows_i32) > 0 && int(kept_rows_i32) < cur_rows {
				cur_rows = int(kept_rows_i32)
				prenorm_ready = false
				prenorm_prefill_ready = false
				attn_mix_ready = false
			}
		}
		if m.async_attn.aux_in_flight {
			m.streams.join_aux()
			m.async_attn.aux_in_flight = false
		}
		if !batch.dry_run && batch.dflash_active && m.dflash_ready() {
			m.dflash.target_layer_offset = m.cfg.dflash_target_layer_offset
			tap_streams := if !is_dense_arch {
				m.hc_slots.streams_f32
			} else {
				unsafe { &f32(nil) }
			}
			tap_mult := if !is_dense_arch { hc_mult } else { 1 }
			tap_bsz := if bsz > 0 && cur_rows >= bsz && cur_rows % bsz == 0 { bsz } else { 1 }
			tap_rows := if tap_bsz > 1 { cur_rows / tap_bsz } else { cur_rows }
			_ = m.dflash.capture_target_tap(tap_streams, m.act.hidden, tap_bsz, tap_rows, tap_mult, hidden_dim, l.idx, m.streams.compute)!
		}
		if !batch.dry_run && m.obs_active() {
			if l.has_hc_mix && !is_dense_arch && lw.attn_hc_norm_w != unsafe { nil } && m.act.residual != unsafe { nil } {
				rc_tb := cuda.hc_collapse_f16(m.hc_slots.streams_f32, lw.attn_hc_norm_w, lw.attn_hc_down_w, lw.attn_hc_up_w, eps, m.act.residual, i32(cur_rows), i32(hidden_dim), i32(hc_mult), i32(hc_lowrank), m.streams.compute)
				if rc_tb != 0 {
					return error('layer ${l.idx} tap boundary collapse failed: rc=${rc_tb}')
				}
				m.tap_stage('L${l.idx}:boundary_hidden', m.act.residual, cur_rows, hidden_dim, false)!
			} else {
				m.tap_stage('L${l.idx}:boundary_hidden', m.act.hidden, cur_rows, hidden_dim, false)!
			}
		}
		if !batch.dry_run && m.depth_attn_state.enabled {
			dst := m.depth_attn_state.observe(l.idx, &m.hc_slots, &m.act, m.streams)!
			if m.depth_attn_state.rows > 0 && m.depth_attn_state.dim > 0 && (!dst.applied || m.depth_attn_state.block_count <= 0) {
				return error('layer ${l.idx}: Block AttnRes depth attention did not apply')
			}
		}
		if !batch.dry_run && m.steering.capture.enabled && m.steering.capture.layer_idx == l.idx {
			mut cap_ptr := m.act.hidden
			if l.has_hc_mix && !is_dense_arch && lw.attn_hc_norm_w != unsafe { nil } && m.hc_slots.streams_f32 != unsafe { nil } && m.act.residual != unsafe { nil } {
				rc_cap := cuda.hc_collapse_f16(m.hc_slots.streams_f32, lw.attn_hc_norm_w, lw.attn_hc_down_w, lw.attn_hc_up_w, eps, m.act.residual, i32(cur_rows), i32(hidden_dim), i32(hc_mult), i32(hc_lowrank), m.streams.compute)
				if rc_cap != 0 {
					return error('layer ${l.idx} activation capture collapse failed: rc=${rc_cap}')
				}
				cap_ptr = m.act.residual
			}
			if cap_ptr != unsafe { nil } {
				m.steering.observe_hidden(l.idx, cap_ptr, true, cur_rows, hidden_dim, m.streams)!
			}
		}
	}
	m.act.last_prefill_rows = cur_rows
	return gdn_n, qsa_n, moe_n, gr_n
}
