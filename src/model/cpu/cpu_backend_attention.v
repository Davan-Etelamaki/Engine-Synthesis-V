module cpu

import kv.alloc
import kv.codecs
import kv.gdn
import math

struct CpuMilestoneRestorePlan {
	checkpoint    codecs.GdnMilestoneCheckpoint
	milestone_pos int
}

// Validate and resolve a GDN milestone restore for pos > 0. Fail-closed: a
// checkpoint must exist exactly at pos-1 (no stale older-ancestor restore) and
// its prefix_hash must match the current branch. Any failure returns an error
// so the caller can mark the job stale instead of zeroing recurrent state.
fn cpu_plan_gdn_milestone_restore(pos int, tbl &codecs.GdnRadixMilestoneTable, branch_hashes map[int]u64) !CpuMilestoneRestorePlan {
	if pos <= 0 {
		return error('cpu_backend: GDN milestone restore requires pos > 0, got ${pos}')
	}
	nearest := tbl.seek_nearest_prior(pos - 1)!
	if !nearest.found {
		return error('cpu_backend: GDN milestone restore failed at pos ${pos}: missing checkpoint at or before ${pos - 1}')
	}
	if nearest.milestone_pos != pos - 1 {
		return error('cpu_backend: GDN milestone restore refused at pos ${pos}: nearest checkpoint ${nearest.milestone_pos} is an older ancestor, replay required')
	}
	if nearest.milestone_pos !in branch_hashes {
		return error('cpu_backend: GDN milestone restore failed at pos ${pos}: missing branch hash for checkpoint ${nearest.milestone_pos}')
	}
	if branch_hashes[nearest.milestone_pos] != nearest.checkpoint.prefix_hash {
		return error('cpu_backend: GDN milestone restore refused at pos ${pos}: branch prefix hash mismatch at checkpoint ${nearest.milestone_pos}')
	}
	branch := tbl.seek_branch_milestone(pos - 1, branch_hashes)!
	if !branch.found || branch.milestone_pos != pos - 1 {
		return error('cpu_backend: GDN branch milestone verification failed at pos ${pos}')
	}
	if branch.checkpoint.prefix_hash != nearest.checkpoint.prefix_hash {
		return error('cpu_backend: GDN milestone branch/nearest prefix hash mismatch at pos ${pos}')
	}
	return CpuMilestoneRestorePlan{
		checkpoint:    nearest.checkpoint
		milestone_pos: nearest.milestone_pos
	}
}

fn cpu_loop_pass_attention(q_head []f32, pool &gdn.LoopSwaPool, loop_passes int, seq_len int, window int, scale f64) !gdn.AttentionPartial {
	prefix_len := if seq_len > window { seq_len - window } else { 0 }
	mut pkeys := [][]f32{}
	mut pvals := [][]f32{}
	for i, pos in pool.pass1_global_positions {
		if pos >= 0 && pos < prefix_len && i < pool.pass1_global_keys.len
			&& i < pool.pass1_global_values.len {
			pkeys << pool.pass1_global_keys[i]
			pvals << pool.pass1_global_values[i]
		}
	}
	mut acc := gdn.compute_attention_partial_fp64(q_head, pkeys, pvals, scale)!
	mut rkeys := [][]f32{}
	mut rvals := [][]f32{}
	for p in 1 .. loop_passes {
		entries := pool.ring_active_entries(p)!
		rkeys.clear()
		rvals.clear()
		for e in entries {
			if e.token_pos >= prefix_len && e.token_pos < seq_len {
				rkeys << e.key
				rvals << e.value
			}
		}
		if rkeys.len > 0 {
			spart := gdn.compute_attention_partial_fp64(q_head, rkeys, rvals, scale)!
			acc = gdn.merge_pass1_global_and_swa_ring(acc, spart)!
		}
	}
	return acc
}

fn (m &CpuQwen35Model) cpu_attention_forward(l int, kv_idx int, mut st CpuQwen35State, q []f32, gate []f32, k_eff []f32, v_eff []f32, pos int, seq_len int, tok_id int, downstream_gdn bool) []f32 {
	q_dim := m.num_q_heads * m.head_dim
	head_dim := m.head_dim
	kv_dim := st.kv_rt.kv_dim
	mut o := []f32{len: q_dim}
	scale := f32(1.0 / math.sqrt(f64(head_dim)))
	mut token_idxs := []int{len: seq_len}
	for t in 0 .. seq_len {
		token_idxs[t] = t
	}
	if st.kv_rt.opts.wavefront_budget && seq_len >= 2 {
		mut wf_scores := []f32{len: seq_len}
		mut k_flat := []f32{len: seq_len * head_dim}
		mut block_keys := [][]f32{len: seq_len}
		mut best_t := 0
		mut best_s := f32(-1e30)
		mut max_raw := f32(-1e30)
		for t in 0 .. seq_len {
			base := t * head_dim
			mut dot := f32(0.0)
			for d in 0 .. head_dim {
				kv_val := k_eff[t * kv_dim + d]
				k_flat[base + d] = kv_val
				dot += q[d] * kv_val
			}
			block_keys[t] = k_flat[base..base + head_dim]
			s_t := dot * scale
			wf_scores[t] = s_t
			if s_t > best_s {
				best_s = s_t
				best_t = t
			}
			if s_t > max_raw {
				max_raw = s_t
			}
		}
		mut probs := []f32{len: seq_len}
		mut sum_p := f64(0.0)
		for t in 0 .. seq_len {
			e := math.exp(f64(wf_scores[t] - max_raw))
			probs[t] = f32(e)
			sum_p += e
		}
		if sum_p > 0.0 {
			for t in 0 .. seq_len {
				probs[t] = f32(f64(probs[t]) / sum_p)
			}
			ent, _ := codecs.compute_attn_entropy_and_sharpness(probs) or {
				panic('cpu_backend: compute_attn_entropy_and_sharpness: ${err}')
			}
			wf_budget := codecs.compute_entropy_adaptive_kv_budget(ent, seq_len) or {
				panic('cpu_backend: compute_entropy_adaptive_kv_budget: ${err}')
			}
			n_clusters := if seq_len >= 4 { (seq_len + 3) / 4 } else { 1 }
			mut excl := codecs.new_cluster_exclusion_mask(n_clusters) or {
				panic('cpu_backend: new_cluster_exclusion_mask: ${err}')
			}
			mut clusters := []int{len: seq_len}
			for t in 0 .. seq_len {
				clusters[t] = t / 4
			}
			if n_clusters > 1 {
				mut mean_s := f64(0.0)
				for s_t in wf_scores {
					mean_s += f64(s_t)
				}
				mean_s /= f64(seq_len)
				mut var_s := f64(0.0)
				for s_t in wf_scores {
					df := f64(s_t) - mean_s
					var_s += df * df
				}
				std_s := math.sqrt(var_s / f64(seq_len))
				for cid := 0; cid < n_clusters; cid++ {
					mut csum := f64(0.0)
					mut ccnt := 0
					for t in 0 .. seq_len {
						if clusters[t] == cid {
							csum += f64(wf_scores[t])
							ccnt++
						}
					}
					if ccnt > 0 && cid != clusters[best_t] && csum / f64(ccnt) < mean_s - 2.0 * std_s {
						excl.exclude(cid) or {
							panic('cpu_backend: cluster exclude failed: ${err}')
						}
					}
				}
			}
			excl.include(clusters[best_t]) or {
				panic('cpu_backend: anchor cluster include failed: ${err}')
			}
			wf_res := codecs.expand_coherence_wavefront(block_keys, [best_t], wf_budget,
				codecs.wavefront_default_coherence_tau, &excl, clusters) or {
				panic('cpu_backend: expand_coherence_wavefront: ${err}')
			}
			if wf_res.selected_blocks.len > 0 {
				token_idxs = wf_res.selected_blocks.clone()
				mut in_sel := []bool{len: seq_len}
				for idx in token_idxs {
					in_sel[idx] = true
				}
				mut far_sum := f64(0.0)
				mut far_cnt := 0
				mut best_far_idx := -1
				mut best_far_s := f32(-1e30)
				for t := 0; t < seq_len; t++ {
					if !in_sel[t] && !excl.is_excluded(clusters[t]) {
						far_sum += f64(wf_scores[t])
						far_cnt++
						if wf_scores[t] > best_far_s {
							best_far_s = wf_scores[t]
							best_far_idx = t
						}
					}
				}
				if far_cnt > 0 && best_far_idx >= 0 {
					far_score := codecs.compute_far_field_attn_score(far_sum / f64(far_cnt), far_cnt) or {
						panic('cpu_backend: compute_far_field_attn_score: ${err}')
					}
					if far_score > f64(best_s) - 2.0 {
						excl.include(clusters[best_far_idx]) or {
							panic('cpu_backend: far-field cluster include failed: ${err}')
						}
						token_idxs << best_far_idx
						in_sel[best_far_idx] = true
					}
					if token_idxs.len < wf_budget && block_keys.len > 0 && block_keys[0].len > 0 {
						mut nov_res := codecs.new_novelty_reservoir(wf_budget - token_idxs.len,
							block_keys[0].len) or {
							panic('cpu_backend: new_novelty_reservoir: ${err}')
						}
						mut nov_accepted := 0
						for t := 0; t < seq_len; t++ {
							if !in_sel[t] && !excl.is_excluded(clusters[t]) {
								if nov_res.consider_key(t, block_keys[t], 0.15) or {
									panic('cpu_backend: novelty consider_key: ${err}')
								} {
									nov_accepted++
								}
							}
						}
						if nov_accepted > 0 {
							for nid in nov_res.ids {
								if token_idxs.len >= wf_budget {
									break
								}
								if !in_sel[nid] {
									token_idxs << nid
									in_sel[nid] = true
								}
							}
						}
					}
				}
			}
		}
	}
	if st.kv_rt.opts.tsp {
		mut token_scores := []f32{len: seq_len}
		for hd in 0 .. m.num_q_heads {
			kvh := hd / st.kv_rt.head_group
			q_off := hd * head_dim
			for t in 0 .. seq_len {
				k_off := t * kv_dim + kvh * head_dim
				mut dot := f32(0.0)
				for d in 0 .. head_dim {
					dot += q[q_off + d] * k_eff[k_off + d]
				}
				token_scores[t] += dot * scale
			}
		}
		for t in 0 .. seq_len {
			token_scores[t] = token_scores[t] / f32(m.num_q_heads)
		}
		obs := if seq_len > 8 { 8 } else { seq_len / 2 }
		tcfg := codecs.TspConfig{
			layer_idx:          l
			tsp_layer:          0
			is_gdn_layer:       false
			has_downstream_gdn: downstream_gdn
			seq_len:            seq_len
			obs_window:         obs
			tsp_rate:           0.75
			kv_retain_rate:     0.75
		}
		plan := codecs.plan_decoupled_tsp(token_scores, tcfg) or {
			panic('cpu_backend: plan_decoupled_tsp: ${err}')
		}
		mut hs := st.kv_rt.header_span_start
		mut he := st.kv_rt.header_span_end
		mut a_start := st.kv_rt.active_span_start
		mut ae := st.kv_rt.active_span_end
		if st.kv_rt.has_spans {
			if hs < 0 {
				hs = 0
			}
			if hs > seq_len {
				hs = seq_len
			}
			if he < hs {
				he = hs
			}
			if he > seq_len {
				he = seq_len
			}
			if a_start < 0 {
				a_start = 0
			}
			if a_start > seq_len {
				a_start = seq_len
			}
			if ae < a_start {
				ae = a_start
			}
			if ae > seq_len {
				ae = seq_len
			}
		} else {
			hs = 0
			he = 0
			a_start = 0
			ae = 0
		}
		pcfg := codecs.ControlPlanePinConfig{
			seq_len:           seq_len
			tool_schema_spans: []codecs.TokenSpan{}
			active_turn_span:  codecs.TokenSpan{start: a_start, end: ae}
			header_span:       codecs.TokenSpan{start: hs, end: he}
			max_pinned_budget: 0
			header_first:      true
		}
		pplan := codecs.plan_control_plane_pinning(pcfg) or {
			panic('cpu_backend: plan_control_plane_pinning: ${err}')
		}
		if plan.tsp_applied {
			mut keep := []bool{len: seq_len}
			for idx in plan.kept_indices {
				if idx >= 0 && idx < seq_len {
					keep[idx] = true
				}
			}
			for t in 0 .. seq_len {
				if codecs.is_token_pinned(&pplan, t) {
					keep[t] = true
				}
			}
			mut kept := []int{cap: seq_len}
			for t in 0 .. seq_len {
				if keep[t] {
					kept << t
				}
			}
			if kept.len > 0 {
				token_idxs = kept.clone()
			}
		} else {
			mut pinned := []int{}
			mut rest := []int{}
			for t in 0 .. seq_len {
				if codecs.is_token_pinned(&pplan, t) {
					pinned << t
				} else {
					rest << t
				}
			}
			mut ordered := []int{cap: seq_len}
			for t in pinned {
				ordered << t
			}
			for t in rest {
				ordered << t
			}
			if ordered.len > 0 {
				token_idxs = ordered.clone()
			}
		}
	}
	if st.kv_rt.opts.sgf && kv_idx >= 0 && kv_idx < st.kv_rt.sgf_fields.len {
		mut f := st.kv_rt.sgf_fields[kv_idx]
		cfg := st.kv_rt.sgf_cfgs[kv_idx]
		k_now := k_eff[pos * kv_dim .. (pos + 1) * kv_dim].clone()
		v_now := v_eff[pos * kv_dim .. (pos + 1) * kv_dim].clone()
		topic := f.update_or_assign_topic(k_now, 8, 0.85)
		xtok := codecs.SgfExactToken{
			token_id:  tok_id
			true_pos:  f64(pos)
			key:       k_now.clone()
			value:     v_now.clone()
			topic_id:  topic
		}
		f.append_token(xtok, cfg)
		f.compute_frame_positions(cfg)
		rot := f.apply_frame_rerotation()
		st.kv_rt.sgf_rerotated += rot
		st.kv_rt.sgf_active_query_pos = f64(f.active_query_pos())
		st.kv_rt.sgf_fields[kv_idx] = f
		if f.gist.len > 0 {
			mut well_weights := []f32{len: f.gist.len}
			mut q_scores := []f64{len: m.num_q_heads}
			for gi in 0 .. f.gist.len {
				gk := f.gist[gi].key_centroid
				for hd2 in 0 .. m.num_q_heads {
					kvh2 := hd2 / st.kv_rt.head_group
					off2 := kvh2 * head_dim
					qoff2 := hd2 * head_dim
					mut dsum := f64(0.0)
					for d in 0 .. head_dim {
						if off2 + d < gk.len {
							dsum += f64(q[qoff2 + d]) * f64(gk[off2 + d])
						}
					}
					q_scores[hd2] = dsum * f64(scale)
				}
				red := codecs.sgf_reduce_gqa_scores(q_scores, m.num_kv_heads, st.kv_rt.head_group)
				mut wsum := f64(0.0)
				for rv in red {
					wsum += rv
				}
				well_weights[gi] = f32(if red.len > 0 { wsum / f64(red.len) } else { 0.0 })
			}
			off := f.record_attention_feedback(well_weights, &cfg)
			st.kv_rt.sgf_offloaded += off.len
			st.kv_rt.sgf_fields[kv_idx] = f
		}
	}
	mut head_kept := [][]int{}
	if st.kv_rt.opts.tsp {
		mut attn_obs := [][][]f32{len: m.num_q_heads, init: [][]f32{len: 1, init: []f32{len: seq_len}}}
		for hd0 in 0 .. m.num_q_heads {
			kvh0 := hd0 / st.kv_rt.head_group
			mut max_s0 := f32(-1e30)
			for t in 0 .. seq_len {
				mut dot0 := f32(0.0)
				for d in 0 .. head_dim {
					dot0 += q[hd0 * head_dim + d] * k_eff[t * kv_dim + kvh0 * head_dim + d]
				}
				s0 := dot0 * scale
				attn_obs[hd0][0][t] = s0
				if s0 > max_s0 {
					max_s0 = s0
				}
			}
			mut sum0 := f32(0.0)
			for t in 0 .. seq_len {
				e0 := f32(math.exp(f64(attn_obs[hd0][0][t] - max_s0)))
				attn_obs[hd0][0][t] = e0
				sum0 += e0
			}
			if sum0 > 0 {
				for t in 0 .. seq_len {
					attn_obs[hd0][0][t] = attn_obs[hd0][0][t] / sum0
				}
			}
		}
		kv_scores := codecs.gqa_pooled_importance_scores(attn_obs, m.num_kv_heads, 3, .avg) or {
			panic('cpu_backend: gqa_pooled_importance_scores: ${err}')
		}
		obs_w := if seq_len > 4 { 4 } else { 0 }
		mut budget := int(f64(seq_len) * 0.75)
		if budget < obs_w {
			budget = obs_w
		}
		if budget < 1 {
			budget = 1
		}
		head_kept = codecs.select_gqa_topk_with_recent(kv_scores, budget, obs_w) or {
			panic('cpu_backend: select_gqa_topk_with_recent: ${err}')
		}
	}
	mut sgf_keys := [][]f32{}
	mut sgf_vals := [][]f32{}
	mut sgf_biases := []f32{}
	mut idxs := []int{cap: token_idxs.len}
	mut keep_h := []bool{len: seq_len}
	mut sel0 := []int{cap: token_idxs.len}
	mut qt := [][][]f32{len: 1}
	mut q_layers := [][]f32{len: m.num_kv_heads}
	mut bkeep := []bool{len: seq_len}
	mut sel := []int{cap: token_idxs.len}
	mut keys := [][]f32{}
	mut vals := [][]f32{}
	mut biases := []f32{}
	mut probe := []f32{len: head_dim}
	mut ck := [][]f32{}
	mut cv := [][]f32{}
	mut pq := [][]f32{len: 1}
	mut acc_out := []f32{}
	for hd in 0 .. m.num_q_heads {
		kvh := hd / st.kv_rt.head_group
		q_off := hd * head_dim
		if st.kv_rt.opts.sgf && kv_idx >= 0 && kv_idx < st.kv_rt.sgf_fields.len {
			f := st.kv_rt.sgf_fields[kv_idx]
			q_head := q[q_off..q_off + head_dim]
			delta := st.kv_rt.sgf_active_query_pos - f64(pos)
			q_use := codecs.rope_rotate_half(q_head, delta, m.rotary_dim, f64(m.rope_theta), false)
			base := kvh * head_dim
			sgf_keys.clear()
			sgf_vals.clear()
			sgf_biases.clear()
			for i in 0 .. f.anchor.len {
				kk := f.anchor[i].key
				vv := f.anchor[i].value
				if kk.len >= base + head_dim && vv.len >= base + head_dim {
					sgf_keys << kk[base..base + head_dim]
					sgf_vals << vv[base..base + head_dim]
					sgf_biases << f32(0.0)
				}
			}
			for i in 0 .. f.recalled.len {
				kk := f.recalled[i].key
				vv := f.recalled[i].value
				if kk.len >= base + head_dim && vv.len >= base + head_dim {
					sgf_keys << kk[base..base + head_dim]
					sgf_vals << vv[base..base + head_dim]
					sgf_biases << f32(0.0)
				}
			}
			for i in 0 .. f.bridge.len {
				kk := f.bridge[i].key
				vv := f.bridge[i].value
				if kk.len >= base + head_dim && vv.len >= base + head_dim {
					sgf_keys << kk[base..base + head_dim]
					sgf_vals << vv[base..base + head_dim]
					sgf_biases << f32(0.0)
				}
			}
			for i in 0 .. f.window.len {
				kk := f.window[i].key
				vv := f.window[i].value
				if kk.len >= base + head_dim && vv.len >= base + head_dim {
					sgf_keys << kk[base..base + head_dim]
					sgf_vals << vv[base..base + head_dim]
					sgf_biases << f32(0.0)
				}
			}
			for gi in 0 .. f.gist.len {
				kk := f.gist[gi].key_centroid
				vv := f.gist[gi].val_centroid
				if kk.len >= base + head_dim && vv.len >= base + head_dim {
					sgf_keys << kk[base..base + head_dim]
					sgf_vals << vv[base..base + head_dim]
					sgf_biases << f.logit_bias_for_well(gi)
				}
			}
			out_head, _ := cpu_manual_attention(q_use, sgf_keys, sgf_vals, sgf_biases, scale)
			for d in 0 .. head_dim {
				o[q_off + d] = out_head[d] * cpu_sigmoid(gate[q_off + d])
			}
			continue
		}
		idxs.clear()
		idxs << token_idxs
		if st.kv_rt.opts.tsp && kvh < head_kept.len {
			for t in 0 .. seq_len {
				keep_h[t] = false
			}
			for t in head_kept[kvh] {
				if t >= 0 && t < seq_len {
					keep_h[t] = true
				}
			}
			sel0.clear()
			for idx in idxs {
				if idx >= 0 && idx < seq_len && keep_h[idx] {
					sel0 << idx
				}
			}
			if sel0.len > 0 {
				idxs.clear()
				idxs << sel0
			}
		}
		if st.kv_rt.opts.value_index || st.kv_rt.opts.photon {
			for kvh2 in 0 .. m.num_kv_heads {
				mut hd2 := kvh2 * st.kv_rt.head_group + (hd % st.kv_rt.head_group)
				if hd2 >= m.num_q_heads {
					hd2 = hd
				}
				q_layers[kvh2] = q[hd2 * head_dim..hd2 * head_dim + head_dim]
			}
			qt[0] = q_layers
			mut tk := 4
			if st.kv_rt.layer_profiles.len > kv_idx {
				tk = st.kv_rt.layer_profiles[kv_idx].raw_block_budget
			}
			if tk < 1 {
				tk = 1
			}
			b_scores := st.kv_rt.value_idxs[kv_idx].query_blocks(qt, tk, true) or {
				panic('cpu_backend: query_blocks: ${err}')
			}
			for t in 0 .. seq_len {
				bkeep[t] = false
			}
			for bs in b_scores {
				if bs.block_id >= 0 {
					start_t := bs.block_id * 16
					mut end_t := start_t + 16
					if end_t > seq_len {
						end_t = seq_len
					}
					if start_t < end_t {
						for t in start_t .. end_t {
							bkeep[t] = true
						}
					}
				}
			}
			recent_start := if seq_len > 4 { seq_len - 4 } else { 0 }
			for t in recent_start .. seq_len {
				bkeep[t] = true
			}
			sel.clear()
			for idx in idxs {
				if idx >= 0 && idx < seq_len && bkeep[idx] {
					sel << idx
				}
			}
			if sel.len > 0 {
				idxs.clear()
				idxs << sel
			}
		}
		keys.clear()
		vals.clear()
		biases.clear()
		if st.kv_rt.opts.photon {
			sched := codecs.schedule_two_level_photon_kv(seq_len, 4, 2, head_dim, 1, f64(pos) / f64(if seq_len > 0 { seq_len } else { 1 })) or {
				panic('cpu_backend: schedule_two_level_photon_kv: ${err}')
			}
			st.kv_rt.photon_gate = sched.gate_weight
			mut old_end := idxs.len
			if old_end > 4 {
				old_end = old_end - 4
			} else {
				old_end = 0
			}
			mut chunk_size := 4
			if sched.top_chunks > 0 {
				mut cs := (old_end + sched.top_chunks - 1) / sched.top_chunks
				if cs < 2 {
					cs = 2
				}
				chunk_size = cs
			}
			mu, isd := st.kv_rt.value_idxs[kv_idx].running_stats(kvh) or {
				panic('cpu_backend: running_stats: ${err}')
			}
			for d in 0 .. head_dim {
				probe[d] = (q[q_off + d] - f32(mu[d])) * f32(isd[d])
			}
			mut start := 0
			for start < old_end {
				mut end := start + chunk_size
				if end > old_end {
					end = old_end
				}
				ck.clear()
				cv.clear()
				for ci in start .. end {
					t := idxs[ci]
					ck << k_eff[t * kv_dim + kvh * head_dim..t * kv_dim + kvh * head_dim + head_dim]
					cv << v_eff[t * kv_dim + kvh * head_dim..t * kv_dim + kvh * head_dim + head_dim]
				}
				if ck.len >= 2 {
					split := codecs.photon_fps_kmeans_split_k2(ck, cv, probe, 2) or {
						panic('cpu_backend: photon_fps_kmeans_split_k2: ${err}')
					}
					pq[0] = probe
					pooled := codecs.photon_split_pooling(cv, pq) or {
						panic('cpu_backend: photon_split_pooling: ${err}')
					}
					for ci in 0 .. 2 {
						cl := split.clusters[ci]
						if cl.key.len == head_dim {
							kvv := if ci == 0 && pooled.len == head_dim { pooled } else { cl.val }
							keys << cl.key
							vals << kvv
							biases << f32(0.0)
						}
					}
					if idxs[start] >= 0 && st.kv_rt.hs_wk[kv_idx].len > 0 {
						bid := idxs[start] / 16
						if st.kv_rt.hs_cache.has_block(kv_idx, bid) {
							k_full, v_full := st.kv_rt.hs_cache.restore_and_project_kv(kv_idx, bid,
								st.kv_rt.hs_wk[kv_idx], st.kv_rt.hs_wv[kv_idx]) or {
								panic('cpu_backend: restore_and_project_kv: ${err}')
							}
							if k_full.len >= kvh * head_dim + head_dim
								&& v_full.len >= kvh * head_dim + head_dim {
								keys << k_full[kvh * head_dim..kvh * head_dim + head_dim]
								vals << v_full[kvh * head_dim..kvh * head_dim + head_dim]
								biases << f32(0.0)
							}
						}
					}
				} else {
					for ci in start .. end {
						t := idxs[ci]
						keys << k_eff[t * kv_dim + kvh * head_dim..t * kv_dim + kvh * head_dim + head_dim]
						vals << v_eff[t * kv_dim + kvh * head_dim..t * kv_dim + kvh * head_dim + head_dim]
						biases << f32(0.0)
					}
				}
				start = end
			}
			for ci in old_end .. idxs.len {
				t := idxs[ci]
				keys << k_eff[t * kv_dim + kvh * head_dim..t * kv_dim + kvh * head_dim + head_dim]
				vals << v_eff[t * kv_dim + kvh * head_dim..t * kv_dim + kvh * head_dim + head_dim]
				biases << f32(0.0)
			}
		} else {
			for t in idxs {
				keys << k_eff[t * kv_dim + kvh * head_dim..t * kv_dim + kvh * head_dim + head_dim]
				vals << v_eff[t * kv_dim + kvh * head_dim..t * kv_dim + kvh * head_dim + head_dim]
			}
		}
		if st.kv_rt.opts.loop_passes > 1 {
			q_head := q[q_off..q_off + head_dim]
			pool_idx := kv_idx * m.num_kv_heads + kvh
			gpart := cpu_loop_pass_attention(q_head, &st.kv_rt.loop_pools[pool_idx],
				st.kv_rt.opts.loop_passes, seq_len, 64, f64(scale)) or {
				panic('cpu_backend: cpu_loop_pass_attention: ${err}')
			}
			for d in 0 .. head_dim {
				o[q_off + d] = gpart.out[d] * cpu_sigmoid(gate[q_off + d])
			}
			continue
		}
		if st.kv_rt.opts.split_kv >= 2 {
			n := keys.len
			acc_out.clear()
			mut acc_lse := f32(-1e30)
			if n > 0 {
				mut nchunks := st.kv_rt.opts.split_kv
				if nchunks > n {
					nchunks = n
				}
				chunk_len := (n + nchunks - 1) / nchunks
				mut first := true
				mut cstart := 0
				q_head := q[q_off..q_off + head_dim]
				for cstart < n {
					mut cend := cstart + chunk_len
					if cend > n {
						cend = n
					}
					part := gdn.compute_attention_partial_fp64(q_head, keys[cstart..cend], vals[cstart..cend], f64(scale)) or {
						panic('cpu_backend: compute_attention_partial_fp64 split: ${err}')
					}
					if first {
						acc_out.clear()
						acc_out << part.out
						acc_lse = f32(part.lse)
						first = false
					} else {
						merged, mlse := alloc.merge_split_kv_partials(acc_out, acc_lse, part.out,
							f32(part.lse))
						acc_out.clear()
						acc_out << merged
						acc_lse = mlse
					}
					cstart = cend
				}
			}
			if acc_out.len == head_dim {
				for d in 0 .. head_dim {
					o[q_off + d] = acc_out[d] * cpu_sigmoid(gate[q_off + d])
				}
			}
			continue
		}
		q_head2 := q[q_off..q_off + head_dim]
		out_head, _ := cpu_manual_attention(q_head2, keys, vals, biases, scale)
		for d in 0 .. head_dim {
			o[q_off + d] = out_head[d] * cpu_sigmoid(gate[q_off + d])
		}
	}
	if st.kv_rt.opts.profile {
		mut comp_o := []f32{len: q_dim}
		win := if seq_len > 4 { 4 } else { seq_len }
		start_t := seq_len - win
		mut prof_ck := [][]f32{cap: win}
		mut prof_cv := [][]f32{cap: win}
		for hd in 0 .. m.num_q_heads {
			kvh := hd / st.kv_rt.head_group
			q_off := hd * head_dim
			prof_ck.clear()
			prof_cv.clear()
			for t in start_t .. seq_len {
				prof_ck << k_eff[t * kv_dim + kvh * head_dim..t * kv_dim + kvh * head_dim + head_dim]
				prof_cv << v_eff[t * kv_dim + kvh * head_dim..t * kv_dim + kvh * head_dim + head_dim]
			}
			q_head := q[q_off..q_off + head_dim]
			part := gdn.compute_attention_partial_fp64(q_head, prof_ck, prof_cv, f64(scale)) or {
				panic('cpu_backend: compute_attention_partial_fp64 profile: ${err}')
			}
			for d in 0 .. head_dim {
				comp_o[q_off + d] = part.out[d] * cpu_sigmoid(gate[q_off + d])
			}
		}
		mut probs0 := []f32{len: seq_len}
		mut head_scores := []f32{len: seq_len}
		for hd in 0 .. m.num_q_heads {
			kvh := hd / st.kv_rt.head_group
			q_off := hd * head_dim
			mut head_max := f32(-1e30)
			for t in 0 .. seq_len {
				mut dot := f32(0.0)
				for d in 0 .. head_dim {
					dot += q[q_off + d] * k_eff[t * kv_dim + kvh * head_dim + d]
				}
				s := dot * scale
				head_scores[t] = s
				if s > head_max {
					head_max = s
				}
			}
			mut head_sum := f32(0.0)
			for t in 0 .. seq_len {
				e := f32(math.exp(f64(head_scores[t] - head_max)))
				head_scores[t] = e
				head_sum += e
			}
			if head_sum > 0 {
				for t in 0 .. seq_len {
					probs0[t] += head_scores[t] / head_sum
				}
			}
		}
		if m.num_q_heads > 0 {
			for t in 0 .. seq_len {
				probs0[t] = probs0[t] / f32(m.num_q_heads)
			}
		}
		drift := codecs.compute_layer_relative_drift(o, comp_o) or {
			panic('cpu_backend: compute_layer_relative_drift: ${err}')
		}
		ent, sharp := codecs.compute_attn_entropy_and_sharpness(probs0) or {
			panic('cpu_backend: compute_attn_entropy_and_sharpness: ${err}')
		}
		if drift >= 0.0 && ent >= 0.0 && sharp >= 0.0 {
			st.kv_rt.profile_samples << codecs.RetrievalLayerSample{
				layer_idx:      l
				exact_out:      o.clone()
				compressed_out: comp_o
				attn_probs:     probs0
			}
		}
	}
	return o
}
