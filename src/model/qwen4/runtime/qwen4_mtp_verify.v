module runtime

import cuda
import math
import model.adapters
import model.qwen4.infra

pub struct MtpTensorStat {
pub:
	min_v f32
	max_v f32
	rms   f32
	nans  int
	v0    f32
	v1    f32
	v2    f32
	v3    f32
}

pub struct MtpHypCfg {
pub:
	name                 string
	stream_tap_false     bool
	embed_unit_offset    i32 = 1
	hidden_unit_offset   i32 = 1
	qknorm_unit_offset   i32 = 1
	use_prev_stream      bool
	use_collapsed_hidden bool
	skip_mtp_kv          bool
	half_scale           bool
	no_fc_hidden         bool
	no_fc_embed          bool
	no_int8              bool
}

pub fn (mut rt Qwen4MtpRuntime) stat_dev_f32(ptr voidptr, n int) MtpTensorStat {
	mut m := rt.arenas
	if ptr == unsafe { nil } || n <= 0 {
		return MtpTensorStat{}
	}
	mut host := []f32{len: n}
	m.streams.dma_d2h_sync(host.data, ptr, u64(n) * 4)
	mut mn := f32(1e30)
	mut mx := f32(-1e30)
	mut sq := f64(0.0)
	mut nans := 0
	for v in host {
		if math.is_nan(f64(v)) || math.is_inf(f64(v), 0) {
			nans++
			continue
		}
		if v < mn {
			mn = v
		}
		if v > mx {
			mx = v
		}
		sq += f64(v) * f64(v)
	}
	valid := n - nans
	rms := if valid > 0 { f32(math.sqrt(sq / f64(valid))) } else { f32(0.0) }
	return MtpTensorStat{
		min_v: mn
		max_v: mx
		rms:   rms
		nans:  nans
		v0:    if n > 0 { host[0] } else { f32(0.0) }
		v1:    if n > 1 { host[1] } else { f32(0.0) }
		v2:    if n > 2 { host[2] } else { f32(0.0) }
		v3:    if n > 3 { host[3] } else { f32(0.0) }
	}
}

pub fn (mut rt Qwen4MtpRuntime) stat_dev_f16(ptr voidptr, n int) MtpTensorStat {
	mut m := rt.arenas
	if ptr == unsafe { nil } || n <= 0 {
		return MtpTensorStat{}
	}
	mut host_u16 := []u16{len: n}
	m.streams.dma_d2h_sync(host_u16.data, ptr, u64(n) * 2)
	mut mn := f32(1e30)
	mut mx := f32(-1e30)
	mut sq := f64(0.0)
	mut nans := 0
	mut first := [4]f32{}
	for i, h in host_u16 {
		v := adapters.f16_u16_to_f32(h)
		if i < 4 {
			first[i] = v
		}
		if math.is_nan(f64(v)) || math.is_inf(f64(v), 0) {
			nans++
			continue
		}
		if v < mn {
			mn = v
		}
		if v > mx {
			mx = v
		}
		sq += f64(v) * f64(v)
	}
	valid := n - nans
	rms := if valid > 0 { f32(math.sqrt(sq / f64(valid))) } else { f32(0.0) }
	return MtpTensorStat{
		min_v: mn
		max_v: mx
		rms:   rms
		nans:  nans
		v0:    first[0]
		v1:    first[1]
		v2:    first[2]
		v3:    first[3]
	}
}

pub fn fmt_stat(label string, st &MtpTensorStat) string {
	return '[verify-mtp] stage=${label:-22s} rms=${st.rms:8.4f} min=${st.min_v:9.4f} max=${st.max_v:9.4f} nan=${st.nans} v0..3=[${st.v0:.4f}, ${st.v1:.4f}, ${st.v2:.4f}, ${st.v3:.4f}]'
}

pub fn (mut rt Qwen4MtpRuntime) mtp_eval_single_step(
	hcfg &MtpHypCfg,
	streams_host []f32,
	tok_id u32,
	kv_pos int,
	rope_pos int,
	block_table []i32,
	print_stages bool,
) !(int, int, f32, []int) {
	mut m := rt.arenas
	if m.manifest.cfg.hidden_size <= 0 || m.manifest.cfg.num_attention_heads <= 0
		|| m.manifest.cfg.num_key_value_heads <= 0 || m.manifest.cfg.head_dim <= 0
		|| m.manifest.cfg.vocab_size <= 0 || m.manifest.cfg.rms_norm_eps <= 0
		|| m.manifest.cfg.rope_theta <= 1.0 || m.manifest.cfg.hc_count <= 0
		|| m.manifest.cfg.hc_lowrank <= 0 {
		return error('mtp_eval_single_step: invalid model config dims (hidden=${m.manifest.cfg.hidden_size}, q_heads=${m.manifest.cfg.num_attention_heads}, kv_heads=${m.manifest.cfg.num_key_value_heads}, head_dim=${m.manifest.cfg.head_dim}, vocab=${m.manifest.cfg.vocab_size}, eps=${m.manifest.cfg.rms_norm_eps}, theta=${m.manifest.cfg.rope_theta}, hc_count=${m.manifest.cfg.hc_count}, hc_lowrank=${m.manifest.cfg.hc_lowrank})')
	}
	hidden_dim := m.manifest.cfg.hidden_size
	num_q_heads := m.manifest.cfg.num_attention_heads
	num_kv_heads := m.manifest.cfg.num_key_value_heads
	head_dim := m.manifest.cfg.head_dim
	if m.manifest.cfg.rotary_dim < 0 || m.manifest.cfg.rotary_dim > head_dim {
		return error('mtp_eval_single_step: invalid rotary_dim=${m.manifest.cfg.rotary_dim} (head_dim=${head_dim})')
	}
	rotary_dim := if m.manifest.cfg.rotary_dim > 0 { m.manifest.cfg.rotary_dim } else { head_dim }
	num_experts := m.manifest.cfg.num_experts
	top_k := m.manifest.cfg.num_experts_per_tok
	moe_inter_dim := m.manifest.cfg.moe_intermediate_size
	if num_experts < 0 || top_k < 0 || moe_inter_dim < 0 {
		return error('mtp_eval_single_step: negative MoE config dims (num_experts=${num_experts}, top_k=${top_k}, moe_inter_dim=${moe_inter_dim})')
	}
	if num_experts > 0 && (moe_inter_dim <= 0 || top_k <= 0 || top_k > num_experts) {
		return error('mtp_eval_single_step: invalid MoE config dims (num_experts=${num_experts}, top_k=${top_k}, moe_inter_dim=${moe_inter_dim})')
	}
	shared_inter_dim := if m.manifest.cfg.shared_expert_intermediate_size > 0 {
		m.manifest.cfg.shared_expert_intermediate_size
	} else {
		moe_inter_dim
	}
	vocab_size := m.manifest.cfg.vocab_size
	eps := m.manifest.cfg.rms_norm_eps
	orig_max := if m.manifest.cfg.original_max_position_embeddings > 0 {
		m.manifest.cfg.original_max_position_embeddings
	} else if m.manifest.cfg.max_position_embeddings > 0 {
		m.manifest.cfg.max_position_embeddings
	} else {
		return error('mtp_eval_single_step: missing original_max_position_embeddings and max_position_embeddings')
	}
	theta := m.manifest.cfg.rope_theta
	sm_scale := f32(1.0 / math.sqrt(f64(head_dim)))
	hc_mult := m.manifest.cfg.hc_count
	hc_lowrank := m.manifest.cfg.hc_lowrank
	use_int8 := m.cfg.hc_int8 && !hcfg.no_int8

	// Upload streams_host -> m.mtp_head.streams_f32
	m.streams.dma_h2d_sync(voidptr(m.mtp_head.streams_f32), streams_host.data, u64(streams_host.len) * 4)
	if print_stages {
		st0 := rt.stat_dev_f32(voidptr(m.mtp_head.streams_f32), hc_mult * hidden_dim)
		println(fmt_stat('0_trunk_streams_in', &st0))
	}

	// Upload token, pos, seqlen, block_table
	tok_arr := [i32(tok_id)]
	pos_arr := [i32(rope_pos)]
	eff_kv := if hcfg.skip_mtp_kv { 0 } else { kv_pos }
	seq_arr := [i32(eff_kv)]
	slot_arr := [i32(0)]
	m.streams.dma_h2d_sync(voidptr(m.mtp_head.d_tok_buf), tok_arr.data, 4)
	m.streams.dma_h2d_sync(voidptr(m.kv_bufs.d_positions), pos_arr.data, 4)
	m.streams.dma_h2d_sync(voidptr(m.kv_bufs.d_seqlens), seq_arr.data, 4)
	m.streams.dma_h2d_sync(voidptr(m.kv_bufs.d_block_table), block_table.data, u64(block_table.len) * 4)
	m.streams.dma_h2d_sync(voidptr(m.kv_bufs.d_slots), slot_arr.data, 4)

	mut desc_val := cuda.EsGraphDesc{
		active_rows:     1
		bucket_rows:     1
		max_seq_pages:   i32(if m.graph_runner.max_seq_pages > 0 { m.graph_runner.max_seq_pages } else { block_table.len })
		extra_tokens:    1
		d_cache_seqlens: m.kv_bufs.d_seqlens
		d_block_table:   m.kv_bufs.d_block_table
		d_row_ids:       m.kv_bufs.d_slots
	}

	// 1. Embed -> pre_fc_norm_embedding -> fc_embedding
	if cuda.embed_lookup_f16(m.mtp_head.d_tok_buf, m.act.embed_w, m.mtp_head.tok_emb_buf, 1, i32(hidden_dim), i32(vocab_size), m.streams.compute) != 0 {
		return error('embed_lookup_f16 failed')
	}
	if print_stages {
		st1 := rt.stat_dev_f16(m.mtp_head.tok_emb_buf, hidden_dim)
		println(fmt_stat('1_tok_emb', &st1))
	}
	if cuda.rmsnorm_f16(m.mtp_head.tok_emb_buf, m.mtp_head.pre_fc_norm_embed_w, unsafe { nil }, m.act.normed, 1, i32(hidden_dim), eps, 0, hcfg.embed_unit_offset, m.streams.compute) != 0 {
		return error('pre_fc_norm_embedding failed')
	}
	if print_stages {
		st2 := rt.stat_dev_f16(m.act.normed, hidden_dim)
		println(fmt_stat('2_pre_fc_norm_emb', &st2))
	}
	if m.run_linear(m.act.normed, &m.mtp_head.fc_embed_lin, m.mtp_head.tok_emb_buf, 1, hidden_dim, hidden_dim) != 0 {
		return error('fc_embedding failed')
	}
	if print_stages {
		st3 := rt.stat_dev_f16(m.mtp_head.tok_emb_buf, hidden_dim)
		println(fmt_stat('3_fc_embed_out', &st3))
	}

	// 2. Hidden combine
	if hcfg.use_collapsed_hidden {
		if cuda.hc_collapse_f16(m.mtp_head.streams_f32, m.act.final_hc_norm_w, m.act.final_hc_down_w, m.act.final_hc_up_w, eps, m.act.residual, 1, i32(hidden_dim), i32(hc_mult), i32(hc_lowrank), m.streams.compute) != 0 {
			return error('final_hc_collapse failed')
		}
		if cuda.rmsnorm_f16(m.act.residual, m.mtp_head.pre_fc_norm_hidden_w, unsafe { nil }, m.act.normed, 1, i32(hidden_dim), eps, 0, hcfg.hidden_unit_offset, m.streams.compute) != 0 {
			return error('collapsed rmsnorm failed')
		}
		if m.run_linear(m.act.normed, &m.mtp_head.fc_hidden_lin, m.mtp_head.next_hidden, 1, hidden_dim, hidden_dim) != 0 {
			return error('collapsed fc_hidden failed')
		}
		if cuda.hc_expand_f32(m.mtp_head.next_hidden, m.mtp_head.streams_f32, 1, i32(hidden_dim), i32(hc_mult), m.streams.compute) != 0 {
			return error('collapsed hc_expand failed')
		}
		if !hcfg.no_fc_embed {
			if cuda.gr_apply_f32(m.mtp_head.streams_f32, m.mtp_head.tok_emb_buf, m.mtp_head.ones_f32, 1, i32(hidden_dim), i32(hc_mult), m.streams.compute) != 0 {
				return error('collapsed gr_apply failed')
			}
		}
	} else {
		if cuda.rmsnorm_grouped_f32_f16(m.mtp_head.streams_f32, m.mtp_head.pre_fc_norm_hidden_w, m.mtp_head.normed_streams_f16, i32(hc_mult), i32(hc_mult), i32(hidden_dim), eps, hcfg.hidden_unit_offset, m.streams.compute) != 0 {
			return error('rmsnorm_grouped failed')
		}
		if print_stages {
			st4 := rt.stat_dev_f16(m.mtp_head.normed_streams_f16, hc_mult * hidden_dim)
			println(fmt_stat('4_pre_fc_norm_hid', &st4))
		}
		if m.run_linear(m.mtp_head.normed_streams_f16, &m.mtp_head.fc_hidden_lin, m.mtp_head.next_hidden, hc_mult, hidden_dim, hidden_dim) != 0 {
			return error('fc_hidden failed')
		}
		if print_stages {
			st5 := rt.stat_dev_f16(m.mtp_head.next_hidden, hc_mult * hidden_dim)
			println(fmt_stat('5_fc_hidden_out', &st5))
		}
		if hcfg.stream_tap_false || hcfg.half_scale || hcfg.no_fc_hidden || hcfg.no_fc_embed {
			mut fh_u16 := []u16{len: hc_mult * hidden_dim}
			mut fe_u16 := []u16{len: hidden_dim}
			m.streams.dma_d2h_sync(fh_u16.data, m.mtp_head.next_hidden, u64(fh_u16.len) * 2)
			m.streams.dma_d2h_sync(fe_u16.data, m.mtp_head.tok_emb_buf, u64(fe_u16.len) * 2)
			mut comb := []f32{len: hc_mult * hidden_dim}
			scale := if hcfg.half_scale { f32(0.5) } else { f32(1.0) }
			for d := 0; d < hidden_dim; d++ {
				ev := if hcfg.no_fc_embed { f32(0.0) } else { adapters.f16_u16_to_f32(fe_u16[d]) }
				if hcfg.stream_tap_false {
					mut mean_h := f32(0.0)
					if !hcfg.no_fc_hidden {
						for h := 0; h < hc_mult; h++ {
							mean_h += adapters.f16_u16_to_f32(fh_u16[h * hidden_dim + d])
						}
						mean_h /= f32(hc_mult)
					}
					v := scale * (mean_h + ev)
					for h := 0; h < hc_mult; h++ {
						comb[h * hidden_dim + d] = v
					}
				} else {
					for h := 0; h < hc_mult; h++ {
						hv := if hcfg.no_fc_hidden { f32(0.0) } else { adapters.f16_u16_to_f32(fh_u16[h * hidden_dim + d]) }
						comb[h * hidden_dim + d] = scale * (hv + ev)
					}
				}
			}
			m.streams.dma_h2d_sync(voidptr(m.mtp_head.streams_f32), comb.data, u64(comb.len) * 4)
		} else {
			if cuda.cast_f16_to_f32(m.mtp_head.next_hidden, m.mtp_head.streams_f32, i32(hc_mult * hidden_dim), m.streams.compute) != 0 {
				return error('cast_f16_to_f32 failed')
			}
			if cuda.gr_apply_f32(m.mtp_head.streams_f32, m.mtp_head.tok_emb_buf, m.mtp_head.ones_f32, 1, i32(hidden_dim), i32(hc_mult), m.streams.compute) != 0 {
				return error('gr_apply_f32 failed')
			}
		}
	}
	if print_stages {
		st6 := rt.stat_dev_f32(voidptr(m.mtp_head.streams_f32), hc_mult * hidden_dim)
		println(fmt_stat('6_combined_streams', &st6))
	}

	// 3. mtp.layers.0
	lw := m.mtp_head.layer0
	if use_int8 && lw.attn_hc_down_i8 != unsafe { nil } {
		if cuda.gr_mix_int8_f32(m.mtp_head.streams_f32, lw.attn_hc_norm_w, lw.attn_hc_down_i8, lw.attn_hc_down_sc, lw.attn_hc_up_i8, lw.attn_hc_up_sc, lw.attn_hc_inject_i8, lw.attn_hc_inject_sc, eps, m.hc_slots.post_a_f32, m.act.normed, m.hc_slots.dots_f32, 1, i32(hidden_dim), i32(hc_mult), i32(hc_lowrank), m.streams.compute) != 0 {
			return error('mtp attn gr_mix_int8 failed')
		}
	} else {
		if cuda.gr_mix_f32(m.mtp_head.streams_f32, lw.attn_hc_norm_w, lw.attn_hc_down_w, lw.attn_hc_up_w, lw.attn_hc_inject_w, eps, m.hc_slots.post_a_f32, m.act.normed, m.hc_slots.dots_f32, 1, i32(hidden_dim), i32(hc_mult), i32(hc_lowrank), m.streams.compute) != 0 {
			return error('mtp attn gr_mix_f32 failed')
		}
	}
	if print_stages {
		st7 := rt.stat_dev_f16(m.act.normed, hidden_dim)
		println(fmt_stat('7_after_attn_grmix', &st7))
	}
	rt.run_qsa_attn_cb(&lw, 'mtp.layers.0', false, m.mtp_head.kv_layer_idx, 0, 0, 1, 1, 1, eff_kv, rope_pos, hidden_dim, num_q_heads, num_kv_heads, head_dim, rotary_dim, eps, theta, orig_max, sm_scale, hcfg.qknorm_unit_offset, false, false, false, unsafe { &u16(nil) }, voidptr(&desc_val), m.act.normed, []i32{}, []i32{})!
	if print_stages {
		st8 := rt.stat_dev_f16(m.act.normed, hidden_dim)
		println(fmt_stat('8_after_qsa_attn', &st8))
	}
	if cuda.gr_apply_f32(m.mtp_head.streams_f32, m.act.normed, m.hc_slots.post_a_f32, 1, i32(hidden_dim), i32(hc_mult), m.streams.compute) != 0 {
		return error('mtp attn gr_apply failed')
	}
	if use_int8 && lw.mlp_hc_down_i8 != unsafe { nil } {
		if cuda.gr_mix_int8_f32(m.mtp_head.streams_f32, lw.mlp_hc_norm_w, lw.mlp_hc_down_i8, lw.mlp_hc_down_sc, lw.mlp_hc_up_i8, lw.mlp_hc_up_sc, lw.mlp_hc_inject_i8, lw.mlp_hc_inject_sc, eps, m.hc_slots.post_b_f32, m.act.normed, m.hc_slots.dots_f32, 1, i32(hidden_dim), i32(hc_mult), i32(hc_lowrank), m.streams.compute) != 0 {
			return error('mtp mlp gr_mix_int8 failed')
		}
	} else {
		if cuda.gr_mix_f32(m.mtp_head.streams_f32, lw.mlp_hc_norm_w, lw.mlp_hc_down_w, lw.mlp_hc_up_w, lw.mlp_hc_inject_w, eps, m.hc_slots.post_b_f32, m.act.normed, m.hc_slots.dots_f32, 1, i32(hidden_dim), i32(hc_mult), i32(hc_lowrank), m.streams.compute) != 0 {
			return error('mtp mlp gr_mix_f32 failed')
		}
	}
	rt.run_moe_exl3_cb(&lw, 'mtp.layers.0', 1, hidden_dim, moe_inter_dim, shared_inter_dim, num_experts, top_k, f32(0.0), false)!
	if print_stages {
		st9 := rt.stat_dev_f16(m.act.moe_out, hidden_dim)
		println(fmt_stat('9_after_moe', &st9))
	}
	if cuda.gr_apply_f32(m.mtp_head.streams_f32, m.act.moe_out, m.hc_slots.post_b_f32, 1, i32(hidden_dim), i32(hc_mult), m.streams.compute) != 0 {
		return error('mtp mlp gr_apply failed')
	}
	if use_int8 && m.mtp_head.mixer_hc_down_i8 != unsafe { nil } {
		if cuda.gr_mix_int8_f32(m.mtp_head.streams_f32, m.mtp_head.mixer_hc_norm_w, m.mtp_head.mixer_hc_down_i8, m.mtp_head.mixer_hc_down_sc, m.mtp_head.mixer_hc_up_i8, m.mtp_head.mixer_hc_up_sc, unsafe { nil }, unsafe { nil }, eps, unsafe { nil }, m.mtp_head.next_hidden, unsafe { nil }, 1, i32(hidden_dim), i32(hc_mult), i32(hc_lowrank), m.streams.compute) != 0 {
			return error('mtp mixer gr_mix_int8 failed')
		}
	} else {
		if cuda.hc_collapse_f16(m.mtp_head.streams_f32, m.mtp_head.mixer_hc_norm_w, m.mtp_head.mixer_hc_down_w, m.mtp_head.mixer_hc_up_w, eps, m.mtp_head.next_hidden, 1, i32(hidden_dim), i32(hc_mult), i32(hc_lowrank), m.streams.compute) != 0 {
			return error('mtp mixer hc_collapse failed')
		}
	}
	if print_stages {
		st10 := rt.stat_dev_f16(m.mtp_head.next_hidden, hidden_dim)
		println(fmt_stat('10_after_mixer', &st10))
	}

	// 4. Full lm_head logits -> host f32 -> top-5 + target rank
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
	if m.run_linear(m.mtp_head.next_hidden, &lm_lin, m.act.logits_f16, 1, hidden_dim, vocab_size) != 0 {
		return error('mtp verify lm_head failed')
	}
	if cuda.cast_f16_to_f32(m.act.logits_f16, m.mtp_head.logits_buf, i32(vocab_size), m.streams.compute) != 0 {
		return error('mtp verify cast_f16_to_f32 failed')
	}
	mut logits := []f32{len: vocab_size}
	m.streams.dma_d2h_sync(logits.data, voidptr(m.mtp_head.logits_buf), u64(vocab_size) * 4)
	mut top5_ids := []int{len: 5, init: -1}
	mut top5_vals := []f32{len: 5, init: f32(-1e30)}
	for id, v in logits {
		if math.is_nan(f64(v)) {
			continue
		}
		if v > top5_vals[4] {
			mut k := 4
			for k > 0 && v > top5_vals[k - 1] {
				top5_vals[k] = top5_vals[k - 1]
				top5_ids[k] = top5_ids[k - 1]
				k--
			}
			top5_vals[k] = v
			top5_ids[k] = id
		}
	}
	return top5_ids[0], 0, top5_vals[0], top5_ids
}

pub fn rank_in_logits(logits []f32, target int) (int, f32) {
	if target < 0 || target >= logits.len {
		return -1, f32(0.0)
	}
	tv := logits[target]
	mut r := 0
	for v in logits {
		if v > tv {
			r++
		}
	}
	return r, tv
}

pub fn (mut rt Qwen4MtpRuntime) run_verify_mtp(prompt_toks []u32) ! {
	mut m := rt.arenas
	if !m.mtp_head.active {
		return error('model has no active MTP head')
	}
	if prompt_toks.len < 4 {
		return error('prompt_toks too short (${prompt_toks.len})')
	}
	if m.manifest.cfg.hidden_size <= 0 || m.manifest.cfg.hc_count <= 0
		|| m.manifest.cfg.vocab_size <= 0 {
		return error('run_verify_mtp: invalid model config dims (hidden=${m.manifest.cfg.hidden_size}, hc_count=${m.manifest.cfg.hc_count}, vocab=${m.manifest.cfg.vocab_size})')
	}
	hidden_dim := m.manifest.cfg.hidden_size
	hc_mult := m.manifest.cfg.hc_count
	vocab_size := m.manifest.cfg.vocab_size
	stream_elems := hc_mult * hidden_dim

	println('[verify-mtp] prompt_len=${prompt_toks.len} hidden=${hidden_dim} hc=${hc_mult} kv_layer_idx=${m.mtp_head.kv_layer_idx} kv_num_layers=${m.kv_bufs.kv_num_layers}')
	println('[verify-mtp] mtp.layer0: q_out_dim=${m.mtp_head.layer0.q_out_dim} q_bpw=${m.mtp_head.layer0.q_lin.bpw} k_bpw=${m.mtp_head.layer0.k_lin.bpw} o_bpw=${m.mtp_head.layer0.o_lin.bpw} exp_gu_bpw=${m.mtp_head.layer0.expert_gate_up_bpw} exp_dn_bpw=${m.mtp_head.layer0.expert_down_bpw} shared_folded=${m.mtp_head.layer0.shared_expert_folded}')

	block_table := [i32(0), i32(1)]
	rt.reset_mtp_kv(0)

	// 1. Prefill trunk on prompt_toks[..len-1] + populate MTP KV
	pre_toks := prompt_toks[..prompt_toks.len - 1]
	mut pre_pos := []i32{cap: pre_toks.len}
	for i := 0; i < pre_toks.len; i++ {
		pre_pos << i32(i)
	}
	_ = rt.forward_step_cb(&infra.ForwardBatch{
		token_ids:      pre_toks
		positions:      pre_pos
		seq_lens:       [i32(0)]
		block_table:    block_table
		slot_ids:       [i32(0)]
		extra_tokens:   pre_toks.len
		sample_last_n:  1
		is_prefill:     true
		staged_gdn:     false
		loop_passes:    1
		temperature:    0.0
		rep_penalty:    1.0
		use_cuda_graph: false
	})!
	rt.prefill_mtp_kv(0, pre_toks, pre_pos, block_table, 0, false)!

	// 2. Generate 16 ground-truth tokens via trunk d=0, recording trunk_streams[t] after each step
	n_steps := 16
	mut gt_in := []u32{cap: n_steps}
	mut gt_out := []u32{cap: n_steps}
	mut gt_pos := []int{cap: n_steps}
	mut saved_streams := [][]f32{len: n_steps, init: []f32{len: stream_elems}}
	mut cur_tok := prompt_toks[prompt_toks.len - 1]
	mut cur_pos := pre_toks.len

	for t := 0; t < n_steps; t++ {
		res := rt.forward_step_cb(&infra.ForwardBatch{
			token_ids:      [cur_tok]
			positions:      [i32(cur_pos)]
			seq_lens:       [i32(cur_pos)]
			block_table:    block_table
			slot_ids:       [i32(0)]
			extra_tokens:   1
			sample_last_n:  1
			is_prefill:     false
			staged_gdn:     false
			loop_passes:    1
			temperature:    0.0
			rep_penalty:    1.0
			use_cuda_graph: false
		})!
		next_t := u32(res.next_tokens[0])
		m.streams.dma_d2h_sync(saved_streams[t].data, voidptr(m.hc_slots.streams_f32), u64(stream_elems) * 4)
		gt_in << cur_tok
		gt_out << next_t
		gt_pos << cur_pos
		// Keep MTP KV populated with ground truth tokens up to cur_pos
		rt.resync_mtp_kv(0, 0, [cur_tok], cur_pos, block_table, false)!
		cur_tok = next_t
		cur_pos++
	}
	println('[verify-mtp] gt_out=${gt_out}')

	// 3. Stage-by-stage probe on t=0: (saved_streams[0], gt_out[0]) -> should predict gt_out[1]
	println('=== STAGE PROBE (t=0: in_tok=${gt_out[0]} -> expected=${gt_out[1]}) ===')
	top1_0, _, top1_v0, top5_0 := rt.mtp_eval_single_step(&MtpHypCfg{ name: 'H0_baseline' }, saved_streams[0], gt_out[0], gt_pos[0] + 1, gt_pos[0] + 1, block_table, true)!
	mut logits0 := []f32{len: vocab_size}
	m.streams.dma_d2h_sync(logits0.data, voidptr(m.mtp_head.logits_buf), u64(vocab_size) * 4)
	r0, lv0 := rank_in_logits(logits0, int(gt_out[1]))
	r_echo, lv_echo := rank_in_logits(logits0, int(gt_out[0]))
	println('[verify-mtp] t=0 top5=${top5_0} top1_logit=${top1_v0:.3f} | expected(${gt_out[1]}) rank=${r0} logit=${lv0:.3f} | echo(${gt_out[0]}) rank=${r_echo} logit=${lv_echo:.3f}')
	_ = top1_0

	// 4. 12-hypothesis matrix across t = 0..14 (predicting gt_out[t+1])
	hyps := [
		MtpHypCfg{ name: 'H0_baseline' },
		MtpHypCfg{ name: 'H1_stream_tap_false', stream_tap_false: true },
		MtpHypCfg{ name: 'H2_no_emb_unit_off', embed_unit_offset: 0 },
		MtpHypCfg{ name: 'H3_no_hid_unit_off', hidden_unit_offset: 0 },
		MtpHypCfg{ name: 'H4_no_qknorm_unit_off', qknorm_unit_offset: 0 },
		MtpHypCfg{ name: 'H5_prev_trunk_stream', use_prev_stream: true },
		MtpHypCfg{ name: 'H6_collapsed_hid_bcast', use_collapsed_hidden: true },
		MtpHypCfg{ name: 'H7_skip_mtp_kv_self', skip_mtp_kv: true },
		MtpHypCfg{ name: 'H8_add_half_scale', half_scale: true },
		MtpHypCfg{ name: 'H9_no_fc_hidden', no_fc_hidden: true },
		MtpHypCfg{ name: 'H10_no_fc_embed', no_fc_embed: true },
		MtpHypCfg{ name: 'H11_fp16_grmix_no_i8', no_int8: true },
	]
	println('=== 12-HYPOTHESIS MATRIX (15 steps: predicting gt_out[t+1]) ===')
	mut logits_buf := []f32{len: vocab_size}
	mut first_preds := []int{cap: 5}
	for h in hyps {
		mut top1_hits := 0
		mut top5_hits := 0
		mut rank_sum := f64(0.0)
		first_preds.clear()
		n_eval := n_steps - 1
		for t := 0; t < n_eval; t++ {
			st_idx := if h.use_prev_stream && t > 0 { t - 1 } else { t }
			p1, _, _, p5 := rt.mtp_eval_single_step(&h, saved_streams[st_idx], gt_out[t], gt_pos[t] + 1, gt_pos[t] + 1, block_table, false)!
			m.streams.dma_d2h_sync(logits_buf.data, voidptr(m.mtp_head.logits_buf), u64(vocab_size) * 4)
			exp_tok := int(gt_out[t + 1])
			rk, _ := rank_in_logits(logits_buf, exp_tok)
			if p1 == exp_tok {
				top1_hits++
			}
			if exp_tok in p5 {
				top5_hits++
			}
			rank_sum += f64(rk)
			if t < 5 {
				first_preds << p1
			}
		}
		avg_rk := rank_sum / f64(n_eval)
		pct := f64(top1_hits) * 100.0 / f64(n_eval)
		println('[verify-mtp] ' + h.name + ' | top1=' + top1_hits.str() + '/' + n_eval.str()
			+ ' (' + pct.str() + '%) | top5=' + top5_hits.str() + '/' + n_eval.str()
			+ ' | avg_rank=' + avg_rk.str() + ' | pred0..4=' + first_preds.str())
	}

	// 5. Multi-step autoregressive depth probe (s=0,1,2,3) using REAL forward_mtp_draft (graphed)
	println('=== MULTI-STEP AUTOREGRESSIVE PROBE (forward_mtp_draft num_drafts=4) ===')
	mut depth_hits := [4]int{}
	mut prefix_hits := [4]int{}
	n_ms := n_steps - 4
	for t := 0; t < n_ms; t++ {
		// Place saved_streams[t] at hc_slots.streams_f32 (last_offset=0)
		m.hc_slots.last_offset = 0
		m.streams.dma_h2d_sync(voidptr(m.hc_slots.streams_f32), saved_streams[t].data, u64(stream_elems) * 4)
		rt.set_mtp_kv_len(0, gt_pos[t] + 1)
		res_ms := rt.forward_mtp_draft(m.act.hidden, [gt_out[t]], 4, false, gt_pos[t] + 1, 0)!
		mut pref_ok := true
		for s := 0; s < 4 && s < res_ms.draft_tokens.len; s++ {
			exp_t := i32(gt_out[t + 1 + s])
			if res_ms.draft_tokens[s] == exp_t {
				depth_hits[s]++
				if pref_ok {
					prefix_hits[s]++
				}
			} else {
				pref_ok = false
			}
		}
		if t < 4 {
			println('[verify-mtp] ms t=' + t.str() + ': draft=' + res_ms.draft_tokens.str()
				+ ' expected=[' + gt_out[t + 1].str() + ', ' + gt_out[t + 2].str() + ', '
				+ gt_out[t + 3].str() + ', ' + gt_out[t + 4].str() + ']')
		}
	}
	for s := 0; s < 4; s++ {
		dpct := f64(depth_hits[s]) * 100.0 / f64(n_ms)
		ppct := f64(prefix_hits[s]) * 100.0 / f64(n_ms)
		println('[verify-mtp] depth s=' + s.str() + ' (d=' + (s + 1).str() + '): per_pos='
			+ depth_hits[s].str() + '/' + n_ms.str() + ' (' + dpct.str() + '%) | exact_prefix='
			+ prefix_hits[s].str() + '/' + n_ms.str() + ' (' + ppct.str() + '%)')
	}

	// 6. Candidate-token scoring probe: score the observed trunk tokens on the real
	//    prompt through the candidate logit path and require finite logits.
	rt.slot_bank.reset_slot_state(0)
	cand_ids := [gt_out[0], gt_out[n_steps - 1]]
	cand_scores := rt.slot_bank.score_next_token_logits(prompt_toks, cand_ids, 0, block_table, 0, false)!
	if cand_scores.len != cand_ids.len {
		return error('verify-mtp: candidate scoring returned ${cand_scores.len} scores for ${cand_ids.len} candidates')
	}
	mut nonzero_scores := 0
	for ci, sc in cand_scores {
		if math.is_nan(f64(sc)) || math.is_inf(f64(sc), 0) || sc <= f32(-1.0e8) {
			return error('verify-mtp: candidate ${cand_ids[ci]} score invalid: ${sc}')
		}
		if sc != 0.0 {
			nonzero_scores++
		}
	}
	if nonzero_scores == 0 {
		return error('verify-mtp: candidate scoring returned only zero-placeholder logits (${cand_scores}); real logits readback required')
	}
	println('[verify-mtp] candidate_scores=${cand_scores}')
}
