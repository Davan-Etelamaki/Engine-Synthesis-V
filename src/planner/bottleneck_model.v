// Native V op-DAG, formal complexity, coupon-collector, and additive shortfall model.
module planner

import loader.manifest
import math
import os

pub struct OpDagNode {
pub:
	name              string
	count             int
	complexity        string
	bytes_per_step    f64
	flops_per_tok     f64
	launches_per_step int
	hbm_eff_key       string
	source_ref        string
}

pub struct RegimeBreakdown {
pub mut:
	name                   string
	batch                  int
	stride                 int
	ctx_tokens             int
	expected_accepted_toks f64
	unique_experts         f64
	tile_amp_m32           f64
	tile_amp_m64           f64
	tile_amp_m128          f64
	bytes_ideal            f64
	bytes_actual           f64
	flops_ideal            f64
	t_sol_ms               f64
	launch_fusion_ms       f64
	kernel_eff_ms          f64
	wave_underfill_ms      f64
	weight_reread_ms       f64
	quant_overhead_ms      f64
	graph_miss_launch_ms   f64
	algo_scaling_ms        f64
	batch_serialization_ms f64
	host_sync_ms           f64
	t_model_ms             f64
	launches               int
	counterfactual         string
	dominant_bottleneck    string
}

pub struct AutotuneRecommendation {
pub:
	enabled         bool
	fingerprint     string
	selected_cf     string
	baseline_spread f64
	accepted_knobs  map[string]string
	decisions       []AutotuneDecision
}

pub struct BottleneckAnalysis {
pub mut:
	hw                HardwareSpec
	weights           ModelWeightProfile
	counterfactual    string
	microbench_arch   string
	microbench_count  int
	op_dag            []OpDagNode
	regimes           []RegimeBreakdown
	cuobjdump         CuobjdumpReport
	has_cuobjdump     bool
	autotune          AutotuneRecommendation
	routed_loop_depth int
	warnings          []string
}

pub fn coupon_collector_expected_unique(num_experts int, top_k int, rows int) f64 {
	if num_experts <= 0 || top_k <= 0 || rows <= 0 { return 0.0 }
	if top_k >= num_experts { return f64(num_experts) }
	return f64(num_experts) * (1.0 - math.pow(1.0 - (f64(top_k) / f64(num_experts)), f64(rows)))
}

pub fn tile_amplification_factor(m_tile int, rows int, num_experts int, top_k int) f64 {
	if m_tile <= 0 || rows <= 0 || num_experts <= 0 || top_k <= 0 { return 1.0 }
	lambda := (f64(rows) * f64(top_k)) / f64(num_experts)
	if lambda <= 1e-12 { return 1.0 }
	p_active := 1.0 - math.exp(-lambda)
	if p_active <= 1e-12 { return 1.0 }
	// Exact Poisson tail sum E[ceil(X / m_tile)] / P(X > 0) guarantees monotonicity:
	// 1.0 <= A(128, R) <= A(64, R) <= A(32, R).
	mut cdf := math.exp(-lambda)
	mut pmf := cdf
	mut exp_tiles := p_active
	max_x := int(lambda + 10.0 * math.sqrt(lambda) + 64.0)
	for x := 1; x <= max_x; x++ {
		pmf *= lambda / f64(x)
		cdf += pmf
		if x % m_tile == 0 {
			tail := 1.0 - cdf
			if tail > 0.0 { exp_tiles += tail }
			if tail < 1e-10 { break }
		}
	}
	amp := exp_tiles / p_active
	return if amp < 1.0 { 1.0 } else { amp }
}

struct PrefillArchDims {
mut:
	wide_res_streams int
	q_heads          int
	kv_heads         int
	head_dim         int
	dsa_n_heads      int
	dsa_head_dim     int
	dsa_topk         int
	gdp_hv           int
	gdp_dk           int
	gdp_dv           int
	gdp_nhh          int
	gdp_wy_c         int
}

fn resolve_prefill_arch_dims(wp &ModelWeightProfile) PrefillArchDims {
	mut d := PrefillArchDims{
		wide_res_streams: if wp.n_gdp_layers > 0 { 3 } else { 1 }
		q_heads:          16
		kv_heads:         1
		head_dim:         256
		dsa_n_heads:      if wp.n_dsa_layers > 0 { 4 } else { 0 }
		dsa_head_dim:     128
		dsa_topk:         2048
		gdp_hv:           24
		gdp_dk:           128
		gdp_dv:           64
		gdp_nhh:          3
		gdp_wy_c:         16
	}
	if wp.model_dir.len > 0 && os.is_dir(wp.model_dir) {
		if cfg := manifest.load_model_config(wp.model_dir) {
			if cfg.wide_residual_num_residuals > 0 { d.wide_res_streams = cfg.wide_residual_num_residuals }
			if cfg.num_attention_heads > 0 { d.q_heads = cfg.num_attention_heads }
			if cfg.num_key_value_heads > 0 { d.kv_heads = cfg.num_key_value_heads }
			if cfg.head_dim > 0 { d.head_dim = cfg.head_dim }
			if cfg.dsa_n_heads > 0 { d.dsa_n_heads = cfg.dsa_n_heads }
			if cfg.dsa_head_dim > 0 { d.dsa_head_dim = cfg.dsa_head_dim }
			if cfg.dsa_topk > 0 { d.dsa_topk = cfg.dsa_topk }
			if cfg.gdp_n_v_heads > 0 { d.gdp_hv = cfg.gdp_n_v_heads }
			if cfg.gdp_qk_head_dim > 0 { d.gdp_dk = cfg.gdp_qk_head_dim }
			if cfg.gdp_v_head_dim > 0 { d.gdp_dv = cfg.gdp_v_head_dim }
			if cfg.gdp_num_householder > 0 { d.gdp_nhh = cfg.gdp_num_householder }
		}
	}
	return d
}

fn causal_topk_pairs(seq_len int, topk int) f64 {
	if seq_len <= 0 || topk <= 0 { return 0.0 }
	if seq_len <= topk {
		return f64(seq_len) * f64(seq_len + 1) * 0.5
	}
	return f64(topk) * f64(topk + 1) * 0.5 + f64(seq_len - topk) * f64(topk)
}

fn prefill_extra_bytes_and_flops(b int, s int, ctx int, wp &ModelWeightProfile, d &PrefillArchDims) (f64, f64) {
	rows := f64(b * s)
	h := f64(wp.hidden_size)
	mut extra_b := 0.0
	mut extra_f := 0.0

	// 1. wide_res fused write+read+rmsnorm: 2 sublayers/layer, (2R+2) FP16 streams.
	if d.wide_res_streams > 1 && wp.n_layers > 0 && wp.hidden_size > 0 {
		sublayers := f64(wp.n_layers * 2)
		r := f64(d.wide_res_streams)
		extra_b += sublayers * rows * (2.0 * r + 2.0) * h * 2.0
		extra_f += sublayers * rows * h * (4.0 * r + 3.0)
	}

	// 2. dsa_attn (sparse top-k causal MQA) + 3. dsa_indexer (O(L^2) causal scan in prefill, FP8 key scan in decode).
	if wp.n_dsa_layers > 0 {
		nd := f64(wp.n_dsa_layers)
		qh := f64(d.q_heads)
		kvh := f64(d.kv_heads)
		hd := f64(d.head_dim)
		inh := f64(d.dsa_n_heads)
		ihd := f64(d.dsa_head_dim)
		if s > 1 {
			pairs := f64(b) * causal_topk_pairs(s, d.dsa_topk)
			extra_b += nd * (rows * (2.0 * qh + 2.0 * kvh) * hd * 2.0 + pairs * kvh * hd * 4.0)
			extra_f += nd * 4.0 * pairs * qh * hd
			if d.dsa_n_heads > 0 && d.dsa_head_dim > 0 {
				idx_pairs := f64(b) * f64(s) * f64(s + 1) * 0.5
				extra_b += nd * (rows * (inh * ihd * 2.0 + ihd) + idx_pairs * (8.0 + ihd))
				extra_f += nd * 2.0 * idx_pairs * inh * ihd
			}
		} else if ctx > 0 {
			eff_k := if ctx < d.dsa_topk { f64(ctx) } else { f64(d.dsa_topk) }
			attn_pairs := f64(b) * eff_k
			extra_b += nd * attn_pairs * kvh * hd * 4.0
			extra_f += nd * 4.0 * attn_pairs * qh * hd
			if d.dsa_n_heads > 0 && d.dsa_head_dim > 0 {
				idx_pairs := f64(b) * f64(ctx)
				extra_b += nd * idx_pairs * ihd
				extra_f += nd * 2.0 * idx_pairs * inh * ihd
			}
		}
	}

	// 4. gdp_wy chunkwise WY-form prefill (C=16, M=N_HH*C) or decode SSM state R+W.
	if wp.n_gdp_layers > 0 && d.gdp_hv > 0 && d.gdp_dk > 0 && d.gdp_dv > 0 {
		ng := f64(wp.n_gdp_layers)
		hv := f64(d.gdp_hv)
		dk := f64(d.gdp_dk)
		dv := f64(d.gdp_dv)
		if s > 1 {
			c_i := if d.gdp_wy_c > 0 { d.gdp_wy_c } else { 16 }
			c := f64(c_i)
			m := f64(d.gdp_nhh * c_i)
			n_chunks := f64(b) * f64((s + c_i - 1) / c_i)
			in_b := 2.0 * (c * dk + m * dk + m * dv)
			scratch_rw_b := 2.0 * (2.0 * (c * dk + 2.0 * m * dk + m * dv + c * dv) + 4.0 * c * m)
			out_b := 2.0 * c * dv
			s12_f := 4.0 * m * m * dk + 2.0 * m * m * dv + 2.0 * c * m * (dk + dv) + (m * m * m) / 3.0
			s3_f := 2.0 * (c + 2.0 * m) * dk * dv
			extra_b += ng * hv * n_chunks * (in_b + scratch_rw_b + out_b)
			extra_f += ng * hv * n_chunks * (s12_f + s3_f)
		} else {
			extra_b += ng * hv * f64(b) * dk * dv * 8.0
			extra_f += ng * hv * f64(b) * dk * dv * f64(2 * d.gdp_nhh)
		}
	}

	return extra_b, extra_f
}

pub fn build_op_dag(wp ModelWeightProfile) []OpDagNode {
	e_b := f64(wp.active_exl3_bytes)
	lm_b := f64(wp.lmhead_bytes)
	non_lm_exl3 := if e_b > lm_b { e_b - lm_b } else { e_b }
	routed_b := f64(wp.active_mxfp4_routed_b)
	bf16_b := f64(wp.active_bf16_bytes)
	mtp_b := if wp.mtp_active_bytes > 0 { f64(wp.mtp_active_bytes) } else { f64(wp.mtp_bytes) }
	ad := resolve_prefill_arch_dims(&wp)
	wr_b, wr_f := if ad.wide_res_streams > 1 && wp.hidden_size > 0 {
		f64(wp.n_layers * 2) * (2.0 * f64(ad.wide_res_streams) + 2.0) * f64(wp.hidden_size) * 2.0,
		f64(wp.n_layers * 2) * f64(wp.hidden_size) * (4.0 * f64(ad.wide_res_streams) + 3.0)
	} else {
		0.0, 0.0
	}
	return [
		OpDagNode{ 'embed', 1, 'O(H)', f64(wp.hidden_size * 2), 0.0, 1, 'none', 'nemochonk_forward.v' },
		OpDagNode{ 'wide_res', wp.n_layers * 2, 'O(L * R * H)', wr_b, wr_f, wp.n_layers * 2, 'nc_wide_res_read_rmsnorm_f16_roofline', 'nc_ops_wide_res.cu' },
		OpDagNode{ 'gdp_proj', wp.n_gdp_layers, 'O(L_gdp * H^2)', non_lm_exl3 * 0.30, non_lm_exl3 * 0.30 * 3.5, wp.n_gdp_layers * 3, 'nc_gemv_4b6b_w2_r1_gbs', 'nc_gemv_4b6b.cu' },
		OpDagNode{ 'gdp_wy_step', wp.n_gdp_layers, 'O(L_gdp * H_v * C * D_k * D_v)', f64(wp.n_gdp_layers * ad.gdp_hv * ad.gdp_dk * ad.gdp_dv) * 8.0, f64(wp.n_gdp_layers * ad.gdp_hv * ad.gdp_dk * ad.gdp_dv * 2 * ad.gdp_nhh), wp.n_gdp_layers * 2, 'nc_gdp_dec_16h_us', 'nc_gdp_wy.cu' },
		OpDagNode{ 'dsa_proj', wp.n_dsa_layers, 'O(L_dsa * H^2)', non_lm_exl3 * 0.14, non_lm_exl3 * 0.14 * 3.5, wp.n_dsa_layers * 3, 'nc_gemv_4b6b_w2_r1_gbs', 'nc_gemv_4b6b.cu' },
		OpDagNode{ 'dsa_idx_score', wp.n_dsa_layers, 'O(L_dsa * ctx^2 * H_idx * D_idx)', f64(wp.n_dsa_layers * ad.dsa_head_dim), f64(wp.n_dsa_layers * ad.dsa_n_heads * ad.dsa_head_dim) * 2.0, wp.n_dsa_layers * 2, 'nc_dsa_idx_fp8_384k_us', 'nc_dsa_indexer_fp8.cu' },
		OpDagNode{ 'dsa_sparse_attn', wp.n_dsa_layers, 'O(L_dsa * topk * H_q * D)', f64(wp.n_dsa_layers * ad.dsa_topk * ad.kv_heads * ad.head_dim) * 4.0, f64(wp.n_dsa_layers * ad.dsa_topk * ad.q_heads * ad.head_dim) * 4.0, wp.n_dsa_layers, 'nc_dsa_attn_32h_hd256_us', 'nc_dsa_attn_mqa.cu' },
		OpDagNode{ 'dense_ffn', wp.n_dense_layers, 'O(L_dense * H * D_ff)', non_lm_exl3 * 0.16, non_lm_exl3 * 0.16 * 3.5, wp.n_dense_layers * 3, 'nc_gemv_4b6b_w2_r1_gbs', 'nc_gemv_4b6b.cu' },
		OpDagNode{ 'moe_router', wp.n_moe_layers, 'O(L_moe * H * E)', bf16_b * 0.62, bf16_b * 0.62, wp.n_moe_layers * 2, 'none', 'nc_moe_mxfp4.cu' },
		OpDagNode{ 'moe_w1_w2', wp.n_moe_layers, 'O(L_moe * E_act(R) * D_lat * D_m)', routed_b, routed_b * 3.765, wp.n_moe_layers * 2, 'nc_moe_mxfp4_w1_dec_gbs', 'nc_moe_mxfp4.cu' },
		OpDagNode{ 'moe_shared', wp.n_moe_layers, 'O(L_moe * H * D_sh)', non_lm_exl3 * 0.40, non_lm_exl3 * 0.40 * 3.5, wp.n_moe_layers * 2, 'nc_gemv_4b6b_w2_r1_gbs', 'nc_gemv_4b6b.cu' },
		OpDagNode{ 'lm_head', 1, 'O(H * V)', lm_b, lm_b * 2.67, 2, 'nc_gemv_4b6b_w2_r1_gbs', 'nc_gemv_4b6b.cu' },
		OpDagNode{ 'mtp_draft_layer', wp.mtp_depth, 'O(d * H^2)', mtp_b, mtp_b, wp.mtp_depth * 6, 'none', 'nemochonk_mtp.v' },
		OpDagNode{ 'mtp_draft_lmhead', wp.mtp_depth, 'O(d * H * V)', lm_b * f64(wp.mtp_depth), lm_b * f64(wp.mtp_depth) * 2.67, wp.mtp_depth * 2, 'nc_gemv_4b6b_w2_r1_gbs', 'nemochonk_mtp.v:556-560' },
	]
}

fn eval_regime(name string, b int, s int, d int, ctx int, cf string, hw HardwareSpec, wp ModelWeightProfile, floors map[string]f64) RegimeBreakdown {
	bw_gbs := if hw.mem_bw_gbs > 0.0 { hw.mem_bw_gbs } else { 1.0 }
	bw_bps := bw_gbs * 1e9
	rows_i64 := i64(b) * i64(s)
	rows := if rows_i64 > i64(max_int) { max_int } else { int(rows_i64) }
	rows_f := f64(rows_i64)
	n_exp := if wp.n_experts > 0 { wp.n_experts } else { 1 }
	top_k := if wp.top_k > 0 { wp.top_k } else { 1 }
	u_exp := coupon_collector_expected_unique(n_exp, top_k, rows)
	u_single := coupon_collector_expected_unique(n_exp, top_k, s)
	e_full_bytes := f64(wp.hot_routed_bytes)
	routed_shared_b := if wp.n_experts > 0 { e_full_bytes * (u_exp / f64(n_exp)) } else { e_full_bytes }
	routed_serial_b := if wp.n_experts > 0 { f64(b) * e_full_bytes * (u_single / f64(n_exp)) } else { e_full_bytes * f64(b) }
	exl3_b := f64(wp.active_exl3_bytes)
	lm_b := f64(wp.lmhead_bytes)
	non_lm_exl3 := if exl3_b > lm_b { exl3_b - lm_b } else { exl3_b }
	bf16_b := f64(wp.active_bf16_bytes)
	ad := resolve_prefill_arch_dims(&wp)
	prefill_extra_b, prefill_extra_f := prefill_extra_bytes_and_flops(b, s, ctx, &wp, &ad)
	// Counterfactual switches (moe_native_mxfp4_tc gated strictly on hw.tc_fp4_flops_per_sm_cycle > 0).
	cf_all := cf == 'all_ideal'
	has_fp4 := hw.tc_fp4_flops_per_sm_cycle > 0.0
	use_mtp_sl := cf == 'mtp_shortlist_lmhead' || cf_all
	use_mtp_fp8 := cf == 'mtp_fp8_draft' || cf_all
	use_lm_prune := cf == 'lmhead_bitplane_prune' || cf_all
	use_m64 := cf == '9a_m64'
	use_m128 := cf == '9a_m128' || cf_all
	use_9b := cf == '9b' || cf_all
	use_9c := cf == '9c' || cf_all
	use_fusion := cf == 'fusion_decode' || cf_all
	use_gemv_1600 := cf == 'gemv_4b6b_1600gbs' || cf_all
	use_mxfp4_tc := (cf == 'moe_native_mxfp4_tc' || cf_all) && has_fp4

	eff_lm_b := if use_lm_prune && rows <= 16 { lm_b * 0.125 } else { lm_b }
	mut mtp_bytes_round, mut mtp_lm_bytes, mut host_sync_ms := 0.0, 0.0, 0.0
	if d > 0 {
		mtp_base := if wp.mtp_active_bytes > 0 { f64(wp.mtp_active_bytes) } else { f64(wp.mtp_bytes) }
		mtp_bytes_round = f64(d) * (if use_mtp_fp8 { mtp_base * 0.5 } else { mtp_base })
		mtp_lm_bytes = f64(d) * (if use_mtp_sl { lm_b * 0.06 } else { lm_b })
		if !use_mtp_sl { host_sync_ms = f64(d) * 0.025 }
	}
	bytes_ideal := non_lm_exl3 + eff_lm_b + bf16_b + routed_shared_b + prefill_extra_b + mtp_bytes_round + mtp_lm_bytes
	// Exact per-token FLOPs: each token executes shared EXL3 + exactly top_k routed experts
	// (NOT all E_act(rows) unique experts!). Prefill chunks (s >= 16) run lm_head on the final
	// token per sequence only (b rows), whereas decode/verify (s < 16) runs lm_head on all b*s rows.
	// Includes exact wide_res, dsa_attn (topk), dsa_indexer (causal O(L^2)), gdp_wy (C=16), and MTP d x lmhead.
	lm_flop_rows := if s >= 16 { f64(b) } else { rows_f }
	active_routed_per_tok := f64(wp.active_mxfp4_routed_b)
	flops_ideal := non_lm_exl3 * 3.5 * rows_f + eff_lm_b * 2.67 * lm_flop_rows
		+ active_routed_per_tok * 3.765 * rows_f + bf16_b * rows_f
		+ mtp_bytes_round + mtp_lm_bytes * 2.67 + prefill_extra_f
	t_sol_mem_ms := (bytes_ideal / bw_bps) * 1e3
	peak_flops := if rows_i64 >= 16 && has_fp4 && use_mxfp4_tc { hw.peak_fp4_tflops * 1e12 } else { hw.peak_fp16_tflops * 1e12 }
	t_sol_cmp_ms := if peak_flops > 0.0 { (flops_ideal / peak_flops) * 1e3 } else { 0.0 }
	t_sol_ms := if t_sol_mem_ms > t_sol_cmp_ms { t_sol_mem_ms } else { t_sol_cmp_ms }

	raw_gemv_gbs := floors['nc_gemv_4b6b_w2_r1_gbs'] or { floors['exl3_gemv_4k_gbs'] or { bw_gbs * 0.65 } }
	mut gemv_eff := if use_gemv_1600 {
		(if 1600.0 < bw_gbs * 0.90 { 1600.0 } else { bw_gbs * 0.90 }) / bw_gbs
	} else { raw_gemv_gbs / bw_gbs }
	if gemv_eff < 0.15 { gemv_eff = 0.15 }
	if gemv_eff > 0.96 { gemv_eff = 0.96 }
	mut moe_eff := (floors['nc_moe_mxfp4_w1_dec_gbs'] or { bw_gbs * 0.72 }) / bw_gbs
	if moe_eff < 0.15 { moe_eff = 0.15 }
	if moe_eff > 0.95 { moe_eff = 0.95 }
	exl3_t_sol := ((non_lm_exl3 + eff_lm_b) / bw_bps) * 1e3
	moe_t_sol := (routed_shared_b / bw_bps) * 1e3
	kernel_eff_ms := exl3_t_sol * (1.0 / gemv_eff - 1.0) + moe_t_sol * (1.0 / moe_eff - 1.0)
	base_launches := wp.n_layers * 7 + (if d > 0 { d * 8 } else { 0 }) + 4
	launch_fusion_ms := (f64(base_launches) * (if use_fusion { 0.85 } else { 2.25 })) / 1e3
	wave_underfill_ms := if wp.n_gdp_layers > 0 && hw.sms > 0 && !use_9b && 24.0 * f64(b) < f64(hw.sms) {
		f64(wp.n_gdp_layers) * 0.0032 * (1.0 - (24.0 * f64(b)) / f64(hw.sms))
	} else { 0.0 }
	a32 := tile_amplification_factor(32, rows, n_exp, top_k)
	a64 := tile_amplification_factor(64, rows, n_exp, top_k)
	a128 := tile_amplification_factor(128, rows, n_exp, top_k)
	active_amp := if use_m128 { a128 } else if use_m64 { a64 } else { a32 }
	weight_reread_ms := if rows >= 16 { moe_t_sol * (active_amp - 1.0) * 0.42 } else { 0.0 }
	quant_overhead_ms := if rows >= 16 && !use_mxfp4_tc { moe_t_sol * 0.55 } else { 0.0 }
	graph_miss_launch_ms := if (s == 32 || s == 64) && !use_9c { f64(base_launches) * 0.0030 } else { 0.0 }
	algo_scaling_ms := if ctx > 2048 && wp.n_dsa_layers > 0 {
		(f64(wp.n_dsa_layers) * (floors['nc_dsa_idx_fp8_384k_us'] or { 90.0 }) * (f64(ctx) / 393216.0)) / 1e3
	} else { 0.0 }
	mut batch_serial_ms := 0.0
	if b > 1 && s > 1 && !use_9c {
		extra_b := (f64(b - 1) * (non_lm_exl3 + eff_lm_b + bf16_b)) + (routed_serial_b - routed_shared_b)
		if extra_b > 0.0 { batch_serial_ms = (extra_b / bw_bps) * 1e3 }
	}
	t_model_ms := t_sol_ms + launch_fusion_ms + kernel_eff_ms + wave_underfill_ms
		+ weight_reread_ms + quant_overhead_ms + graph_miss_launch_ms + algo_scaling_ms
		+ batch_serial_ms + host_sync_ms
	exp_acc := if d > 0 { (1.0 - math.pow(0.75, f64(d + 1))) / 0.25 } else { f64(s) }
	mut dom, mut dom_v := 'kernel_eff', kernel_eff_ms
	for label, val in {
		'launch_fusion':       launch_fusion_ms
		'wave_underfill':      wave_underfill_ms
		'weight_reread':       weight_reread_ms
		'quant_overhead':      quant_overhead_ms
		'graph_miss_launch':   graph_miss_launch_ms
		'algo_scaling':        algo_scaling_ms
		'batch_serialization': batch_serial_ms
		'host_sync':           host_sync_ms
	} {
		if val > dom_v {
			dom = label
			dom_v = val
		}
	}
	return RegimeBreakdown{
		name: name, batch: b, stride: s, ctx_tokens: ctx, expected_accepted_toks: exp_acc
		unique_experts: u_exp, tile_amp_m32: a32, tile_amp_m64: a64, tile_amp_m128: a128
		bytes_ideal: bytes_ideal
		bytes_actual: bytes_ideal + (if b > 1 && s > 1 && !use_9c { batch_serial_ms * bw_bps / 1e3 } else { 0.0 })
		flops_ideal: flops_ideal, t_sol_ms: t_sol_ms, launch_fusion_ms: launch_fusion_ms
		kernel_eff_ms: kernel_eff_ms, wave_underfill_ms: wave_underfill_ms
		weight_reread_ms: weight_reread_ms, quant_overhead_ms: quant_overhead_ms
		graph_miss_launch_ms: graph_miss_launch_ms, algo_scaling_ms: algo_scaling_ms
		batch_serialization_ms: batch_serial_ms, host_sync_ms: host_sync_ms
		t_model_ms: t_model_ms, launches: base_launches, counterfactual: cf, dominant_bottleneck: dom
	}
}

pub fn analyze_bottlenecks(hw HardwareSpec, wp ModelWeightProfile, microbench_json string, cuobjdump_file string, counterfactual string) !BottleneckAnalysis {
	mut cf := if counterfactual.len > 0 { counterfactual } else { 'baseline' }
	mut warnings := hw.warnings.clone()
	floors := load_microbench_floors(microbench_json, hw.arch)
	if floors.len == 0 && microbench_json.len > 0 {
		warnings << 'no calibrated microbench floors found for arch=${hw.arch} in ${microbench_json}; using conservative defaults'
	}
	mut autotune_rec := AutotuneRecommendation{}
	mut routed_depth := 0
	if cf == 'autotune' {
		mut tuner := new_spread_gated_autotuner(hw, SpreadAutotunerConfig{
			margin:           0.01
			interleave_every: 2
			confirm_pairs:    2
			higher_is_better: false
			content_tag:      'bottleneck_cf:${wp.n_layers}:${wp.hidden_size}'
		})!
		cands := [
			AutotuneCandidate{ knob_name: 'cf', value: '9a_m64' },
			AutotuneCandidate{ knob_name: 'cf', value: '9a_m128' },
			AutotuneCandidate{ knob_name: 'cf', value: 'fusion_decode' },
			AutotuneCandidate{ knob_name: 'cf', value: 'gemv_4b6b_1600gbs' },
			AutotuneCandidate{ knob_name: 'cf', value: 'moe_native_mxfp4_tc' },
		]
		measure_cf := fn [hw, wp, floors] (knobs map[string]string) !f64 {
			active_cf := knobs['cf'] or { 'baseline' }
			r_dec := eval_regime('c1_decode', 1, 1, 0, 0, active_cf, hw, wp, floors)
			r_pf := eval_regime('prefill_4k', 1, 4096, 0, 0, active_cf, hw, wp, floors)
			return r_dec.t_model_ms + r_pf.t_model_ms
		}
		decisions := tuner.run(cands, measure_cf)!
		chosen := tuner.accepted_knobs()
		spread := tuner.baseline_spread()
		if best_cf := chosen['cf'] {
			cf = best_cf
		} else {
			cf = 'baseline'
			warnings << 'autotune retained baseline (spread=${spread:.4f}ms)'
		}
		autotune_rec = AutotuneRecommendation{
			enabled:         true
			fingerprint:     tuner.journal.fingerprint
			selected_cf:     cf
			baseline_spread: spread
			accepted_knobs:  chosen
			decisions:       decisions
		}
	} else if cf == 'loop_routed' {
		router := new_pass1_depth_router(2, 4, [
			[1.2, 0.8, 0.5, 0.5],
			[0.9, 0.6, 0.4, 0.4],
			[0.7, 0.5, 0.3, 0.3],
		], [0.2, 0.0, -0.3], [0.0, 0.0, 0.0, 0.0], [1.0, 1.0, 1.0, 1.0], [0.5, 0.5, 0.5])!
		h_norm := f64(wp.hidden_size) / 4096.0
		l_norm := f64(wp.n_layers) / 64.0
		route := router.route_pass1([h_norm, l_norm, h_norm, l_norm], 2)!
		routed_depth = route.selected_depth
		warnings << 'loop_routed selected depth=${route.selected_depth}/${router.max_loops}'
	}
	if cf == 'moe_native_mxfp4_tc' && hw.tc_fp4_flops_per_sm_cycle <= 0.0 {
		warnings << 'counterfactual moe_native_mxfp4_tc is a no-op on ${hw.arch} (tc_fp4_flops_per_sm_cycle=0)'
	}
	let_d := if wp.mtp_depth > 0 { wp.mtp_depth } else { 3 }
	regimes := [
		eval_regime('c1_decode', 1, 1, 0, 0, cf, hw, wp, floors),
		eval_regime('c1_mtp_d3', 1, 1, let_d, 0, cf, hw, wp, floors),
		eval_regime('replay_s8', 1, 8, 0, 0, cf, hw, wp, floors),
		eval_regime('replay_s16', 1, 16, 0, 0, cf, hw, wp, floors),
		eval_regime('replay_s32', 1, 32, 0, 0, cf, hw, wp, floors),
		eval_regime('replay_s64', 1, 64, 0, 0, cf, hw, wp, floors),
		eval_regime('c4_decode', 4, 1, 0, 0, cf, hw, wp, floors),
		eval_regime('c4_spec', 4, 4, 0, 0, cf, hw, wp, floors),
		eval_regime('c6_decode', 6, 1, 0, 0, cf, hw, wp, floors),
		eval_regime('c6_spec', 6, 4, 0, 0, cf, hw, wp, floors),
		eval_regime('prefill_1k', 1, 1024, 0, 0, cf, hw, wp, floors),
		eval_regime('prefill_4k', 1, 4096, 0, 0, cf, hw, wp, floors),
		eval_regime('long_24k', 1, 1, 0, 24576, cf, hw, wp, floors),
		eval_regime('long_384k', 1, 1, 0, 393216, cf, hw, wp, floors),
	]
	mut cu_rep := CuobjdumpReport{}
	mut has_cu := false
	if cuobjdump_file.len > 0 {
		cu_rep = parse_cuobjdump_resource_usage(os.read_file(cuobjdump_file)!, hw)
		has_cu = true
		if !cu_rep.has_zero_spills {
			warnings << 'cuobjdump detected ${cu_rep.spill_count} kernel(s) with STACK/LOCAL spills'
		}
	}
	return BottleneckAnalysis{
		hw: hw, weights: wp, counterfactual: cf, microbench_arch: hw.arch
		microbench_count: floors.len, op_dag: build_op_dag(wp), regimes: regimes
		cuobjdump: cu_rep, has_cuobjdump: has_cu, autotune: autotune_rec
		routed_loop_depth: routed_depth, warnings: warnings
	}
}
