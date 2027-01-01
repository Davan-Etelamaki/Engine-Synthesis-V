// Text/JSON rendering, global bottleneck ranking, benchmark reconciliation, and CLI driver.
module planner

import json2
import math
import os
import strings

pub struct RankedBottleneck {
pub:
	rank        int
	name        string
	regime      string
	recoverable f64
	class       string
	action      string
}

pub struct ReconciliationRow {
pub:
	regime      string
	source      string
	t_sol_ms    f64
	t_model_ms  f64
	t_meas_ms   f64
	residual_ms f64
	err_pct     f64
	alarm       string
}

pub struct BottleneckCliOptions {
pub:
	model_dir       string
	hw_spec_path    string
	dump_hw_path    string
	reconcile_path  string
	w5_bench_path   string
	counterfactual  string
	cuobjdump_file  string
	microbench_json string
	mem_bw_gbs      f64
	device_index    int
	as_json         bool
}

struct BottleneckJsonPayload {
	hw                HardwareSpec
	counterfactual    string
	microbench_arch   string
	microbench_n      int
	weights           ModelWeightProfile
	op_dag            []OpDagNode
	regimes           []RegimeBreakdown
	ranked            []RankedBottleneck
	reconciliation    []ReconciliationRow
	autotune          AutotuneRecommendation
	routed_loop_depth int
	warnings          []string
}

fn find_regime(analysis BottleneckAnalysis, name string) ?RegimeBreakdown {
	for r in analysis.regimes {
		if r.name == name {
			return r
		}
	}
	return none
}

pub fn rank_bottlenecks(analysis BottleneckAnalysis) []RankedBottleneck {
	mut items := []RankedBottleneck{}
	c1 := find_regime(analysis, 'c1_decode') or { RegimeBreakdown{} }
	mtp := find_regime(analysis, 'c1_mtp_d3') or { RegimeBreakdown{} }
	r64 := find_regime(analysis, 'replay_s64') or { RegimeBreakdown{} }
	c4s := find_regime(analysis, 'c4_spec') or { RegimeBreakdown{} }
	c6s := find_regime(analysis, 'c6_spec') or { RegimeBreakdown{} }
	pf4 := find_regime(analysis, 'prefill_4k') or { RegimeBreakdown{} }
	l384 := find_regime(analysis, 'long_384k') or { RegimeBreakdown{} }

	lm_b := f64(analysis.weights.lmhead_bytes)
	bw_bps := if analysis.hw.mem_bw_gbs > 0.0 { analysis.hw.mem_bw_gbs * 1e9 } else { 1.0 }
	mtp_lm_save := if analysis.weights.mtp_depth > 0 {
		(f64(analysis.weights.mtp_depth) * lm_b * 0.94 / bw_bps) * 1e3 + mtp.host_sync_ms
	} else {
		0.0
	}
	mtp_base := if analysis.weights.mtp_active_bytes > 0 { f64(analysis.weights.mtp_active_bytes) } else { f64(analysis.weights.mtp_bytes) }
	mtp_fp8_save := if analysis.weights.mtp_depth > 0 {
		(f64(analysis.weights.mtp_depth) * mtp_base * 0.5 / bw_bps) * 1e3
	} else {
		0.0
	}
	lm_prune_save := (lm_b * 0.875 / bw_bps) * 1e3

	items << RankedBottleneck{ 0, 'mtp_shortlist_lmhead', 'c1_mtp_d3', mtp_lm_save, 'lossless_tv0', '32K shortlist + fused d-step MTP graph (nemochonk_mtp.v:556-560)' }
	items << RankedBottleneck{ 0, 'batch_spec_verify', 'c6_spec', c6s.batch_serialization_ms, 'lossless', 'enable batched spec verify (http.v:706) + bsz=2..8 verify graphs' }
	items << RankedBottleneck{ 0, 'batch_spec_verify_c4', 'c4_spec', c4s.batch_serialization_ms, 'lossless', 'enable batched spec verify for c=4' }
	items << RankedBottleneck{ 0, 'verify_graph_32_64', 'replay_s64', r64.graph_miss_launch_ms, 'lossless', 'extend verify_graph buckets to 32, 64 (nemochonk_forward.v:465)' }
	items << RankedBottleneck{ 0, 'moe_quant_overhead_4k', 'prefill_4k', pf4.quant_overhead_ms, 'isa_gated', 'native block-scale FP4 TC when tc_fp4_flops > 0' }
	items << RankedBottleneck{ 0, 'moe_tile_reread_4k', 'prefill_4k', pf4.weight_reread_ms, 'lossless', 'adaptive M=64/128 WMMA tile for prefill' }
	items << RankedBottleneck{ 0, 'kernel_eff_c1', 'c1_decode', c1.kernel_eff_ms, 'lossless', 'raise EXL3/MXFP4 effective HBM utilization' }
	items << RankedBottleneck{ 0, 'launch_fusion_c1', 'c1_decode', c1.launch_fusion_ms, 'lossless', 'fuse decode kernels + overlap shared/routed MoE' }
	items << RankedBottleneck{ 0, 'dsa_idx_scaling_384k', 'long_384k', l384.algo_scaling_ms, 'lossless', 'Cauchy-Schwarz + box upper-bound block pruning' }
	items << RankedBottleneck{ 0, 'lmhead_bitplane_prune', 'c1_decode', lm_prune_save, 'lossless_exact', 'certified 2b/4b bit-plane B&B LM-head pruning' }
	items << RankedBottleneck{ 0, 'mtp_fp8_draft', 'c1_mtp_d3', mtp_fp8_save, 'lossless_tv0', 'draft-only FP8 quantization of mtp_layers.0' }
	items << RankedBottleneck{ 0, 'gdp_dv_splits_8', 'c1_decode', c1.wave_underfill_ms, 'lossless', 'port DV_SPLITS=8 (grid=192) to GDP decode/verify' }

	items.sort(a.recoverable > b.recoverable)
	mut ranked := []RankedBottleneck{cap: items.len}
	for i, it in items {
		ranked << RankedBottleneck{
			rank:        i + 1
			name:        it.name
			regime:      it.regime
			recoverable: it.recoverable
			class:       it.class
			action:      it.action
		}
	}
	return ranked
}

fn make_recon_row(regime string, source string, t_sol_ms f64, t_model_ms f64, t_meas_ms f64) ReconciliationRow {
	residual := t_meas_ms - t_model_ms
	err_pct := if t_meas_ms > 0.0 { (residual / t_meas_ms) * 100.0 } else { 0.0 }
	alarm := if math.abs(err_pct) > 10.0 { 'ALARM: UNMODELED_STALL' } else { 'OK' }
	return ReconciliationRow{
		regime:      regime
		source:      source
		t_sol_ms:    t_sol_ms
		t_model_ms:  t_model_ms
		t_meas_ms:   t_meas_ms
		residual_ms: residual
		err_pct:     err_pct
		alarm:       alarm
	}
}

pub fn reconcile_benchmarks(analysis BottleneckAnalysis, spec_bench_path string, w5_bench_path string) ![]ReconciliationRow {
	mut rows := []ReconciliationRow{}
	if w5_bench_path.len > 0 {
		txt := os.read_file(w5_bench_path)!
		root := json2.decode[json2.Any](txt)!.as_map()
		if 'c1_decode' in root {
			m := (root['c1_decode'] or { json2.Any(map[string]json2.Any{}) }).as_map()
			ctok := (m['completion_tokens'] or { json2.Any(0) }).f64()
			pms := (m['predicted_ms'] or { json2.Any(0.0) }).f64()
			if ctok > 0.0 && pms > 0.0 {
				if r := find_regime(analysis, 'c1_decode') {
					rows << make_recon_row('c1_decode', 'w5_bench', r.t_sol_ms, r.t_model_ms, pms / ctok)
				}
			}
		}
		if 'c4_decode' in root {
			m := (root['c4_decode'] or { json2.Any(map[string]json2.Any{}) }).as_map()
			conc := (m['conc'] or { json2.Any(4) }).f64()
			tps := (m['agg_predicted_tps'] or { json2.Any(0.0) }).f64()
			if tps > 0.0 {
				if r := find_regime(analysis, 'c4_decode') {
					rows << make_recon_row('c4_decode', 'w5_bench', r.t_sol_ms, r.t_model_ms, (conc * 1000.0) / tps)
				}
			}
		}
		if 'c6_decode' in root {
			m := (root['c6_decode'] or { json2.Any(map[string]json2.Any{}) }).as_map()
			conc := (m['conc'] or { json2.Any(6) }).f64()
			tps := (m['agg_predicted_tps'] or { json2.Any(0.0) }).f64()
			if tps > 0.0 {
				if r := find_regime(analysis, 'c6_decode') {
					rows << make_recon_row('c6_decode', 'w5_bench', r.t_sol_ms, r.t_model_ms, (conc * 1000.0) / tps)
				}
			}
		}
		if 'prefill' in root {
			arr := (root['prefill'] or { json2.Any([]json2.Any{}) }).as_array()
			for entry in arr {
				m := entry.as_map()
				lbl := (m['label'] or { json2.Any('') }).str()
				ptok := (m['prompt_tokens'] or { json2.Any(0) }).f64()
				pms := (m['prompt_ms'] or { json2.Any(0.0) }).f64()
				if lbl == '1K' && ptok > 0.0 && pms > 0.0 {
					if r := find_regime(analysis, 'prefill_1k') {
						rows << make_recon_row('prefill_1k', 'w5_bench', r.t_sol_ms, r.t_model_ms, pms * (1024.0 / ptok))
					}
				} else if lbl == '4K' && ptok > 0.0 && pms > 0.0 {
					if r := find_regime(analysis, 'prefill_4k') {
						rows << make_recon_row('prefill_4k', 'w5_bench', r.t_sol_ms, r.t_model_ms, pms * (4096.0 / ptok))
					}
				}
			}
		}
	}
	if spec_bench_path.len > 0 {
		txt := os.read_file(spec_bench_path)!
		root := json2.decode[json2.Any](txt)!.as_map()
		if 'c1_prose' in root {
			m := (root['c1_prose'] or { json2.Any(map[string]json2.Any{}) }).as_map()
			ctok := (m['completion_tokens'] or { json2.Any(0) }).f64()
			pms := (m['predicted_ms'] or { json2.Any(0.0) }).f64()
			if ctok > 0.0 && pms > 0.0 {
				if r := find_regime(analysis, 'c1_mtp_d3') {
					// Compare measured ms/accepted-tok against model round_ms / E[accepted_toks].
					eff_model := if r.expected_accepted_toks > 0.0 { r.t_model_ms / r.expected_accepted_toks } else { r.t_model_ms }
					eff_sol := if r.expected_accepted_toks > 0.0 { r.t_sol_ms / r.expected_accepted_toks } else { r.t_sol_ms }
					rows << make_recon_row('c1_mtp_d3_per_tok', 'spec_bench', eff_sol, eff_model, pms / ctok)
				}
			}
		}
		if 'c4_decode' in root {
			m := (root['c4_decode'] or { json2.Any(map[string]json2.Any{}) }).as_map()
			conc := (m['conc'] or { json2.Any(4) }).f64()
			tps := (m['agg_pred_tps'] or { json2.Any(0.0) }).f64()
			if tps > 0.0 {
				if r := find_regime(analysis, 'c4_decode') {
					rows << make_recon_row('c4_decode', 'spec_bench', r.t_sol_ms, r.t_model_ms, (conc * 1000.0) / tps)
				}
			}
		}
		if 'c6_decode' in root {
			m := (root['c6_decode'] or { json2.Any(map[string]json2.Any{}) }).as_map()
			conc := (m['conc'] or { json2.Any(6) }).f64()
			tps := (m['agg_pred_tps'] or { json2.Any(0.0) }).f64()
			if tps > 0.0 {
				if r := find_regime(analysis, 'c6_decode') {
					rows << make_recon_row('c6_decode', 'spec_bench', r.t_sol_ms, r.t_model_ms, (conc * 1000.0) / tps)
				}
			}
		}
	}
	return rows
}

pub fn format_bottleneck_report(analysis BottleneckAnalysis, rows []ReconciliationRow) string {
	mut sb := strings.new_builder(4096)
	hw := analysis.hw
	wp := analysis.weights
	sb.writeln('=== Bottleneck & Complexity Proof Report ===')
	bw_src := if hw.mem_bw_overridden { 'override' } else { 'probe' }
	sb.writeln('Hardware : arch=${hw.arch} dev=${hw.device_index} sms=${hw.sms} cc=${hw.cc_major}.${hw.cc_minor} clk=${hw.sm_clock_khz}kHz bw=${hw.mem_bw_gbs:.1f}GB/s(${bw_src}) fp16=${hw.peak_fp16_tflops:.1f}TF fp8=${hw.peak_fp8_tflops:.1f}TF(tc=${hw.has_fp8_tc}) fp4=${hw.peak_fp4_tflops:.1f}TF(tc=${hw.has_fp4_tc}) src=${hw.source}')
	if hw.fingerprint.len > 0 {
		sb.writeln('HW-FP    : ${hw.fingerprint}')
	}
	if analysis.routed_loop_depth > 0 {
		sb.writeln('LoopDepth: ${analysis.routed_loop_depth}')
	}
	sb.writeln('Model    : layers=${wp.n_layers} (gdp=${wp.n_gdp_layers} dsa=${wp.n_dsa_layers} moe=${wp.n_moe_layers} dense=${wp.n_dense_layers}) E=${wp.n_experts} k=${wp.top_k} mtp_d=${wp.mtp_depth}')
	sb.writeln('Weights  : header=${f64(wp.total_header_bytes) / 1e9:.3f}GB exl3=${f64(wp.hot_exl3_bytes) / 1e9:.3f}GB mxfp4=${f64(wp.hot_mxfp4_bytes) / 1e9:.3f}GB nvfp4=${f64(wp.hot_nvfp4_bytes) / 1e9:.3f}GB shared=${f64(wp.hot_shared_bytes) / 1e9:.3f}GB bf16_hot=${f64(wp.hot_bf16_bytes) / 1e6:.2f}MB lmhead=${f64(wp.lmhead_bytes) / 1e6:.2f}MB mtp_active=${f64(wp.mtp_active_bytes) / 1e6:.2f}MB (tot=${f64(wp.mtp_bytes) / 1e6:.2f}MB bf16=${f64(wp.mtp_bf16_bytes) / 1e6:.2f}MB) vision=${f64(wp.vision_bytes) / 1e9:.3f}GB embed=${f64(wp.embed_bytes) / 1e9:.3f}GB')
	sb.writeln('ActiveC1 : total=${f64(wp.active_c1_bytes) / 1e9:.3f}GB (exl3=${f64(wp.active_exl3_bytes) / 1e9:.3f} routed=${f64(wp.active_mxfp4_routed_b) / 1e9:.3f} other=${f64(wp.active_bf16_bytes) / 1e9:.3f}) | cf=${analysis.counterfactual} | microbench=${analysis.microbench_arch}(${analysis.microbench_count})')
	for w in analysis.warnings {
		sb.writeln('WARN     : ${w}')
	}
	if wp.unquantized_hot_mats.len > 0 {
		sb.writeln('\n-- Unquantized Hot-Path Matrices (top 5) --')
		lim := if wp.unquantized_hot_mats.len < 5 { wp.unquantized_hot_mats.len } else { 5 }
		for i := 0; i < lim; i++ {
			um := wp.unquantized_hot_mats[i]
			sb.writeln('  ${um.dtype} ${f64(um.bytes) / 1e6:.2f}MB  ${um.name}')
		}
	}
	sb.writeln('\n-- Regime Shortfall Decomposition (ms) --')
	sb.writeln('regime       T_SOL  T_mod  launch  keff   wave   reread quant  gmiss  algo   serial hsync  dom')
	for r in analysis.regimes {
		sb.writeln('${r.name:-12} ${r.t_sol_ms:6.3f} ${r.t_model_ms:6.3f} ${r.launch_fusion_ms:6.3f} ${r.kernel_eff_ms:6.3f} ${r.wave_underfill_ms:6.3f} ${r.weight_reread_ms:6.3f} ${r.quant_overhead_ms:6.3f} ${r.graph_miss_launch_ms:6.3f} ${r.algo_scaling_ms:6.3f} ${r.batch_serialization_ms:6.3f} ${r.host_sync_ms:6.3f} ${r.dominant_bottleneck}')
	}
	sb.writeln('\n-- Global Ranked Recoverable Bottlenecks --')
	for rb in rank_bottlenecks(analysis) {
		sb.writeln('  #${rb.rank:2} ${rb.name:-22} ${rb.recoverable:7.3f}ms [${rb.regime:-10}] (${rb.class}) ${rb.action}')
	}
	if analysis.autotune.enabled {
		at := analysis.autotune
		sb.writeln('\n-- Spread-Gated Autotune Recommendations --')
		sb.writeln('  selected_cf=${at.selected_cf} spread=${at.baseline_spread:.4f}ms fp=${at.fingerprint}')
		for d in at.decisions {
			sb.writeln('  ${d.knob_name}=${d.value} accepted=${d.accepted} confirmed=${d.confirmed} gain=${d.gain:.4f}ms spread=${d.spread:.4f}ms (${d.reason})')
		}
	}
	if analysis.has_cuobjdump {
		cu := analysis.cuobjdump
		sb.writeln('\n-- cuobjdump Resource Audit --')
		sb.writeln('  kernels=${cu.kernels.len} spills=${cu.spill_count} min_occ=${cu.min_occ_pct:.1f}% avg_occ=${cu.avg_occ_pct:.1f}% zero_spills=${cu.has_zero_spills}')
	}
	if rows.len > 0 {
		sb.writeln('\n-- Benchmark Reconciliation --')
		sb.writeln('regime             source      T_SOL  T_mod  T_meas  resid   err%    status')
		for row in rows {
			sb.writeln('${row.regime:-18} ${row.source:-10} ${row.t_sol_ms:6.3f} ${row.t_model_ms:6.3f} ${row.t_meas_ms:7.3f} ${row.residual_ms:+7.3f} ${row.err_pct:+6.1f}%  ${row.alarm}')
		}
	}
	return sb.str()
}

pub fn format_bottleneck_json(analysis BottleneckAnalysis, rows []ReconciliationRow) string {
	payload := BottleneckJsonPayload{
		hw:                analysis.hw
		counterfactual:    analysis.counterfactual
		microbench_arch:   analysis.microbench_arch
		microbench_n:      analysis.microbench_count
		weights:           analysis.weights
		op_dag:            analysis.op_dag
		regimes:           analysis.regimes
		ranked:            rank_bottlenecks(analysis)
		reconciliation:    rows
		autotune:          analysis.autotune
		routed_loop_depth: analysis.routed_loop_depth
		warnings:          analysis.warnings
	}
	return json2.encode(payload, prettify: true)
}

pub fn run_bottleneck_cli(opts BottleneckCliOptions) ! {
	hw := resolve_hardware_spec(opts.hw_spec_path, opts.device_index, opts.mem_bw_gbs)!
	if opts.dump_hw_path.len > 0 {
		dump_hw_spec(opts.dump_hw_path, hw)!
		println('[planner] wrote hardware spec JSON: ${opts.dump_hw_path} (arch=${hw.arch}, bw=${hw.mem_bw_gbs:.1f} GB/s)')
		if opts.model_dir.len == 0 {
			return
		}
	}
	if opts.model_dir.len == 0 {
		return error('--bottlenecks requires --model-dir <path>')
	}
	wp := analyze_model_weights(opts.model_dir)!
	mb_path := if opts.microbench_json.len > 0 {
		opts.microbench_json
	} else if os.is_file('scripts/bench/cuda_microbench_floors.json') {
		'scripts/bench/cuda_microbench_floors.json'
	} else {
		''
	}
	analysis := analyze_bottlenecks(hw, wp, mb_path, opts.cuobjdump_file, opts.counterfactual)!
	rows := if opts.reconcile_path.len > 0 || opts.w5_bench_path.len > 0 {
		reconcile_benchmarks(analysis, opts.reconcile_path, opts.w5_bench_path)!
	} else {
		[]ReconciliationRow{}
	}
	if opts.as_json {
		println(format_bottleneck_json(analysis, rows))
	} else {
		print(format_bottleneck_report(analysis, rows))
	}
}
