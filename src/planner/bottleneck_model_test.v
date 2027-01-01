// Scope: Hardware-agnostic bottleneck, op-DAG, complexity, and reconciliation proofs.
// Targets: hardware_probe, bottleneck_model, bottleneck_report, and CLI orchestration.
// Invariants: T_SOL <= T_model, exact additive shortfall sum, monotonic tile amplification,
// ISA-gated FP4 TC counterfactuals, matched-payload header accounting, and spill detection.
module planner

import encoding.binary
import json2
import math
import os

fn write_synthetic_safetensors(path string, hdr_json string, payload_bytes int) ! {
	mut buf := []u8{len: 8}
	binary.little_endian_put_u64(mut buf, u64(hdr_json.len))
	buf << hdr_json.bytes()
	if payload_bytes > 0 {
		buf << []u8{len: payload_bytes}
	}
	os.write_file_array(path, buf)!
}

fn make_temp_dir(tag string) string {
	dir := os.join_path(os.temp_dir(), 'es_bn_${tag}_${os.getpid()}')
	if os.exists(dir) {
		os.rmdir_all(dir) or {}
	}
	os.mkdir_all(dir) or { panic('mkdir failed: ${err}') }
	return dir
}

fn build_hardware_spec(arch string, cc_major int, cc_minor int, sms int, sm_clock_khz i64, mem_bw_gbs f64) HardwareSpec {
	fp16, fp8, fp4, has_fp8, has_fp4, warn := derive_isa_tc_caps(cc_major, cc_minor)
	mut warnings := []string{}
	if warn.len > 0 {
		warnings << warn
	}
	resolved_arch := if arch.len > 0 { arch } else { 'sm_${cc_major}${cc_minor}' }
	mut spec := HardwareSpec{
		arch: resolved_arch, device_index: 0, device_name: resolved_arch
		cc_major: cc_major, cc_minor: cc_minor, sms: sms
		smem_per_sm_bytes: 102400, optin_smem_per_block_bytes: 101376
		regs_per_sm: 65536, max_threads_per_sm: 1536, warp_size: 32
		sm_clock_khz: sm_clock_khz, mem_bw_gbs: mem_bw_gbs
		mem_bw_overridden: mem_bw_gbs > 0.0
		tc_fp16_flops_per_sm_cycle: fp16, tc_fp8_flops_per_sm_cycle: fp8
		tc_fp4_flops_per_sm_cycle: fp4, has_fp8_tc: has_fp8, has_fp4_tc: has_fp4
		source: 'synthetic_isa', warnings: warnings
	}
	recompute_peak_tflops(mut spec)
	return spec
}

fn test_live_probe_and_hw_spec_roundtrip() {
	tmp := make_temp_dir('hw_rt')
	defer { os.rmdir_all(tmp) or {} }
	spec_path := os.join_path(tmp, 'hw_spec.json')

	mut spec := probe_hardware_live(0, 0.0) or {
		// Graceful skip only when driver/device is absent on CPU-only host.
		build_hardware_spec('sm_89', 8, 9, 128, 2520000, 1008.0)
	}
	if spec.source == 'driver_live' {
		assert spec.sms > 0
		assert spec.cc_major >= 7
		assert spec.warp_size > 0
	}
	dump_hw_spec(spec_path, spec) or {
		assert false, 'dump_hw_spec failed: ${err}'
		return
	}
	loaded := load_hw_spec(spec_path) or {
		assert false, 'load_hw_spec failed: ${err}'
		return
	}
	assert loaded.arch == spec.arch
	assert loaded.sms == spec.sms
	assert loaded.cc_major == spec.cc_major
	assert loaded.cc_minor == spec.cc_minor
	assert loaded.source == 'hw_spec_json'

	resolved := resolve_hardware_spec(spec_path, 0, 1234.5) or {
		assert false, 'resolve_hardware_spec failed: ${err}'
		return
	}
	assert resolved.mem_bw_overridden
	assert math.abs(resolved.mem_bw_gbs - 1234.5) < 1e-6
}

fn test_multi_arch_isa_portability_and_fp4_gate() {
	hw87 := build_hardware_spec('sm_87', 8, 7, 16, 1300000, 204.0)
	hw89 := build_hardware_spec('sm_89', 8, 9, 128, 2520000, 1008.0)
	hw120 := build_hardware_spec('sm_120', 12, 0, 188, 2600000, 1792.0)

	assert hw87.tc_fp4_flops_per_sm_cycle == 0.0
	assert !hw87.has_fp4_tc
	assert hw89.tc_fp4_flops_per_sm_cycle == 0.0
	assert !hw89.has_fp4_tc
	assert hw120.tc_fp4_flops_per_sm_cycle > 0.0
	assert hw120.has_fp4_tc

	wp := ModelWeightProfile{
		n_layers:             72
		n_gdp_layers:         32
		n_dsa_layers:         8
		n_moe_layers:         28
		n_dense_layers:       4
		hidden_size:          3072
		vocab_size:           262144
		n_experts:            512
		top_k:                10
		moe_latent_dim:       768
		moe_inter:            4096
		mtp_depth:            3
		hot_exl3_bytes:       2620000000
		hot_mxfp4_bytes:      47900000000
		hot_bf16_bytes:       144000000
		hot_routed_bytes:     47900000000
		lmhead_bytes:         604000000
		mtp_bytes:            153000000
		active_exl3_bytes:    2620000000
		active_bf16_bytes:    144000000
		active_mxfp4_routed_b: 936000000
		active_c1_bytes:      3700000000
	}
	base89 := analyze_bottlenecks(hw89, wp, '', '', 'baseline') or { panic(err) }
	assert !base89.warnings.any(it.contains('no-op'))
	cf89 := analyze_bottlenecks(hw89, wp, '', '', 'moe_native_mxfp4_tc') or { panic(err) }
	assert cf89.warnings.any(it.contains('no-op'))
	for i, r in base89.regimes {
		assert math.abs(r.t_model_ms - cf89.regimes[i].t_model_ms) < 1e-12
	}

	base120 := analyze_bottlenecks(hw120, wp, '', '', 'baseline') or { panic(err) }
	cf120 := analyze_bottlenecks(hw120, wp, '', '', 'moe_native_mxfp4_tc') or { panic(err) }
	assert !cf120.warnings.any(it.contains('no-op'))
	pf4_b := base120.regimes.filter(it.name == 'prefill_4k')[0]
	pf4_c := cf120.regimes.filter(it.name == 'prefill_4k')[0]
	assert pf4_c.t_model_ms < pf4_b.t_model_ms
	assert pf4_c.quant_overhead_ms == 0.0

	// Unknown future CC must emit warning.
	hw_future := build_hardware_spec('', 15, 0, 200, 3000000, 3000.0)
	assert hw_future.warnings.len > 0

	// Report formatting surfaces mem_bw_overridden, has_fp8_tc, has_fp4_tc, and weight totals.
	wp_rep := ModelWeightProfile{
		...wp
		total_header_bytes: 50664000000
		hot_nvfp4_bytes:    1200000000
		hot_shared_bytes:   3400000000
		mtp_bf16_bytes:     42000000
	}
	rep120 := format_bottleneck_report(analyze_bottlenecks(hw120, wp_rep, '', '', 'baseline') or {
		panic(err)
	}, []ReconciliationRow{})
	assert rep120.contains('(override)')
	assert rep120.contains('fp8=${hw120.peak_fp8_tflops:.1f}TF(tc=true)')
	assert rep120.contains('fp4=${hw120.peak_fp4_tflops:.1f}TF(tc=true)')
	assert rep120.contains('header=50.664GB')
	assert rep120.contains('nvfp4=1.200GB')
	assert rep120.contains('shared=3.400GB')
	assert rep120.contains('bf16=42.00MB')

	mut hw_probe := hw89
	hw_probe.mem_bw_overridden = false
	rep89 := format_bottleneck_report(analyze_bottlenecks(hw_probe, wp_rep, '', '', 'baseline') or {
		panic(err)
	}, []ReconciliationRow{})
	assert rep89.contains('(probe)')
	assert rep89.contains('fp8=${hw_probe.peak_fp8_tflops:.1f}TF(tc=false)')
	assert rep89.contains('fp4=${hw_probe.peak_fp4_tflops:.1f}TF(tc=false)')
}

fn test_synthetic_manifest_header_accounting_precedence() {
	tmp := make_temp_dir('manifest')
	defer { os.rmdir_all(tmp) or {} }
	cfg_json := '{"model_type":"llama","num_hidden_layers":2,"hidden_size":128,"intermediate_size":256,"vocab_size":1024,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":32,"num_experts":4,"num_experts_per_tok":2}'
	os.write_file(os.join_path(tmp, 'config.json'), cfg_json) or { panic(err) }

	// Layer 0 wq has BOTH .trellis (EXL3) and .weight (BF16); EXL3 must win.
	// Payload size matches the maximum tensor end offset (199672) under strict validation.
	hdr := '{"layers.0.wq.trellis":{"dtype":"I16","shape":[500],"data_offsets":[0,1000]},"layers.0.wq.suh":{"dtype":"F16","shape":[128],"data_offsets":[1000,1256]},"layers.0.wq.weight":{"dtype":"BF16","shape":[128,128],"data_offsets":[1256,34024]},"layers.0.ffn.experts.0.w1.weight":{"dtype":"U8","shape":[16,16],"data_offsets":[34024,34280]},"layers.0.ffn.experts.0.w1.weight_scale":{"dtype":"U8","shape":[16,1],"data_offsets":[34280,34296]},"layers.0.ffn.gate.weight":{"dtype":"BF16","shape":[256,256],"data_offsets":[34296,165368]},"vision_encoder.conv.weight":{"dtype":"BF16","shape":[16,16],"data_offsets":[165368,165880]},"patch_merger.merging_layer.weight":{"dtype":"BF16","shape":[16,16],"data_offsets":[165880,166392]},"mtp_layers.0.wo.weight":{"dtype":"BF16","shape":[16,16],"data_offsets":[166392,166904]},"output.weight":{"dtype":"BF16","shape":[128,128],"data_offsets":[166904,199672]}}'
	write_synthetic_safetensors(os.join_path(tmp, 'model.safetensors'), hdr, 199672) or { panic(err) }

	wp := analyze_model_weights(tmp) or {
		assert false, 'analyze_model_weights failed: ${err}'
		return
	}
	assert wp.hot_exl3_bytes == 1256
	assert wp.hot_mxfp4_bytes == 272
	assert wp.hot_routed_bytes == 272
	assert wp.vision_bytes == 1024
	assert wp.mtp_bytes == 512
	assert wp.mtp_bf16_bytes == 512
	assert wp.mtp_active_bytes == 512
	assert wp.lmhead_bytes == 32768
	assert wp.hot_bf16_bytes == 131072 + 32768
	assert wp.unquantized_hot_mats.any(it.name == 'layers.0.ffn.gate' && it.dtype == 'BF16')

	// Single F32 (rank 0) tensor must still record raw_dtype='F32' and best_fmt='fp32'.
	tmp_f32 := make_temp_dir('manifest_f32')
	defer { os.rmdir_all(tmp_f32) or {} }
	os.write_file(os.join_path(tmp_f32, 'config.json'), cfg_json) or { panic(err) }
	hdr_f32 := '{"layers.0.ffn.gate.weight":{"dtype":"F32","shape":[128,128],"data_offsets":[0,65536]}}'
	write_synthetic_safetensors(os.join_path(tmp_f32, 'model.safetensors'), hdr_f32, 65536) or {
		panic(err)
	}
	wp_f32 := analyze_model_weights(tmp_f32) or {
		assert false, 'analyze_model_weights f32 failed: ${err}'
		return
	}
	assert wp_f32.hot_fp32_bytes == 65536
	assert wp_f32.unquantized_hot_mats.any(it.name == 'layers.0.ffn.gate' && it.dtype == 'F32')
}

fn test_additive_decomposition_coupon_collector_and_tile_monotonicity() {
	hw := build_hardware_spec('sm_120', 12, 0, 188, 2600000, 1792.0)
	wp := ModelWeightProfile{
		n_layers: 72, n_gdp_layers: 32, n_dsa_layers: 8, n_moe_layers: 28, n_dense_layers: 4
		hidden_size: 3072, vocab_size: 262144, n_experts: 512, top_k: 10
		moe_latent_dim: 768, moe_inter: 4096, mtp_depth: 3
		hot_exl3_bytes: 2620000000, hot_mxfp4_bytes: 47900000000, hot_bf16_bytes: 144000000
		hot_routed_bytes: 47900000000, lmhead_bytes: 604000000, mtp_bytes: 153000000
		active_exl3_bytes: 2620000000, active_bf16_bytes: 144000000
		active_mxfp4_routed_b: 936000000, active_c1_bytes: 3700000000
	}
	// Exact coupon-collector bounds
	assert coupon_collector_expected_unique(512, 10, 0) == 0.0
	u_1 := coupon_collector_expected_unique(512, 10, 1)
	u_4 := coupon_collector_expected_unique(512, 10, 4)
	u_16 := coupon_collector_expected_unique(512, 10, 16)
	u_64 := coupon_collector_expected_unique(512, 10, 64)
	assert math.abs(u_1 - 10.0) < 1e-6
	assert u_1 < u_4 && u_4 < u_16 && u_16 < u_64 && u_64 <= 512.0

	// Tile amplification strict monotonicity: 1.0 <= A(128,N) <= A(64,N) <= A(32,N)
	for n in [1, 16, 256, 1024, 4096] {
		a32 := tile_amplification_factor(32, n, 512, 10)
		a64 := tile_amplification_factor(64, n, 512, 10)
		a128 := tile_amplification_factor(128, n, 512, 10)
		assert a128 >= 1.0
		assert a128 <= a64 + 1e-9
		assert a64 <= a32 + 1e-9
	}

	floors := load_microbench_floors('scripts/bench/cuda_microbench_floors.json', 'sm_120')
	assert floors.len > 0
	dag := build_op_dag(wp)
	assert dag.len >= 12
	analysis := analyze_bottlenecks(hw, wp, 'scripts/bench/cuda_microbench_floors.json', '', 'baseline') or { panic(err) }
	for r in analysis.regimes {
		assert r.t_sol_ms <= r.t_model_ms + 1e-9
		sum := r.t_sol_ms + r.launch_fusion_ms + r.kernel_eff_ms + r.wave_underfill_ms
			+ r.weight_reread_ms + r.quant_overhead_ms + r.graph_miss_launch_ms
			+ r.algo_scaling_ms + r.batch_serialization_ms + r.host_sync_ms
		assert math.abs(sum - r.t_model_ms) < 1e-9
	}
	ranked := rank_bottlenecks(analysis)
	assert ranked.len > 0
	for i := 1; i < ranked.len; i++ {
		assert ranked[i - 1].recoverable >= ranked[i].recoverable
	}

	// Verify exact first-principles prefill accounting (wide_res + dsa_attn + dsa_indexer + gdp_wy)
	// raises prefill_4k T_SOL on sm_120 to ~90 ms (well above old weight-only ~44.2 ms) and keeps
	// M=32/64/128 counterfactuals monotonic.
	pf1 := analysis.regimes.filter(it.name == 'prefill_1k')[0]
	pf4 := analysis.regimes.filter(it.name == 'prefill_4k')[0]
	l24 := analysis.regimes.filter(it.name == 'long_24k')[0]
	l384 := analysis.regimes.filter(it.name == 'long_384k')[0]
	assert pf4.t_sol_ms > 85.0 && pf4.t_sol_ms < 100.0
	assert pf1.t_sol_ms < pf4.t_sol_ms
	assert l24.t_sol_ms < l384.t_sol_ms
	cf_m64 := analyze_bottlenecks(hw, wp, 'scripts/bench/cuda_microbench_floors.json', '', '9a_m64') or { panic(err) }
	cf_m128 := analyze_bottlenecks(hw, wp, 'scripts/bench/cuda_microbench_floors.json', '', '9a_m128') or { panic(err) }
	pf4_m64 := cf_m64.regimes.filter(it.name == 'prefill_4k')[0]
	pf4_m128 := cf_m128.regimes.filter(it.name == 'prefill_4k')[0]
	assert pf4_m128.t_model_ms <= pf4_m64.t_model_ms + 1e-9
	assert pf4_m64.t_model_ms <= pf4.t_model_ms + 1e-9
}

fn test_cuobjdump_spill_detection_and_reconciliation_alarm() {
	hw := build_hardware_spec('sm_120', 12, 0, 188, 2600000, 1792.0)
	cu_txt := 'Function clean_kern:\n  REG:64 STACK:0 SHARED:8192 LOCAL:0\nFunction bad_kern:\n  REG:128 STACK:32 SHARED:4096 LOCAL:16\n'
	rep := parse_cuobjdump_resource_usage(cu_txt, hw)
	assert rep.kernels.len == 2
	assert !rep.has_zero_spills
	assert rep.spill_count == 1
	assert !rep.kernels[0].is_spill
	assert rep.kernels[1].is_spill
	assert rep.min_occ_pct >= 0.0 && rep.avg_occ_pct <= 100.0

	tmp := make_temp_dir('recon')
	defer { os.rmdir_all(tmp) or {} }
	w5_p := os.join_path(tmp, 'w5.json')
	spec_p := os.join_path(tmp, 'spec.json')
	os.write_file(w5_p, '{"c1_decode":{"completion_tokens":100,"predicted_ms":5000.0},"c4_decode":{"conc":4,"agg_predicted_tps":400.0},"prefill":[{"label":"1K","prompt_tokens":1024,"prompt_ms":50.0},{"label":"4K","prompt_tokens":4096,"prompt_ms":200.0}]}') or { panic(err) }
	os.write_file(spec_p, '{"c1_prose":{"completion_tokens":100,"predicted_ms":500.0},"c4_decode":{"conc":4,"agg_pred_tps":500.0},"c6_decode":{"conc":6,"agg_pred_tps":600.0}}') or { panic(err) }

	wp := ModelWeightProfile{
		n_layers: 12, n_gdp_layers: 4, n_dsa_layers: 2, n_moe_layers: 4, n_dense_layers: 2
		hidden_size: 1024, vocab_size: 32000, n_experts: 64, top_k: 4, mtp_depth: 3
		hot_exl3_bytes: 500000000, hot_mxfp4_bytes: 2000000000, hot_routed_bytes: 2000000000
		lmhead_bytes: 100000000, mtp_bytes: 40000000
		active_exl3_bytes: 500000000, active_mxfp4_routed_b: 125000000, active_c1_bytes: 625000000
	}
	analysis := analyze_bottlenecks(hw, wp, '', '', 'baseline') or { panic(err) }
	rows := reconcile_benchmarks(analysis, spec_p, w5_p) or { panic(err) }
	assert rows.len >= 6
	assert rows.any(it.regime == 'c1_decode' && it.alarm == 'ALARM: UNMODELED_STALL')

	txt_out := format_bottleneck_report(analysis, rows)
	assert txt_out.contains('Bottleneck & Complexity Proof Report')
	assert txt_out.contains('ALARM: UNMODELED_STALL')
	js_out := format_bottleneck_json(analysis, rows)
	decoded := json2.decode[json2.Any](js_out) or { panic(err) }
	assert 'regimes' in decoded.as_map()

	// Exercise run_bottleneck_cli end-to-end on --dump-hw-spec path.
	hw_out := os.join_path(tmp, 'cli_hw.json')
	run_bottleneck_cli(BottleneckCliOptions{
		hw_spec_path: os.join_path(tmp, 'missing_unused.json')
		dump_hw_path: hw_out
		device_index: 0
	}) or {
		// Expected error when hw_spec_path does not exist.
		assert err.msg().len > 0
	}
	dump_hw_spec(hw_out, hw) or { panic(err) }
	run_bottleneck_cli(BottleneckCliOptions{
		hw_spec_path: hw_out
		dump_hw_path: hw_out
		device_index: 0
	}) or { panic(err) }
}
