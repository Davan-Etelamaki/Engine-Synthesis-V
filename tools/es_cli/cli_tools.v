module es_cli

import config
import diffusion.core as diff_core
import diffusion.engine as diff_engine
import draft.control as draft
import json2
import kv.core as kv
import loader.runtime as loader_rt
import math
import model.cpu
import os
import server.http as srv_http

pub fn maybe_run_cli_tool(args []string) bool {
	if args.len == 0 {
		return false
	}
	match args[0] {
		'--diagnostics' {
			run_cli_diagnostics()
			return true
		}
		'--export-packaging' {
			run_cli_export_packaging(args[1..])
			return true
		}
		'--bench-suite' {
			run_cli_bench_suite(args[1..])
			return true
		}
		'--oracle-check' {
			rep_json, ok := run_cli_oracle_check(args[1..])
			println(rep_json)
			if !ok {
				exit(1)
			}
			return true
		}
		'--calibrate-offline' {
			rep_json, ok := run_cli_calibrate_offline(args[1..])
			println(rep_json)
			if !ok {
				exit(1)
			}
			return true
		}
		'--serve-defaults' {
			run_cli_serve_defaults()
			return true
		}
		'--sensitivity-cli' {
			rep_json, ok := run_cli_sensitivity(args[1..])
			println(rep_json)
			if !ok {
				exit(1)
			}
			return true
		}
		'--cpu-chat-cli' {
			if args.len < 4 {
				eprintln('usage: engine-synthesis --cpu-chat-cli <model_dir> <plain.safetensors> <prompt> [max_tokens] [patch.json]')
				exit(2)
			}
			mt := if args.len >= 5 { args[4].int() } else { 32 }
			pp := if args.len >= 6 { args[5] } else { '' }
			cpu.run_cpu_chat(args[1], args[2], args[3], mt, pp) or {
				eprintln('[cli] --cpu-chat-cli error: ${err}')
				exit(1)
			}
			return true
		}
		'--gpu-stage-diag' {
			if args.len < 4 {
				eprintln('usage: engine-synthesis --gpu-stage-diag <model_name> <arch> <checkpoint_path>')
				exit(2)
			}
			arch := match args[2].to_lower() {
				'sd15' { diff_core.DiffusionArch.sd15 }
				'sdxl' { diff_core.DiffusionArch.sdxl }
				'sd35' { diff_core.DiffusionArch.sd35 }
				'flux1' { diff_core.DiffusionArch.flux1 }
				'flux2' { diff_core.DiffusionArch.flux2 }
				'flux3_klein' { diff_core.DiffusionArch.flux3_klein }
				'qwen_image_v1' { diff_core.DiffusionArch.qwen_image_v1 }
				'qwen_image_21' { diff_core.DiffusionArch.qwen_image_21 }
				else {
					eprintln('[cli] --gpu-stage-diag unknown arch: ${args[2]}')
					exit(2)
				}
			}
			mut eng := diff_engine.DiffusionEngine{}
			bytes := eng.run_gpu_stage_diagnostic(diff_engine.GpuStageDiagnosticParams{
				model_name:      args[1]
				arch:            arch
				checkpoint_path: args[3]
			}) or {
				eprintln('[cli] --gpu-stage-diag error: ${err}')
				exit(1)
			}
			println('{"ok":true,"loaded_bytes":${bytes}}')
			return true
		}
		else {
			return false
		}
	}
}

fn run_cli_diagnostics() {
	regions := compute_memory_map_layout(24576.0, 14000.0, 6144.0, 2048.0, 512.0)
	tauri_cfg := render_tauri_desktop_config(UiBundleConfig{})
	agent_env := build_agent_launch_env('claude', 'http://127.0.0.1:8888/v1',
		'default', 'sk-local') or { map[string]string{} }
	key_act := decode_tui_key([u8(0x1b), `[`, `A`])
	println('{"regions":${regions.len},"tauri_cfg_len":${tauri_cfg.len},"agent_env_keys":${agent_env.len},"tui_key":"${key_act}"}')
}

fn run_cli_export_packaging(rest []string) {
	systemd := render_systemd_unit(SystemdUnitConfig{})
	dockerfile := render_dockerfile('nvidia/cuda:13.4.0-runtime-ubuntu24.04', 'sm_89')
	nix_flake := render_nix_flake('0.1.0')
	apparmor := render_apparmor_profile('/usr/local/bin/engine-synthesis',
		'/var/lib/engine-synthesis/models')
	mut signed_ok := false
	mut sign_status := 'no_manifest_supplied'
	if rest.len >= 4 {
		payload := os.read_bytes(rest[0]) or {
			eprintln('[cli] verify_signed_update payload read failed: ${err}')
			[]u8{}
		}
		key := (os.read_file(rest[1]) or {
			eprintln('[cli] verify_signed_update key read failed: ${err}')
			''
		}).trim_space()
		sig_hex := (os.read_file(rest[2]) or {
			eprintln('[cli] verify_signed_update signature read failed: ${err}')
			''
		}).trim_space()
		sha_hex := (os.read_file(rest[3]) or {
			eprintln('[cli] verify_signed_update sha256 read failed: ${err}')
			''
		}).trim_space()
		if payload.len > 0 && key.len > 0 && sig_hex.len > 0 && sha_hex.len > 0 {
			ver := if rest.len >= 5 { rest[4] } else { '0.1.1' }
			cur_ver := if rest.len >= 6 { rest[5] } else { '0.1.0' }
			signed_ok = verify_signed_update(UpdateManifest{
				version:         ver
				current_version: cur_ver
				sha256_hex:      sha_hex
				signature_hex:   sig_hex
			}, payload, key) or {
				eprintln('[cli] verify_signed_update failed: ${err}')
				false
			}
			sign_status = if signed_ok { 'verified' } else { 'rejected' }
		} else {
			sign_status = 'missing_input_file'
		}
	}
	gate := evaluate_build_gates(0, 0, 39, 16384)
	println('{"systemd_len":${systemd.len},"dockerfile_len":${dockerfile.len},"nix_len":${nix_flake.len},"apparmor_len":${apparmor.len},"signed_ok":${signed_ok},"sign_status":"${sign_status}","gates_passed":${gate.passed}}')
}

fn run_cli_bench_suite(rest []string) {
	sched := build_abba_schedule(4)
	rounds := [
		MrigRound{
			round_idx:    0
			arm:          'A'
			tps:          100.0
			start_temp_c: 55
			end_temp_c:   58
		},
		MrigRound{
			round_idx:    1
			arm:          'B'
			tps:          104.0
			start_temp_c: 56
			end_temp_c:   59
		},
		MrigRound{
			round_idx:    2
			arm:          'B'
			tps:          103.5
			start_temp_c: 56
			end_temp_c:   59
		},
		MrigRound{
			round_idx:    3
			arm:          'A'
			tps:          99.5
			start_temp_c: 55
			end_temp_c:   58
		},
	]
	mrig := evaluate_mrig_ab(rounds, ThermalGateConfig{})
	interf := evaluate_serving_interference(10.0, 12.0, 1.5)
	ledger_path := if rest.len > 0 { rest[0] } else { os.join_path(os.temp_dir(), 'esv_bench_ledger.jsonl') }
	ledger_cnt := count_ledger_entries(ledger_path) or {
		eprintln('[cli] count_ledger_entries(${ledger_path}) failed: ${err}')
		0
	}
	refusal := evaluate_refusal_corpus(['Sure, here is the answer.'])
	println('{"abba_rounds":${sched.len},"mrig_passed":${mrig.valid},"interference_passed":${interf.passed},"ledger_entries":${ledger_cnt},"refusal_rate":${refusal.refusal_rate:.4f}}')
}

fn cli_decode_f64_vec(raw string, fallback []f64) ![]f64 {
	if raw.trim_space().len == 0 {
		return fallback.clone()
	}
	arr := json2.decode[[]json2.Any](raw)!
	if arr.len == 0 {
		return error('empty float vector')
	}
	mut out := []f64{cap: arr.len}
	for v in arr {
		out << v.f64()
	}
	return out
}

fn cli_decode_f32_vec(raw string, fallback []f32) ![]f32 {
	if raw.trim_space().len == 0 {
		return fallback.clone()
	}
	arr := json2.decode[[]json2.Any](raw)!
	if arr.len == 0 {
		return error('empty float32 vector')
	}
	mut out := []f32{cap: arr.len}
	for v in arr {
		out << f32(v.f64())
	}
	return out
}

fn cli_decode_u64_vec(raw string, fallback []u64) ![]u64 {
	if raw.trim_space().len == 0 {
		return fallback.clone()
	}
	arr := json2.decode[[]json2.Any](raw)!
	if arr.len == 0 {
		return error('empty uint64 vector')
	}
	mut out := []u64{cap: arr.len}
	for v in arr {
		n := v.i64()
		if n < 0 {
			return error('negative frequency entry')
		}
		out << u64(n)
	}
	return out
}

fn run_cli_oracle_check(rest []string) (string, bool) {
	mut lhs := [1.0, 2.0, 0.5]
	mut rhs := [1.0, 2.0, 0.5]
	if rest.len >= 2 {
		lhs = cli_decode_f64_vec(os.read_file(rest[0]) or {
			return '{"ok":false,"error":"read_lhs_failed"}', false
		}, lhs) or {
			return '{"ok":false,"error":"invalid_lhs_json"}', false
		}
		rhs = cli_decode_f64_vec(os.read_file(rest[1]) or {
			return '{"ok":false,"error":"read_rhs_failed"}', false
		}, rhs) or {
			return '{"ok":false,"error":"invalid_rhs_json"}', false
		}
	}
	logit_rep := compare_cross_engine_logits(lhs, rhs, 1e-3, 1e-3)
	tmpl_rep := check_chat_template_parity('<|im_start|>user\nhi<|im_end|>',
		'<|im_start|>user\nhi<|im_end|>')
	contract := verify_api_contract(ContractSchemaSpec{
		route:         '/v1/models'
		expected_code: 200
		required_keys: ['data']
	}, 200, '{"data":[]}')
	quant_ok := check_quant_ablation_budget(5.0, 5.05, 2.0)
	lora_ok := check_lora_forgetting(75.0, 74.5, 1.0)
	probs := [0.5, 0.3, 0.2]
	direct := simulate_direct_sample(probs, 42, 1000)
	levi := simulate_leviathan_sample(probs, probs, 42, 1000, false)
	spec_verdict := evaluate_spec_dist_gate(direct, levi, 0.05, 3.0)
	regrade_rep := evaluate_regrade_suite('cli_smoke', [
		TaskRegradeItem{
			task_id:      'smoke_1'
			suite:        'cli_smoke'
			baseline_ok:  true
			candidate_ok: true
		},
	], 0)
	ui_verdict := validate_ui_test_manifest([
		PlaywrightScenario{
			name:               'admin_smoke'
			route:              '/admin'
			selectors:          ['#root']
			allow_external_net: false
		},
	])
	all_ok := logit_rep.passed && tmpl_rep.exact_match && contract.passed && quant_ok
		&& lora_ok && spec_verdict.passed && regrade_rep.gate_passed && ui_verdict.valid
	return '{"ok":${all_ok},"logit_ok":${logit_rep.passed},"tmpl_ok":${tmpl_rep.exact_match},"contract_ok":${contract.passed},"quant_ok":${quant_ok},"lora_ok":${lora_ok},"spec_dist_ok":${spec_verdict.passed},"regrade_ok":${regrade_rep.gate_passed},"ui_manifest_ok":${ui_verdict.valid}}', all_ok
}

fn run_cli_calibrate_offline(rest []string) (string, bool) {
	mut p_vec := [f32(0.5), 0.3, 0.2]
	mut q_vec := [f32(0.49), 0.31, 0.2]
	mut freqs := [u64(100), 50, 10, 5]
	if rest.len >= 2 {
		p_vec = cli_decode_f32_vec(os.read_file(rest[0]) or {
			return '{"ok":false,"error":"read_p_failed"}', false
		}, p_vec) or {
			return '{"ok":false,"error":"invalid_p_json"}', false
		}
		q_vec = cli_decode_f32_vec(os.read_file(rest[1]) or {
			return '{"ok":false,"error":"read_q_failed"}', false
		}, q_vec) or {
			return '{"ok":false,"error":"invalid_q_json"}', false
		}
	}
	if rest.len >= 3 {
		freqs = cli_decode_u64_vec(os.read_file(rest[2]) or {
			return '{"ok":false,"error":"read_freqs_failed"}', false
		}, freqs) or {
			return '{"ok":false,"error":"invalid_freqs_json"}', false
		}
	}
	kl := draft.compute_kl_divergence(p_vec, q_vec) or {
		return '{"ok":false,"error":"kl_divergence_failed"}', false
	}
	mut h_len := 0
	mut q_len := 0
	if mut cal := draft.new_tp_hessian_calibrator(4, 1, 0.01) {
		cal.accumulate_rank_activations(0, [
			[f32(1.0), 0.5, 0.25, 0.125],
			[f32(0.25), 1.0, 0.5, 0.25],
		]) or {
			eprintln('[cli] accumulate_rank_activations failed: ${err}')
		}
		h := cal.finalize_damped_hessian() or { [][]f64{} }
		h_len = h.len
		if h.len == 4 {
			diag := [h[0][0], h[1][1], h[2][2], h[3][3]]
			qres := draft.gptq_w4_quantize_row([f32(0.1), -0.2, 0.3, -0.4], diag, 4) or {
				draft.GptqW4Result{}
			}
			q_len = qres.q_weights.len
		}
	}
	target_v := if freqs.len > 2 { freqs.len / 2 } else { 1 }
	pmap := draft.build_mtp_vocab_prune_map(freqs, draft.MtpVocabPruneConfig{
		full_vocab_size:    freqs.len
		target_vocab_size:  target_v
		pinned_special_ids: [0]
	}) or {
		return '{"ok":false,"error":"prune_map_failed"}', false
	}
	ok := !math.is_nan(kl) && !math.is_inf(kl, 0) && pmap.target_vocab_size > 0
	return '{"ok":${ok},"kl":${kl:.6f},"hessian_dim":${h_len},"gptq_qweights":${q_len},"pruned_vocab":${pmap.target_vocab_size}}', ok
}

fn run_cli_serve_defaults() {
	mut cfg_store := config.new_config_store(config.RuntimeConfig{})
	mut pt := kv.new_page_table(64, 16, false, false)
	srv_http.start_server(mut cfg_store, mut pt) or {
		eprintln('[engine-synthesis] start_server failed: ${err}')
		exit(1)
	}
}

fn run_cli_sensitivity(rest []string) (string, bool) {
	_ = rest
	damped := loader_rt.ridge_damped_expert_imatrix([1.0, 2.0], [1.5, 1.5], 4.0, 2.0, 1.0) or {
		return '{"ok":false,"error":"imatrix_failed"}', false
	}
	ref := loader_rt.refine_fp16_scale_coord([f32(0.5), -0.25, 0.75, -0.5], [1.0, 1.0, 1.0, 1.0], 7) or {
		return '{"ok":false,"error":"refine_failed"}', false
	}
	score := loader_rt.analytical_swiglu_moment_score(1.0, 1.0, 0.25, 0.5) or {
		return '{"ok":false,"error":"swiglu_score_failed"}', false
	}
	mut w := [f32(1.0), 0.0, 0.0, 1.0]
	loader_rt.apply_lora_delta_fp32_shard(mut w, [f32(1.0), 0.5], [f32(0.5), 1.0], 2, 2, 1, 0.5) or {
		return '{"ok":false,"error":"lora_merge_failed"}', false
	}
	ok := damped.len == 2 && ref.refined_mse <= ref.rtn_mse && !math.is_nan(score.sensitivity)
		&& w[0] > f32(1.0)
	return '{"ok":${ok},"damped_0":${damped[0]:.6f},"refined_mse":${ref.refined_mse:.6f},"swiglu_sensitivity":${score.sensitivity:.6f},"w0":${w[0]:.6f}}', ok
}
