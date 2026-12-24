module server

import config
import draft
import kv
import os
import substrate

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
			run_cli_export_packaging()
			return true
		}
		'--bench-suite' {
			run_cli_bench_suite(args[1..])
			return true
		}
		'--oracle-check' {
			run_cli_oracle_check()
			return true
		}
		'--calibrate-offline' {
			run_cli_calibrate_offline()
			return true
		}
		'--serve-defaults' {
			run_cli_serve_defaults()
			return true
		}
		else {
			return false
		}
	}
}

fn run_cli_diagnostics() {
	regions := substrate.compute_memory_map_layout(24576.0, 14000.0, 6144.0, 2048.0, 512.0)
	_ = substrate.new_api_monitor_ring(128)
	tauri_cfg := substrate.render_tauri_desktop_config(substrate.UiBundleConfig{})
	agent_env := substrate.build_agent_launch_env('claude', 'http://127.0.0.1:8888/v1',
		'default', 'sk-local') or { map[string]string{} }
	key_act := substrate.decode_tui_key([u8(0x1b), `[`, `A`])
	println('{"regions":${regions.len},"tauri_cfg_len":${tauri_cfg.len},"agent_env_keys":${agent_env.len},"tui_key":"${key_act}"}')
}

fn run_cli_export_packaging() {
	systemd := substrate.render_systemd_unit(substrate.SystemdUnitConfig{})
	dockerfile := substrate.render_dockerfile('nvidia/cuda:13.4.0-runtime-ubuntu24.04', 'sm_89')
	nix_flake := substrate.render_nix_flake('0.1.0')
	apparmor := substrate.render_apparmor_profile('/usr/local/bin/engine-synthesis',
		'/var/lib/engine-synthesis/models')
	signed_ok := substrate.verify_signed_update(substrate.UpdateManifest{
		version:         '0.1.1'
		current_version: '0.1.0'
		sha256_hex:      ''
		signature_hex:   ''
	}, [u8(1), 2, 3, 4], 'release-signing-key') or {
		eprintln('[cli] verify_signed_update failed: ${err}')
		false
	}
	gate := substrate.evaluate_build_gates(0, 0, 39, 16384)
	println('{"systemd_len":${systemd.len},"dockerfile_len":${dockerfile.len},"nix_len":${nix_flake.len},"apparmor_len":${apparmor.len},"signed_ok":${signed_ok},"gates_passed":${gate.passed}}')
}

fn run_cli_bench_suite(rest []string) {
	sched := substrate.build_abba_schedule(4)
	rounds := [
		substrate.MrigRound{
			round_idx:    0
			arm:          'A'
			tps:          100.0
			start_temp_c: 55
			end_temp_c:   58
		},
		substrate.MrigRound{
			round_idx:    1
			arm:          'B'
			tps:          104.0
			start_temp_c: 56
			end_temp_c:   59
		},
		substrate.MrigRound{
			round_idx:    2
			arm:          'B'
			tps:          103.5
			start_temp_c: 56
			end_temp_c:   59
		},
		substrate.MrigRound{
			round_idx:    3
			arm:          'A'
			tps:          99.5
			start_temp_c: 55
			end_temp_c:   58
		},
	]
	mrig := substrate.evaluate_mrig_ab(rounds, substrate.ThermalGateConfig{})
	interf := substrate.evaluate_serving_interference(10.0, 12.0, 1.5)
	ledger_path := if rest.len > 0 { rest[0] } else { os.join_path(os.temp_dir(), 'esv_bench_ledger.jsonl') }
	ledger_cnt := substrate.count_ledger_entries(ledger_path) or {
		eprintln('[cli] count_ledger_entries(${ledger_path}) failed: ${err}')
		0
	}
	refusal := substrate.evaluate_refusal_corpus(['Sure, here is the answer.'])
	println('{"abba_rounds":${sched.len},"mrig_passed":${mrig.valid},"interference_passed":${interf.passed},"ledger_entries":${ledger_cnt},"refusal_rate":${refusal.refusal_rate:.4f}}')
}

fn run_cli_oracle_check() {
	logit_rep := substrate.compare_cross_engine_logits([1.0, 2.0, 0.5], [1.0, 2.0, 0.5],
		1e-3, 1e-3)
	tmpl_rep := substrate.check_chat_template_parity('<|im_start|>user\nhi<|im_end|>',
		'<|im_start|>user\nhi<|im_end|>')
	contract := substrate.verify_api_contract(substrate.ContractSchemaSpec{
		route:         '/v1/models'
		expected_code: 200
		required_keys: ['data']
	}, 200, '{"data":[]}')
	quant_ok := substrate.check_quant_ablation_budget(5.0, 5.05, 2.0)
	lora_ok := substrate.check_lora_forgetting(75.0, 74.5, 1.0)
	probs := [0.5, 0.3, 0.2]
	direct := substrate.simulate_direct_sample(probs, 42, 1000)
	levi := substrate.simulate_leviathan_sample(probs, probs, 42, 1000, false)
	spec_verdict := substrate.evaluate_spec_dist_gate(direct, levi, 0.05, 3.0)
	regrade_rep := substrate.evaluate_regrade_suite('cli_smoke', [
		substrate.TaskRegradeItem{
			task_id:      'smoke_1'
			suite:        'cli_smoke'
			baseline_ok:  true
			candidate_ok: true
		},
	], 0)
	ui_verdict := substrate.validate_ui_test_manifest([
		substrate.PlaywrightScenario{
			name:               'admin_smoke'
			route:              '/admin'
			selectors:          ['#root']
			allow_external_net: false
		},
	])
	println('{"logit_ok":${logit_rep.passed},"tmpl_ok":${tmpl_rep.exact_match},"contract_ok":${contract.passed},"quant_ok":${quant_ok},"lora_ok":${lora_ok},"spec_dist_ok":${spec_verdict.passed},"regrade_ok":${regrade_rep.gate_passed},"ui_manifest_ok":${ui_verdict.valid}}')
}

fn run_cli_calibrate_offline() {
	kl := draft.compute_kl_divergence([f32(0.5), 0.3, 0.2], [f32(0.49), 0.31, 0.2]) or { f64(0.0) }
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
	pmap := draft.build_mtp_vocab_prune_map([u64(100), 50, 10, 5], draft.MtpVocabPruneConfig{
		full_vocab_size:    4
		target_vocab_size:  2
		pinned_special_ids: [0]
	}) or { draft.MtpVocabPruneMap{} }
	println('{"kl":${kl:.6f},"hessian_dim":${h_len},"gptq_qweights":${q_len},"pruned_vocab":${pmap.target_vocab_size}}')
}

fn run_cli_serve_defaults() {
	mut cfg_store := config.new_config_store(config.RuntimeConfig{})
	mut pt := kv.new_page_table(64, 16, false, false)
	start_server(mut cfg_store, mut pt) or {
		eprintln('[engine-synthesis] start_server failed: ${err}')
		exit(1)
	}
}
