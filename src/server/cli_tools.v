module server

import config
import draft
import json2
import kv
import math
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
		else {
			return false
		}
	}
}

fn run_cli_diagnostics() {
	regions := substrate.compute_memory_map_layout(24576.0, 14000.0, 6144.0, 2048.0, 512.0)
	tauri_cfg := substrate.render_tauri_desktop_config(substrate.UiBundleConfig{})
	agent_env := substrate.build_agent_launch_env('claude', 'http://127.0.0.1:8888/v1',
		'default', 'sk-local') or { map[string]string{} }
	key_act := substrate.decode_tui_key([u8(0x1b), `[`, `A`])
	println('{"regions":${regions.len},"tauri_cfg_len":${tauri_cfg.len},"agent_env_keys":${agent_env.len},"tui_key":"${key_act}"}')
}

fn run_cli_export_packaging(rest []string) {
	systemd := substrate.render_systemd_unit(substrate.SystemdUnitConfig{})
	dockerfile := substrate.render_dockerfile('nvidia/cuda:13.4.0-runtime-ubuntu24.04', 'sm_89')
	nix_flake := substrate.render_nix_flake('0.1.0')
	apparmor := substrate.render_apparmor_profile('/usr/local/bin/engine-synthesis',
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
			signed_ok = substrate.verify_signed_update(substrate.UpdateManifest{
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
	gate := substrate.evaluate_build_gates(0, 0, 39, 16384)
	println('{"systemd_len":${systemd.len},"dockerfile_len":${dockerfile.len},"nix_len":${nix_flake.len},"apparmor_len":${apparmor.len},"signed_ok":${signed_ok},"sign_status":"${sign_status}","gates_passed":${gate.passed}}')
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
	logit_rep := substrate.compare_cross_engine_logits(lhs, rhs, 1e-3, 1e-3)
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
	start_server(mut cfg_store, mut pt) or {
		eprintln('[engine-synthesis] start_server failed: ${err}')
		exit(1)
	}
}
