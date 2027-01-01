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
import server.protocols.openai as srv_openai
import tokenizer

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
			rep_json, ok := run_cli_bench_suite(args[1..])
			println(rep_json)
			if !ok {
				exit(1)
			}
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

fn cli_is_finite_f64(v f64) bool {
	return !math.is_nan(v) && !math.is_inf(v, 0)
}

fn cli_json_any_to_f64(v json2.Any) !f64 {
	num := match v {
		f64 { v }
		f32 { f64(v) }
		i64 { f64(v) }
		int { f64(v) }
		i32 { f64(v) }
		i16 { f64(v) }
		i8 { f64(v) }
		u64 { f64(v) }
		u32 { f64(v) }
		u16 { f64(v) }
		u8 { f64(v) }
		else { return error('non-numeric float vector entry') }
	}
	if !cli_is_finite_f64(num) {
		return error('non-finite float entry')
	}
	return num
}

fn cli_json_any_to_int(v json2.Any) !int {
	val := match v {
		int {
			v
		}
		i32 {
			int(v)
		}
		i16 {
			int(v)
		}
		i8 {
			int(v)
		}
		i64 {
			if v < i64(-2147483648) || v > i64(2147483647) {
				return error('int out of range')
			}
			int(v)
		}
		u64 {
			if v > u64(2147483647) {
				return error('int out of range')
			}
			int(v)
		}
		u32 {
			if v > u32(2147483647) {
				return error('int out of range')
			}
			int(v)
		}
		u16 {
			int(v)
		}
		u8 {
			int(v)
		}
		else {
			return error('non-integer entry')
		}
	}
	return val
}

fn cli_json_any_to_u64(v json2.Any) !u64 {
	val := match v {
		u64 {
			v
		}
		u32 {
			u64(v)
		}
		u16 {
			u64(v)
		}
		u8 {
			u64(v)
		}
		i64 {
			if v < 0 {
				return error('negative frequency entry')
			}
			u64(v)
		}
		int {
			if v < 0 {
				return error('negative frequency entry')
			}
			u64(v)
		}
		i32 {
			if v < 0 {
				return error('negative frequency entry')
			}
			u64(v)
		}
		i16 {
			if v < 0 {
				return error('negative frequency entry')
			}
			u64(v)
		}
		i8 {
			if v < 0 {
				return error('negative frequency entry')
			}
			u64(v)
		}
		else {
			return error('non-integer frequency entry')
		}
	}
	return val
}

fn cli_require_obj(raw string) !map[string]json2.Any {
	if raw.trim_space().len == 0 {
		return error('empty json object')
	}
	root := json2.decode[json2.Any](raw)!
	obj := match root {
		map[string]json2.Any { root }
		else { return error('expected json object') }
	}
	return obj
}

fn cli_req_f64(obj map[string]json2.Any, key string) !f64 {
	v := obj[key] or { return error('missing key ${key}') }
	return cli_json_any_to_f64(v)
}

fn cli_req_int(obj map[string]json2.Any, key string) !int {
	v := obj[key] or { return error('missing key ${key}') }
	return cli_json_any_to_int(v)
}

fn cli_req_string(obj map[string]json2.Any, key string) !string {
	v := obj[key] or { return error('missing key ${key}') }
	s := match v {
		string { v }
		else { return error('non-string key ${key}') }
	}
	return s
}

fn cli_to_f64_vec_any(v json2.Any) ![]f64 {
	arr := match v {
		[]json2.Any { v }
		else { return error('expected float array') }
	}
	if arr.len == 0 {
		return error('empty float vector')
	}
	mut out := []f64{cap: arr.len}
	for item in arr {
		out << cli_json_any_to_f64(item)!
	}
	return out
}

fn cli_to_f32_vec_any(v json2.Any) ![]f32 {
	vals := cli_to_f64_vec_any(v)!
	mut out := []f32{cap: vals.len}
	for num in vals {
		fv := f32(num)
		if !cli_is_finite_f64(f64(fv)) {
			return error('float32 overflow entry')
		}
		out << fv
	}
	return out
}

fn cli_to_f32_matrix_any(v json2.Any) ![][]f32 {
	rows := match v {
		[]json2.Any { v }
		else { return error('expected activation matrix array') }
	}
	if rows.len == 0 {
		return error('empty activation matrix')
	}
	mut out := [][]f32{cap: rows.len}
	for row in rows {
		out << cli_to_f32_vec_any(row)!
	}
	return out
}

fn cli_to_string_vec_any(v json2.Any) ![]string {
	arr := match v {
		[]json2.Any { v }
		else { return error('expected string array') }
	}
	if arr.len == 0 {
		return error('empty string array')
	}
	mut out := []string{cap: arr.len}
	for item in arr {
		s := match item {
			string { item }
			else { return error('non-string array entry') }
		}
		out << s
	}
	return out
}

fn cli_decode_mrig_rounds_any(v json2.Any) ![]MrigRound {
	arr := match v {
		[]json2.Any { v }
		else { return error('expected rounds array') }
	}
	if arr.len == 0 {
		return error('empty rounds array')
	}
	mut out := []MrigRound{cap: arr.len}
	for item in arr {
		robj := match item {
			map[string]json2.Any { item }
			else { return error('round entry must be object') }
		}
		round_idx := cli_req_int(robj, 'round_idx')!
		arm := cli_req_string(robj, 'arm')!
		tps := cli_req_f64(robj, 'tps')!
		start_temp_c := cli_req_int(robj, 'start_temp_c')!
		end_temp_c := cli_req_int(robj, 'end_temp_c')!
		if arm != 'A' && arm != 'B' {
			return error('invalid round arm')
		}
		out << MrigRound{
			round_idx:    round_idx
			arm:          arm
			tps:          tps
			start_temp_c: start_temp_c
			end_temp_c:   end_temp_c
		}
	}
	return out
}

fn run_cli_bench_suite(rest []string) (string, bool) {
	if rest.len < 1 {
		return '{"ok":false,"error":"missing_bench_input_path"}', false
	}
	if rest.len > 2 {
		return '{"ok":false,"error":"too_many_args"}', false
	}
	raw := os.read_file(rest[0]) or {
		return '{"ok":false,"error":"read_bench_input_failed"}', false
	}
	obj := cli_require_obj(raw) or {
		return '{"ok":false,"error":"invalid_bench_input_json"}', false
	}
	rounds_any := obj['rounds'] or {
		return '{"ok":false,"error":"missing_rounds"}', false
	}
	rounds := cli_decode_mrig_rounds_any(rounds_any) or {
		return '{"ok":false,"error":"invalid_rounds"}', false
	}
	solo_itl_ms := cli_req_f64(obj, 'solo_itl_ms') or {
		return '{"ok":false,"error":"invalid_interference_inputs"}', false
	}
	loaded_itl_ms := cli_req_f64(obj, 'loaded_itl_ms') or {
		return '{"ok":false,"error":"invalid_interference_inputs"}', false
	}
	max_allowed_ratio := cli_req_f64(obj, 'max_allowed_ratio') or {
		return '{"ok":false,"error":"invalid_interference_inputs"}', false
	}
	if solo_itl_ms <= 0.0 || loaded_itl_ms <= 0.0 || max_allowed_ratio < 1.0 {
		return '{"ok":false,"error":"invalid_interference_inputs"}', false
	}
	resp_any := obj['responses'] or {
		return '{"ok":false,"error":"missing_responses"}', false
	}
	responses := cli_to_string_vec_any(resp_any) or {
		return '{"ok":false,"error":"invalid_responses"}', false
	}
	ledger_path := if rest.len >= 2 {
		rest[1].trim_space()
	} else {
		(cli_req_string(obj, 'ledger_path') or {
			return '{"ok":false,"error":"missing_ledger_path"}', false
		}).trim_space()
	}
	if ledger_path.len == 0 {
		return '{"ok":false,"error":"missing_ledger_path"}', false
	}
	ledger_cnt := count_ledger_entries(ledger_path) or {
		return '{"ok":false,"error":"read_ledger_failed"}', false
	}
	sched := build_abba_schedule(rounds.len)
	mrig := evaluate_mrig_ab(rounds, ThermalGateConfig{})
	interf := evaluate_serving_interference(solo_itl_ms, loaded_itl_ms, max_allowed_ratio)
	refusal := evaluate_refusal_corpus(responses)
	ok := mrig.valid && interf.passed
	return '{"ok":${ok},"abba_rounds":${sched.len},"mrig_passed":${mrig.valid},"interference_passed":${interf.passed},"ledger_entries":${ledger_cnt},"refusal_rate":${refusal.refusal_rate:.4f}}', ok
}

fn cli_decode_f64_vec(raw string) ![]f64 {
	if raw.trim_space().len == 0 {
		return error('empty float vector')
	}
	arr := json2.decode[[]json2.Any](raw)!
	if arr.len == 0 {
		return error('empty float vector')
	}
	mut out := []f64{cap: arr.len}
	for v in arr {
		out << cli_json_any_to_f64(v)!
	}
	return out
}

fn cli_decode_f32_vec(raw string) ![]f32 {
	vals := cli_decode_f64_vec(raw)!
	mut out := []f32{cap: vals.len}
	for num in vals {
		fv := f32(num)
		if !cli_is_finite_f64(f64(fv)) {
			return error('float32 overflow entry')
		}
		out << fv
	}
	return out
}

fn cli_decode_u64_vec(raw string) ![]u64 {
	if raw.trim_space().len == 0 {
		return error('empty uint64 vector')
	}
	arr := json2.decode[[]json2.Any](raw)!
	if arr.len == 0 {
		return error('empty uint64 vector')
	}
	mut out := []u64{cap: arr.len}
	for v in arr {
		out << cli_json_any_to_u64(v)!
	}
	return out
}

fn run_cli_oracle_check(rest []string) (string, bool) {
	ln2 := math.log(2.0)
	ln4 := math.log(4.0)
	// Independent negative controls verifying logit parity catches real defects.
	kl_analytic := compare_cross_engine_logits([ln4, ln2, ln2], [ln2, ln2, ln4], 10.0, 10.0)
	kl_analytic_ok := math.abs(kl_analytic.kl_fwd - 0.25 * ln2) < 1e-12 && !kl_analytic.top1_match
		&& !kl_analytic.passed && kl_analytic.reason == 'top1_mismatch'
	shift_rep := compare_cross_engine_logits([2.0, 1.0, 0.0], [5.0, 4.0, 3.0], 1e-3, 1e-3)
	shift_ok := shift_rep.top1_match && shift_rep.kl_fwd < 1e-12 && !shift_rep.passed
		&& shift_rep.reason == 'max_abs_err_exceeded'
	nan_rep := compare_cross_engine_logits([1.0, 2.0, 0.5], [1.0, math.nan(), 0.5], 1e-3, 1e-3)
	pinf_rep := compare_cross_engine_logits([1.0, 2.0, 0.5], [1.0, math.inf(1), 0.5], 1e-3, 1e-3)
	ninf_rep := compare_cross_engine_logits([1.0, 2.0, 0.5], [1.0, math.inf(-1), 0.5], 1e-3, 1e-3)
	kl_exceed_rep := compare_cross_engine_logits([ln4, ln2, ln2], [ln4 - 0.5, ln2, ln2], 1.0, 1e-4)
	dim_rep := compare_cross_engine_logits([1.0, 2.0], [1.0, 2.0, 0.5], 1e-3, 1e-3)
	logit_neg_ok := kl_analytic_ok && shift_ok && !nan_rep.passed
		&& nan_rep.reason == 'non_finite_logit' && !pinf_rep.passed
		&& pinf_rep.reason == 'non_finite_logit' && !ninf_rep.passed
		&& ninf_rep.reason == 'non_finite_logit' && !kl_exceed_rep.passed
		&& kl_exceed_rep.reason == 'kl_exceeded' && !dim_rep.passed
		&& dim_rep.reason == 'dimension_mismatch'
	mut mode := 'self_oracle'
	mut logit_ok := false
	if rest.len == 1 {
		return '{"ok":false,"error":"missing_rhs_path"}', false
	}
	if rest.len > 2 {
		return '{"ok":false,"error":"too_many_args"}', false
	}
	if rest.len == 2 {
		mode = 'file_pair'
		lhs := cli_decode_f64_vec(os.read_file(rest[0]) or {
			return '{"ok":false,"error":"read_lhs_failed"}', false
		}) or {
			return '{"ok":false,"error":"invalid_lhs_json"}', false
		}
		rhs := cli_decode_f64_vec(os.read_file(rest[1]) or {
			return '{"ok":false,"error":"read_rhs_failed"}', false
		}) or {
			return '{"ok":false,"error":"invalid_rhs_json"}', false
		}
		file_rep := compare_cross_engine_logits(lhs, rhs, 1e-3, 1e-3)
		logit_ok = file_rep.passed && logit_neg_ok
	} else {
		pos_rep := compare_cross_engine_logits([2.0, 1.0, 0.0], [2.0002, 1.0001, -0.0001], 1e-3,
			1e-3)
		logit_ok = pos_rep.passed && pos_rep.max_abs_err > 1e-5 && logit_neg_ok
	}
	// Production chat template renderer vs independent ChatML specification + single-byte mutation check.
	rendered := tokenizer.render_chat_prompt([
		tokenizer.ChatMessage{
			role:    'user'
			content: 'hi'
		},
	], [], false, false, '')
	expected_tmpl := '<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'
	tmpl_pos := check_chat_template_parity(expected_tmpl, rendered)
	tmpl_neg := check_chat_template_parity(expected_tmpl, rendered.replace_once('hi', 'ho'))
	tmpl_diff_ok := if hi_idx := expected_tmpl.index('hi') {
		tmpl_neg.first_diff_byte == hi_idx + 1
	} else {
		false
	}
	tmpl_ok := tmpl_pos.exact_match && !tmpl_neg.exact_match && tmpl_diff_ok
	// Production model catalog serializer vs API contract schema + negative controls.
	oracle_cfg := config.RuntimeConfig{
		served_name: 'oracle-test-model'
		max_seq_len: 8192
	}
	catalog_json := srv_openai.system_one_models_catalog_json_with_vision(&oracle_cfg, false)
	api_spec := ContractSchemaSpec{
		route:          '/api/system-one/config'
		expected_code:  200
		required_keys:  ['name', 'displayName', 'capabilities', 'limits', 'maxContextTokens']
		forbidden_keys: ['api_key', 'secret', 'password']
	}
	c_pos := verify_api_contract(api_spec, 200, catalog_json)
	c_miss := verify_api_contract(api_spec, 200, '{"name":"only_name"}')
	catalog_shape_ok := catalog_json.ends_with('}]')
	leaked_json := if catalog_shape_ok {
		catalog_json[..catalog_json.len - 2] + ',"secret":"leak"}]'
	} else {
		''
	}
	c_leak := verify_api_contract(api_spec, 200, leaked_json)
	c_stat := verify_api_contract(api_spec, 500, catalog_json)
	contract_ok := catalog_shape_ok && c_pos.passed && catalog_json.contains('"oracle-test-model"')
		&& catalog_json.contains('8192') && !c_miss.passed
		&& c_miss.missing == ['displayName', 'capabilities', 'limits', 'maxContextTokens']
		&& !c_leak.passed && c_leak.leaked == ['secret'] && !c_stat.passed && !c_stat.status_ok
	// Budget & forgetting boundary checks (positive, exceeded, and invalid inputs).
	quant_ok := check_quant_ablation_budget(5.0, 5.08, 2.0)
		&& !check_quant_ablation_budget(5.0, 5.11, 2.0)
		&& !check_quant_ablation_budget(0.0, 1.0, 2.0)
		&& !check_quant_ablation_budget(5.0, 5.0, -0.1)
	lora_ok := check_lora_forgetting(75.0, 74.25, 1.0)
		&& !check_lora_forgetting(75.0, 73.75, 1.0)
		&& !check_lora_forgetting(-1.0, 0.0, 1.0)
		&& !check_lora_forgetting(75.0, 75.0, -0.5)
	// Speculative sampling equivalence with distinct proposal q != p where p > q on
	// multiple tokens (so Dirac-residual collapse at argmax_p strictly biases output),
	// distinct seeds, orthogonal analytical TVD/JSD ground truths, and sabotage negative control.
	p_dist := [0.35, 0.25, 0.18, 0.12, 0.06, 0.04]
	q_dist := [0.15, 0.40, 0.10, 0.20, 0.10, 0.05]
	direct := simulate_direct_sample(p_dist, u64(0x13579bdf), 20000)
	levi_ok := simulate_leviathan_sample(p_dist, q_dist, u64(0x2468ace0), 20000, false)
	levi_bad := simulate_leviathan_sample(p_dist, q_dist, u64(0x2468ace0), 20000, true)
	spec_pos := evaluate_spec_dist_gate(direct, levi_ok, 0.025, 3.5)
	spec_neg := evaluate_spec_dist_gate(direct, levi_bad, 0.025, 3.5)
	tvd_orth := tvd_distance([1.0, 0.0], [0.0, 1.0])
	jsd_orth := jsd_divergence([1.0, 0.0], [0.0, 1.0])
	spec_dist_ok := spec_pos.passed && !spec_neg.passed
		&& math.abs(tvd_orth - 1.0) < 1e-12 && math.abs(jsd_orth - ln2) < 1e-12
	// Mixed regrade accounting + empty-suite rejection.
	mixed_items := [
		TaskRegradeItem{ task_id: 't1', suite: 'oracle', baseline_ok: true, candidate_ok: true },
		TaskRegradeItem{ task_id: 't2', suite: 'oracle', baseline_ok: true, candidate_ok: false },
		TaskRegradeItem{ task_id: 't3', suite: 'oracle', baseline_ok: false, candidate_ok: true },
		TaskRegradeItem{ task_id: 't4', suite: 'oracle', baseline_ok: false, candidate_ok: false },
	]
	rg_strict := evaluate_regrade_suite('oracle_mixed', mixed_items, 0)
	rg_allow := evaluate_regrade_suite('oracle_mixed', mixed_items, 1)
	rg_empty := evaluate_regrade_suite('oracle_empty', [], 0)
	regrade_ok := !rg_strict.gate_passed && rg_strict.regressions == 1
		&& rg_strict.improvements == 1 && math.abs(rg_strict.pass_rate_pct - 50.0) < 1e-9
		&& rg_allow.gate_passed && !rg_empty.gate_passed
	// UI manifest validation positive + negative controls.
	ui_pos := validate_ui_test_manifest([
		PlaywrightScenario{
			name:               'admin_edit_surface'
			route:              '/admin'
			selectors:          ['#img_ai_edit_input']
			allow_external_net: false
		},
	])
	ui_empty := validate_ui_test_manifest([])
	ui_route := validate_ui_test_manifest([
		PlaywrightScenario{ name: 'bad_route', route: 'http://example.invalid/admin', selectors: ['#a'] },
	])
	ui_sel := validate_ui_test_manifest([
		PlaywrightScenario{ name: 'no_sel', route: '/admin', selectors: [] },
	])
	ui_net := validate_ui_test_manifest([
		PlaywrightScenario{ name: 'net_leak', route: '/admin', selectors: ['#a'], allow_external_net: true },
	])
	ui_ok := ui_pos.valid && !ui_empty.valid && !ui_route.valid && !ui_sel.valid && !ui_net.valid
	all_ok := logit_ok && tmpl_ok && contract_ok && quant_ok && lora_ok && spec_dist_ok
		&& regrade_ok && ui_ok
	return '{"ok":${all_ok},"mode":"${mode}","logit_ok":${logit_ok},"logit_neg_ok":${logit_neg_ok},"tmpl_ok":${tmpl_ok},"contract_ok":${contract_ok},"quant_ok":${quant_ok},"lora_ok":${lora_ok},"spec_dist_ok":${spec_dist_ok},"regrade_ok":${regrade_ok},"ui_manifest_ok":${ui_ok}}', all_ok
}

fn run_cli_calibrate_offline(rest []string) (string, bool) {
	if rest.len < 4 {
		return '{"ok":false,"error":"missing_calibrate_input_paths"}', false
	}
	if rest.len > 4 {
		return '{"ok":false,"error":"too_many_args"}', false
	}
	p_vec := cli_decode_f32_vec(os.read_file(rest[0]) or {
		return '{"ok":false,"error":"read_p_failed"}', false
	}) or {
		return '{"ok":false,"error":"invalid_p_json"}', false
	}
	q_vec := cli_decode_f32_vec(os.read_file(rest[1]) or {
		return '{"ok":false,"error":"read_q_failed"}', false
	}) or {
		return '{"ok":false,"error":"invalid_q_json"}', false
	}
	freqs := cli_decode_u64_vec(os.read_file(rest[2]) or {
		return '{"ok":false,"error":"read_freqs_failed"}', false
	}) or {
		return '{"ok":false,"error":"invalid_freqs_json"}', false
	}
	cal_obj := cli_require_obj(os.read_file(rest[3]) or {
		return '{"ok":false,"error":"read_cal_input_failed"}', false
	}) or {
		return '{"ok":false,"error":"invalid_cal_input_json"}', false
	}
	dim := cli_req_int(cal_obj, 'dim') or {
		return '{"ok":false,"error":"invalid_calibrate_hessian"}', false
	}
	damp := cli_req_f64(cal_obj, 'damp_percent') or {
		return '{"ok":false,"error":"invalid_calibrate_hessian"}', false
	}
	group_size := cli_req_int(cal_obj, 'group_size') or {
		return '{"ok":false,"error":"invalid_calibrate_hessian"}', false
	}
	if dim <= 0 || damp <= 0.0 || group_size <= 0 {
		return '{"ok":false,"error":"invalid_calibrate_hessian"}', false
	}
	acts_any := cal_obj['activations'] or {
		return '{"ok":false,"error":"missing_activations"}', false
	}
	acts := cli_to_f32_matrix_any(acts_any) or {
		return '{"ok":false,"error":"invalid_calibrate_hessian"}', false
	}
	weights_any := cal_obj['weights'] or {
		return '{"ok":false,"error":"missing_weights"}', false
	}
	weights := cli_to_f32_vec_any(weights_any) or {
		return '{"ok":false,"error":"invalid_weights"}', false
	}
	if weights.len != dim {
		return '{"ok":false,"error":"weights_dim_mismatch"}', false
	}
	kl := draft.compute_kl_divergence(p_vec, q_vec) or {
		return '{"ok":false,"error":"kl_divergence_failed"}', false
	}
	mut cal := draft.new_tp_hessian_calibrator(dim, 1, damp) or {
		return '{"ok":false,"error":"hessian_calibrator_init_failed"}', false
	}
	cal.accumulate_rank_activations(0, acts) or {
		return '{"ok":false,"error":"accumulate_rank_activations_failed"}', false
	}
	h := cal.finalize_damped_hessian() or {
		return '{"ok":false,"error":"finalize_damped_hessian_failed"}', false
	}
	h_len := h.len
	if h_len != dim {
		return '{"ok":false,"error":"hessian_dim_mismatch"}', false
	}
	mut diag := []f64{len: dim}
	for i := 0; i < dim; i++ {
		if h[i].len != dim {
			return '{"ok":false,"error":"hessian_dim_mismatch"}', false
		}
		diag[i] = h[i][i]
	}
	qres := draft.gptq_w4_quantize_row(weights, diag, group_size) or {
		return '{"ok":false,"error":"gptq_w4_quantize_row_failed"}', false
	}
	q_len := qres.q_weights.len
	if q_len != dim {
		return '{"ok":false,"error":"gptq_dim_mismatch"}', false
	}
	target_v := if freqs.len > 2 { freqs.len / 2 } else { 1 }
	pmap := draft.build_mtp_vocab_prune_map(freqs, draft.MtpVocabPruneConfig{
		full_vocab_size:    freqs.len
		target_vocab_size:  target_v
		pinned_special_ids: [0]
	}) or {
		return '{"ok":false,"error":"prune_map_failed"}', false
	}
	ok := cli_is_finite_f64(kl) && h_len == dim && q_len == dim && pmap.target_vocab_size > 0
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
	if rest.len < 1 {
		return '{"ok":false,"error":"missing_sensitivity_input_path"}', false
	}
	if rest.len > 1 {
		return '{"ok":false,"error":"too_many_args"}', false
	}
	obj := cli_require_obj(os.read_file(rest[0]) or {
		return '{"ok":false,"error":"read_sensitivity_input_failed"}', false
	}) or {
		return '{"ok":false,"error":"invalid_sensitivity_input_json"}', false
	}
	i_e := cli_to_f64_vec_any(obj['i_e'] or {
		return '{"ok":false,"error":"invalid_sensitivity_input"}', false
	}) or {
		return '{"ok":false,"error":"invalid_sensitivity_input"}', false
	}
	i_layer := cli_to_f64_vec_any(obj['i_layer'] or {
		return '{"ok":false,"error":"invalid_sensitivity_input"}', false
	}) or {
		return '{"ok":false,"error":"invalid_sensitivity_input"}', false
	}
	n_e := cli_req_f64(obj, 'n_e') or {
		return '{"ok":false,"error":"invalid_sensitivity_input"}', false
	}
	n_bar := cli_req_f64(obj, 'n_bar') or {
		return '{"ok":false,"error":"invalid_sensitivity_input"}', false
	}
	lambda := cli_req_f64(obj, 'lambda') or {
		return '{"ok":false,"error":"invalid_sensitivity_input"}', false
	}
	weights := cli_to_f32_vec_any(obj['weights'] or {
		return '{"ok":false,"error":"invalid_sensitivity_input"}', false
	}) or {
		return '{"ok":false,"error":"invalid_sensitivity_input"}', false
	}
	imatrix := cli_to_f64_vec_any(obj['imatrix'] or {
		return '{"ok":false,"error":"invalid_sensitivity_input"}', false
	}) or {
		return '{"ok":false,"error":"invalid_sensitivity_input"}', false
	}
	qmax := cli_req_int(obj, 'qmax') or {
		return '{"ok":false,"error":"invalid_sensitivity_input"}', false
	}
	sigma_g := cli_req_f64(obj, 'sigma_g') or {
		return '{"ok":false,"error":"invalid_sensitivity_input"}', false
	}
	sigma_u := cli_req_f64(obj, 'sigma_u') or {
		return '{"ok":false,"error":"invalid_sensitivity_input"}', false
	}
	rho := cli_req_f64(obj, 'rho') or {
		return '{"ok":false,"error":"invalid_sensitivity_input"}', false
	}
	down_rms := cli_req_f64(obj, 'down_rms') or {
		return '{"ok":false,"error":"invalid_sensitivity_input"}', false
	}
	mut w := cli_to_f32_vec_any(obj['lora_w'] or {
		return '{"ok":false,"error":"invalid_sensitivity_input"}', false
	}) or {
		return '{"ok":false,"error":"invalid_sensitivity_input"}', false
	}
	lora_b := cli_to_f32_vec_any(obj['lora_b'] or {
		return '{"ok":false,"error":"invalid_sensitivity_input"}', false
	}) or {
		return '{"ok":false,"error":"invalid_sensitivity_input"}', false
	}
	lora_a := cli_to_f32_vec_any(obj['lora_a'] or {
		return '{"ok":false,"error":"invalid_sensitivity_input"}', false
	}) or {
		return '{"ok":false,"error":"invalid_sensitivity_input"}', false
	}
	out_dim := cli_req_int(obj, 'out_dim') or {
		return '{"ok":false,"error":"invalid_sensitivity_input"}', false
	}
	in_dim := cli_req_int(obj, 'in_dim') or {
		return '{"ok":false,"error":"invalid_sensitivity_input"}', false
	}
	rank := cli_req_int(obj, 'rank') or {
		return '{"ok":false,"error":"invalid_sensitivity_input"}', false
	}
	scale := cli_req_f64(obj, 'scale') or {
		return '{"ok":false,"error":"invalid_sensitivity_input"}', false
	}
	if qmax <= 0 || out_dim <= 0 || in_dim <= 0 || rank <= 0 {
		return '{"ok":false,"error":"invalid_sensitivity_input"}', false
	}
	damped := loader_rt.ridge_damped_expert_imatrix(i_e, i_layer, n_e, n_bar, lambda) or {
		return '{"ok":false,"error":"imatrix_failed"}', false
	}
	ref := loader_rt.refine_fp16_scale_coord(weights, imatrix, qmax) or {
		return '{"ok":false,"error":"refine_failed"}', false
	}
	score := loader_rt.analytical_swiglu_moment_score(sigma_g, sigma_u, rho, down_rms) or {
		return '{"ok":false,"error":"swiglu_score_failed"}', false
	}
	loader_rt.apply_lora_delta_fp32_shard(mut w, lora_b, lora_a, out_dim, in_dim, rank, f32(scale)) or {
		return '{"ok":false,"error":"lora_merge_failed"}', false
	}
	ok := damped.len == i_e.len && ref.refined_mse <= ref.rtn_mse
		&& cli_is_finite_f64(score.sensitivity) && w.len > 0 && cli_is_finite_f64(f64(w[0]))
	return '{"ok":${ok},"damped_0":${damped[0]:.6f},"refined_mse":${ref.refined_mse:.6f},"swiglu_sensitivity":${score.sensitivity:.6f},"w0":${w[0]:.6f}}', ok
}
