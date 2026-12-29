// CLI and doctor preflight integration for src/contracts validation helpers:
// canonical JSON, structural JSON diff, JSONL smoke replay, release revision +
// pinned publisher key verification, telemetry schema validation, and doctor
// PreflightRegistry checks.
module main

import config
import contracts
import cuda
import loader.runtime
import math
import model.adapters
import model.qwen4.infra
import os
import strconv
import sys
import sys.telemetry
import tokenizer

const contracts_cli_max_file_bytes = u64(16 * 1024 * 1024)

fn read_contract_file_bounded(path string) !string {
	if path.trim_space().len == 0 {
		return error('empty file path')
	}
	if os.is_link(path) {
		return error('refusing symlink input: ${path}')
	}
	if !os.is_file(path) {
		return error('file not found: ${path}')
	}
	sz := os.file_size(path)
	if sz > contracts_cli_max_file_bytes {
		return error('file size ${sz} exceeds cap ${contracts_cli_max_file_bytes}: ${path}')
	}
	return os.read_file(path)
}

fn evaluate_doctor_preflight(snap &config.RuntimeConfig, doc &telemetry.DoctorReport) !contracts.PreflightReport {
	mut reg := contracts.new_preflight_registry()
	cfg_copy := *snap
	reg.register('runtime_config', fn [cfg_copy] () contracts.PreflightCheckResult {
		config.validate_config(cfg_copy) or {
			return contracts.PreflightCheckResult{
				name:   'runtime_config'
				status: .fail
				detail: err.msg()
			}
		}
		return contracts.PreflightCheckResult{
			name:   'runtime_config'
			status: .pass
			detail: 'valid'
		}
	})!
	for chk in doc.checks {
		c_name := chk.name
		c_status := match chk.status {
			'PASS' { contracts.PreflightStatus.pass }
			'WARN' { contracts.PreflightStatus.warn }
			else { contracts.PreflightStatus.fail }
		}
		c_detail := chk.detail
		reg.register(c_name, fn [c_name, c_status, c_detail] () contracts.PreflightCheckResult {
			return contracts.PreflightCheckResult{
				name:   c_name
				status: c_status
				detail: c_detail
			}
		})!
	}
	return reg.run_all()
}

fn verify_release_revision_cli(prev_raw string, next_raw string, pin_hex string, cand_hex string) !string {
	prev_i := strconv.parse_int(prev_raw.trim_space(), 10, 64) or {
		return error('invalid previous revision integer: ${prev_raw}')
	}
	next_i := strconv.parse_int(next_raw.trim_space(), 10, 64) or {
		return error('invalid next revision integer: ${next_raw}')
	}
	prev_rev := contracts.new_release_revision(prev_i)!
	next_rev := contracts.new_release_revision(next_i)!
	next_rev.must_advance_from(prev_rev)!
	pin := contracts.parse_pinned_pubkey_hex(pin_hex)!
	contracts.verify_publisher_pubkey_pin(&pin, cand_hex)!
	return '[release-rev] ok=true prev=${prev_rev.value} next=${next_rev.value} pin_prefix=${pin.hex[..8]}'
}

fn validate_telemetry_file_cli(path string) !string {
	raw := read_contract_file_bounded(path)!
	contracts.validate_canonical_telemetry_json(raw)!
	return '[telemetry-schema] ok=true path=${path}'
}

fn canonicalize_json_file_cli(path string) !string {
	raw := read_contract_file_bounded(path)!
	return contracts.canonicalize_json(raw)!
}

fn structural_json_diff_files_cli(expected_path string, actual_path string) !(bool, string) {
	exp_raw := read_contract_file_bounded(expected_path)!
	act_raw := read_contract_file_bounded(actual_path)!
	diff := contracts.structural_json_diff(exp_raw, act_raw)!
	if diff.equal {
		return true, '[json-diff] equal=true'
	}
	return false, '[json-diff] equal=false diffs=${diff.diffs.join(',')}'
}

fn replay_smoke_file_cli(path string, iters_raw string, term string) !string {
	expected_iters := strconv.atoi(iters_raw.trim_space()) or {
		return error('invalid expected_iterations integer: ${iters_raw}')
	}
	raw := read_contract_file_bounded(path)!
	res := contracts.replay_smoke_jsonl(raw, contracts.SmokeExpectation{
		expected_iterations:  expected_iters
		expected_termination: term
	})!
	return '[smoke-replay] ok=true iterations=${res.iterations} termination=${res.termination}'
}

fn maybe_run_contracts_cli(args []string) bool {
	if args.len == 0 {
		return false
	}
	match args[0] {
		'--json-canon' {
			if args.len < 2 {
				eprintln('usage: engine-synthesis --json-canon <file.json>')
				exit(2)
			}
			out := canonicalize_json_file_cli(args[1]) or {
				eprintln('[engine-synthesis] --json-canon error: ${err}')
				exit(1)
			}
			println(out)
			return true
		}
		'--json-diff' {
			if args.len < 3 {
				eprintln('usage: engine-synthesis --json-diff <expected.json> <actual.json>')
				exit(2)
			}
			eq, line := structural_json_diff_files_cli(args[1], args[2]) or {
				eprintln('[engine-synthesis] --json-diff error: ${err}')
				exit(1)
			}
			println(line)
			if !eq {
				exit(1)
			}
			return true
		}
		'--replay-smoke' {
			if args.len < 4 {
				eprintln('usage: engine-synthesis --replay-smoke <trace.jsonl> <expected_iters> <expected_termination>')
				exit(2)
			}
			line := replay_smoke_file_cli(args[1], args[2], args[3]) or {
				eprintln('[engine-synthesis] --replay-smoke error: ${err}')
				exit(1)
			}
			println(line)
			return true
		}
		'--verify-release-rev' {
			if args.len < 5 {
				eprintln('usage: engine-synthesis --verify-release-rev <prev_rev> <next_rev> <pinned_pubkey_hex> <candidate_pubkey_hex>')
				exit(2)
			}
			line := verify_release_revision_cli(args[1], args[2], args[3], args[4]) or {
				eprintln('[engine-synthesis] --verify-release-rev error: ${err}')
				exit(1)
			}
			println(line)
			return true
		}
		'--validate-telemetry' {
			if args.len < 2 {
				eprintln('usage: engine-synthesis --validate-telemetry <payload.json>')
				exit(2)
			}
			line := validate_telemetry_file_cli(args[1]) or {
				eprintln('[engine-synthesis] --validate-telemetry error: ${err}')
				exit(1)
			}
			println(line)
			return true
		}
		else {
			return false
		}
	}
}

fn read_abl_prompts(path string) ![]string {
	if !os.is_file(path) {
		return error('prompt file not found: ${path}')
	}
	txt := os.read_file(path)!
	mut out := []string{}
	for line in txt.split_into_lines() {
		v := line.trim_space()
		if v.len > 0 {
			out << v
		}
	}
	if out.len == 0 {
		return error('prompt file is empty: ${path}')
	}
	return out
}

fn build_serve_bootstrap_opts(log_format string, log_level string, img_enabled bool, img_only bool, img_audio_ready bool, img_models_dir string, img_te_dir string, img_lora_dir string, img_emb_dir string, img_cn_dir string, img_lora_mb int, img_cn_mb int, img_vram_mb int, allowed_model_roots string, pa_url string, pa_model string, pa_key string, pa_allow_net string, pa_allow_private bool) &ServeBootstrapOptions {
	return &ServeBootstrapOptions{
		log_format:          log_format
		log_level:           log_level
		img_enabled:         img_enabled
		img_only:            img_only
		img_audio_ready:     img_audio_ready
		img_models_dir:      img_models_dir
		img_te_dir:          img_te_dir
		img_lora_dir:        img_lora_dir
		img_emb_dir:         img_emb_dir
		img_cn_dir:          img_cn_dir
		img_lora_mb:         img_lora_mb
		img_cn_mb:           img_cn_mb
		img_vram_mb:         img_vram_mb
		allowed_model_roots: allowed_model_roots
		pa_url:              pa_url
		pa_model:            pa_model
		pa_key:              pa_key
		pa_allow_net:        pa_allow_net
		pa_allow_private:    pa_allow_private
	}
}

fn check_serve_shutdown_resources(have_boot_res_snap bool, boot_res_snap contracts.ResourceSnapshot, assert_res_on_shutdown bool) {
	if !have_boot_res_snap {
		return
	}
	_ = sys.trigger_host_gc_unmap()
	if shut_snap := contracts.capture_resource_snapshot(false) {
		res_limits := contracts.ResourceLimits{
			max_rss_growth_kb: 256 * 1024
			max_thread_growth: 16
			max_fd_growth:     64
		}
		if assert_res_on_shutdown {
			contracts.assert_resource_invariance(boot_res_snap, shut_snap, res_limits,
				'serve_shutdown')
		} else {
			res_delta := contracts.check_resource_invariance(boot_res_snap, shut_snap, res_limits,
				'serve_shutdown') or {
				eprintln('[engine-synthesis] warning: ${err}')
				contracts.compute_resource_delta(boot_res_snap, shut_snap)
			}
			println('[engine-synthesis] shutdown: resource_delta rss_kb=${res_delta.rss_growth_kb} threads=${res_delta.thread_growth} fds=${res_delta.fd_growth}')
		}
	} else {
		eprintln('[engine-synthesis] warning: shutdown resource snapshot unavailable: ${err}')
	}
}

fn validate_backend_cli(req &infra.BackendStartupRequest) {
	dec := infra.validate_backend_startup_with_env(*req, telemetry.probe_host_ram_gib(),
		build_host_gpu_env_probe()) or {
		eprintln('[engine-synthesis] backend configuration error: ${err}')
		exit(2)
	}
	println('[backend] selected=${dec.selected.backend} vendor=${dec.selected.vendor} arch=${dec.selected.arch_tag} detected=${dec.detected.len} vulkan_smem=${dec.vulkan_checked} seismic=${dec.seismic_checked} nvrtc_flags=${dec.nvrtc_flags.len} peer_staged=${dec.peer_plan.requires_host_staging} uma_guard=${dec.uma_checked}')
}

// run_abliterate_mode runs real forward passes over positive/negative prompt
// files, captures live layer activations, computes a Fisher-LDA direction, and
// writes an orthogonalized weight safetensors artifact.
fn run_abliterate_mode(snap &config.RuntimeConfig, layer int, pos_path string, neg_path string, out_path string, tensor_name string, strength f32, second_alpha f32, max_samples int) ! {
	if snap.model_dir.len == 0 {
		return error('--abliterate-bake requires --model-dir <path>')
	}
	if pos_path.len == 0 || neg_path.len == 0 {
		return error('--abliterate-bake requires --abl-pos-file and --abl-neg-file')
	}
	if out_path.len == 0 {
		return error('--abliterate-bake requires --abl-out <path>')
	}
	if !cuda.is_cuda_enabled() {
		return error('--abliterate-bake requires a live CUDA runtime for activation capture')
	}
	manifest := runtime.load_model_manifest(snap.model_dir)!
	vram_gib := probe_vram_gib(snap.model_dir, true)
	mut qm := build_qwen4_exp_from_env(*snap, manifest, vram_gib)!
	defer {
		qm.close()
	}
	qm.init_device_arenas(false)!
	qm.load_weights(false)!
	if layer < 0 || layer >= qm.layers.len {
		return error('--abl-layer ${layer} out of range [0, ${qm.layers.len})')
	}
	mut tok := tokenizer.load_bpe_tokenizer(snap.model_dir)!
	pos_prompts := read_abl_prompts(pos_path)!
	neg_prompts := read_abl_prompts(neg_path)!
	eff_max := if max_samples > 0 { max_samples } else { 8 }
	if pos_prompts.len > eff_max || neg_prompts.len > eff_max {
		return error('prompt counts (pos=${pos_prompts.len} neg=${neg_prompts.len}) exceed --abl-max-samples=${eff_max}')
	}
	pos_n := capture_activation_class(mut qm, mut tok, pos_prompts, layer, 1, eff_max)!
	neg_n := capture_activation_class(mut qm, mut tok, neg_prompts, layer, 2, eff_max)!
	dir := qm.steering.calibrate_direction(layer, f32(1e-4), f32(1.0), second_alpha)!
	mut norm := f64(0.0)
	for v in dir.primary_dir {
		norm += f64(v) * f64(v)
	}
	norm = math.sqrt(norm)
	mut tname := tensor_name.trim_space()
	if tname.len == 0 {
		for cand in [
			'model.layers.${layer}.self_attn.o_proj.weight',
			'model.language_model.layers.${layer}.self_attn.o_proj.weight',
			'model.layers.${layer}.linear_attn.out_proj.weight',
			'model.language_model.layers.${layer}.linear_attn.out_proj.weight',
		] {
			if _ := manifest.find_tensor(cand) {
				tname = cand
				break
			}
		}
	}
	if tname.len == 0 {
		return error('no abliteration target weight tensor found for layer ${layer}; pass --abl-tensor <name>')
	}
	rep := adapters.bake_safetensors_tensor(snap.model_dir, tname, dir.primary_dir, strength, out_path)!
	println('[abliterate] layer=${layer} pos=${pos_n} neg=${neg_n} dir_dim=${dir.primary_dir.len} dir_norm=${norm:.4f} strength=${strength} tensor=${rep.tensor_name} rows=${rep.rows} cols=${rep.cols} residual=${rep.max_direction_residual} out=${rep.out_path}')
}

fn clamp_startup_sysmem_budgets(kv_mb int, rec_mb int, mm_mb int, allocatable_bytes u64) (int, int, int, bool) {
	k := if kv_mb > 0 { kv_mb } else { 0 }
	r := if rec_mb > 0 { rec_mb } else { 0 }
	m := if mm_mb > 0 { mm_mb } else { 0 }
	total := i64(k) + i64(r) + i64(m)
	if total <= 0 {
		return k, r, m, false
	}
	allowed_mb := i64(allocatable_bytes / (1024 * 1024))
	if total <= allowed_mb {
		return k, r, m, false
	}
	if allowed_mb <= 0 {
		return 0, 0, 0, true
	}
	new_k := int((i64(k) * allowed_mb) / total)
	new_r := int((i64(r) * allowed_mb) / total)
	new_m := int((i64(m) * allowed_mb) / total)
	return new_k, new_r, new_m, true
}
