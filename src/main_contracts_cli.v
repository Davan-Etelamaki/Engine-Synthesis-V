// CLI and doctor preflight integration for src/contracts validation helpers:
// canonical JSON, structural JSON diff, JSONL smoke replay, release revision +
// pinned publisher key verification, telemetry schema validation, and doctor
// PreflightRegistry checks.
module main

import config
import contracts
import os
import strconv
import sys.telemetry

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
