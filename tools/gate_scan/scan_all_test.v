// Scope: Unit and parity tests for gate_scan single-pass scan-all dispatch,
// --profile-json schema validation, O(E log E) overlap deduplication, and
// UNUSEDIGNORE dead-baseline / stale-inline-ignore positive and negative controls.
module main

import json2
import os

struct ParsedProfileChecker {
	id           string
	files_seen   int
	findings_raw int
	elapsed_ms   f64
	status       string
}

struct ParsedProfileFinding {
	rule       string
	file       string
	line       int
	end_line   int
	severity   string
	checker_id string
	detail     string
}

struct ParsedUnusedIgnore {
	source string
	line   int
	entry  string
	reason string
}

struct ParsedProfileJson {
	repo_root           string
	files_scanned       int
	total_elapsed_ms    f64
	raw_findings        int
	deduped_findings    int
	overlap_removed     int
	unused_ignore_count int
	status              string
	checkers            []ParsedProfileChecker
	findings            []ParsedProfileFinding
	unused_ignores      []ParsedUnusedIgnore
}

fn test_checker_capability_dispatch() {
	caps := scan_all_capabilities()
	mut by_id := map[string]CheckerCapability{}
	for c in caps {
		by_id[c.id] = c
	}
	assert checker_matches_file(by_id['public-hygiene'], 'README.md', classify_file_role('README.md'))
	assert !checker_matches_file(by_id['monoliths'], 'README.md', classify_file_role('README.md'))
	assert checker_matches_file(by_id['monoliths'], 'scripts/run.sh', classify_file_role('scripts/run.sh'))
	assert !checker_matches_file(by_id['safety-lint'], 'scripts/run.sh', classify_file_role('scripts/run.sh'))
	assert checker_matches_file(by_id['safety-lint'], 'kernels/cuda/a.cu', classify_file_role('kernels/cuda/a.cu'))
	assert !checker_matches_file(by_id['arch-health'], 'kernels/cuda/a.cu', classify_file_role('kernels/cuda/a.cu'))
	assert checker_matches_file(by_id['arch-health'], 'src/core/a.v', classify_file_role('src/core/a.v'))
	assert checker_matches_file(by_id['zero-unwired'], 'src/core/a.v', classify_file_role('src/core/a.v'))
}

fn test_overlap_dedup_collapses_same_rule_preserves_distinct_rules() {
	inputs := [
		ScanFinding{ rule: 'R1', file: 'a.v', line: 10, end_line: 15, severity: 'warn', detail: 'w1', checker_id: 'c1' },
		ScanFinding{ rule: 'R1', file: 'a.v', line: 14, end_line: 20, severity: 'error', detail: 'e1', checker_id: 'c1' },
		ScanFinding{ rule: 'R1', file: 'a.v', line: 19, end_line: 25, severity: 'warn', detail: 'w2', checker_id: 'c1' },
		ScanFinding{ rule: 'R2', file: 'a.v', line: 14, end_line: 14, severity: 'error', detail: 'e2', checker_id: 'c2' },
		ScanFinding{ rule: 'R1', file: 'a.v', line: 30, end_line: 32, severity: 'warn', detail: 'w3', checker_id: 'c1' },
	]
	deduped, removed := dedup_overlapping_findings(inputs)
	assert removed == 2, 'expected 2 overlapping findings collapsed, got ${removed}'
	assert deduped.len == 3
	// First R1 merged span [10, 25] keeping highest severity ('error').
	assert deduped[0].rule == 'R1'
	assert deduped[0].line == 10 && deduped[0].end_line == 25
	assert deduped[0].severity == 'error'
	// Second R1 disjoint span [30, 32] preserved.
	assert deduped[1].rule == 'R1' && deduped[1].line == 30
	// Distinct rule R2 on overlapping line 14 preserved.
	assert deduped[2].rule == 'R2' && deduped[2].line == 14
}

fn test_unused_ignore_positive_and_negative_controls() {
	active := [
		ScanFinding{
			rule:       'monolith'
			file:       'src/demo/big.v'
			line:       1600
			end_line:   1600
			severity:   'error'
			detail:     '1600 LOC > max 1500'
			checker_id: 'monoliths'
		},
		ScanFinding{
			rule:       'CUDA_UNSAFE_FREE'
			file:       'kernels/cuda/a.cu'
			line:       10
			end_line:   10
			severity:   'error'
			detail:     'unguarded cudaFree'
			checker_id: 'safety-lint'
		},
	]
	entries := parse_baseline_lines('scripts/test.baseline', [
		'# comment ignored',
		'monolith|src/demo/big.v',
		'monolith|src/demo/fixed.v',
		'CHECK 11|LiveCfg.keep_field',
		'CHECK 11|GhostCfg.removed_field',
		'CHECK 12|src/demo/big.v:keep_field',
		'CHECK 12|src/demo/big.v:gone_field',
	].join('\n'))
	inline_refs := [
		InlineIgnoreRef{ file: 'kernels/cuda/a.cu', line: 10, rule: 'CUDA_UNSAFE_FREE' },
		InlineIgnoreRef{ file: 'kernels/cuda/a.cu', line: 20, rule: 'CUDA_UNSAFE_FREE' },
	]
	struct_fields := { 'LiveCfg.keep_field': true }
	file_idents := { 'src/demo/big.v': { 'keep_field': true } }

	unused := detect_unused_ignores_with_ns(entries, inline_refs, active, struct_fields,
		file_idents, map[string]int{}, map[string]int{}, false)
	assert unused.len == 4, 'expected 4 UNUSEDIGNORE hits (fixed monolith, ghost CHECK 11, gone CHECK 12, stale inline), got ${unused.len}: ${unused}'
	mut reasons := []string{}
	for u in unused {
		reasons << '${u.entry}'
	}
	assert 'monolith|src/demo/fixed.v' in reasons
	assert 'CHECK 11|GhostCfg.removed_field' in reasons
	assert 'CHECK 12|src/demo/big.v:gone_field' in reasons
	assert 'CUDA_UNSAFE_FREE' in reasons
}

fn test_scan_all_single_pass_parity_and_profile_json_schema() {
	dir := os.join_path(os.temp_dir(), 'es_gs_scanall_${os.getpid()}')
	if os.exists(dir) {
		os.rmdir_all(dir) or { panic(err) }
	}
	os.mkdir_all(os.join_path(dir, 'src/config')) or { assert false }
	os.mkdir_all(os.join_path(dir, 'src/demo')) or { assert false }
	os.mkdir_all(os.join_path(dir, 'kernels/include')) or { assert false }
	os.mkdir_all(os.join_path(dir, 'kernels/cuda')) or { assert false }
	os.mkdir_all(os.join_path(dir, 'tests/cuda')) or { assert false }
	os.mkdir_all(os.join_path(dir, 'scripts')) or { assert false }
	defer {
		if os.exists(dir) {
			os.rmdir_all(dir) or { panic(err) }
		}
	}

	os.write_file(os.join_path(dir, 'src/config/runtime_config.v'), 'module config\npub struct RuntimeConfig {\npub mut:\n\tval int\n}\n') or {
		assert false
	}
	os.write_file(os.join_path(dir, 'src/config/runtime_config_test.v'), 'module config\nfn test_cfg() {\n\tmut c := RuntimeConfig{}\n\tc.val = 1\n\tassert c.val == 1\n}\n') or {
		assert false
	}
	// Construct monolith (>20 LOC when max_loc=20) with stale inline ignore and forbidden host pattern split at runtime.
	mut big_lines := ['module demo', '// es-ignore: CUDA_UNSAFE_FREE', 'pub fn demo_fn(x int) int {']
	for i := 0; i < 22; i++ {
		big_lines << '\t_ = ${i}'
	}
	big_lines << '\treturn x'
	big_lines << '}'
	os.write_file(os.join_path(dir, 'src/demo/big.v'), big_lines.join('\n') + '\n') or {
		assert false
	}
	os.write_file(os.join_path(dir, 'src/demo/big_test.v'), 'module demo\nfn test_demo() {\n\tassert demo_fn(3) == 3\n}\n') or {
		assert false
	}
	// Include a forbidden marker constructed at runtime so this test file stays hygiene-clean.
	bad_path := '/' + 'home/' + 'alice/secret'
	os.write_file(os.join_path(dir, 'scripts/note.sh'), '#!/usr/bin/env bash\necho "${bad_path}"\n') or {
		assert false
	}
	os.write_file(os.join_path(dir, 'kernels/include/es_kernels.h'), 'void es_ping(void);\n') or {
		assert false
	}
	os.write_file(os.join_path(dir, 'kernels/cuda/bad.cu'), '__global__ void k(float* p) {\n\tcudaFree(p);\n}\n') or {
		assert false
	}
	os.write_file(os.join_path(dir, 'tests/cuda/test_ping.cu'), 'int main() { es_ping(); assert(1); return 0; }\n') or {
		assert false
	}
	baseline_path := os.join_path(dir, 'scripts/dead.baseline')
	baseline_orig := 'monolith|src/demo/does_not_exist.v\n'
	os.write_file(baseline_path, baseline_orig) or { assert false }

	rep, rc := run_scan_all_collect(dir, 20, [baseline_path])
	assert rc == 1
	assert rep.files_scanned >= 8
	assert rep.status == 'fail'
	assert rep.unused_ignore_count == 2, 'expected 1 dead baseline + 1 stale inline ignore, got ${rep.unused_ignore_count}: ${rep.unused_ignores}'

	// Ensure baseline file was NOT silently mutated or deleted.
	assert (os.read_file(baseline_path) or { '' }) == baseline_orig

	// Check single-pass parity with safety-lint directly.
	io_ac := new_blocking_io_ac()
	safety_direct := scan_safety_source_with_ac('kernels/cuda/bad.cu', os.read_file(os.join_path(dir, 'kernels/cuda/bad.cu')) or { '' }, &io_ac)
	mut single_pass_safety := 0
	mut rules := map[string]bool{}
	for f in rep.findings {
		rules[f.rule] = true
		if f.checker_id == 'safety-lint' && f.file == 'kernels/cuda/bad.cu' {
			single_pass_safety++
		}
	}
	assert single_pass_safety == safety_direct.len && safety_direct.len == 1
	assert rules['monolith']
	assert rules['public-hygiene']
	assert rules['UNUSEDIGNORE']

	// Validate --profile-json output parses cleanly and contains required schema fields.
	js := format_scan_all_json(rep)
	parsed := json2.decode[ParsedProfileJson](js) or {
		assert false, 'invalid --profile-json output: ${err}\n${js}'
		return
	}
	assert parsed.files_scanned == rep.files_scanned
	assert parsed.unused_ignore_count == 2
	assert parsed.checkers.len == 8
	assert js.contains('"dispositions":[')
	for c in parsed.checkers {
		assert c.id.len > 0
		assert c.elapsed_ms >= 0.0
	}

	// Verify tab, control bytes, and UTF-8 >= 0x80 escape and round-trip cleanly.
	escaped := arch_json_escape('src/storage\t17\t11641\b\f\n\r\x00\x01\x1f"\\café')
	assert escaped == 'src/storage\\t17\\t11641\\b\\f\\n\\r\\u0000\\u0001\\u001f\\"\\\\café'
	tsv_rep := ScanAllReport{
		repo_root:           dir
		status:              'fail'
		unused_ignore_count: 1
		findings:            [
			ScanFinding{
				rule:       'UNUSEDIGNORE'
				file:       'scripts/gates/data/namespace_size.baseline'
				line:       13
				end_line:   13
				severity:   'error'
				detail:     'src/storage\t17\t11641 (within ceiling)'
				checker_id: 'unused-ignore'
			},
		]
		unused_ignores:      [
			UnusedIgnoreEntry{
				source: 'scripts/gates/data/namespace_size.baseline'
				line:   13
				entry:  'src/storage\t17\t11641'
				reason: 'within ceiling'
			},
		]
	}
	tsv_js := format_scan_all_json(tsv_rep)
	tsv_parsed := json2.decode[ParsedProfileJson](tsv_js) or {
		assert false, 'invalid JSON with TSV tabs: ${err}\n${tsv_js}'
		return
	}
	assert tsv_parsed.unused_ignore_count == 1
	assert tsv_parsed.findings.len == 1
	assert tsv_parsed.findings[0].detail == 'src/storage\t17\t11641 (within ceiling)'
	assert tsv_parsed.unused_ignores.len == 1
	assert tsv_parsed.unused_ignores[0].entry == 'src/storage\t17\t11641'
}
