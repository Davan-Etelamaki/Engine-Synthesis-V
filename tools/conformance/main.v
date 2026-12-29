module main

import integration.truth
import os

// Standalone conformance CLI runner relocated out of prod main_bootstrap.v
// (DEBT-EDGE-039). Compile with `-path src:@vlib:@vmodules` plus the CUDA link
// flags matching Makefile's engine-synthesis target.

fn main() {
	vec_dir := os.join_path(os.dir(os.executable()), '..', 'tests', 'conformance')
	fallback_dir := 'tests/conformance'
	dir := if os.is_dir(fallback_dir) { fallback_dir } else { vec_dir }
	results := truth.run_all_conformance(dir) or {
		eprintln('[es-conformance] error: ${err}')
		exit(1)
	}
	mut all_ok := true
	for r in results {
		status := if r.passed { 'PASS' } else { 'FAIL' }
		println('[conformance] ${status} ${r.vector_name} (max_err=${r.max_abs_err}, ${r.detail})')
		if !r.passed {
			all_ok = false
		}
	}
	if !all_ok {
		exit(1)
	}
}
