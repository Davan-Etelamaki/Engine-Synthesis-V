// Scope: Unit tests for gate_scan/escape verifying rca_t_skip_line classification
// and fail-closed run_escape_rca behavior on an incomplete repository fixture.
module escape

import os

fn test_rca_t_skip_line_classification() {
	assert rca_t_skip_line('cur_sha="\$(sha256_file "\${repo}/bin/engine-synthesis")"')
	assert rca_t_skip_line('sha256_file "\${repo}/bin/engine-synthesis"')
	assert rca_t_skip_line('atomic_copy_verified "\${src}" "\${repo}/bin/engine-synthesis"')
	assert !rca_t_skip_line('./bin/engine-synthesis --port 8888 &')
	assert !rca_t_skip_line('bin/engine-synthesis --serve')
	assert !rca_t_skip_line('evil="\$(bin/engine-synthesis --serve)"')
}

fn test_run_escape_rca_fails_closed_on_empty_repo() {
	dir := os.join_path(os.vtmp_dir(), 'es_gate_scan_escape_test_${os.getpid()}')
	os.mkdir_all(dir) or { assert false }
	defer {
		os.rmdir_all(dir) or {}
	}
	rc := run_escape_rca(dir, false, true)
	assert rc != 0
}
