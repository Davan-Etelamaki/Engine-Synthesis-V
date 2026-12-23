module substrate

// Scope: request log page-cache drop path recognizes .fitq model weights.
// Targets: drop_model_dir_page_cache.
// Invariants: only model-weight extensions are dropped; .fitq is included.

import os

fn test_drop_model_dir_page_cache_includes_fitq() {
	tmp := os.join_path(os.temp_dir(), 'es_reqlog_fitq_${os.getpid()}')
	os.mkdir_all(tmp) or { panic(err) }
	defer {
		os.rmdir_all(tmp) or {}
	}
	os.write_file(os.join_path(tmp, 'notes.txt'), 'not a weight file') or { panic(err) }
	os.write_file(os.join_path(tmp, 'model.fitq'), 'fitq weight placeholder') or { panic(err) }
	rep := drop_model_dir_page_cache(tmp)
	assert rep.files_dropped == 1, 'expected exactly the .fitq weight to be dropped, got ${rep.files_dropped} (errors=${rep.errors})'
	assert rep.errors == 0, 'page-cache drop reported ${rep.errors} errors'

	// A second .fitq in the folder is also counted (no extension exclusion).
	os.write_file(os.join_path(tmp, 'drafter.fitq'), 'second fitq') or { panic(err) }
	rep2 := drop_model_dir_page_cache(tmp)
	assert rep2.files_dropped == 2, 'expected both .fitq files dropped, got ${rep2.files_dropped}'
	assert rep2.errors == 0
	// Non-existent directory is a no-op report, not a panic.
	missing := drop_model_dir_page_cache(os.join_path(tmp, 'missing-dir'))
	assert missing.files_dropped == 0 && missing.errors == 0
}
