// Scope: Positive and sabotage unit tests for L5.1a cache-integrity primitives:
// 1-second settled stat_sig guard, Probe/Dir/Canon classification, CACHEDIR.TAG,
// build_id memoization, cgroup cpu.max reading, O_APPEND folded stats, and
// same-second modification invalidation.
module main

import os
import time

fn test_settled_stat_sig_and_sabotage_invalidation() {
	dir := os.join_path(os.temp_dir(), 'es_tr_ci_${os.getpid()}')
	os.rmdir_all(dir) or {}
	os.mkdir_all(dir) or { assert false }
	defer {
		os.rmdir_all(dir) or {}
	}
	f := os.join_path(dir, 'dep.v')
	os.write_file(f, 'v1') or { assert false }
	now_ns := time.now().unix_nano()

	// Freshly touched file MUST omit stat_sig and hash content directly.
	assert settled_stat_sig(f, now_ns) == ''
	k1 := compute_dep_record_key(f, now_ns)
	assert k1.starts_with('H:')

	// Same-second 1-byte mutation MUST invalidate the key (sabotage proof).
	os.write_file(f, 'v2') or { assert false }
	k2 := compute_dep_record_key(f, now_ns)
	assert k2.starts_with('H:') && k1 != k2

	// With a future clock (+5s), file is settled and yields a non-empty stat_sig.
	future_ns := now_ns + 5_000_000_000
	sig := settled_stat_sig(f, future_ns)
	assert sig.len > 0
	assert compute_dep_record_key(f, future_ns).starts_with('R:')
}

fn test_probe_dir_canon_and_cachedir_tag() {
	dir := os.join_path(os.temp_dir(), 'es_tr_ci_probe_${os.getpid()}')
	os.rmdir_all(dir) or {}
	os.mkdir_all(dir) or { assert false }
	defer {
		os.rmdir_all(dir) or {}
	}
	assert classify_cache_probe(os.join_path(dir, 'absent')) == '-'
	assert classify_cache_probe(dir) == 'd'
	f := os.join_path(dir, 'a.v')
	os.write_file(f, 'hello') or { assert false }
	assert classify_cache_probe(f) == 'f5'
	sym := os.join_path(dir, 's.v')
	os.symlink(f, sym) or { assert false }
	assert classify_cache_probe(sym) == 'l'
	assert canon_path_tag(f) == os.real_path(f)
	assert canon_path_tag(os.join_path(dir, 'absent')) == '-'

	d1 := dir_entry_kind_digest(dir) or { assert false; '' }
	os.write_file(os.join_path(dir, 'shadow.v'), 'x') or { assert false }
	d2 := dir_entry_kind_digest(dir) or { assert false; '' }
	assert d1 != d2, 'adding a file must change dir_entry_kind_digest'

	assert !has_cachedir_tag(dir)
	ensure_cachedir_tag(dir) or { assert false }
	assert has_cachedir_tag(dir)

	bid1 := runner_build_id(f, os.join_path(dir, 'memo'))
	bid2 := runner_build_id(f, os.join_path(dir, 'memo'))
	assert bid1.len == 64 && bid1 == bid2
}

fn test_stats_append_fold_and_cgroup_probe() {
	dir := os.join_path(os.temp_dir(), 'es_tr_ci_stats_${os.getpid()}')
	os.rmdir_all(dir) or {}
	os.mkdir_all(dir) or { assert false }
	defer {
		os.rmdir_all(dir) or {}
	}
	append_folded_stat(dir, `h`) or { assert false }
	append_folded_stat(dir, `h`) or { assert false }
	append_folded_stat(dir, `m`) or { assert false }
	append_folded_stat(dir, `u`) or { assert false }
	log_path := os.join_path(dir, 'stats.log')
	inode_before := (os.lstat(log_path) or { panic(err) }).inode
	fold_stats_log(dir) or { assert false }
	inode_after := (os.lstat(log_path) or { panic(err) }).inode
	assert inode_before == inode_after, 'fold_stats_log must truncate in-place without replacing inode'
	tot := (os.read_file(os.join_path(dir, 'stats_total.txt')) or { '' }).trim_space()
	assert tot == '2 1 1', 'unexpected folded stats: ${tot}'

	// Interleaved append + fold rounds must lose zero outcome bytes.
	for _ in 0 .. 10 {
		append_folded_stat(dir, `h`) or { assert false }
		append_folded_stat(dir, `m`) or { assert false }
		fold_stats_log(dir) or { assert false }
	}
	tot2 := (os.read_file(os.join_path(dir, 'stats_total.txt')) or { '' }).trim_space()
	assert tot2 == '12 11 1', 'lost stats across fold rounds: ${tot2}'

	// Sabotage: invalid outcome byte rejected fail-closed.
	if _ := append_folded_stat(dir, `z`) {
		assert false, 'invalid outcome byte must fail'
	}
	// cgroup reader returns >= 0 without crashing.
	assert read_cgroup_cpu_quota_limit() >= 0
}
