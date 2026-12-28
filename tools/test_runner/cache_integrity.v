// Scope: L5.1a cache-integrity primitives for es_test_runner: 1-second settled
// stat_sig guard against racily-clean writes, Probe/Dir/Canon dependency tags,
// CACHEDIR.TAG ownership marker, build_id() digest memoization, cgroup v2
// cpu.max quota discovery, and O_APPEND 64 KiB folded outcome statistics.
module main

import crypto.sha256
import os
import strings
import time

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

const cachedir_tag_header = 'Signature: 8a477f597d28d172789f06886806bc55\n# This file is a cache directory tag created by es_test_runner.\n'
const settled_guard_ns = i64(1_000_000_000)
const stats_fold_bytes = i64(65536)

fn C.lstat(path &char, buf &C.stat) int

// settled_stat_sig returns a composite file identity signature only when both
// mtime and ctime are strictly older than now_ns - 1s. Recently modified files
// return '' so callers must re-read and hash file contents (no racily-clean hit).
fn settled_stat_sig(path string, now_ns i64) string {
	mut st := C.stat{}
	if C.lstat(&char(path.str), &st) != 0 {
		return ''
	}
	mt_ns := i64(st.st_mtim.tv_sec) * 1_000_000_000 + i64(st.st_mtim.tv_nsec)
	ct_ns := i64(st.st_ctim.tv_sec) * 1_000_000_000 + i64(st.st_ctim.tv_nsec)
	if now_ns - mt_ns <= settled_guard_ns || now_ns - ct_ns <= settled_guard_ns {
		return ''
	}
	return '${st.st_dev}:${st.st_ino}:${st.st_size}:${mt_ns}:${ct_ns}'
}

// classify_cache_probe returns a negative/positive lookup tag:
// '-' missing, 'd' directory, 'l' symlink, 'f<size>' regular file, 'o' other.
fn classify_cache_probe(path string) string {
	mut st := C.stat{}
	if C.lstat(&char(path.str), &st) != 0 {
		return '-'
	}
	mode := st.st_mode & u32(0o170000)
	if mode == u32(0o040000) {
		return 'd'
	}
	if mode == u32(0o120000) {
		return 'l'
	}
	if mode == u32(0o100000) {
		return 'f${st.st_size}'
	}
	return 'o'
}

// canon_path_tag returns the resolved real path or '-' when absent.
fn canon_path_tag(path string) string {
	if !os.exists(path) {
		return '-'
	}
	return os.real_path(path)
}

// dir_entry_kind_digest hashes sorted (name, kind_tag) pairs inside dir to
// catch newly added or removed shadowing files.
fn dir_entry_kind_digest(dir string) !string {
	if !os.is_dir(dir) {
		return '-'
	}
	mut entries := os.ls(dir)!
	entries.sort()
	mut sb := strings.new_builder(entries.len * 32)
	for name in entries {
		tag := classify_cache_probe(os.join_path(dir, name))
		sb.write_string('${name.len}:${name}:${tag}\n')
	}
	return sha256.sum(sb.str().bytes()).hex()
}

fn ensure_cachedir_tag(dir string) ! {
	os.mkdir_all(dir)!
	tag_path := os.join_path(dir, 'CACHEDIR.TAG')
	if has_cachedir_tag(dir) {
		return
	}
	tmp := '${tag_path}.tmp.${os.getpid()}'
	os.write_file(tmp, cachedir_tag_header)!
	os.mv(tmp, tag_path) or {
		os.rm(tmp) or {
			eprintln('[test_runner] WARN: failed to remove temp tag ${tmp}: ${err}')
		}
		return err
	}
}

fn has_cachedir_tag(dir string) bool {
	tag_path := os.join_path(dir, 'CACHEDIR.TAG')
	if !os.is_file(tag_path) {
		return false
	}
	raw := os.read_file(tag_path) or { return false }
	return raw.starts_with('Signature: 8a477f597d28d172789f06886806bc55')
}

// runner_build_id returns the SHA-256 content digest of exe_path, memoized by
// 2s-settled nanosecond stat_sig inside memo_dir so sub-second rebuilds never alias.
fn runner_build_id(exe_path string, memo_dir string) string {
	sig := settled_stat_sig_2s(exe_path, time.now().unix_nano())
	if sig.len > 0 {
		key := sig.replace(':', '-')
		memo_path := os.join_path(memo_dir, 'build_id_${key}.sha')
		if os.is_file(memo_path) {
			saved := (os.read_file(memo_path) or { '' }).trim_space()
			if saved.len == 64 {
				return saved
			}
		}
		data := os.read_bytes(exe_path) or {
			eprintln('[test_runner] WARN: failed to read ${exe_path} for build_id: ${err}')
			return 'missing'
		}
		dig := sha256.sum(data).hex()
		atomic_write_durable(memo_path, dig + '\n') or {
			eprintln('[test_runner] WARN: failed to write build_id memo ${memo_path}: ${err}')
		}
		return dig
	}
	data := os.read_bytes(exe_path) or { return 'missing' }
	return sha256.sum(data).hex()
}

// read_cgroup_cpu_quota_limit returns the minimum integer CPU ceiling from
// cgroup v2 cpu.max across /proc/self/cgroup ancestors, or 0 if unlimited.
fn read_cgroup_cpu_quota_limit() int {
	cg_raw := os.read_file('/proc/self/cgroup') or { return 0 }
	mut rel := ''
	for ln in cg_raw.split_into_lines() {
		if ln.starts_with('0::') {
			rel = ln[3..].trim_space()
			break
		}
	}
	if rel.len == 0 {
		return 0
	}
	mut cur := rel
	mut best := 0
	for {
		max_file := if cur == '/' {
			'/sys/fs/cgroup/cpu.max'
		} else {
			'/sys/fs/cgroup${cur}/cpu.max'
		}
		if raw := os.read_file(max_file) {
			parts := raw.trim_space().fields()
			if parts.len >= 2 && parts[0] != 'max' {
				quota := parts[0].i64()
				period := parts[1].i64()
				if quota > 0 && period > 0 {
					mut cpus := int((quota + period - 1) / period)
					if cpus < 1 {
						cpus = 1
					}
					if best == 0 || cpus < best {
						best = cpus
					}
				}
			}
		}
		if cur == '/' || cur.len == 0 {
			break
		}
		slash := cur.last_index('/') or { break }
		cur = if slash == 0 { '/' } else { cur[..slash] }
	}
	return best
}

// append_folded_stat appends a single outcome byte ('h'/'m'/'u') under LOCK_SH
// with O_APPEND and folds stats into stats_total under LOCK_EX once the raw log
// reaches 64 KiB.
fn append_folded_stat(cache_dir string, outcome u8) ! {
	if outcome != `h` && outcome != `m` && outcome != `u` {
		return error('invalid outcome byte: ${outcome}')
	}
	os.mkdir_all(cache_dir)!
	lock_path := os.join_path(cache_dir, 'stats.lock')
	log_path := os.join_path(cache_dir, 'stats.log')
	with_shared_file_lock(lock_path, fn [log_path, outcome] () ! {
		mut f := os.open_append(log_path)!
		f.write([outcome])!
		f.close()
	})!
	if os.file_size(log_path) >= stats_fold_bytes {
		fold_stats_log(cache_dir)!
	}
}

fn fold_stats_log(cache_dir string) ! {
	lock_path := os.join_path(cache_dir, 'stats.lock')
	log_path := os.join_path(cache_dir, 'stats.log')
	tot_path := os.join_path(cache_dir, 'stats_total.txt')
	with_file_lock(lock_path, fn [log_path, tot_path] () ! {
		raw := os.read_bytes(log_path) or { return }
		if raw.len == 0 {
			return
		}
		mut hits := i64(0)
		mut misses := i64(0)
		mut uncached := i64(0)
		if old := os.read_file(tot_path) {
			parts := old.trim_space().fields()
			if parts.len >= 3 {
				hits = parts[0].i64()
				misses = parts[1].i64()
				uncached = parts[2].i64()
			}
		}
		for b in raw {
			match b {
				`h` { hits++ }
				`m` { misses++ }
				`u` { uncached++ }
				else {}
			}
		}
		atomic_write_durable(tot_path, '${hits} ${misses} ${uncached}\n')!
		// Truncate in-place on the same inode while holding LOCK_EX so concurrent
		// appenders waiting on LOCK_SH never write to an unlinked old inode.
		fd := C.open(&char(log_path.str), C.O_WRONLY | C.O_CLOEXEC)
		if fd < 0 {
			return error('open stats log for truncate failed: ${log_path}')
		}
		rc := C.ftruncate(fd, 0)
		C.close(fd)
		if rc != 0 {
			return error('ftruncate failed for ${log_path}')
		}
	})!
}

// compute_dep_record_key binds settled stat_sig (when settled), content SHA-256
// (always when unsettled), probe tag, canonical path, and directory digest.
fn compute_dep_record_key(path string, now_ns i64) string {
	probe := classify_cache_probe(path)
	canon := canon_path_tag(path)
	if !probe.starts_with('f') {
		return 'P:${probe}|C:${canon}'
	}
	sig := settled_stat_sig(path, now_ns)
	if sig.len > 0 {
		return 'R:${sig}|C:${canon}'
	}
	data := os.read_bytes(path) or { return 'P:err|C:${canon}' }
	return 'H:${sha256.sum(data).hex()}|C:${canon}'
}
