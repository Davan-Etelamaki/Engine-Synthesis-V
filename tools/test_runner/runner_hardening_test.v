// Scope: Positive and sabotage unit tests for WP-08 runner hardening helpers:
// sealed manifests, LPT bucket scheduler, memo sabotage audit, pidfd wait,
// header hash memo, env key folding, coverage bitset OR-merge, failure
// signature normalization, secret redaction, log rotation, and ptxas sidecars.
module main

import crypto.sha256
import os
import strings
import time

#include <poll.h>
#include <sys/syscall.h>
#include <unistd.h>

const manifest_magic = 'ESMF1'
const manifest_max_candidates = 8
const sys_pidfd_open_x86_64 = i64(434)

struct C.pollfd {
	fd      i32
	events  i16
	revents i16
}

fn C.poll(fds &C.pollfd, nfds u64, timeout i32) i32
fn C.syscall(number i64, arg1 i64, arg2 u32) i64

fn seal_manifest(entries []string) !string {
	if entries.len > manifest_max_candidates {
		return error('manifest exceeds max_candidates (${entries.len} > ${manifest_max_candidates})')
	}
	mut sb := strings.new_builder(entries.len * 64 + 64)
	for e in entries {
		sb.writeln(e)
	}
	payload := sb.str()
	digest := sha256.sum(payload.bytes()).hex()[..32]
	return '${payload}${manifest_magic}:${digest}\n'
}

fn verify_and_read_manifest(raw string) ![]string {
	trimmed := raw.trim_right('\r\n')
	nl := trimmed.last_index('\n') or {
		if !trimmed.starts_with('${manifest_magic}:') {
			return error('manifest missing sealed trailer')
		}
		trailer_sig := trimmed.all_after('${manifest_magic}:')
		if trailer_sig.len != 32 {
			return error('manifest trailer digest length invalid')
		}
		if trailer_sig != sha256.sum([]u8{}).hex()[..32] {
			return error('manifest digest mismatch')
		}
		return []string{}
	}
	payload := trimmed[..nl + 1]
	trailer := trimmed[nl + 1..]
	if !trailer.starts_with('${manifest_magic}:') {
		return error('manifest missing magic trailer')
	}
	got_sig := trailer.all_after('${manifest_magic}:')
	if got_sig.len != 32 {
		return error('manifest trailer digest length invalid')
	}
	if got_sig != sha256.sum(payload.bytes()).hex()[..32] {
		return error('manifest digest mismatch')
	}
	mut entries := []string{}
	for ln in payload.split_into_lines() {
		entries << ln
	}
	if entries.len > manifest_max_candidates {
		return error('manifest exceeds max_candidates (${entries.len} > ${manifest_max_candidates})')
	}
	return entries
}

fn read_shared_cpu_lists() []string {
	base := '/sys/devices/system/cpu'
	if !os.is_dir(base) {
		return []string{}
	}
	mut seen := map[string]bool{}
	mut out := []string{}
	entries := os.ls(base) or { return []string{} }
	for name in entries {
		if !name.starts_with('cpu') || name.len < 4 || name[3] < `0` || name[3] > `9` {
			continue
		}
		p := os.join_path(base, name, 'cache', 'index3', 'shared_cpu_list')
		if !os.is_file(p) {
			continue
		}
		val := (os.read_file(p) or { continue }).trim_space()
		if val.len > 0 && !seen[val] {
			seen[val] = true
			out << val
		}
	}
	out.sort()
	return out
}

struct LptBucketItem {
	id     string
	est_ms i64
}

fn schedule_lpt_buckets(items []LptBucketItem, num_buckets int) [][]LptBucketItem {
	nb := if num_buckets < 1 { 1 } else { num_buckets }
	mut buckets := [][]LptBucketItem{len: nb}
	if items.len == 0 {
		return buckets
	}
	mut sorted := items.clone()
	sorted.sort_with_compare(fn (a &LptBucketItem, b &LptBucketItem) int {
		if a.est_ms != b.est_ms {
			return if a.est_ms > b.est_ms { -1 } else { 1 }
		}
		return if a.id < b.id { -1 } else if a.id > b.id { 1 } else { 0 }
	})
	mut loads := []i64{len: nb}
	for it in sorted {
		mut best := 0
		for b := 1; b < nb; b++ {
			if loads[b] < loads[best] {
				best = b
			}
		}
		buckets[best] << it
		loads[best] += if it.est_ms > 0 { it.est_ms } else { i64(1) }
	}
	return buckets
}

fn verify_memo_entry(path string, cached_key string, now_ns i64) ! {
	fresh := compute_dep_record_key(path, now_ns)
	if cached_key.starts_with('R:') && fresh.starts_with('R:') {
		if cached_key != fresh {
			return error('memo mismatch for ${path}: cached=${cached_key} fresh=${fresh}')
		}
		return
	}
	data := os.read_bytes(path) or { return error('verify_memo read failed for ${path}: ${err}') }
	expected := 'H:${sha256.sum(data).hex()}|C:${canon_path_tag(path)}'
	if cached_key.starts_with('H:') && cached_key != expected {
		return error('memo content mismatch for ${path}: cached=${cached_key} expected=${expected}')
	}
	if !cached_key.starts_with('H:') && !cached_key.starts_with('R:') {
		return error('invalid memo key prefix for ${path}: ${cached_key}')
	}
}

fn wait_pidfd_with_timeout(pid i32, timeout_ms int) !bool {
	if pid <= 1 {
		return error('invalid pid: ${pid}')
	}
	$if linux && amd64 {
		pfd := i32(C.syscall(sys_pidfd_open_x86_64, i64(pid), u32(0)))
		if pfd >= 0 {
			defer {
				C.close(pfd)
			}
			mut fds := [1]C.pollfd{}
			fds[0] = C.pollfd{
				fd:     pfd
				events: i16(1)
			}
			return C.poll(&fds[0], u64(1), i32(timeout_ms)) > 0
		}
	}
	sw := time.new_stopwatch()
	for {
		if C.kill(pid, 0) != 0 {
			return true
		}
		if sw.elapsed().milliseconds() >= i64(timeout_ms) {
			return false
		}
		C.poll(unsafe { nil }, u64(0), i32(5))
	}
	return false
}

struct HeaderMemoEntry {
	mtime_ns i64
	size     i64
	sha256   string
}

struct HeaderHashMemo {
mut:
	entries map[string]HeaderMemoEntry
	hits    int
	misses  int
}

fn new_header_hash_memo() HeaderHashMemo {
	return HeaderHashMemo{
		entries: map[string]HeaderMemoEntry{}
	}
}

fn (mut m HeaderHashMemo) hash_header(abs_path string) !string {
	mut st := C.stat{}
	if C.lstat(&char(abs_path.str), &st) != 0 {
		return error('lstat failed: ${abs_path}')
	}
	mt_ns := i64(st.st_mtim.tv_sec) * 1_000_000_000 + i64(st.st_mtim.tv_nsec)
	sz := i64(st.st_size)
	if prev := m.entries[abs_path] {
		if prev.mtime_ns == mt_ns && prev.size == sz && prev.sha256.len == 64 {
			m.hits++
			return prev.sha256
		}
	}
	data := os.read_bytes(abs_path)!
	dig := sha256.sum(data).hex()
	m.entries[abs_path] = HeaderMemoEntry{
		mtime_ns: mt_ns
		size:     sz
		sha256:   dig
	}
	m.misses++
	return dig
}

struct LineCoverageBitset {
mut:
	base_line int
	words     []u64
}

fn new_line_bitset(base_line int, max_line int) LineCoverageBitset {
	span := if max_line >= base_line { max_line - base_line + 1 } else { 0 }
	return LineCoverageBitset{
		base_line: base_line
		words:     []u64{len: (span + 63) / 64}
	}
}

fn (mut b LineCoverageBitset) set_line(line int) {
	if line < b.base_line {
		return
	}
	off := line - b.base_line
	wi := off / 64
	for b.words.len <= wi {
		b.words << u64(0)
	}
	b.words[wi] |= u64(1) << u64(off & 63)
}

fn (b LineCoverageBitset) is_line_hit(line int) bool {
	if line < b.base_line {
		return false
	}
	off := line - b.base_line
	wi := off / 64
	if wi >= b.words.len {
		return false
	}
	return (b.words[wi] & (u64(1) << u64(off & 63))) != 0
}

fn (mut b LineCoverageBitset) or_merge(other LineCoverageBitset) {
	if other.words.len == 0 {
		return
	}
	if other.base_line == b.base_line {
		for b.words.len < other.words.len {
			b.words << u64(0)
		}
		for i, w in other.words {
			b.words[i] |= w
		}
		return
	}
	for wi, w in other.words {
		if w == 0 {
			continue
		}
		for bit := 0; bit < 64; bit++ {
			if (w & (u64(1) << u64(bit))) != 0 {
				b.set_line(other.base_line + wi * 64 + bit)
			}
		}
	}
}

fn (b LineCoverageBitset) hit_count() int {
	mut total := 0
	for w0 in b.words {
		mut w := w0
		for w != 0 {
			w &= w - 1
			total++
		}
	}
	return total
}

fn build_compiler_dep_manifest(dep_path string) !string {
	text := os.read_file(dep_path) or { return error('missing depfile ${dep_path}') }
	colon := text.index(':') or { return error('malformed depfile ${dep_path}') }
	rhs := text[colon + 1..].replace('\\\n', ' ').replace('\\\r\n', ' ')
	mut seen := map[string]bool{}
	mut paths := []string{}
	for tok in rhs.fields() {
		if tok.len == 0 || seen[tok] {
			continue
		}
		seen[tok] = true
		paths << tok
	}
	paths.sort()
	mut sb := strings.new_builder(paths.len * 96)
	for p in paths {
		data := os.read_bytes(p) or { return error('missing dep target ${p}') }
		sb.writeln('${p}\t${sha256.sum(data).hex()}')
	}
	return sb.str()
}

fn rotate_log_files(log_path string, max_files int) ! {
	keep_rotated := if max_files > 1 { max_files - 1 } else { 0 }
	dir := os.dir(log_path)
	base := os.base(log_path)
	if os.is_file(log_path) && keep_rotated > 0 {
		rotated := os.join_path(dir, '${base}.${time.now().unix_nano()}.log')
		os.mv(log_path, rotated)!
	} else if os.is_file(log_path) && keep_rotated == 0 {
		os.rm(log_path)!
	}
	if !os.is_dir(dir) {
		return
	}
	entries := os.ls(dir) or { return }
	mut rotated_names := []string{}
	prefix := '${base}.'
	for name in entries {
		if name.starts_with(prefix) && name.ends_with('.log') {
			rotated_names << name
		}
	}
	rotated_names.sort()
	for rotated_names.len > keep_rotated {
		os.rm(os.join_path(dir, rotated_names[0]))!
		rotated_names.delete(0)
	}
}

fn test_sealed_manifest_roundtrip_and_sabotage() {
	sealed := seal_manifest(['a\t1', 'b\t2']) or {
		assert false, 'seal_manifest failed: ${err}'
		return
	}
	entries := verify_and_read_manifest(sealed) or {
		assert false, 'verify_and_read_manifest failed: ${err}'
		return
	}
	assert entries == ['a\t1', 'b\t2']
	if _ := verify_and_read_manifest(sealed.replace('a\t1', 'a\t9')) {
		assert false, 'tampered manifest must fail verification'
	}
	mut too_many := []string{}
	for i in 0 .. manifest_max_candidates + 1 {
		too_many << 'e${i}'
	}
	if _ := seal_manifest(too_many) {
		assert false, 'manifest > max_candidates must fail'
	}
}

fn test_lpt_buckets_and_shared_cpu_lists() {
	items := [
		LptBucketItem{id: 'a', est_ms: 100},
		LptBucketItem{id: 'b', est_ms: 90},
		LptBucketItem{id: 'c', est_ms: 40},
		LptBucketItem{id: 'd', est_ms: 30},
	]
	buckets := schedule_lpt_buckets(items, 2)
	assert buckets.len == 2
	mut l0 := i64(0)
	mut l1 := i64(0)
	for x in buckets[0] {
		l0 += x.est_ms
	}
	for x in buckets[1] {
		l1 += x.est_ms
	}
	assert l0 == 130 && l1 == 130, 'expected balanced 130/130, got ${l0}/${l1}'
	_ := read_shared_cpu_lists()
}

fn test_verify_memo_and_header_hash_memo() {
	dir := os.join_path(os.temp_dir(), 'es_tr_wp08_memo_${os.getpid()}')
	if os.exists(dir) {
		os.rmdir_all(dir) or { panic(err) }
	}
	os.mkdir_all(dir) or { assert false }
	defer {
		if os.exists(dir) {
			os.rmdir_all(dir) or { panic(err) }
		}
	}
	hdr := os.join_path(dir, 'h.h')
	os.write_file(hdr, '#define X 1\n') or { assert false }
	now_ns := time.now().unix_nano()
	k := compute_dep_record_key(hdr, now_ns)
	verify_memo_entry(hdr, k, now_ns) or { assert false, 'valid memo entry failed audit: ${err}' }
	os.write_file(hdr, '#define X 2\n') or { assert false }
	if _ := verify_memo_entry(hdr, k, now_ns) {
		assert false, 'stale memo entry must fail verify_memo_entry'
	}
	mut memo := new_header_hash_memo()
	h1 := memo.hash_header(hdr) or { assert false; '' }
	h2 := memo.hash_header(hdr) or { assert false; '' }
	assert h1 == h2 && memo.hits == 1 && memo.misses == 1
}

fn test_pidfd_wait_and_env_sig_and_bitset() {
	rc := wait_pidfd_with_timeout(os.getpid(), 10) or {
		assert false, 'wait_pidfd_with_timeout errored: ${err}'
		return
	}
	assert !rc, 'live current process must time out'
	base := collect_runner_behavior_env_sig()
	os.setenv('ESV_WP08_LOG_X', 'verbose', true)
	os.setenv('ESV_WP08_TIMINGS_X', '1', true)
	os.setenv('V_WP08_TRACE_X', '1', true)
	os.setenv('ESV_WP08_API_KEY', 'k1', true)
	os.setenv('ESV_WP08_SECRET', 's1', true)
	os.setenv('ESV_WP08_TOKEN', 't1', true)
	os.setenv('ESV_WP08_URL', 'http://127.0.0.1:9999', true)
	defer {
		os.unsetenv('ESV_WP08_LOG_X')
		os.unsetenv('ESV_WP08_TIMINGS_X')
		os.unsetenv('V_WP08_TRACE_X')
		os.unsetenv('ESV_WP08_API_KEY')
		os.unsetenv('ESV_WP08_SECRET')
		os.unsetenv('ESV_WP08_TOKEN')
		os.unsetenv('ESV_WP08_URL')
		os.unsetenv('ESV_WP08_BEHAVIOR_X')
	}
	assert collect_runner_behavior_env_sig() == base
	os.setenv('ESV_WP08_BEHAVIOR_X', 'on', true)
	assert collect_runner_behavior_env_sig() != base

	mut b1 := new_line_bitset(10, 80)
	b1.set_line(12)
	b1.set_line(75)
	mut b2 := new_line_bitset(10, 80)
	b2.set_line(12)
	b2.set_line(50)
	b1.or_merge(b2)
	assert b1.is_line_hit(12) && b1.is_line_hit(50) && b1.is_line_hit(75)
	assert !b1.is_line_hit(13) && b1.hit_count() == 3
}

fn test_failure_norm_redaction_rotation_and_dep_manifest() {
	raw := 'FAIL pid=4219 file=/tmp/vt_abc/x.v expected=42 got=99 elapsed 123.4ms'
	norm := normalize_failure_signature(raw)
	assert norm.contains('pid=<PID>') && norm.contains('file=<TMP>') && norm.contains('<DUR>')
	assert norm.contains('expected=42 got=99')
	red := redact_failure_output('Authorization: Bearer supersecret123 api_key=abc999')
	assert !red.contains('supersecret123') && !red.contains('abc999') && red.contains('<REDACTED>')

	dir := os.join_path(os.temp_dir(), 'es_tr_wp08_rot_${os.getpid()}')
	if os.exists(dir) {
		os.rmdir_all(dir) or { panic(err) }
	}
	os.mkdir_all(dir) or { assert false }
	defer {
		if os.exists(dir) {
			os.rmdir_all(dir) or { panic(err) }
		}
	}
	logp := os.join_path(dir, 'runner.log')
	for i in 0 .. 5 {
		os.write_file(logp, 'run ${i}\n') or { assert false }
		rotate_log_files(logp, 3) or { assert false }
	}
	assert (os.ls(dir) or { []string{} }).len <= 2

	hdr := os.join_path(dir, 'a.h')
	os.write_file(hdr, 'int x;\n') or { assert false }
	dep := os.join_path(dir, 'a.d')
	os.write_file(dep, 'a.o: ${hdr}\n') or { assert false }
	assert (build_compiler_dep_manifest(dep) or {
		assert false, 'build_compiler_dep_manifest failed: ${err}'
		return
	}).contains(hdr)

	objp := os.join_path(dir, 'a.o')
	write_ptxas_sidecar(objp, 'ptxas info    : 0 bytes gmem\nnoise\nptxas info    : Used 32 registers\n') or {
		assert false, 'write_ptxas_sidecar failed: ${err}'
	}
	sc := os.read_file(ptxas_sidecar_path(objp)) or { '' }
	assert sc.contains('0 bytes gmem') && sc.contains('Used 32 registers') && !sc.contains('noise')
}

fn test_behavior_env_sig_excludes_scheduling_keeps_cov_and_behavior() {
	keys := ['ESV_COV_JOBS', 'ESV_MAX_TOTAL_JOBS', 'ESV_MAX_GPU_RUN_JOBS', 'ESV_SPILLS_JOBS',
		'ESV_LOCK_WAIT_SEC', 'ESV_NO_PASS_CACHE', 'ESV_V_BIN', 'ESV_DISABLE_NVML',
		'CUDA_VISIBLE_DEVICES', 'V_CACHE_DIR', 'ESV_FV_WORK_TMP', 'ESV_FV_LANE_PID',
		'ESV_FV_MAX_TOTAL', 'ES_COV_GCOV_LINK_ARG', 'ESV_WP08_BEHAVIOR_X']
	mut saved := map[string]string{}
	mut was_set := map[string]bool{}
	for k in keys {
		if v := os.getenv_opt(k) {
			saved[k] = v
			was_set[k] = true
		}
	}
	defer {
		for k in keys {
			if was_set[k] {
				os.setenv(k, saved[k], true)
			} else {
				os.unsetenv(k)
			}
		}
	}
	base := collect_runner_behavior_env_sig()
	for k in ['ESV_COV_JOBS', 'ESV_MAX_TOTAL_JOBS', 'ESV_MAX_GPU_RUN_JOBS', 'ESV_SPILLS_JOBS',
		'ESV_LOCK_WAIT_SEC', 'ESV_NO_PASS_CACHE', 'ESV_V_BIN', 'ESV_DISABLE_NVML',
		'CUDA_VISIBLE_DEVICES', 'V_CACHE_DIR', 'ESV_FV_WORK_TMP', 'ESV_FV_LANE_PID',
		'ESV_FV_MAX_TOTAL'] {
		os.setenv(k, 'ephemeral_val_12345', true)
		assert collect_runner_behavior_env_sig() == base, '${k} must not affect compile cache key'
	}
	os.setenv('ES_COV_GCOV_LINK_ARG', '-lgcov_custom_sig_probe', true)
	assert collect_runner_behavior_env_sig() != base, 'ES_COV_GCOV_LINK_ARG must affect compile cache key'
	if was_set['ES_COV_GCOV_LINK_ARG'] {
		os.setenv('ES_COV_GCOV_LINK_ARG', saved['ES_COV_GCOV_LINK_ARG'], true)
	} else {
		os.unsetenv('ES_COV_GCOV_LINK_ARG')
	}
	os.setenv('ESV_WP08_BEHAVIOR_X', 'on', true)
	assert collect_runner_behavior_env_sig() != base, 'ESV_WP08_BEHAVIOR_X must affect compile cache key'
}
