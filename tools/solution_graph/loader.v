module main

import checks
import model
import crypto.sha256
import json2
import os
import time

#include <errno.h>
#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>

struct C.timespec {
	tv_sec  i64
	tv_nsec i64
}

struct C.stat {
	st_dev  u64
	st_ino  u64
	st_size i64
	st_mode u32
	st_mtim C.timespec
	st_ctim C.timespec
}

fn C.lstat(pathname &char, buf &C.stat) int
fn C.read(fd i32, buf voidptr, count u64) i64
fn C.open(pathname &char, flags int, mode int) int
fn C.close(fd int) int
fn C.flock(fd i32, operation i32) i32
fn C.fsync(fd i32) i32
fn C.write(fd i32, buf voidptr, count u64) i64

const stat_sig_guard_ns = i64(2_000_000_000)
const max_git_stdout_bytes = 4 * 1024 * 1024

pub fn discover_source_files(repo_root string) []string {
	mut out := []string{}
	src_dir := os.join_path(repo_root, 'src')
	if os.is_dir(src_dir) {
		for p in os.walk_ext(src_dir, '.v') {
			rel := model.rel_path_from(repo_root, p)
			if rel.len > 0 {
				out << rel
			}
		}
	}
	// tools/es_cli is imported directly by src/main.v and tools/conformance drives truth.run_all_conformance.
	for tool_rel in ['tools/es_cli', 'tools/conformance'] {
		tool_dir := os.join_path(repo_root, tool_rel)
		if os.is_dir(tool_dir) {
			for p in os.walk_ext(tool_dir, '.v') {
				if p.ends_with('_test.v') {
					continue
				}
				rel := model.rel_path_from(repo_root, p)
				if rel.len > 0 {
					out << rel
				}
			}
		}
	}
	for ui_rel in ['web/admin.html', 'web/admin.js'] {
		if os.exists(os.join_path(repo_root, ui_rel)) {
			out << ui_rel
		}
	}
	out.sort()
	return out
}

pub fn file_sha256(abs_path string) string {
	data := os.read_bytes(abs_path) or { return '' }
	return sha256.hexhash(data.bytestr())
}

fn is_safe_cache_rel_path(rel string) bool {
	if rel.len == 0 || rel.starts_with('/') || rel.contains('\x00') {
		return false
	}
	for seg in rel.split('/') {
		if seg == '..' || seg == '.' || seg.len == 0 {
			return false
		}
	}
	return true
}

fn acquire_cache_lock(cache_path string, exclusive bool) !int {
	dir := os.dir(cache_path)
	if dir.len > 0 && !os.is_dir(dir) {
		os.mkdir_all(dir)!
	}
	lock_path := '${cache_path}.lock'
	fd := C.open(&char(lock_path.str), C.O_CREAT | C.O_RDWR | C.O_CLOEXEC, 0o600)
	if fd < 0 {
		return error('failed to open cache lock ${lock_path}')
	}
	op := if exclusive { C.LOCK_EX } else { C.LOCK_SH }
	if C.flock(fd, op) != 0 {
		C.close(fd)
		return error('failed to lock cache ${lock_path}')
	}
	return fd
}

fn release_cache_lock(fd int) {
	if fd >= 0 {
		C.flock(fd, C.LOCK_UN)
		C.close(fd)
	}
}

// load_cached_graph_checked performs transactional partial cache validation,
// reporting STALE_NAME / STALE_STRUCTURE and dropping only invalidated entries.
pub fn load_cached_graph_checked(cache_path string, expected_repo_root string) model.CacheLoadResult {
	if !os.exists(cache_path) {
		return model.CacheLoadResult{
			kind:   .missing
			graph:  none
			detail: 'cache file does not exist'
		}
	}
	lock_fd := acquire_cache_lock(cache_path, false) or {
		return model.CacheLoadResult{
			kind:   .stale_structure
			graph:  none
			detail: 'cache lock error: ${err}'
		}
	}
	defer {
		release_cache_lock(lock_fd)
	}
	raw := os.read_file(cache_path) or {
		return model.CacheLoadResult{
			kind:   .stale_structure
			graph:  none
			detail: 'cache read failed: ${err}'
		}
	}
	g := json2.decode[model.SolutionGraph](raw) or {
		return model.CacheLoadResult{
			kind:   .stale_structure
			graph:  none
			detail: 'STALE_STRUCTURE: malformed JSON cache (${err})'
		}
	}
	if g.schema_version != model.graph_schema_version {
		return model.CacheLoadResult{
			kind:   .stale_structure
			graph:  none
			detail: 'STALE_STRUCTURE: schema_version=${g.schema_version} != ${model.graph_schema_version}'
		}
	}
	if expected_repo_root.len > 0 && g.repo_root.len > 0 {
		exp_canon := os.real_path(expected_repo_root)
		got_canon := os.real_path(g.repo_root)
		if exp_canon != got_canon {
			return model.CacheLoadResult{
				kind:   .stale_structure
				graph:  none
				detail: 'STALE_STRUCTURE: repo_root mismatch (${got_canon} != ${exp_canon})'
			}
		}
	}
	mut kept := map[string]model.FileGraph{}
	mut stale := []string{}
	mut has_struct_stale := false
	for key, fg in g.files {
		if !is_safe_cache_rel_path(key) || key != fg.path {
			stale << 'STALE_NAME:${key}'
			continue
		}
		if expected_repo_root.len > 0 && !os.is_file(os.join_path(expected_repo_root, key)) {
			stale << 'STALE_NAME:${key}'
			continue
		}
		if !fg.parse_ok || fg.sha256.len == 0
			|| (expected_repo_root.len > 0 && key.ends_with('.v') && fg.api_sig_sha256.len == 0) {
			stale << 'STALE_STRUCTURE:${key}'
			has_struct_stale = true
			continue
		}
		kept[key] = fg
	}
	stale.sort()
	partial := model.SolutionGraph{
		schema_version: g.schema_version
		repo_root:      g.repo_root
		elf_lib_sig:    g.elf_lib_sig
		elf_kernels:    g.elf_kernels
		cpu_c_symbols:  g.cpu_c_symbols
		receipts:       g.receipts
		files:          kept
	}
	kind := if stale.len == 0 {
		model.CacheValidationKind.clean
	} else if has_struct_stale {
		model.CacheValidationKind.stale_structure
	} else {
		model.CacheValidationKind.stale_name
	}
	detail := if stale.len == 0 {
		'clean (${kept.len} entries)'
	} else {
		'${kind}: dropped ${stale.len} stale entries, kept ${kept.len}'
	}
	return model.CacheLoadResult{
		kind:          kind
		graph:         partial
		stale_entries: stale
		detail:        detail
	}
}

pub fn load_session_cached_graph(cache_path string, expected_repo_root string) model.CacheLoadResult {
	return load_cached_graph_checked(cache_path, expected_repo_root)
}

pub fn load_cached_graph(cache_path string) ?model.SolutionGraph {
	res := load_cached_graph_checked(cache_path, '')
	return res.graph
}

fn remove_temp_cache_warn(tmp_path string) {
	os.rm(tmp_path) or {
		eprintln('WARN [cache] failed to remove temp cache ${tmp_path}: ${err}')
	}
}

fn fsync_parent_dir(dir string) ! {
	target := if dir.len > 0 { dir } else { '.' }
	dfd := C.open(&char(target.str), C.O_RDONLY | C.O_CLOEXEC, 0)
	if dfd < 0 {
		return error('open dir for fsync failed: ${target}')
	}
	fs_rc := C.fsync(dfd)
	cl_rc := C.close(dfd)
	if fs_rc != 0 {
		return error('fsync dir failed: ${target}')
	}
	if cl_rc != 0 {
		return error('close dir failed: ${target}')
	}
}

pub fn save_cached_graph(cache_path string, g model.SolutionGraph) ! {
	lock_fd := acquire_cache_lock(cache_path, true)!
	defer {
		release_cache_lock(lock_fd)
	}
	// Never persist failed parses as clean cached entries.
	mut clean := model.SolutionGraph{
		schema_version: g.schema_version
		repo_root:      g.repo_root
		elf_lib_sig:    g.elf_lib_sig
		elf_kernels:    g.elf_kernels
		cpu_c_symbols:  g.cpu_c_symbols
		receipts:       g.receipts
		files:          map[string]model.FileGraph{}
	}
	for k, fg in g.files {
		if fg.parse_ok && is_safe_cache_rel_path(k) {
			clean.files[k] = fg
		}
	}
	tmp_path := '${cache_path}.tmp.${os.getpid()}.${os.getuid()}'
	encoded := json2.encode(clean)
	tfd := C.open(&char(tmp_path.str), C.O_CREAT | C.O_WRONLY | C.O_EXCL | C.O_NOFOLLOW
		| C.O_CLOEXEC, 0o600)
	if tfd < 0 {
		return error('failed to create temp cache ${tmp_path}')
	}
	raw_bytes := encoded.bytes()
	mut off := 0
	for off < raw_bytes.len {
		nw := C.write(tfd, unsafe { &u8(raw_bytes.data) + off }, u64(raw_bytes.len - off))
		if nw < 0 {
			if C.errno == C.EINTR {
				continue
			}
			if C.close(tfd) != 0 {
				eprintln('WARN [cache] close failed after write error on ${tmp_path}')
			}
			remove_temp_cache_warn(tmp_path)
			return error('write failed on temp cache ${tmp_path}')
		}
		if nw == 0 {
			if C.close(tfd) != 0 {
				eprintln('WARN [cache] close failed after short write on ${tmp_path}')
			}
			remove_temp_cache_warn(tmp_path)
			return error('short write failed on temp cache ${tmp_path}')
		}
		off += int(nw)
	}
	if C.fsync(tfd) != 0 {
		if C.close(tfd) != 0 {
			eprintln('WARN [cache] close failed after fsync error on ${tmp_path}')
		}
		remove_temp_cache_warn(tmp_path)
		return error('fsync failed on temp cache ${tmp_path}')
	}
	if C.close(tfd) != 0 {
		remove_temp_cache_warn(tmp_path)
		return error('close failed on temp cache ${tmp_path}')
	}
	os.mv(tmp_path, cache_path) or {
		remove_temp_cache_warn(tmp_path)
		return err
	}
	fsync_parent_dir(os.dir(cache_path))!
}

// settled_stat_sig_2s returns dev:inode:size:mtime_ns:ctime_ns only when both
// mtime and ctime are strictly older than now_ns - 2s; otherwise returns ''
// forcing fresh inspection across the 2-second racily-clean window.
pub fn settled_stat_sig_2s(path string, now_ns i64) string {
	mut st := C.stat{}
	if C.lstat(&char(path.str), &st) != 0 {
		return ''
	}
	mt_ns := i64(st.st_mtim.tv_sec) * 1_000_000_000 + i64(st.st_mtim.tv_nsec)
	ct_ns := i64(st.st_ctim.tv_sec) * 1_000_000_000 + i64(st.st_ctim.tv_nsec)
	if now_ns - mt_ns <= stat_sig_guard_ns || now_ns - ct_ns <= stat_sig_guard_ns {
		return ''
	}
	return '${st.st_dev}:${st.st_ino}:${st.st_size}:${mt_ns}:${ct_ns}'
}

pub fn elf_lib_signature(repo_root string) (string, string) {
	candidates := [
		os.join_path(repo_root, 'build/lib/sm_120/libes_kernels.so'),
		os.join_path(repo_root, 'bin/libes_kernels.so'),
	]
	now_ns := time.now().unix_nano()
	for c in candidates {
		if os.exists(c) {
			sig := settled_stat_sig_2s(c, now_ns)
			if sig.len == 0 {
				return c, ''
			}
			return c, '${c}:${sig}'
		}
	}
	return '', ''
}

pub fn load_elf_cuda_kernels(repo_root string) map[string]bool {
	mut out := map[string]bool{}
	lib_path, _ := elf_lib_signature(repo_root)
	if lib_path.len == 0 {
		return out
	}
	res := os.exec(['nm', '-D', '--defined-only', lib_path])
	if res.exit_code != 0 {
		return out
	}
	for line in res.output.split_into_lines() {
		parts := line.fields()
		if parts.len >= 3 {
			sym := parts[2]
			if sym.starts_with('es_') {
				out['C.${sym}'] = true
			}
		}
	}
	return out
}

// load_cpu_c_symbols indexes real C function definitions (including static inline helpers)
// from kernels/cpu/*.c, kernels/include/*.h, and src/loader/*.h using comment/string-aware
// multi-line parsing so C.es_* FFI verification checks BOTH libes_kernels.so (nm -D) AND
// compiled CPU C definitions without false prototype or comment hits.
pub fn load_cpu_c_symbols(repo_root string) map[string]bool {
	mut out := map[string]bool{}
	dirs := [
		os.join_path(repo_root, 'kernels/cpu'),
		os.join_path(repo_root, 'kernels/include'),
		os.join_path(repo_root, 'src/loader'),
	]
	for d in dirs {
		if !os.is_dir(d) {
			continue
		}
		entries := os.ls(d) or { continue }
		for name in entries {
			if !name.ends_with('.c') && !name.ends_with('.h') {
				continue
			}
			full := os.join_path(d, name)
			raw := os.read_file(full) or { continue }
			is_header := name.ends_with('.h')
			for info in parse_cpu_c_symbols_from_text(raw, is_header, full) {
				if is_c_symbol_exported_for_ffi(info, is_header) {
					out['C.${info.name}'] = true
				}
			}
		}
	}
	return out
}

fn is_flag_platform_token(tok string) bool {
	return tok in ['linux', 'darwin', 'macos', 'freebsd', 'openbsd', 'netbsd', 'windows',
		'android', 'ios', 'solaris', 'dragonfly', 'haiku', 'serenity', 'gnu', 'musl', 'glibc',
		'amd64', 'arm64', 'x64', 'x32', 'i386', 'riscv64']
}

fn extract_flag_c_paths(repo_root string, raw_src string) []string {
	real_root := os.real_path(repo_root).trim_right('/')
	if real_root.len == 0 {
		return []string{}
	}
	root_prefix := real_root + '/'
	mut out := []string{}
	mut seen := map[string]bool{}
	for raw_line in raw_src.split_into_lines() {
		line := raw_line.trim_space()
		if !line.starts_with('#flag ') && !line.starts_with('#flag\t') {
			continue
		}
		toks := line.fields()
		mut i := 1
		if i < toks.len && is_flag_platform_token(toks[i]) {
			i++
		}
		for i < toks.len {
			tok := toks[i].trim('\'"')
			if tok == '-I' || tok == '-L' || tok == '-isystem' || tok == '-include' {
				i += 2
				continue
			}
			if tok.starts_with('-') {
				i++
				continue
			}
			if tok.ends_with('.c') {
				resolved := if tok.starts_with('@VMODROOT/') {
					os.join_path(real_root, tok['@VMODROOT/'.len..])
				} else if tok.starts_with('@') {
					i++
					continue
				} else if tok.starts_with('/') {
					tok
				} else {
					os.join_path(real_root, tok)
				}
				if os.is_file(resolved) {
					canon := os.real_path(resolved)
					if canon.starts_with(root_prefix) && !(canon in seen) {
						seen[canon] = true
						out << canon
					}
				}
			}
			i++
		}
	}
	return out
}

fn index_flag_c_symbols_from_v(repo_root string, raw_src string, mut seen_files map[string]bool, mut out map[string]bool) {
	for c_path in extract_flag_c_paths(repo_root, raw_src) {
		if c_path in seen_files {
			continue
		}
		seen_files[c_path] = true
		raw := os.read_file(c_path) or {
			eprintln('[es-solution-graph] WARN: unreadable #flag C file ${c_path}: ${err}')
			continue
		}
		for info in parse_cpu_c_symbols_from_text(raw, false, c_path) {
			if is_c_symbol_exported_for_ffi(info, false) {
				out['C.${info.name}'] = true
			}
		}
	}
}

pub fn load_coverage_encounters(repo_root string) ?model.CoverageEncounters {
	path := os.join_path(repo_root, '.v3cache/coverage_encounters.json')
	if !os.exists(path) {
		return none
	}
	raw := os.read_file(path) or { return none }
	cov := json2.decode[model.CoverageEncounters](raw) or { return none }
	if cov.schema_version != 1 {
		return none
	}
	return cov
}

fn parse_covered_line_ranges(raw []string) []checks.LineRange {
	mut out := []checks.LineRange{cap: raw.len}
	for entry in raw {
		t := entry.trim_space()
		if t.len == 0 {
			continue
		}
		if t.contains('-') {
			s := t.all_before('-').int()
			e := t.all_after('-').int()
			if s > 0 && e >= s {
				out << checks.LineRange{ start: s, end: e }
			}
		} else {
			ln := t.int()
			if ln > 0 {
				out << checks.LineRange{ start: ln, end: ln }
			}
		}
	}
	return out
}

fn count_covered_overlap(start_line int, end_line int, ranges []checks.LineRange) int {
	if start_line <= 0 || end_line < start_line {
		return 0
	}
	mut total := 0
	for r in ranges {
		lo := if r.start > start_line { r.start } else { start_line }
		hi := if r.end < end_line { r.end } else { end_line }
		if hi >= lo {
			total += hi - lo + 1
		}
	}
	span := end_line - start_line + 1
	return if total > span { span } else { total }
}

pub fn apply_coverage_encounters(mut g model.SolutionGraph, cov model.CoverageEncounters) {
	mut by_file := map[string]model.CoverageEncounterFile{}
	for cf in cov.files {
		norm := cf.file.trim_left('./')
		by_file[norm] = cf
	}
	for path, mut fg in g.files {
		cf := by_file[path] or { continue }
		ranges := parse_covered_line_ranges(cf.covered_line_ranges)
		for mut n in fg.nodes {
			if ranges.len > 0 && n.kind in [model.node_kind_fn, model.node_kind_method, model.node_kind_test_fn] {
				end_l := if n.end_line >= n.line { n.end_line } else { n.line }
				span := if end_l >= n.line { end_l - n.line + 1 } else { 1 }
				hits := count_covered_overlap(n.line, end_l, ranges)
				n.covered_lines = hits
				n.executable_lines = span
				if hits == 0 {
					n.line_cov_pct = 0.0
					n.branch_cov_pct = 0.0
					n.covering_suites = []string{}
				} else {
					n.line_cov_pct = f64(hits) * 100.0 / f64(span)
					n.branch_cov_pct = cf.branch_pct
					n.covering_suites = cf.suites.clone()
					n.last_traced_ms = cf.last_hit_ms
				}
			} else {
				n.covered_lines = cf.covered_lines
				n.executable_lines = cf.executable_lines
				n.line_cov_pct = cf.line_pct
				n.branch_cov_pct = cf.branch_pct
				n.covering_suites = cf.suites.clone()
				n.last_traced_ms = cf.last_hit_ms
			}
		}
		g.files[path] = fg
	}
}

pub fn load_behavioral_receipts(receipt_dir string) []model.ReceiptEntry {
	mut out := []model.ReceiptEntry{}
	if receipt_dir.len == 0 || !os.is_dir(receipt_dir) {
		return out
	}
	entries := os.ls(receipt_dir) or { return out }
	for name in entries {
		if !name.ends_with('.receipt') {
			continue
		}
		raw := os.read_file(os.join_path(receipt_dir, name)) or { continue }
		for line in raw.split_into_lines() {
			trimmed := line.trim_space()
			if !trimmed.starts_with('PASS|') {
				continue
			}
			parts := trimmed.split('|')
			if parts.len >= 4 {
				out << model.ReceiptEntry{
					kind:      parts[1]
					target:    parts[2]
					test_name: parts[3]
				}
			}
		}
	}
	return out
}

pub fn apply_elf_and_receipts(mut g model.SolutionGraph) {
	mut verified_tests := map[string]bool{}
	mut verified_targets := map[string]bool{}
	for r in g.receipts {
		verified_tests[r.test_name] = true
		verified_targets[r.target] = true
	}
	for path, mut fg in g.files {
		for mut n in fg.nodes {
			if n.kind == model.node_kind_cuda_kernel {
				n.elf_verified = (n.name in g.elf_kernels) || (n.name in g.cpu_c_symbols)
			}
			if n.name in verified_tests || n.name in verified_targets {
				n.runtime_verified = true
			}
		}
		g.files[path] = fg
	}
}

fn is_tracked_dirty_source_path(p string) bool {
	if p.len == 0 {
		return false
	}
	for skip_pfx in ['build/', 'bin/', '.git/', '.v3cache/', '.reviews/'] {
		if p.starts_with(skip_pfx) {
			return false
		}
	}
	if p.ends_with('.v') && (p.starts_with('src/')
		|| ((p.starts_with('tools/es_cli/') || p.starts_with('tools/conformance/'))
		&& !p.ends_with('_test.v'))) {
		return true
	}
	if p == 'web/admin.html' || p == 'web/admin.js' {
		return true
	}
	return p.ends_with('.c') || p.ends_with('.h') || p.ends_with('.cu')
		|| p.ends_with('.cuh') || p.ends_with('.sh')
}

// exec_bounded_stdout runs argv capturing stdout up to max_bytes. If stdout
// exceeds max_bytes, the child process is terminated and an error is returned.
fn exec_bounded_stdout(argv []string, max_bytes int) !(int, string) {
	if argv.len == 0 || max_bytes <= 0 {
		return error('invalid exec_bounded_stdout arguments')
	}
	mut p := os.new_process(argv[0])
	if argv.len > 1 {
		p.set_args(argv[1..])
	}
	p.set_redirect_stdio()
	p.run()
	mut buf := []u8{len: 8192}
	mut out := []u8{}
	fd := p.stdio_fd[1]
	for {
		n := C.read(fd, buf.data, u64(buf.len))
		if n < 0 {
			if C.errno == C.EINTR {
				continue
			}
			p.signal_kill()
			p.wait()
			p.close()
			return error('stdout read failed (errno=${C.errno})')
		}
		if n == 0 {
			break
		}
		if out.len + int(n) > max_bytes {
			p.signal_kill()
			p.wait()
			p.close()
			return error('stdout exceeded maxBuffer (${max_bytes} bytes)')
		}
		out << buf[..int(n)]
	}
	p.wait()
	rc := p.code
	p.close()
	return rc, out.bytestr()
}

// probe_git_repo_state classifies repository state into fresh/dirty/stale/unknown
// using porcelain=v2 with --end-of-options and a bounded stdout capture cap.
pub fn probe_git_repo_state(repo_root string, max_bytes int) model.GitStatusProbe {
	canon_root := os.real_path(repo_root)
	if canon_root.len == 0 || !os.is_dir(canon_root) {
		return model.GitStatusProbe{
			state:  .unknown
			detail: 'invalid repo_root: ${repo_root}'
		}
	}
	cap := if max_bytes > 0 { max_bytes } else { max_git_stdout_bytes }
	rc, raw_out := exec_bounded_stdout([
		'/usr/bin/timeout',
		'-k',
		'2',
		'15',
		'/usr/bin/git',
		'-C',
		canon_root,
		'status',
		'--porcelain=v2',
		'--branch',
		'-z',
		'-uall',
		'--end-of-options',
		'--',
		'.',
	], cap) or {
		return model.GitStatusProbe{
			state:  .unknown
			detail: 'git status failed: ${err}'
		}
	}
	if rc != 0 {
		return model.GitStatusProbe{
			state:  .unknown
			detail: 'git status exited rc=${rc}'
		}
	}
	mut dirty := map[string]bool{}
	mut any_dirty := false
	mut ahead := 0
	mut behind := 0
	records := raw_out.split('\x00')
	mut i := 0
	for i < records.len {
		rec := records[i]
		i++
		if rec.len == 0 {
			continue
		}
		if rec.starts_with('# branch.ab ') {
			parts := rec.fields()
			if parts.len >= 4 {
				ahead = parts[2].trim_left('+').int()
				behind = parts[3].trim_left('-').int()
			}
			continue
		}
		if rec.starts_with('# ') {
			continue
		}
		if rec.starts_with('? ') {
			any_dirty = true
			p := rec[2..]
			if is_tracked_dirty_source_path(p) {
				dirty[p] = true
			}
			continue
		}
		if rec.starts_with('1 ') || rec.starts_with('u ') {
			any_dirty = true
			p := path_from_porcelain_v2(rec)
			if is_tracked_dirty_source_path(p) {
				dirty[p] = true
			}
			continue
		}
		if rec.starts_with('2 ') {
			any_dirty = true
			p := path_from_porcelain_v2(rec)
			if is_tracked_dirty_source_path(p) {
				dirty[p] = true
			}
			// Rename/copy emits extra origPath NUL token.
			i++
		}
	}
	mut dirty_files := dirty.keys()
	dirty_files.sort()
	stale_kind := if ahead > 0 && behind > 0 {
		model.GitStaleKind.diverged
	} else if behind > 0 {
		model.GitStaleKind.behind
	} else if ahead > 0 {
		model.GitStaleKind.ahead
	} else {
		model.GitStaleKind.none
	}
	state := if any_dirty {
		model.GitRepoState.dirty
	} else if stale_kind != .none {
		model.GitRepoState.stale
	} else {
		model.GitRepoState.fresh
	}
	return model.GitStatusProbe{
		state:       state
		stale_kind:  stale_kind
		dirty_files: dirty_files
		ahead:       ahead
		behind:      behind
		detail:      'ahead=${ahead} behind=${behind} dirty_tracked=${dirty_files.len}'
	}
}

fn path_from_porcelain_v2(rec string) string {
	// Ordinary: `1 <XY> <sub> <mH> <mI> <mW> <hH> <hI> <path>` (8 spaces before path)
	// Rename:   `2 <XY> <sub> <mH> <mI> <mW> <hH> <hI> <Xscore> <path>` (9 spaces before path)
	// Unmerged: `u <XY> <sub> <m1> <m2> <m3> <mW> <h1> <h2> <h3> <path>` (10 spaces before path)
	need_spaces := if rec.starts_with('2 ') {
		9
	} else if rec.starts_with('u ') {
		10
	} else {
		8
	}
	mut seen := 0
	for idx := 0; idx < rec.len; idx++ {
		if rec[idx] == ` ` {
			seen++
			if seen == need_spaces {
				return rec[idx + 1..]
			}
		}
	}
	return ''
}

pub fn git_dirty_source_files(repo_root string) ![]string {
	probe := probe_git_repo_state(repo_root, max_git_stdout_bytes)
	if probe.state == .unknown {
		return error('git_dirty_source_files: ${probe.detail}')
	}
	return probe.dirty_files
}

// build_or_update_graph performs an incremental (or forced full) AST graph build.
pub fn build_or_update_graph(repo_root string, prev ?model.SolutionGraph, force_full bool, receipt_dir string) (model.SolutionGraph, model.GraphStats) {
	files := discover_source_files(repo_root)
	_, cur_sig := elf_lib_signature(repo_root)
	mut elf_map := map[string]bool{}
	if !force_full {
		if p := prev {
			if p.elf_lib_sig == cur_sig && cur_sig.len > 0 {
				elf_map = p.elf_kernels.clone()
			} else {
				elf_map = load_elf_cuda_kernels(repo_root)
			}
		} else {
			elf_map = load_elf_cuda_kernels(repo_root)
		}
	} else {
		elf_map = load_elf_cuda_kernels(repo_root)
	}
	mut g := model.SolutionGraph{
		schema_version: model.graph_schema_version
		repo_root:      repo_root
		elf_lib_sig:    cur_sig
		elf_kernels:    elf_map
		cpu_c_symbols:  load_cpu_c_symbols(repo_root)
		receipts:       load_behavioral_receipts(receipt_dir)
		files:          map[string]model.FileGraph{}
	}
	mut stats := model.GraphStats{
		total_files: files.len
	}
	prev_files := if p := prev { p.files } else { map[string]model.FileGraph{} }

	mut seen_flag_c := map[string]bool{}
	for rel in files {
		abs_path := os.join_path(repo_root, rel)
		mut read_ok := true
		raw_bytes := os.read_bytes(abs_path) or {
			read_ok = false
			[]u8{}
		}
		raw_src := raw_bytes.bytestr()
		if read_ok && rel.ends_with('.v') && raw_src.contains('#flag') {
			index_flag_c_symbols_from_v(repo_root, raw_src, mut seen_flag_c, mut g.cpu_c_symbols)
		}
		sha := if read_ok { sha256.hexhash(raw_src) } else { '' }
		if !force_full {
			if cached := prev_files[rel] {
				if cached.parse_ok && cached.sha256 == sha && sha.len > 0
					&& cached.api_sig_sha256.len > 0 {
					g.files[rel] = cached
					stats.cached_files++
					continue
				}
			}
		}
		mut fg := if rel.ends_with('.v') {
			extract_file_ast(abs_path, rel, sha)
		} else {
			extract_ui_file(abs_path, rel, sha)
		}
		fg.api_sig_sha256 = compute_api_sig_sha256(rel, raw_src, sha, fg)
		if !fg.parse_ok {
			stats.failed_parses++
		}
		g.files[rel] = fg
		stats.parsed_files++
	}
	apply_elf_and_receipts(mut g)
	if cov := load_coverage_encounters(repo_root) {
		apply_coverage_encounters(mut g, cov)
	}
	collect_graph_stats(g, mut stats)
	return g, stats
}

pub fn collect_graph_stats(g model.SolutionGraph, mut stats model.GraphStats) {
	mut seen_nodes := map[string]bool{}
	for _, fg in g.files {
		for n in fg.nodes {
			if n.id in seen_nodes {
				continue
			}
			seen_nodes[n.id] = true
			stats.total_nodes++
			match n.kind {
				model.node_kind_file { stats.file_nodes++ }
				model.node_kind_fn { stats.fn_nodes++ }
				model.node_kind_method { stats.method_nodes++ }
				model.node_kind_struct { stats.struct_nodes++ }
				model.node_kind_field { stats.field_nodes++ }
				model.node_kind_http_route { stats.http_route_nodes++ }
				model.node_kind_ui_dom, model.node_kind_ui_handler { stats.ui_nodes++ }
				model.node_kind_test_fn { stats.test_nodes++ }
				model.node_kind_cuda_kernel {
					stats.cuda_kernel_nodes++
					if n.elf_verified {
						stats.elf_verified_kernels++
					}
				}
				else {}
			}
			if n.runtime_verified {
				stats.runtime_verified_nodes++
			}
		}
		for e in fg.edges {
			stats.total_edges++
			match e.kind {
				model.edge_kind_calls { stats.call_edges++ }
				model.edge_kind_ffi_binds { stats.ffi_binds_edges++ }
				model.edge_kind_reads_field { stats.reads_field_edges++ }
				model.edge_kind_writes_field { stats.writes_field_edges++ }
				model.edge_kind_knob_desc { stats.knob_desc_edges++ }
				model.edge_kind_handles_route { stats.handles_route_edges++ }
				model.edge_kind_covers_test { stats.covers_test_edges++ }
				else {}
			}
		}
	}
}
