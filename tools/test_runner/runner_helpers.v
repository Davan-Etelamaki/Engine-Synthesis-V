// Scope: File hashing, import extraction, directory collection, parallel stat-indexed
// hashing, and V compiler version resolution helpers for es_test_runner.
module main

import crypto.sha256
import os

fn bytes_need_exclusive_gpu(data []u8) bool {
	if data.len == 0 {
		return false
	}
	s := unsafe { tos(data.data, data.len) }
	return s.contains('mem_get_info') || s.contains('free_vram') || s.contains('vram_free')
}

fn hash_file_fast(abs_path string) !(string, []string, bool) {
	h, imps, eg, _ := hash_file_with_meta(abs_path)!
	return h, imps, eg
}

fn hash_file_with_meta(abs_path string) !(string, []string, bool, DepFileMeta) {
	is_v := abs_path.ends_with('.v')
	is_c := abs_path.ends_with('.c') || abs_path.ends_with('.h') || abs_path.ends_with('.cuh')
		|| abs_path.ends_with('.cu')
	fd := C.open(&char(abs_path.str), C.O_RDONLY)
	if fd < 0 {
		return error('open failed: ${abs_path}')
	}
	mut st := C.stat{}
	if C.fstat(fd, &st) != 0 {
		C.close(fd)
		return error('fstat failed: ${abs_path}')
	}
	if (st.st_mode & s_ifmt) != s_ifreg || st.st_size <= 0 {
		C.close(fd)
		return sha256.sum([]u8{}).hex(), []string{}, false, DepFileMeta{}
	}
	sz := u64(st.st_size)
	raw := C.mmap(unsafe { nil }, sz, C.PROT_READ, C.MAP_PRIVATE, fd, 0)
	C.close(fd)
	if raw == unsafe { voidptr(i64(-1)) } {
		return error('mmap failed: ${abs_path}')
	}
	data := unsafe { (&u8(raw)).vbytes(int(st.st_size)) }
	digest := sha256.sum(data).hex()
	mut imports := []string{}
	mut excl_gpu := false
	mut dmeta := DepFileMeta{}
	if is_v {
		imports = extract_v_imports(data)
		dmeta = extract_v_dep_meta(data)
		dmeta.sym_meta = extract_v_file_sym_meta(data)
		if abs_path.ends_with('_gpu_test.v') || abs_path.ends_with('_gpu_integration_test.v') {
			excl_gpu = bytes_need_exclusive_gpu(data)
		}
	} else if is_c {
		collect_es := abs_path.ends_with('.cu') || abs_path.ends_with('.cuh')
			|| abs_path.ends_with('.h')
		dmeta = extract_c_dep_meta(data, collect_es)
	}
	C.munmap(raw, sz)
	return digest, imports, excl_gpu, dmeta
}

fn extract_v_imports(data []u8) []string {
	mut out := []string{}
	mut i := 0
	n := data.len
	for i < n {
		// Skip leading spaces/tabs on line.
		for i < n && (data[i] == ` ` || data[i] == `\t`) {
			i++
		}
		if i + 7 < n && data[i] == `i` && data[i + 1] == `m` && data[i + 2] == `p`
			&& data[i + 3] == `o` && data[i + 4] == `r` && data[i + 5] == `t`
			&& (data[i + 6] == ` ` || data[i + 6] == `\t`) {
			mut j := i + 7
			for j < n && (data[j] == ` ` || data[j] == `\t`) {
				j++
			}
			start := j
			for j < n && ((data[j] >= `a` && data[j] <= `z`) || (data[j] >= `A` && data[j] <= `Z`)
				|| (data[j] >= `0` && data[j] <= `9`) || data[j] == `_` || data[j] == `.`) {
				j++
			}
			if j > start {
				mod_name := unsafe { tos(&data[start], j - start) }.clone()
				if mod_name !in out {
					out << mod_name
				}
			}
		}
		// Advance to next line.
		for i < n && data[i] != `\n` {
			i++
		}
		if i < n {
			i++
		}
	}
	return out
}

fn walk_collect_web_admin(repo string, mut out []string) {
	for wf in ['web/admin.html', 'web/admin.js'] {
		if os.is_file(os.join_path(repo, wf)) {
			out << wf
		}
	}
	admin_dir := os.join_path(repo, 'web', 'admin')
	if os.is_dir(admin_dir) {
		walk_collect_all_files(admin_dir, 'web/admin', mut out)
	}
}

fn walk_collect_all_files(base_dir string, prefix string, mut out []string) {
	entries := os.ls(base_dir) or { return }
	for name in entries {
		if name.starts_with('.') {
			continue
		}
		full := os.join_path(base_dir, name)
		rel := '${prefix}/${name}'
		if os.is_link(full) {
			continue
		}
		if os.is_dir(full) {
			walk_collect_all_files(full, rel, mut out)
		} else if os.is_file(full) {
			out << rel
		}
	}
}

fn walk_collect(base_dir string, prefix string, exts []string, mut out []string) {
	if !os.is_dir(base_dir) {
		return
	}
	entries := os.ls(base_dir) or { return }
	for name in entries {
		if name.starts_with('.') || name.starts_with('_es_gpu_bundle_')
			|| name.starts_with('_es_bundle_') || name.starts_with('_es_vcov_bundle_') {
			continue
		}
		full := os.join_path(base_dir, name)
		rel := if prefix.len > 0 { '${prefix}/${name}' } else { name }
		if os.is_link(full) {
			continue
		}
		if os.is_dir(full) {
			walk_collect(full, rel, exts, mut out)
		} else if os.is_file(full) {
			for ext in exts {
				if name.ends_with(ext) {
					out << rel
					break
				}
			}
		}
	}
}

fn hash_files_parallel(repo string, rels []string, workers int) ![]FileHashEntry {
	n := rels.len
	if n == 0 {
		return []FileHashEntry{}
	}
	stat_idx := load_stat_index(repo)
	now_ns := current_unix_ns()
	mut entries := []FileHashEntry{len: n}
	mut updates := []StatIndexEntry{}
	mut w := workers
	if w < 1 {
		w = 1
	}
	if w > n {
		w = n
	}
	if w == 1 || n < 32 {
		for i, rel in rels {
			e, se, hit := hash_entry_with_stat_index(repo, rel, now_ns, stat_idx)!
			entries[i] = e
			if !hit && se.stat_sig.len > 0 {
				updates << se
			}
		}
		persist_stat_index_updates(repo, updates)
		return entries
	}
	mut threads := []thread ![]StatIndexEntry{}
	chunk := (n + w - 1) / w
	for t := 0; t < w; t++ {
		start := t * chunk
		if start >= n {
			break
		}
		mut end := start + chunk
		if end > n {
			end = n
		}
		threads << spawn fn [repo, rels, start, end, now_ns, stat_idx] (mut entries []FileHashEntry) ![]StatIndexEntry {
			mut local_up := []StatIndexEntry{}
			for i := start; i < end; i++ {
				e, se, hit := hash_entry_with_stat_index(repo, rels[i], now_ns, stat_idx)!
				entries[i] = e
				if !hit && se.stat_sig.len > 0 {
					local_up << se
				}
			}
			return local_up
		}(mut entries)
	}
	for th in threads {
		local_up := th.wait()!
		updates << local_up
	}
	persist_stat_index_updates(repo, updates)
	return entries
}

fn resolve_v_version(v_bin string, repo string, base_env map[string]string) string {
	rc, out := run_proc_capture(v_bin, ['-version'], repo, base_env)
	if rc == 0 {
		ver := out.trim_space()
		if ver.len > 0 {
			return ver
		}
	}
	// Fallback for mock v binaries in self-tests: bind to binary content hash.
	h, _, _ := hash_file_fast(v_bin) or { return 'unknown' }
	return 'bin:${h}'
}

fn line_has_shared_c_decl(trimmed string) bool {
	mut s := trimmed
	if s.starts_with('template') && s.len > 8 && (s[8] == `<` || s[8] == ` ` || s[8] == `\t`) {
		mut p := 8
		for p < s.len && (s[p] == ` ` || s[p] == `\t`) {
			p++
		}
		if p < s.len && s[p] == `<` {
			mut depth := 1
			p++
			for p < s.len && depth > 0 {
				if s[p] == `<` {
					depth++
				} else if s[p] == `>` {
					depth--
				}
				p++
			}
			if depth == 0 {
				s = s[p..].trim_space()
			}
		}
	}
	for {
		if s.starts_with('static') && s.len > 6 && (s[6] == ` ` || s[6] == `\t`) {
			s = s[6..].trim_space()
		} else if s.starts_with('inline') && s.len > 6 && (s[6] == ` ` || s[6] == `\t`) {
			s = s[6..].trim_space()
		} else {
			break
		}
	}
	for kw in ['typedef', 'struct', 'enum', 'union', 'constexpr', 'using'] {
		if s.starts_with(kw) && s.len > kw.len && (s[kw.len] == ` ` || s[kw.len] == `\t`) {
			return true
		}
	}
	return false
}
