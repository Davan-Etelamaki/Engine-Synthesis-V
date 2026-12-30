// Scope: Single-pass multi-target bundled C coverage (--mode ccov) configuration,
// target-map SHA-256 cache-key isolation, clang-23 compiler preference, and
// coverage wrapper environment assembly for es_test_runner.
module main

import crypto.sha256
import os

// resolve_preferred_cc returns the preferred host C compiler executable path/name
// in priority order: clang-23 -> clang -> gcc.
fn resolve_preferred_cc() string {
	for cand in ['clang-23', 'clang', 'gcc'] {
		if path := os.find_abs_path_of_executable(cand) {
			if path.len > 0 {
				return cand
			}
		}
	}
	return 'gcc'
}

fn validate_ccov_config(cfg RunnerConfig, timeout_explicit bool) ! {
	if cfg.mode != 'ccov' {
		return
	}
	if cfg.cc_wrap.trim_space().len == 0 {
		return error('--mode ccov requires --cc-wrap')
	}
	if cfg.cov_target_map.trim_space().len == 0 {
		return error('--mode ccov requires --cov-target-map')
	}
	if cfg.cov_linked_dir.trim_space().len == 0 {
		return error('--mode ccov requires --cov-linked-dir')
	}
	if cfg.cov_gcda_dir.trim_space().len == 0 {
		return error('--mode ccov requires --cov-gcda-dir')
	}
	if timeout_explicit || cfg.timeout_sec != 30 {
		if cfg.timeout_sec <= 0 || cfg.timeout_sec > 30 {
			return error('--mode ccov requires --timeout in [1..30], got ${cfg.timeout_sec}')
		}
	}
}

struct CcovTargetEntry {
	base        string
	target_file string
	obj_file    string
}

fn is_elf_magic(path string) bool {
	mut f := os.open(path) or { return false }
	defer {
		f.close()
	}
	mut buf := []u8{len: 4}
	n := f.read_bytes_into(0, mut buf) or { return false }
	return n >= 4 && buf[0] == 0x7f && buf[1] == `E` && buf[2] == `L` && buf[3] == `F`
}

// is_cacheable_system_cc mirrors V 0.5.3 native_compiler_cache.v: only ELF
// system compilers in /usr/bin or /bin (or Debian/Ubuntu llvm-N/bin symlinks)
// keep v3_thirdparty_objs caching enabled for shipped runtime/mbedtls C files.
fn is_cacheable_system_cc(path string) bool {
	dir := os.dir(path)
	if dir !in ['/usr/bin', '/bin'] {
		return false
	}
	name := os.file_name(path)
	base := name.trim_right('0123456789').trim_right('-')
	if base !in ['cc', 'gcc', 'clang'] {
		return false
	}
	resolved := os.real_path(path)
	rdir := os.dir(resolved)
	if rdir !in ['/usr/bin', '/bin'] {
		if !(rdir.starts_with('/usr/lib/llvm-') && os.file_name(rdir) == 'bin'
			&& os.dir(rdir).all_after_last('llvm-').bytes().all(it.is_digit())) {
			return false
		}
	}
	return is_elf_magic(resolved)
}

// resolve_cacheable_ccov_cc selects the newest system ELF compiler accepted by
// V 0.5.3's v3_thirdparty_objs cache (preferring /usr/bin/clang-N -> clang -> gcc).
fn resolve_cacheable_ccov_cc() string {
	entries := os.ls('/usr/bin') or { []string{} }
	mut clang_vers := []int{}
	mut clang_paths := map[int]string{}
	mut has_unver_clang := false
	for name in entries {
		if name == 'clang' {
			p := '/usr/bin/clang'
			if is_cacheable_system_cc(p) {
				has_unver_clang = true
			}
		} else if name.starts_with('clang-') {
			ver_s := name['clang-'.len..]
			if ver_s.len > 0 && ver_s.bytes().all(it.is_digit()) {
				p := '/usr/bin/${name}'
				if is_cacheable_system_cc(p) {
					v := ver_s.int()
					clang_vers << v
					clang_paths[v] = p
				}
			}
		}
	}
	if clang_vers.len > 0 {
		clang_vers.sort(a > b)
		return clang_paths[clang_vers[0]]
	}
	if has_unver_clang {
		return '/usr/bin/clang'
	}
	for cand in ['/usr/bin/gcc-14', '/usr/bin/gcc', '/usr/bin/cc'] {
		if is_cacheable_system_cc(cand) {
			return cand
		}
	}
	return resolve_preferred_cc()
}

fn load_ccov_target_map(cov_target_map string) ![]CcovTargetEntry {
	text := os.read_file(cov_target_map) or {
		return error('failed to read --cov-target-map ${cov_target_map}: ${err}')
	}
	mut entries := []CcovTargetEntry{}
	for raw_line in text.split_into_lines() {
		line := raw_line.trim_space()
		if line.len == 0 {
			continue
		}
		parts := line.split('|')
		if parts.len != 3 || parts[0].trim_space().len == 0 || parts[1].trim_space().len == 0
			|| parts[2].trim_space().len == 0 {
			return error('malformed --cov-target-map line: ${line}')
		}
		obj := parts[2].trim_space()
		if !os.is_file(obj) {
			return error('missing instrumented target object: ${obj}')
		}
		entries << CcovTargetEntry{
			base:        parts[0].trim_space()
			target_file: parts[1].trim_space()
			obj_file:    obj
		}
	}
	if entries.len == 0 {
		return error('--cov-target-map has no entries: ${cov_target_map}')
	}
	return entries
}

fn match_ccov_flag_token(tok string, targets []CcovTargetEntry) ?CcovTargetEntry {
	for t in targets {
		if tok == t.target_file || tok == '${t.base}.c' || tok.ends_with('/${t.base}.c') {
			return t
		}
	}
	return none
}

fn patch_farm_v_dir_for_ccov(dir string, targets []CcovTargetEntry, mut patched map[string]bool) ! {
	entries := os.ls(dir) or { return }
	for name in entries {
		p := os.join_path(dir, name)
		if os.is_dir(p) && !os.is_link(p) {
			patch_farm_v_dir_for_ccov(p, targets, mut patched)!
			continue
		}
		if !name.ends_with('.v') {
			continue
		}
		content := os.read_file(p) or { continue }
		if !content.contains('#flag') {
			continue
		}
		mut changed := false
		mut out_lines := []string{}
		for line in content.split_into_lines() {
			trimmed := line.trim_space()
			if trimmed.starts_with('#flag ') || trimmed.starts_with('#flag\t') {
				fields := trimmed.fields()
				mut new_fields := fields.clone()
				mut matched_line := false
				for fi := 1; fi < fields.len; fi++ {
					tok := fields[fi].trim('"\'')
					if t := match_ccov_flag_token(tok, targets) {
						new_fields[fi] = t.obj_file
						patched[t.base] = true
						matched_line = true
					}
				}
				if matched_line {
					flag_col := line.index('#flag') or { 0 }
					out_lines << '${line[..flag_col]}${new_fields.join(' ')}'
					changed = true
					continue
				}
			}
			out_lines << line
		}
		if changed {
			// Remove only the farm symlink before writing so repo sources stay untouched.
			os.rm(p)!
			mut final_text := out_lines.join('\n')
			if content.ends_with('\n') {
				final_text += '\n'
			}
			os.write_file(p, final_text)!
		}
	}
}

fn patch_farm_for_ccov(farm string, targets []CcovTargetEntry) ![]string {
	mut patched := map[string]bool{}
	src_dir := os.join_path(farm, 'src')
	if os.is_dir(src_dir) {
		patch_farm_v_dir_for_ccov(src_dir, targets, mut patched)!
	}
	mut bases := patched.keys()
	bases.sort()
	return bases
}

fn append_ccov_v_args(link_cc string, mut args []string) {
	args << '-cc'
	args << link_cc
	is_clang := os.file_name(link_cc).contains('clang')
	args << '-cflags'
	if is_clang {
		args << '-O0 -g0 -Wno-incompatible-pointer-types -Wno-unused-function -Wno-unused-variable -Wno-unused-parameter -Wno-unused-label -Wno-parentheses-equality -Wno-format -Wno-sign-compare -Wno-missing-field-initializers -Wno-int-conversion'
	} else {
		args << '-O0 -g0 -Wno-incompatible-pointer-types -Wno-unused-function -Wno-unused-variable -Wno-unused-parameter -Wno-unused-label -Wno-format -Wno-sign-compare -Wno-missing-field-initializers -Wno-int-conversion'
	}
	mut ld_parts := []string{}
	if _ := os.find_abs_path_of_executable('ld.lld') {
		ld_parts << '-fuse-ld=lld'
	}
	ld_parts << resolve_libgcov_arg(link_cc)
	args << '-ldflags'
	args << ld_parts.join(' ')
}

fn extract_gcov_marker_symbols(obj_path string) ![]string {
	// allow-spawn: inspect __gcov_ marker symbols in compiled instrumented object
	res := os.exec(['nm', '--defined-only', obj_path])
	if res.exit_code != 0 {
		return error('nm failed on ${obj_path}: ${res.output}')
	}
	mut global_es := []string{}
	mut global_other := []string{}
	mut local_syms := []string{}
	mut seen := map[string]bool{}
	for line in res.output.split_into_lines() {
		fields := line.fields()
		if fields.len < 3 {
			continue
		}
		typ := fields[1]
		sym := fields[2]
		if !(sym.starts_with('__gcov_.') || sym.starts_with('__gcov0.')) || seen[sym] {
			continue
		}
		seen[sym] = true
		is_global := typ.len > 0 && typ[0] >= `A` && typ[0] <= `Z`
		if is_global && sym.contains('es_') {
			global_es << sym
		} else if is_global {
			global_other << sym
		} else {
			local_syms << sym
		}
	}
	mut markers := []string{cap: global_es.len + global_other.len + local_syms.len}
	markers << global_es
	markers << global_other
	markers << local_syms
	if markers.len == 0 {
		return error('instrumented object ${obj_path} contains no __gcov_ marker symbols')
	}
	return markers
}

fn verify_and_mark_ccov_linked(bin_path string, cov_target_map string, linked_dir string) ! {
	targets := load_ccov_target_map(cov_target_map)!
	// allow-spawn: verify linked __gcov_ symbols in instrumented test binary
	res := os.exec(['nm', '--defined-only', bin_path])
	if res.exit_code != 0 {
		return error('nm failed on ccov binary ${bin_path}: ${res.output}')
	}
	mut bin_syms := map[string]bool{}
	for line in res.output.split_into_lines() {
		fields := line.fields()
		if fields.len >= 3 {
			bin_syms[fields[2]] = true
		}
	}
	os.mkdir_all(linked_dir)!
	mut matched := 0
	for t in targets {
		markers := extract_gcov_marker_symbols(t.obj_file)!
		mut hit := false
		for m in markers {
			if bin_syms[m] {
				hit = true
				break
			}
		}
		if hit {
			os.write_file(os.join_path(linked_dir, '${t.base}.linked'), '')!
			matched++
		}
	}
	if matched == 0 {
		return error('ccov binary ${bin_path} links zero instrumented targets from ${cov_target_map}')
	}
}

fn prepare_ccov_run_env(cfg RunnerConfig, bin_path string, mut run_env map[string]string) ! {
	apply_hermetic_cpu_env(mut run_env)
	run_env['GCOV_PREFIX'] = cfg.cov_gcda_dir
	run_env['GCOV_PREFIX_STRIP'] = '0'
	verify_and_mark_ccov_linked(bin_path, cfg.cov_target_map, cfg.cov_linked_dir)!
}

fn load_ccov_target_obj_shas(targets []CcovTargetEntry) !map[string]string {
	mut shas := map[string]string{}
	for t in targets {
		obytes := os.read_bytes(t.obj_file) or {
			return error('failed to read instrumented target object ${t.obj_file}: ${err}')
		}
		shas[t.base] = sha256.sum(obytes).hex()
	}
	return shas
}

fn extract_v_file_ccov_bases(abs_path string, targets []CcovTargetEntry) []string {
	content := os.read_file(abs_path) or { return []string{} }
	if !content.contains('#flag') {
		return []string{}
	}
	mut seen := map[string]bool{}
	mut out := []string{}
	for line in content.split_into_lines() {
		trimmed := line.trim_space()
		if !(trimmed.starts_with('#flag ') || trimmed.starts_with('#flag\t')) {
			continue
		}
		fields := trimmed.fields()
		for fi := 1; fi < fields.len; fi++ {
			tok := fields[fi].trim('"\'')
			if t := match_ccov_flag_token(tok, targets) {
				if !seen[t.base] {
					seen[t.base] = true
					out << t.base
				}
			}
		}
	}
	return out
}

fn collect_job_ccov_map_sha(repo string, files []string, queue []string, pkg_non_test_files map[string][]string, targets []CcovTargetEntry, obj_shas map[string]string, mut file_bases_memo map[string][]string) string {
	mut seen_files := map[string]bool{}
	mut seen_bases := map[string]bool{}
	mut bases := []string{}
	mut scan_files := []string{cap: files.len + queue.len * 4}
	for f in files {
		if !seen_files[f] {
			seen_files[f] = true
			scan_files << f
		}
	}
	for p in queue {
		if pfiles := pkg_non_test_files[p] {
			for pf in pfiles {
				if !seen_files[pf] {
					seen_files[pf] = true
					scan_files << pf
				}
			}
		}
	}
	for rel in scan_files {
		mut mb := []string{}
		if cached := file_bases_memo[rel] {
			mb = cached.clone()
		} else {
			mb = extract_v_file_ccov_bases(os.join_path(repo, rel), targets)
			file_bases_memo[rel] = mb
		}
		for b in mb {
			if !seen_bases[b] {
				seen_bases[b] = true
				bases << b
			}
		}
	}
	if bases.len == 0 {
		return 'none'
	}
	bases.sort()
	mut hasher := sha256.new()
	for b in bases {
		hasher.write('base:${b}\nsha:${obj_shas[b]}\n'.bytes()) or {}
	}
	return hasher.sum([]).hex()
}

fn resolve_libgcov_arg(cc_bin string) string {
	// Query gcc first so libgcov.a matches the gcc toolchain compiling
	// --coverage kernel objects (avoids clang-23 picking a newer GCC's libgcov.a).
	if gcc_path := os.find_abs_path_of_executable('gcc') {
		// allow-spawn: query gcc for libgcov.a archive path
		gres := os.exec([gcc_path, '-print-file-name=libgcov.a'])
		if gres.exit_code == 0 {
			p := gres.output.trim_space()
			if p.len > 0 && p != 'libgcov.a' && os.is_file(p) {
				return p
			}
		}
	}
	// allow-spawn: fallback query to cc_bin for libgcov.a archive path
	res := os.exec([cc_bin, '-print-file-name=libgcov.a'])
	if res.exit_code == 0 {
		p := res.output.trim_space()
		if p.len > 0 && p != 'libgcov.a' && os.is_file(p) {
			return p
		}
	}
	return '-lgcov'
}

fn resolve_effective_ccov_link_cc(raw string) string {
	trimmed := raw.trim_space()
	if trimmed.len == 0 {
		return resolve_cacheable_ccov_cc()
	}
	if trimmed.starts_with('/') {
		return trimmed
	}
	abs := os.find_abs_path_of_executable(trimmed) or { '' }
	if abs.len > 0 && is_cacheable_system_cc(abs) {
		return abs
	}
	if abs.len > 0 {
		return abs
	}
	return trimmed
}

fn build_ccov_env(base_env map[string]string, cfg RunnerConfig, vtmp string, vcache string) map[string]string {
	// Keep VTMP persistent under vcache so V 0.5.3 reuses v3_thirdparty_objs
	// across bundles and runs instead of deleting 68+ compiled C objects per job.
	mut shared_vtmp := vtmp
	if vcache.len > 0 {
		p := os.join_path(vcache, 'vtmp_ccov')
		if os.is_dir(p) {
			shared_vtmp = p
		} else {
			os.mkdir_all(p) or {
				eprintln('[test_runner] WARN: mkdir_all(${p}) failed, falling back to per-job vtmp: ${err}')
			}
			if os.is_dir(p) {
				shared_vtmp = p
			}
		}
	}
	mut env := build_gpu_env(base_env, '', shared_vtmp, vcache)
	env['ES_COV_TARGET_MAP'] = cfg.cov_target_map
	env['ES_COV_LINKED_DIR'] = cfg.cov_linked_dir
	env['GCOV_PREFIX'] = cfg.cov_gcda_dir
	env['GCOV_PREFIX_STRIP'] = '0'
	link_cc := resolve_effective_ccov_link_cc(env['ES_COV_LINK_CC'] or { '' })
	env['ES_COV_LINK_CC'] = link_cc
	if existing := env['ES_COV_LLD_FLAG'] {
		if existing.trim_space().len == 0 {
			if _ := os.find_abs_path_of_executable('ld.lld') {
				env['ES_COV_LLD_FLAG'] = '-fuse-ld=lld'
			}
		}
	} else if _ := os.find_abs_path_of_executable('ld.lld') {
		env['ES_COV_LLD_FLAG'] = '-fuse-ld=lld'
	}
	if existing := env['ES_COV_CCACHE_BIN'] {
		if existing.trim_space().len == 0 {
			if cp := os.find_abs_path_of_executable('ccache') {
				env['ES_COV_CCACHE_BIN'] = cp
			}
		}
	} else if cp := os.find_abs_path_of_executable('ccache') {
		env['ES_COV_CCACHE_BIN'] = cp
	}
	if existing := env['ES_COV_GCOV_LINK_ARG'] {
		if existing.trim_space().len == 0 {
			env['ES_COV_GCOV_LINK_ARG'] = resolve_libgcov_arg(link_cc)
		}
	} else {
		env['ES_COV_GCOV_LINK_ARG'] = resolve_libgcov_arg(link_cc)
	}
	return env
}

fn append_preferred_cc_args(ccm string, mut args []string) {
	if ccm == 'tcc' {
		args << '-cc'
		args << 'tcc'
		return
	}
	cc := resolve_preferred_cc()
	args << '-cc'
	args << cc
	args << '-cflags'
	args << if ccm == 'gcc_o2' { '-O2' } else { '-O0' }
}

// append_gpu_o2_cc_args uses a cacheable system ELF compiler (/usr/bin/clang-23 -> clang -> gcc)
// with lld so V 0.5.3 reuses v3_thirdparty_objs when compiling -O2 GPU test bundles.
fn append_gpu_o2_cc_args(mut args []string) {
	args << '-cc'
	args << resolve_cacheable_ccov_cc()
	mut cflags := '-O2 -pipe'
	if _ := os.find_abs_path_of_executable('ld.lld') {
		cflags = '-O2 -pipe -fuse-ld=lld'
	}
	args << '-cflags'
	args << cflags
}

// resolve_cacheable_cc_tier_sig returns a deterministic 16-hex signature binding
// the resolved system C compiler binary digest, optimization flag, and lld state.
fn resolve_cacheable_cc_tier_sig(opt_flag string) string {
	cc := resolve_cacheable_ccov_cc()
	lld := if _ := os.find_abs_path_of_executable('ld.lld') { 'lld=1' } else { 'lld=0' }
	return sha256.sum('${ccov_link_cc_digest(cc)}|${opt_flag}|${lld}'.bytes()).hex()[..16]
}

fn compute_ccov_wrap_sha(cc_wrap string) !string {
	data := os.read_bytes(cc_wrap) or {
		return error('failed to read --cc-wrap ${cc_wrap}: ${err}')
	}
	if data.len == 0 {
		return error('--cc-wrap is empty: ${cc_wrap}')
	}
	return sha256.sum(data).hex()
}

fn ccov_link_cc_digest(link_cc string) string {
	trimmed := link_cc.trim_space()
	if trimmed.len == 0 {
		return 'empty'
	}
	abs := if trimmed.starts_with('/') {
		trimmed
	} else {
		os.find_abs_path_of_executable(trimmed) or { trimmed }
	}
	if !os.is_file(abs) {
		return '${trimmed}:missing'
	}
	st := os.stat(abs) or { return '${abs}:stat_err' }
	data := os.read_bytes(abs) or { return '${abs}:${st.size}:${st.mtime}:read_err' }
	return '${abs}:${st.size}:${st.mtime}:${sha256.sum(data).hex()}'
}

fn build_ccov_cache_key_suffix(cfg RunnerConfig, ccov_map_sha string, ccov_wrap_sha string, link_cc string) string {
	// Exclude per-run temp cov_linked_dir/cov_gcda_dir/cov_target_map from the binary key;
	// verify_and_mark_ccov_linked writes fresh .linked markers into the current run's dir.
	env_sig := collect_runner_behavior_env_sig()
	cc_sig := ccov_link_cc_digest(link_cc)
	return 'ccov_wrap:${cfg.cc_wrap}:${ccov_wrap_sha}\nccov_map:${ccov_map_sha}\nccov_cc:${link_cc}\nccov_cc_sig:${cc_sig}\nccov_env:${env_sig}\n'
}
