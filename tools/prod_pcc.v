module main

// Parallel C-chunk compiler and content-hashed object cache for `-prod` builds.
// Consumes a `v -generate-c-project <dir>` output (`src.c` + `build_command.txt`),
// splits generated C function bodies into hash-bucketed translation units sharing
// a precompiled declaration header (PCH on clang), compiles chunks and support C
// files in parallel across all CPU cores with header-tracked caching, and links
// the final executable atomically.

import crypto.sha256
import os
import runtime
import strings
import sync
import time
import v.modulecache

struct Config {
mut:
	cproj_dir string
	out_path  string
	cache_dir string
	ccache    string
	jobs      int = runtime.nr_jobs()
	chunks    int = 32
	timings   bool
}

struct ParsedBuildCmd {
	cc              string
	gen_c_path      string
	support_c_files []string
	compile_flags   []string
	link_flags      []string
}

struct CompileTask {
	label     string
	cmd       string
	args      []string
	tmp_obj   string
	final_obj string
	dep_tmp   string
	dep_final string
	sig_path  string
}

struct TaskResult {
	label  string
	ok     bool
	output string
}

fn parse_args(args []string) !Config {
	mut cfg := Config{}
	mut i := 1
	for i < args.len {
		a := args[i]
		match a {
			'--cproj' {
				i++
				if i >= args.len {
					return error('missing value for --cproj')
				}
				cfg.cproj_dir = args[i]
			}
			'--out' {
				i++
				if i >= args.len {
					return error('missing value for --out')
				}
				cfg.out_path = args[i]
			}
			'--cache-dir' {
				i++
				if i >= args.len {
					return error('missing value for --cache-dir')
				}
				cfg.cache_dir = args[i]
			}
			'--ccache' {
				i++
				if i >= args.len {
					return error('missing value for --ccache')
				}
				cfg.ccache = args[i]
			}
			'--jobs' {
				i++
				if i >= args.len {
					return error('missing value for --jobs')
				}
				cfg.jobs = args[i].int()
			}
			'--chunks' {
				i++
				if i >= args.len {
					return error('missing value for --chunks')
				}
				cfg.chunks = args[i].int()
			}
			'--timings' {
				cfg.timings = true
			}
			else {
				return error('unknown argument: ${a}')
			}
		}
		i++
	}
	if cfg.cproj_dir == '' || cfg.out_path == '' || cfg.cache_dir == '' {
		return error('usage: prod-pcc --cproj <dir> --out <bin> --cache-dir <dir> [--jobs N] [--chunks M] [--ccache PATH] [--timings]')
	}
	if cfg.jobs < 1 {
		cfg.jobs = 1
	}
	if cfg.chunks < 1 {
		cfg.chunks = 1
	}
	return cfg
}

fn split_shell_tokens(line string) []string {
	mut tokens := []string{}
	mut cur := strings.new_builder(64)
	mut in_single := false
	mut in_double := false
	mut has_tok := false
	mut i := 0
	for i < line.len {
		ch := line[i]
		if in_single {
			if ch == `'` {
				in_single = false
			} else {
				cur.write_u8(ch)
			}
			i++
			continue
		}
		if in_double {
			if ch == `"` {
				in_double = false
			} else if ch == `\\` && i + 1 < line.len {
				i++
				cur.write_u8(line[i])
			} else {
				cur.write_u8(ch)
			}
			i++
			continue
		}
		if ch == ` ` || ch == `\t` || ch == `\r` || ch == `\n` {
			if has_tok {
				tokens << cur.str()
				cur = strings.new_builder(64)
				has_tok = false
			}
			i++
			continue
		}
		has_tok = true
		if ch == `'` {
			in_single = true
		} else if ch == `"` {
			in_double = true
		} else if ch == `\\` && i + 1 < line.len {
			i++
			cur.write_u8(line[i])
		} else {
			cur.write_u8(ch)
		}
		i++
	}
	if has_tok {
		tokens << cur.str()
	}
	return tokens
}

fn parse_build_command(cproj_dir string) !ParsedBuildCmd {
	cmd_path := os.join_path(cproj_dir, 'build_command.txt')
	raw := os.read_file(cmd_path) or {
		return error('failed to read ${cmd_path}: ${err}')
	}
	tokens := split_shell_tokens(raw.trim_space())
	if tokens.len < 2 {
		return error('build_command.txt has too few tokens')
	}
	cc := tokens[0]
	abs_cproj := os.real_path(cproj_dir)
	mut gen_c_path := ''
	mut support_c := []string{}
	mut compile_flags := []string{}
	mut link_flags := []string{}
	mut i := 1
	for i < tokens.len {
		tok := tokens[i]
		if tok == '-o' {
			i += 2
			continue
		}
		if tok in ['-I', '-D', '-isystem', '-include', '-mllvm', '-x', '-U'] {
			if i + 1 < tokens.len {
				compile_flags << tok
				compile_flags << tokens[i + 1]
				i += 2
				continue
			}
		}
		if tok in ['-L', '-Xlinker', '-Wl'] {
			if i + 1 < tokens.len {
				link_flags << tok
				link_flags << tokens[i + 1]
				i += 2
				continue
			}
		}
		if tok.starts_with('-L') || tok.starts_with('-l') || tok.starts_with('-Wl,')
			|| tok.starts_with('-fuse-ld=') || tok in ['-pthread', '-shared', '-static', '-rdynamic'] {
			link_flags << tok
			i++
			continue
		}
		if tok.starts_with('-flto') {
			compile_flags << tok
			link_flags << tok
			i++
			continue
		}
		if !tok.starts_with('-') && tok.ends_with('.c') {
			real_tok := os.real_path(tok)
			if gen_c_path == '' && os.dir(real_tok) == abs_cproj {
				gen_c_path = tok
			} else {
				support_c << tok
			}
			i++
			continue
		}
		if !tok.starts_with('-') && (tok.ends_with('.o') || tok.ends_with('.a') || tok.ends_with('.so')) {
			link_flags << tok
			i++
			continue
		}
		compile_flags << tok
		i++
	}
	if gen_c_path == '' {
		return error('could not locate generated .c source inside ${cproj_dir}')
	}
	return ParsedBuildCmd{
		cc:              cc
		gen_c_path:      gen_c_path
		support_c_files: support_c
		compile_flags:   compile_flags
		link_flags:      link_flags
	}
}

fn fnv1a_64(s string) u64 {
	mut h := u64(14695981039346656037)
	for i in 0 .. s.len {
		h = (h ^ u64(s[i])) * u64(1099511628211)
	}
	return h
}

fn extract_fn_bucket_key(item string) string {
	mut pos := 0
	for pos < item.len {
		nl := item.index_after('\n', pos) or { item.len }
		line := item[pos..nl].trim_space()
		pos = if nl < item.len { nl + 1 } else { item.len }
		if line.len == 0 || line.starts_with('//') || line.starts_with('/*') || line.starts_with('#') {
			continue
		}
		lparen := line.index('(') or { return line }
		before := line[..lparen].trim_space()
		mut end := before.len
		for end > 0 && !(before[end - 1].is_alnum() || before[end - 1] == `_`) {
			end--
		}
		mut start := end
		for start > 0 && (before[start - 1].is_alnum() || before[start - 1] == `_`) {
			start--
		}
		if start < end {
			return before[start..end]
		}
		return before
	}
	return ''
}

fn split_body_into_chunks(body string, num_chunks int) []string {
	mut buckets := []strings.Builder{len: num_chunks, init: strings.new_builder(body.len / num_chunks + 4096)}
	mut item_start := 0
	mut line_start := 0
	mut pp_depth := 0
	for line_start < body.len {
		line_end := body.index_after('\n', line_start) or { body.len }
		line := body[line_start..line_end]
		if line.starts_with('#if') {
			pp_depth++
		} else if line.starts_with('#endif') && pp_depth > 0 {
			pp_depth--
		}
		next_pos := if line_end < body.len { line_end + 1 } else { body.len }
		if line == '}' && pp_depth == 0 {
			item := body[item_start..next_pos]
			key := extract_fn_bucket_key(item)
			idx := int(fnv1a_64(key) % u64(num_chunks))
			buckets[idx].write_string(item)
			item_start = next_pos
		}
		line_start = next_pos
	}
	if item_start < body.len {
		tail := body[item_start..]
		if tail.trim_space().len > 0 {
			buckets[0].write_string(tail)
		}
	}
	mut chunks := []string{cap: num_chunks}
	for mut b in buckets {
		s := b.str()
		if s.len > 0 {
			chunks << s
		}
	}
	return chunks
}

fn parse_depfile_paths(dep_text string) []string {
	cleaned := dep_text.replace('\\\r\n', ' ').replace('\\\n', ' ')
	colon := cleaned.index(': ') or {
		cleaned.index(':\n') or { return []string{} }
	}
	rest := cleaned[colon + 1..]
	mut paths := []string{}
	mut cur := strings.new_builder(64)
	mut i := 0
	for i < rest.len {
		ch := rest[i]
		if ch == `\\` && i + 1 < rest.len && rest[i + 1] == ` ` {
			cur.write_u8(` `)
			i += 2
			continue
		}
		if ch == ` ` || ch == `\t` || ch == `\r` || ch == `\n` {
			if cur.len > 0 {
				paths << cur.str()
				cur = strings.new_builder(64)
			}
			i++
			continue
		}
		cur.write_u8(ch)
		i++
	}
	if cur.len > 0 {
		paths << cur.str()
	}
	return paths
}

fn compute_deps_sig(dep_path string) !string {
	dep_text := os.read_file(dep_path) or { return error('missing depfile ${dep_path}') }
	paths := parse_depfile_paths(dep_text)
	if paths.len == 0 {
		return error('empty depfile ${dep_path}')
	}
	mut sb := strings.new_builder(paths.len * 64)
	for p in paths {
		st := os.stat(p) or { return error('missing dep ${p}') }
		sb.writeln('${p}\t${st.size}\t${st.mtime}')
	}
	return sha256.hexhash(sb.str())
}

fn atomic_write_file(path string, content string) ! {
	tmp := '${path}.tmp.${os.getpid()}'
	os.write_file(tmp, content)!
	os.mv(tmp, path) or {
		os.rm(tmp) or {}
		return err
	}
}

fn run_exec(cmd string, args []string) (int, string) {
	mut argv := []string{cap: args.len + 1}
	argv << cmd
	argv << args
	res := os.exec(argv)
	return res.exit_code, res.output
}

fn resolve_compiler_path(cc string) string {
	if os.is_file(cc) {
		return os.real_path(cc)
	}
	if found := os.find_abs_path_of_executable(cc) {
		return os.real_path(found)
	}
	return cc
}

fn compiler_signature(cc_path string) string {
	st := os.stat(cc_path) or { return cc_path }
	return '${cc_path}:${st.size}:${st.mtime}'
}

struct WorkCursor {
mut:
	idx int
}

fn run_compile_pool(tasks []CompileTask, jobs int) ! {
	if tasks.len == 0 {
		return
	}
	worker_count := if jobs < tasks.len { jobs } else { tasks.len }
	mut cursor := &WorkCursor{}
	mut idx_mu := sync.new_mutex()
	mut results := []TaskResult{len: tasks.len}
	mut threads := []thread{cap: worker_count}
	for _ in 0 .. worker_count {
		threads << spawn fn (tasks []CompileTask, mut cursor &WorkCursor, mut idx_mu &sync.Mutex, mut results []TaskResult) {
			for {
				idx_mu.lock()
				i := cursor.idx
				cursor.idx = i + 1
				idx_mu.unlock()
				if i >= tasks.len {
					return
				}
				t := tasks[i]
				rc, out := run_exec(t.cmd, t.args)
				if rc != 0 {
					os.rm(t.tmp_obj) or {}
					if t.dep_tmp != '' {
						os.rm(t.dep_tmp) or {}
					}
					results[i] = TaskResult{
						label:  t.label
						ok:     false
						output: out
					}
					continue
				}
				if t.dep_tmp != '' && t.dep_final != '' {
					os.mv(t.dep_tmp, t.dep_final) or {}
					if t.sig_path != '' {
						if sig := compute_deps_sig(t.dep_final) {
							atomic_write_file(t.sig_path, sig) or {}
						}
					}
				}
				os.mv(t.tmp_obj, t.final_obj) or {
					os.rm(t.tmp_obj) or {}
					results[i] = TaskResult{
						label:  t.label
						ok:     false
						output: 'failed to move ${t.tmp_obj} -> ${t.final_obj}: ${err}'
					}
					continue
				}
				results[i] = TaskResult{
					label: t.label
					ok:    true
				}
			}
		}(tasks, mut cursor, mut idx_mu, mut results)
	}
	threads.wait()
	for r in results {
		if !r.ok {
			eprintln('FAIL [prod-pcc] ${r.label}:\n${r.output}')
			return error('compilation failed on ${r.label}')
		}
	}
}

fn main() {
	t_total := time.now()
	cfg := parse_args(os.args) or {
		eprintln(err.msg())
		exit(2)
	}
	parsed := parse_build_command(cfg.cproj_dir) or {
		eprintln('prod-pcc: ${err}')
		exit(1)
	}
	cc_path := resolve_compiler_path(parsed.cc)
	cc_sig := compiler_signature(cc_path)
	is_clang := os.base(parsed.cc).starts_with('clang')
	ccache_path := if cfg.ccache != '' { resolve_compiler_path(cfg.ccache) } else { '' }
	flags_sig := sha256.hexhash('${cc_sig}\x00${parsed.compile_flags.join('\x00')}')

	pch_dir := os.join_path(cfg.cache_dir, 'pch')
	units_dir := os.join_path(cfg.cache_dir, 'units')
	support_dir := os.join_path(cfg.cache_dir, 'support')
	os.mkdir_all(pch_dir) or {
		eprintln('prod-pcc: mkdir ${pch_dir}: ${err}')
		exit(1)
	}
	os.mkdir_all(units_dir) or {
		eprintln('prod-pcc: mkdir ${units_dir}: ${err}')
		exit(1)
	}
	os.mkdir_all(support_dir) or {
		eprintln('prod-pcc: mkdir ${support_dir}: ${err}')
		exit(1)
	}

	// Stage 1: Split generated C into prefix (unit_0), declaration header, and hashed function buckets.
	t_split := time.now()
	gen_c := os.read_file(parsed.gen_c_path) or {
		eprintln('prod-pcc: read ${parsed.gen_c_path}: ${err}')
		exit(1)
	}
	vinit_idx := gen_c.index('\nvoid _vinit() {\n') or {
		eprintln('prod-pcc: could not find _vinit boundary in ${parsed.gen_c_path}')
		exit(1)
	}
	prefix := gen_c[..vinit_idx + 1]
	body := gen_c[vinit_idx + 1..]
	mut header := modulecache.declaration_header(prefix)
	header += '\nvoid _vinit(void);\nvoid _vcleanup(void);\n'
	chunks := split_body_into_chunks(body, cfg.chunks)
	split_ms := time.since(t_split).milliseconds()

	// Stage 2: Write declaration header and build/reuse PCH (on clang).
	t_pch := time.now()
	hdr_hash := sha256.hexhash(header)
	hdr_path := os.join_path(pch_dir, '${hdr_hash}.h')
	if !os.is_file(hdr_path) {
		atomic_write_file(hdr_path, header) or {
			eprintln('prod-pcc: write ${hdr_path}: ${err}')
			exit(1)
		}
	}
	pch_base := sha256.hexhash('${hdr_hash}\x00${flags_sig}')
	pch_path := os.join_path(pch_dir, '${pch_base}.h.pch')
	pch_dep := os.join_path(pch_dir, '${pch_base}.h.d')
	pch_sig_file := os.join_path(pch_dir, '${pch_base}.sig')
	mut pch_deps_sig := ''
	mut pch_hit := false
	if is_clang {
		if os.is_file(pch_path) && os.is_file(pch_dep) && os.is_file(pch_sig_file) {
			saved := (os.read_file(pch_sig_file) or { '' }).trim_space()
			cur := compute_deps_sig(pch_dep) or { '' }
			if saved != '' && saved == cur {
				pch_deps_sig = cur
				pch_hit = true
			}
		}
		if !pch_hit {
			pch_tmp := '${pch_path}.tmp.${os.getpid()}'
			dep_tmp := '${pch_dep}.tmp.${os.getpid()}'
			mut pch_args := parsed.compile_flags.clone()
			pch_args << ['-MD', '-MF', dep_tmp, '-x', 'c-header', hdr_path, '-o', pch_tmp]
			rc, out := run_exec(cc_path, pch_args)
			if rc != 0 {
				os.rm(pch_tmp) or {}
				os.rm(dep_tmp) or {}
				eprintln('FAIL [prod-pcc] PCH build:\n${out}')
				exit(1)
			}
			os.mv(dep_tmp, pch_dep) or {}
			os.mv(pch_tmp, pch_path) or {
				os.rm(pch_tmp) or {}
				eprintln('prod-pcc: mv pch: ${err}')
				exit(1)
			}
			pch_deps_sig = compute_deps_sig(pch_dep) or { hdr_hash }
			atomic_write_file(pch_sig_file, pch_deps_sig) or {}
		}
	} else {
		dep_tmp := '${pch_dep}.tmp.${os.getpid()}'
		mut dep_args := parsed.compile_flags.clone()
		dep_args << ['-M', '-MF', dep_tmp, '-x', 'c-header', hdr_path]
		rc, _ := run_exec(cc_path, dep_args)
		if rc == 0 {
			os.mv(dep_tmp, pch_dep) or {}
			pch_deps_sig = compute_deps_sig(pch_dep) or { hdr_hash }
		} else {
			os.rm(dep_tmp) or {}
			pch_deps_sig = hdr_hash
		}
	}
	pch_key := sha256.hexhash('${pch_base}\x00${pch_deps_sig}')
	pch_ms := time.since(t_pch).milliseconds()

	// Stage 3: Prepare compile tasks for unit_0, hashed chunks, and support C files.
	t_cc := time.now()
	mut tasks := []CompileTask{}
	mut link_objs := []string{}
	mut unit_hits := 0
	mut unit_misses := 0
	mut support_hits := 0
	mut support_misses := 0
	pid := os.getpid()

	// unit_0 (owner prefix with all globals & static literals)
	u0_hash := sha256.hexhash('${flags_sig}\x00${pch_deps_sig}\x00${prefix}')
	u0_obj := os.join_path(units_dir, 'u0_${u0_hash}.o')
	link_objs << u0_obj
	if os.is_file(u0_obj) {
		unit_hits++
	} else {
		unit_misses++
		u0_src := os.join_path(cfg.cproj_dir, 'unit_0.c')
		os.write_file(u0_src, prefix) or {
			eprintln('prod-pcc: write ${u0_src}: ${err}')
			exit(1)
		}
		u0_tmp := '${u0_obj}.tmp.${pid}'
		mut args := []string{}
		mut cmd := cc_path
		if ccache_path != '' {
			cmd = ccache_path
			args << cc_path
		}
		args << parsed.compile_flags
		args << ['-c', u0_src, '-o', u0_tmp]
		tasks << CompileTask{
			label:     'unit_0.c'
			cmd:       cmd
			args:      args
			tmp_obj:   u0_tmp
			final_obj: u0_obj
		}
	}

	// Hashed function chunks
	for k, chunk in chunks {
		ckey := sha256.hexhash('${pch_key}\x00${chunk}')
		cobj := os.join_path(units_dir, 'c_${ckey}.o')
		link_objs << cobj
		if os.is_file(cobj) {
			unit_hits++
			continue
		}
		unit_misses++
		csrc := os.join_path(cfg.cproj_dir, 'unit_${k + 1}.c')
		os.write_file(csrc, chunk) or {
			eprintln('prod-pcc: write ${csrc}: ${err}')
			exit(1)
		}
		ctmp := '${cobj}.tmp.${pid}_${k}'
		mut args := parsed.compile_flags.clone()
		if is_clang {
			args << ['-include-pch', pch_path, '-c', csrc, '-o', ctmp]
		} else {
			args << ['-include', hdr_path, '-c', csrc, '-o', ctmp]
		}
		tasks << CompileTask{
			label:     'unit_${k + 1}.c'
			cmd:       cc_path
			args:      args
			tmp_obj:   ctmp
			final_obj: cobj
		}
	}

	// Support C files (mbedtls, gc.c, stbi.c, es_*_kernels.c, etc.)
	for sidx, sfile in parsed.support_c_files {
		skey := sha256.hexhash('${flags_sig}\x00${sfile}')
		sobj := os.join_path(support_dir, '${skey}.o')
		sdep := os.join_path(support_dir, '${skey}.d')
		ssig := os.join_path(support_dir, '${skey}.sig')
		link_objs << sobj
		if os.is_file(sobj) && os.is_file(sdep) && os.is_file(ssig) {
			saved := (os.read_file(ssig) or { '' }).trim_space()
			cur := compute_deps_sig(sdep) or { '' }
			if saved != '' && saved == cur {
				support_hits++
				continue
			}
		}
		support_misses++
		stmp := '${sobj}.tmp.${pid}_${sidx}'
		dtmp := '${sdep}.tmp.${pid}_${sidx}'
		mut args := []string{}
		mut cmd := cc_path
		if ccache_path != '' {
			cmd = ccache_path
			args << cc_path
		}
		args << parsed.compile_flags
		args << ['-MD', '-MF', dtmp, '-c', sfile, '-o', stmp]
		tasks << CompileTask{
			label:     os.base(sfile)
			cmd:       cmd
			args:      args
			tmp_obj:   stmp
			final_obj: sobj
			dep_tmp:   dtmp
			dep_final: sdep
			sig_path:  ssig
		}
	}

	run_compile_pool(tasks, cfg.jobs) or { exit(1) }
	cc_ms := time.since(t_cc).milliseconds()

	// Stage 4: Link atomically using response file.
	t_link := time.now()
	rsp_path := os.join_path(cfg.cproj_dir, 'link_objs.rsp')
	os.write_file(rsp_path, link_objs.join('\n') + '\n') or {
		eprintln('prod-pcc: write ${rsp_path}: ${err}')
		exit(1)
	}
	out_dir := os.dir(cfg.out_path)
	if out_dir != '' {
		os.mkdir_all(out_dir) or {}
	}
	out_tmp := '${cfg.out_path}.tmp.${pid}'
	mut link_args := ['-o', out_tmp, '@${rsp_path}']
	link_args << parsed.link_flags
	rc, out := run_exec(cc_path, link_args)
	if rc != 0 {
		os.rm(out_tmp) or {}
		eprintln('FAIL [prod-pcc] link:\n${out}')
		exit(1)
	}
	os.mv(out_tmp, cfg.out_path) or {
		os.rm(out_tmp) or {}
		eprintln('prod-pcc: mv ${out_tmp} -> ${cfg.out_path}: ${err}')
		exit(1)
	}
	link_ms := time.since(t_link).milliseconds()
	total_ms := time.since(t_total).milliseconds()
	if cfg.timings {
		println('[prod-pcc] split=${split_ms}ms pch=${pch_ms}ms(hit=${pch_hit}) cc=${cc_ms}ms(units=${unit_hits}hit/${unit_misses}miss support=${support_hits}hit/${support_misses}miss) link=${link_ms}ms total=${total_ms}ms')
	}
}
