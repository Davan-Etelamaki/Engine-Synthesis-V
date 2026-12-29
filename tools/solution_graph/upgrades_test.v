// Scope: Unit and adversarial tests for solution_graph upgrades: git dirty
// source scanning (.c/.h/.cu/.cuh/.sh + fail-closed), multi-line C symbol
// parsing, conservative api_sig_sha256 early cutoff, unmapped_files reporting,
// preallocated CCD BFS, directed modularity Q, main-sequence D, and DSM.
module main

import model
import crypto.sha256
import math
import os

fn naive_ccd_map(nodes []string, adj map[string][]string) int {
	mut total := 0
	for m in nodes {
		mut seen := map[string]bool{}
		mut q := [m]
		seen[m] = true
		mut head := 0
		for head < q.len {
			c := q[head]
			head++
			for nb in adj[c] {
				if nb !in seen {
					seen[nb] = true
					q << nb
				}
			}
		}
		total += seen.len
	}
	return total
}

fn test_git_dirty_source_files_extensions_and_fail_closed() {
	dir := os.join_path(os.temp_dir(), 'es_sg_dirty_${os.getpid()}')
	if os.exists(dir) {
		os.rmdir_all(dir) or { panic(err) }
	}
	os.mkdir_all(os.join_path(dir, 'src/demo')) or { assert false }
	os.mkdir_all(os.join_path(dir, 'kernels/cuda/ops')) or { assert false }
	os.mkdir_all(os.join_path(dir, 'kernels/cpu')) or { assert false }
	os.mkdir_all(os.join_path(dir, 'kernels/include')) or { assert false }
	os.mkdir_all(os.join_path(dir, 'scripts')) or { assert false }
	defer {
		if os.exists(dir) {
			os.rmdir_all(dir) or { panic(err) }
		}
	}
	assert os.exec(['git', '-C', dir, 'init', '-q']).exit_code == 0
	assert os.exec(['git', '-C', dir, 'config', 'user.email', 'test@example.invalid']).exit_code == 0
	assert os.exec(['git', '-C', dir, 'config', 'user.name', 'test']).exit_code == 0

	os.write_file(os.join_path(dir, 'src/demo/a.v'), 'module demo\n') or { assert false }
	os.write_file(os.join_path(dir, 'kernels/cpu/a.c'), 'int f(void) { return 0; }\n') or {
		assert false
	}
	os.write_file(os.join_path(dir, 'kernels/include/a.h'), 'int f(void);\n') or { assert false }
	os.write_file(os.join_path(dir, 'kernels/cuda/ops/a.cu'), '__global__ void k() {}\n') or {
		assert false
	}
	os.write_file(os.join_path(dir, 'kernels/cuda/ops/a.cuh'), 'struct S {};\n') or { assert false }
	os.write_file(os.join_path(dir, 'scripts/a.sh'), '#!/usr/bin/env bash\n') or { assert false }
	os.write_file(os.join_path(dir, 'README.md'), 'ignore me\n') or { assert false }

	dirty := git_dirty_source_files(dir) or {
		assert false, 'git_dirty_source_files failed on valid git repo: ${err}'
		return
	}
	assert 'src/demo/a.v' in dirty
	assert 'kernels/cpu/a.c' in dirty
	assert 'kernels/include/a.h' in dirty
	assert 'kernels/cuda/ops/a.cu' in dirty
	assert 'kernels/cuda/ops/a.cuh' in dirty
	assert 'scripts/a.sh' in dirty
	assert 'README.md' !in dirty

	// Fail-closed: non-git directory must return error, never silently empty.
	non_git := os.join_path(os.temp_dir(), 'es_sg_dirty_nongit_${os.getpid()}')
	if os.exists(non_git) {
		os.rmdir_all(non_git) or { panic(err) }
	}
	os.mkdir_all(non_git) or { assert false }
	defer {
		if os.exists(non_git) {
			os.rmdir_all(non_git) or { panic(err) }
		}
	}
	if _ := git_dirty_source_files(non_git) {
		assert false, 'non-git directory must fail closed in git_dirty_source_files'
	}
}

fn test_multiline_c_symbol_parser_linkage_and_comments() {
	src := '
/* int es_in_block_comment(int x) { return x; } */
// void es_in_line_comment(void) { }
#define es_macro_fn(x) do { (void)(x); } while (0)
const char* msg = "void es_in_string(void) { return; } \\"escaped\\"";
char brace_ch = \'{\';
extern void es_proto_only(int a,
                          int b);
static int es_internal_helper(
    int a,
    int b)
{
    return a + b;
}
int
es_exported_multi(
    const char* s,
    int n) __attribute__((visibility("default")))
{
    if (s[0] == \'}\') { return 0; }
    return n;
}
extern "C" {
static inline float es_hdr_inline(
    float x) {
    return x * 2.0f;
}
}
'
	syms := parse_cpu_c_symbols_from_text(src, false, 'demo.c')
	mut by_name := map[string]model.CpuCSymbolInfo{}
	for s in syms {
		by_name[s.name] = s
	}
	assert 'es_in_block_comment' !in by_name
	assert 'es_in_line_comment' !in by_name
	assert 'es_macro_fn' !in by_name
	assert 'es_in_string' !in by_name

	assert 'es_proto_only' in by_name
	assert by_name['es_proto_only'].is_proto
	assert !is_c_symbol_exported_for_ffi(by_name['es_proto_only'], false)
	assert !is_c_symbol_exported_for_ffi(by_name['es_proto_only'], true)

	assert 'es_internal_helper' in by_name
	assert by_name['es_internal_helper'].is_static
	assert !by_name['es_internal_helper'].is_proto
	assert !is_c_symbol_exported_for_ffi(by_name['es_internal_helper'], false)

	assert 'es_exported_multi' in by_name
	assert !by_name['es_exported_multi'].is_static
	assert !by_name['es_exported_multi'].is_proto
	assert is_c_symbol_exported_for_ffi(by_name['es_exported_multi'], false)

	assert 'es_hdr_inline' in by_name
	assert by_name['es_hdr_inline'].is_static
	assert by_name['es_hdr_inline'].is_inline
	assert is_c_symbol_exported_for_ffi(by_name['es_hdr_inline'], true)
}

fn test_api_sig_sha256_early_cutoff_and_conservative_fallback() {
	src_v1 := 'module mathx\npub fn add(a int, b int) int {\n\treturn a + b\n}\n'
	src_v2 := 'module mathx\npub fn add(a int, b int) int {\n\ts := a + b\n\treturn s\n}\n'
	src_v3 := 'module mathx\npub fn add(a f64, b f64) f64 {\n\treturn a + b\n}\n'

	sha1 := sha256.hexhash(src_v1)
	sha2 := sha256.hexhash(src_v2)
	sha3 := sha256.hexhash(src_v3)
	mut fg1 := extract_text_ast('src/mathx/add.v', src_v1, sha1)
	mut fg2 := extract_text_ast('src/mathx/add.v', src_v2, sha2)
	mut fg3 := extract_text_ast('src/mathx/add.v', src_v3, sha3)
	fg1.api_sig_sha256 = compute_api_sig_sha256('src/mathx/add.v', src_v1, sha1, fg1)
	fg2.api_sig_sha256 = compute_api_sig_sha256('src/mathx/add.v', src_v2, sha2, fg2)
	fg3.api_sig_sha256 = compute_api_sig_sha256('src/mathx/add.v', src_v3, sha3, fg3)
	assert fg1.sha256 != fg2.sha256
	assert fg1.api_sig_sha256 == fg2.api_sig_sha256, 'private body edit must keep api_sig_sha256 stable'
	assert fg1.api_sig_sha256 != fg3.api_sig_sha256, 'pub signature edit must change api_sig_sha256'

	// Early-cutoff check in compute_diff.
	dep_fg := model.FileGraph{
		path:           'src/caller/main.v'
		sha256:         'dep_sha'
		api_sig_sha256: 'dep_api'
		module_name:    'caller'
		imports:        ['mathx']
		parse_ok:       true
	}
	g_old := model.SolutionGraph{
		files: {
			'src/mathx/add.v':   fg1
			'src/caller/main.v': dep_fg
		}
	}
	g_body := model.SolutionGraph{
		files: {
			'src/mathx/add.v':   fg2
			'src/caller/main.v': dep_fg
		}
	}
	g_api := model.SolutionGraph{
		files: {
			'src/mathx/add.v':   fg3
			'src/caller/main.v': dep_fg
		}
	}
	idx_b := build_graph_index(g_body)
	diff_b := compute_diff(g_old, g_body, &idx_b, false)
	assert 'src/mathx/add.v' in diff_b.changed_files
	assert 'src/caller/main.v' !in diff_b.dependent_files

	idx_a := build_graph_index(g_api)
	diff_a := compute_diff(g_old, g_api, &idx_a, false)
	assert 'src/caller/main.v' in diff_a.dependent_files

	// Conservative fallbacks: C.*, comptime $if, and unbalanced syntax MUST return impl_sha256.
	c_src := 'module ffi\npub fn call_c() int {\n\treturn C.es_foo()\n}\n'
	c_sha := sha256.hexhash(c_src)
	c_fg := extract_text_ast('src/ffi/c.v', c_src, c_sha)
	assert compute_api_sig_sha256('src/ffi/c.v', c_src, c_sha, c_fg) == c_sha

	ct_src := 'module ct\n\$if cuda ? {\npub fn f() int { return 1 }\n}\n'
	ct_sha := sha256.hexhash(ct_src)
	ct_fg := extract_text_ast('src/ct/ct.v', ct_src, ct_sha)
	assert compute_api_sig_sha256('src/ct/ct.v', ct_src, ct_sha, ct_fg) == ct_sha

	bad_src := 'module bad\npub fn broken( {\n'
	bad_sha := sha256.hexhash(bad_src)
	bad_fg := model.FileGraph{
		path:        'src/bad/bad.v'
		sha256:      bad_sha
		module_name: 'bad'
		parse_ok:    true
	}
	assert compute_api_sig_sha256('src/bad/bad.v', bad_src, bad_sha, bad_fg) == bad_sha

	// Multi-line pub const / pub type continuation lines MUST affect api_sig_sha256.
	mc1 := 'module mc\npub const total = 1 +\n\t2\npub type Sum = int\n\t| string\n'
	mc2 := 'module mc\npub const total = 1 +\n\t3\npub type Sum = int\n\t| string\n'
	mc3 := 'module mc\npub const total = 1 +\n\t2\npub type Sum = int\n\t| f64\n'
	mc_s1 := sha256.hexhash(mc1)
	mc_s2 := sha256.hexhash(mc2)
	mc_s3 := sha256.hexhash(mc3)
	mc_fg1 := extract_text_ast('src/mc/mc.v', mc1, mc_s1)
	mc_fg2 := extract_text_ast('src/mc/mc.v', mc2, mc_s2)
	mc_fg3 := extract_text_ast('src/mc/mc.v', mc3, mc_s3)
	h_mc1 := compute_api_sig_sha256('src/mc/mc.v', mc1, mc_s1, mc_fg1)
	h_mc2 := compute_api_sig_sha256('src/mc/mc.v', mc2, mc_s2, mc_fg2)
	h_mc3 := compute_api_sig_sha256('src/mc/mc.v', mc3, mc_s3, mc_fg3)
	assert h_mc1 != h_mc2, 'multi-line pub const edit must change api_sig_sha256'
	assert h_mc1 != h_mc3, 'multi-line pub type edit must change api_sig_sha256'
}

fn test_affected_reports_unmapped_files() {
	src := 'module demo\npub fn run() int { return 1 }\n'
	mut g := model.SolutionGraph{
		files: {
			'src/demo/run.v': extract_text_ast('src/demo/run.v', src, 'sha1')
		}
	}
	idx := build_graph_index(g)
	rep := affected_nodes_for_files(&idx, ['src/demo/run.v', 'kernels/cuda/ops/x.cu', 'scripts/y.sh'])
	assert rep.affected.len > 0
	assert rep.unmapped_files == ['kernels/cuda/ops/x.cu', 'scripts/y.sh']

	tests, unmapped := affected_tests_and_unmapped(&idx, ['src/demo/run.v', 'kernels/cpu/z.c'])
	assert tests.len == 0
	assert unmapped == ['kernels/cpu/z.c']
}

fn test_ccd_fast_modularity_main_seq_and_dsm_conservation() {
	// 1. Preallocated CCD BFS exact parity vs naive map BFS.
	nodes := ['a', 'b', 'c', 'd', 'e']
	adj := {
		'a': ['b', 'c']
		'b': ['d']
		'c': ['d']
		'd': ['b']
		'e': []string{}
	}
	fast_ccd := compute_ccd_fast(nodes, adj)
	assert fast_ccd == naive_ccd_map(nodes, adj)
	// a->{a,b,c,d}(4), b->{b,d}(2), c->{c,b,d}(3), d->{d,b}(2), e->{e}(1) => 12.
	assert fast_ccd == 12

	// 2. Exact directed modularity Q analytical cases.
	q_empty := compute_directed_modularity(['a', 'b'], map[string][]string{}, { 'a': 0, 'b': 1 })
	assert math.abs(q_empty - 0.0) < 1e-12

	// Two disjoint directed 2-cycles -> Q = 0.5 exactly.
	adj_2cyc := {
		'a': ['b']
		'b': ['a']
		'c': ['d']
		'd': ['c']
	}
	q_pos := compute_directed_modularity(['a', 'b', 'c', 'd'], adj_2cyc, {
		'a': 0
		'b': 0
		'c': 1
		'd': 1
	})
	assert math.abs(q_pos - 0.5) < 1e-12, 'expected Q=0.5, got ${q_pos}'

	// Single community -> Q = 0.0.
	q_one := compute_directed_modularity(['a', 'b'], {
		'a': ['b']
		'b': ['a']
	}, {
		'a': 0
		'b': 0
	})
	assert math.abs(q_one - 0.0) < 1e-12, 'expected Q=0.0, got ${q_one}'

	// Cross-community 2-cycle -> Q = -0.5.
	q_neg := compute_directed_modularity(['a', 'b'], {
		'a': ['b']
		'b': ['a']
	}, {
		'a': 0
		'b': 1
	})
	assert math.abs(q_neg + 0.5) < 1e-12, 'expected Q=-0.5, got ${q_neg}'

	// Pure bipartite between two communities -> Q = 0.0.
	q_bip := compute_directed_modularity(['a', 'b', 'c', 'd'], {
		'a': ['c']
		'b': ['d']
	}, {
		'a': 0
		'b': 0
		'c': 1
		'd': 1
	})
	assert math.abs(q_bip - 0.0) < 1e-12, 'expected Q=0.0, got ${q_bip}'

	// 3. Distance from Main Sequence D excluding I <= 0.30.
	// m_stable: Ca=7, Ce=3 => I=0.30 (exact boundary -> EXCLUDED!)
	// m_mid:    Ca=1, Ce=1 => I=0.50, 1 iface + 1 struct => A=0.50 => D = |0.5 + 0.5 - 1| = 0.0
	// m_top:    Ca=0, Ce=1 => I=1.00, 0 iface + 2 structs => A=0.00 => D = |0.0 + 1.0 - 1| = 0.0
	// m_bad:    Ca=0, Ce=1 => I=1.00, 1 iface + 0 structs => A=1.00 => D = |1.0 + 1.0 - 1| = 1.0
	// Mean D across evaluated {m_mid, m_top, m_bad} = (0 + 0 + 1) / 3 = 1/3.
	mut ms_files := map[string]model.FileGraph{}
	ms_files['src/m_stable/s.v'] = model.FileGraph{
		path:        'src/m_stable/s.v'
		module_name: 'm_stable'
		nodes:       [
			model.GraphNode{ id: 'struct:m_stable.S', kind: model.node_kind_struct, name: 'S' },
		]
	}
	ms_files['src/m_mid/m.v'] = model.FileGraph{
		path:        'src/m_mid/m.v'
		module_name: 'm_mid'
		interfaces:  [model.InterfaceDecl{ name: 'I1', module_name: 'm_mid', methods: ['f'] }]
		nodes:       [
			model.GraphNode{ id: 'struct:m_mid.S1', kind: model.node_kind_struct, name: 'S1' },
		]
	}
	ms_files['src/m_top/t.v'] = model.FileGraph{
		path:        'src/m_top/t.v'
		module_name: 'm_top'
		nodes:       [
			model.GraphNode{ id: 'struct:m_top.S1', kind: model.node_kind_struct, name: 'S1' },
			model.GraphNode{ id: 'struct:m_top.S2', kind: model.node_kind_struct, name: 'S2' },
		]
	}
	ms_files['src/m_bad/b.v'] = model.FileGraph{
		path:        'src/m_bad/b.v'
		module_name: 'm_bad'
		interfaces:  [model.InterfaceDecl{ name: 'I1', module_name: 'm_bad', methods: ['g'] }]
	}
	ms_nodes := ['c1', 'c2', 'c3', 'c4', 'c5', 'c6', 'c7', 'd1', 'd2', 'd3', 'm_bad', 'm_mid',
		'm_stable', 'm_top']
	ms_adj := {
		'c1':       ['m_stable', 'm_mid']
		'c2':       ['m_stable']
		'c3':       ['m_stable']
		'c4':       ['m_stable']
		'c5':       ['m_stable']
		'c6':       ['m_stable']
		'c7':       ['m_stable']
		'm_stable': ['d1', 'd2', 'd3']
		'm_mid':    ['d1']
		'm_top':    ['d1']
		'm_bad':    ['d1']
	}
	ms_g := model.SolutionGraph{
		files: ms_files
	}
	ms_list, avg_d, eval_cnt, excl_cnt := compute_main_sequence_metrics(ms_g, ms_nodes, ms_adj)
	mut ms_by_name := map[string]model.ModuleMainSeqMetric{}
	for item in ms_list {
		ms_by_name[item.module_name] = item
	}
	assert ms_by_name['m_stable'].excluded_stable
	assert math.abs(ms_by_name['m_stable'].instability - 0.30) < 1e-12
	assert !ms_by_name['m_mid'].excluded_stable
	assert !ms_by_name['m_top'].excluded_stable
	assert !ms_by_name['m_bad'].excluded_stable
	// Evaluated: c1..c7 (7 modules, each I=1, A=0, D=0), m_mid (D=0), m_top (D=0), m_bad (D=1) => 10 modules, mean D = 0.1.
	// Excluded (I <= 0.30): d1, d2, d3, m_stable => 4 modules.
	assert eval_cnt == 10, 'expected 10 evaluated modules, got ${eval_cnt}'
	assert excl_cnt == 4, 'expected 4 excluded modules, got ${excl_cnt}'
	assert math.abs(avg_d - 0.1) < 1e-12, 'expected avg D = 0.1, got ${avg_d}'

	// 4. DSM conservation positive + sabotage RED.
	mut dsm := build_dsm(nodes, adj)
	assert dsm.conserved
	assert dsm.graph_edge_count == 5
	assert dsm.matrix_edge_sum == 5
	assert verify_dsm_conservation(dsm)
	dsm.matrix[0][1]++
	assert !verify_dsm_conservation(dsm), 'tampered DSM must fail conservation check'
}

fn test_settled_stat_sig_2s_guard_and_changes() {
	dir := os.join_path(os.temp_dir(), 'es_sg_stat_${os.getpid()}')
	if os.exists(dir) {
		os.rmdir_all(dir) or { panic(err) }
	}
	os.mkdir_all(dir) or { assert false }
	defer {
		if os.exists(dir) {
			os.rmdir_all(dir) or { panic(err) }
		}
	}
	f := os.join_path(dir, 'lib.so')
	os.write_file(f, 'abc') or { assert false }
	now_ns := os.file_last_mod_unix(f) * 1_000_000_000
	// Within 2s window -> must return '' (unsettled).
	assert settled_stat_sig_2s(f, now_ns + 1_000_000_000) == ''
	// Strictly older than 2s -> non-empty nanosecond stat signature.
	sig1 := settled_stat_sig_2s(f, now_ns + 5_000_000_000)
	assert sig1.len > 0 && sig1.split(':').len == 5
	// Content size change changes signature once settled.
	os.write_file(f, 'abcdef') or { assert false }
	sig2 := settled_stat_sig_2s(f, now_ns + 10_000_000_000)
	assert sig2.len > 0 && sig2 != sig1
	assert settled_stat_sig_2s(os.join_path(dir, 'missing.so'), now_ns + 10_000_000_000) == ''
}

fn test_git_probe_four_states_and_max_buffer() {
	base := os.join_path(os.temp_dir(), 'es_sg_probe_${os.getpid()}')
	if os.exists(base) {
		os.rmdir_all(base) or { panic(err) }
	}
	os.mkdir_all(base) or { assert false }
	defer {
		if os.exists(base) {
			os.rmdir_all(base) or { panic(err) }
		}
	}
	// 1. unknown on non-git directory.
	nongit := os.join_path(base, 'nongit')
	os.mkdir_all(nongit) or { assert false }
	assert probe_git_repo_state(nongit, max_git_stdout_bytes).state == .unknown

	// Set up local bare origin + two clones to exercise fresh, dirty, ahead, behind, diverged.
	origin := os.join_path(base, 'origin.git')
	a := os.join_path(base, 'clone_a')
	b := os.join_path(base, 'clone_b')
	assert os.exec(['git', 'init', '--bare', '-q', origin]).exit_code == 0
	assert os.exec(['git', 'clone', '-q', origin, a]).exit_code == 0
	assert os.exec(['git', '-C', a, 'config', 'user.email', 'test@example.invalid']).exit_code == 0
	assert os.exec(['git', '-C', a, 'config', 'user.name', 'test']).exit_code == 0
	os.write_file(os.join_path(a, 'f.v'), 'module m\n') or { assert false }
	assert os.exec(['git', '-C', a, 'add', 'f.v']).exit_code == 0
	assert os.exec(['git', '-C', a, 'commit', '-q', '-m', 'init']).exit_code == 0
	assert os.exec(['git', '-C', a, 'push', '-q', 'origin', 'HEAD']).exit_code == 0
	assert os.exec(['git', 'clone', '-q', origin, b]).exit_code == 0
	assert os.exec(['git', '-C', b, 'config', 'user.email', 'test@example.invalid']).exit_code == 0
	assert os.exec(['git', '-C', b, 'config', 'user.name', 'test']).exit_code == 0

	// 2. fresh
	p_fresh := probe_git_repo_state(a, max_git_stdout_bytes)
	assert p_fresh.state == .fresh && p_fresh.stale_kind == .none

	// 3. dirty
	os.mkdir_all(os.join_path(a, 'src')) or { assert false }
	os.write_file(os.join_path(a, 'src/d.v'), 'module d\n') or { assert false }
	p_dirty := probe_git_repo_state(a, max_git_stdout_bytes)
	assert p_dirty.state == .dirty && 'src/d.v' in p_dirty.dirty_files
	os.rm(os.join_path(a, 'src/d.v')) or { assert false }

	// 4. stale: ahead (clone_a commits locally)
	os.write_file(os.join_path(a, 'f.v'), 'module m\n// a1\n') or { assert false }
	assert os.exec(['git', '-C', a, 'commit', '-am', 'a1', '-q']).exit_code == 0
	p_ahead := probe_git_repo_state(a, max_git_stdout_bytes)
	assert p_ahead.state == .stale && p_ahead.stale_kind == .ahead && p_ahead.ahead == 1

	// Push a1 so clone_b becomes behind after fetch.
	assert os.exec(['git', '-C', a, 'push', '-q', 'origin', 'HEAD']).exit_code == 0
	assert os.exec(['git', '-C', b, 'fetch', '-q', 'origin']).exit_code == 0
	p_behind := probe_git_repo_state(b, max_git_stdout_bytes)
	assert p_behind.state == .stale && p_behind.stale_kind == .behind && p_behind.behind == 1

	// Local commit on clone_b produces diverged.
	os.write_file(os.join_path(b, 'b.v'), 'module b\n') or { assert false }
	assert os.exec(['git', '-C', b, 'add', 'b.v']).exit_code == 0
	assert os.exec(['git', '-C', b, 'commit', '-q', '-m', 'b1']).exit_code == 0
	p_div := probe_git_repo_state(b, max_git_stdout_bytes)
	assert p_div.state == .stale && p_div.stale_kind == .diverged && p_div.ahead == 1
		&& p_div.behind == 1

	// 5. maxBuffer cap enforcement.
	if _, _ := exec_bounded_stdout(['/usr/bin/printf', '%0100d', '0'], 16) {
		assert false, 'exec_bounded_stdout must fail when stdout exceeds max_bytes'
	}
	assert probe_git_repo_state(a, 4).state == .unknown
}
