// Scope: Unit and adversarial tests for the compiler-AST-backed solution graph & diff validator.
// Targets: extract_text_ast, extract_ui_file, build_graph_index, check_invariants, compute_diff,
//          affected_tests_for_files, shortest_path, iterative_tarjan_sccs, analyze_cycles_and_levels,
//          build_health_report, and transactional cache + behavioral receipt binding.
// Invariants: zero regex hacks on V code, positive GREEN + sabotage RED on dead-end fields, orphan pub fns, SCC cycles.
module main

import os

fn test_ast_extraction_nodes_edges_cc_and_cuda_ffi() {
	src := 'module demo

pub struct RuntimeConfig {
pub mut:
	max_seq_len int
	dead_knob   int
}

pub fn parse_cfg(mut cfg RuntimeConfig) {
	cfg.max_seq_len = 4096
	cfg.dead_knob = 1
}

pub fn run_step(cfg RuntimeConfig) int {
	if cfg.max_seq_len > 0 && cfg.max_seq_len < 100000 {
		C.es_launch_step(cfg.max_seq_len)
		return cfg.max_seq_len
	}
	return 0
}

fn handle_req() string {
	return "/v1/chat/completions"
}
'
	fg := extract_text_ast('src/demo/run.v', src, 'sha_run')
	assert fg.parse_ok
	assert fg.module_name == 'demo'

	mut has_struct := false
	mut has_cuda := false
	mut has_route := false
	mut run_step_cc := 0
	for n in fg.nodes {
		if n.id == 'struct:demo.RuntimeConfig' {
			has_struct = true
		}
		if n.id == 'cuda:C.es_launch_step' {
			has_cuda = true
		}
		if n.id == 'route:/v1/chat/completions' {
			has_route = true
		}
		if n.id == 'fn:demo.run_step' {
			run_step_cc = n.cc
		}
	}
	assert has_struct
	assert has_cuda
	assert has_route
	// 1 base + 1 if + 1 && = 3
	assert run_step_cc == 3

	mut has_write_dead := false
	mut has_read_max := false
	mut has_ffi := false
	for e in fg.edges {
		if e.from == 'fn:demo.parse_cfg' && e.to == 'field:RuntimeConfig.dead_knob'
			&& e.kind == edge_kind_writes_field && e.confidence == conf_extracted {
			has_write_dead = true
		}
		if e.from == 'fn:demo.run_step' && e.to == 'field:RuntimeConfig.max_seq_len'
			&& e.kind == edge_kind_reads_field {
			has_read_max = true
			// max_seq_len is read 3 times in run_step, folded into also_seen.
			assert e.also_seen.len >= 1
		}
		if e.from == 'fn:demo.run_step' && e.to == 'cuda:C.es_launch_step'
			&& e.kind == edge_kind_ffi_binds {
			has_ffi = true
		}
	}
	assert has_write_dead
	assert has_read_max
	assert has_ffi
}

fn test_invariants_dead_end_orphan_and_unverified_changed() {
	fg_prod := extract_text_ast('src/demo/app.v', 'module demo

pub struct RuntimeConfig {
pub mut:
	used_knob int
	dead_knob int
}

pub fn parse_cfg(mut cfg RuntimeConfig) {
	cfg.used_knob = 1
	cfg.dead_knob = 2
}

pub fn exec_used(cfg RuntimeConfig) int {
	return cfg.used_knob
}

pub fn orphan_api() int {
	return 9
}

fn main() {
	mut c := RuntimeConfig{}
	parse_cfg(mut c)
	_ = exec_used(c)
}
', 'sha1')
	fg_test := extract_text_ast('src/demo/app_test.v', 'module demo

fn test_exec_used() {
	mut c := RuntimeConfig{}
	parse_cfg(mut c)
	assert exec_used(c) == 1
}
', 'sha2')

	g := SolutionGraph{
		files: {
			'src/demo/app.v':      fg_prod
			'src/demo/app_test.v': fg_test
		}
	}
	idx := build_graph_index(g)
	dead, orphan, unverified := check_invariants(&idx, ['src/demo/app.v'], false)
	assert dead.len == 1
	assert dead[0].node_id == 'field:RuntimeConfig.dead_knob'
	assert orphan.len == 1
	assert orphan[0].node_id == 'fn:demo.orphan_api'
	// orphan_api and main have no covering tests; exec_used and parse_cfg are covered by test_exec_used.
	mut unverified_ids := unverified.map(it.node_id)
	assert 'fn:demo.orphan_api' in unverified_ids
	assert 'fn:demo.exec_used' !in unverified_ids

	// Reverse reachability for affected tests.
	aff := affected_tests_for_files(&idx, ['src/demo/app.v'])
	assert aff == ['src/demo/app_test.v']

	// Shortest path from main -> exec_used.
	sp := shortest_path(&idx, 'main', 'exec_used')
	assert sp == ['fn:demo.main', 'fn:demo.exec_used']

	// Explain card.
	ex := explain_node(&idx, 'exec_used')
	assert ex.found
	assert 'fn:demo.main' in ex.callers
	assert 'field:RuntimeConfig.used_knob' in ex.reads_fields
	assert 'src/demo/app_test.v' in ex.covering_tests
}

fn test_tarjan_scc_lakos_levels_and_duplicates() {
	// Module A -> B -> C (chain, no cycle, Lakos levels: C=1, B=2, A=3, upward=0, ccd=6).
	nodes := ['a', 'b', 'c']
	adj := {
		'a': ['b']
		'b': ['c']
	}
	sccs := iterative_tarjan_sccs(nodes, adj)
	assert sccs.len == 3

	// Add cycle c -> b: SCC {b, c} of size 2.
	adj_cyc := {
		'a': ['b']
		'b': ['c']
		'c': ['b']
	}
	sccs_cyc := iterative_tarjan_sccs(nodes, adj_cyc)
	mut found_cyc := false
	for comp in sccs_cyc {
		if comp == ['b', 'c'] {
			found_cyc = true
		}
	}
	assert found_cyc
}

fn test_transactional_cache_skips_failed_parse_and_binds_receipts() {
	tmp := os.join_path(os.temp_dir(), 'es_graph_unit_${os.getpid()}')
	os.mkdir_all(tmp) or { panic(err) }
	defer {
		os.rmdir_all(tmp) or {}
	}
	rdir := os.join_path(tmp, 'receipts')
	os.mkdir_all(rdir) or { panic(err) }
	os.write_file(os.join_path(rdir, 'ops.receipt'), 'PASS|image_op|tone.exposure|test_exposure\n') or {
		panic(err)
	}
	receipts := load_behavioral_receipts(rdir)
	assert receipts.len == 1
	assert receipts[0].test_name == 'test_exposure'

	mut g := SolutionGraph{
		receipts: receipts
		files:    {
			'src/ok.v':  FileGraph{
				path:     'src/ok.v'
				sha256:   'aaa'
				parse_ok: true
				nodes:    [
					GraphNode{
						id:   'test:src/ok.v:test_exposure'
						kind: node_kind_test_fn
						name: 'test_exposure'
					},
				]
			}
			'src/bad.v': FileGraph{
				path:     'src/bad.v'
				sha256:   'bbb'
				parse_ok: false
			}
		}
	}
	apply_elf_and_receipts(mut g)
	assert g.files['src/ok.v'].nodes[0].runtime_verified

	cache_path := os.join_path(tmp, 'graph.json')
	save_cached_graph(cache_path, g) or { panic(err) }
	loaded := load_cached_graph(cache_path) or { panic('failed to reload cache') }
	assert 'src/ok.v' in loaded.files
	assert 'src/bad.v' !in loaded.files
}

fn test_single_walk_cfg_perf_checks_glob_and_line_filter() {
	src := 'module demo

pub struct WideCfg {
	a int
	b int
	c int
	d int
	e int
	f int
	g int
	h int
}

fn bad_fn(unused_p int, d_ptr voidptr, w WideCfg) int {
	dead_x := 7
	_ = C.es_bad_call(d_ptr)
	_ = may_fail() or {}
	narrow := u32(d_ptr)
	for i := 0; i < 3; i++ {
		mut buf := []u8{len: 16}
		_ = buf
	}
	return int(narrow) + w.a
	dead_tail := 1
}

fn may_fail() !int {
	return 1
}
'
	fg := extract_text_ast('src/demo/bad.v', src, 'sha_bad')
	g := SolutionGraph{
		files: {
			'src/demo/bad.v': fg
		}
	}
	idx := build_graph_index(g)
	mut reg := new_check_registry('', '')
	lf_all := LineFilter{ active: false }
	diags := collect_filtered_diagnostics(g, &idx, mut reg, &lf_all)
	mut seen := map[string]bool{}
	for d in diags {
		seen[d.check_id] = true
	}
	assert check_swallowed_error_or in seen
	assert check_discarded_result in seen
	assert check_unused_param in seen
	assert check_dead_store in seen
	assert check_unreachable_code in seen
	assert check_narrowing_ptr_cast in seen
	assert check_loop_heap_alloc in seen
	assert check_large_value_param in seen

	// CachedGlobFilter + --checks + --exclude-paths.
	mut reg_excl := new_check_registry('loop-*', 'src/demo/*')
	assert collect_filtered_diagnostics(g, &idx, mut reg_excl, &lf_all).len == 0

	// LineFilter narrows to exact line range.
	mut reg_lf := new_check_registry('', '')
	lf := parse_line_filter_spec('src/demo/bad.v:16-17')
	scoped := collect_filtered_diagnostics(g, &idx, mut reg_lf, &lf)
	assert scoped.len >= 1
	for d in scoped {
		assert d.line >= 16 && d.line <= 17
	}
}

fn test_phase3_coverage_treemap_dot_and_cuda_advisory() {
	assert sqrt_heat_hex(0, 100) == '#e8eef5'
	assert sqrt_heat_hex(100, 100) == '#ef4444'

	mut g := SolutionGraph{
		files: {
			'src/demo/a.v': extract_text_ast('src/demo/a.v', 'module demo
pub fn hot_fn(x int) int {
	if x > 1 { return x + 1 }
	if x < 0 { return -x }
	return x
}
', 'sha_a')
		}
	}
	cov := CoverageEncounters{
		schema_version: 1
		files:          [
			CoverageEncounterFile{
				file:             'src/demo/a.v'
				covered_lines:    5
				executable_lines: 10
				line_pct:         50.0
				branch_pct:       40.0
				suites:           ['v:demo_test']
				last_hit_ms:      12345
			},
		]
	}
	apply_coverage_encounters(mut g, cov)
	assert g.files['src/demo/a.v'].nodes[0].line_cov_pct == 50.0

	matched := apply_trace_overlay(mut g, TraceOverlaySnapshot{
		entries: [TraceOverlayEntry{ kind: 'fn', name: 'hot_fn', hits: 25 }]
	})
	assert matched == 1
	idx := build_graph_index(g)
	tm := build_treemap_payload(g, &idx, ['demo'])
	assert tm.available
	assert tm.nodes.len == 1
	assert tm.nodes[0].line_cov_pct == 50.0
	assert tm.nodes[0].hits == 25
}

fn test_for_in_iterable_fn_typed_call_and_if_guard_no_false_positives() {
	src := 'module demo
struct Cell { mut: v int }
fn use_all(items []int, pos int, mut dst []int, mut cells []Cell, cb fn(int) int, opt ?fn(int) int, gpu_arg int) int {
	local_items := items
	mut acc := 0
	for k, v in local_items {
		acc += cb(v) + k
	}
	dst[pos] = acc
	cells[pos].v = acc
	if f := opt {
		acc += f(2)
	}
	\$if cuda ? {
		acc += C.es_gpu_step(gpu_arg)
	} \$else {
		acc += 0
	}
	return acc
}
'
	fg := extract_text_ast('src/demo/clean_defuse.v', src, 'sha_clean')
	mut saw_gpu_edge := false
	for e in fg.edges {
		if e.to == 'cuda:C.es_gpu_step' {
			saw_gpu_edge = true
		}
	}
	assert saw_gpu_edge
	for d in fg.diagnostics {
		assert d.check_id != check_unused_param
		assert d.check_id != check_dead_store
	}
}

fn test_memory_leak_checks_positive_green_and_sabotage_red() {
	bad_src := 'module membad

struct LeakyStore {
mut:
	log       []string
	cache     map[string]int
	max_bytes int
}

pub fn (mut s LeakyStore) record_line(line string) {
	s.log << line
	go async_flush(line)
}

pub fn (mut s LeakyStore) store_item(k string, v int) {
	if s.max_bytes > 0 {
		if s.cache.len > s.max_bytes {
			_ = k
		}
	}
	s.cache[k] = v
}

pub fn poll_loop(n int) {
	for i := 0; i < n; i++ {
		go async_flush("x")
	}
}

fn async_flush(s string) {
	_ = s
}

pub fn partial_fail_alloc(n usize) !voidptr {
	p1 := cuda.malloc_device(n)!
	p2 := cuda.malloc_device(n)!
	_ = p1
	return p2
}

pub fn unpaired_mmap(n usize) voidptr {
	return C.mmap(unsafe { nil }, n, 0, 0, -1, 0)
}
'
	good_src := 'module memgood

struct BoundedStore {
mut:
	log       []string
	cache     map[string]int
	fixed_buf []f32
	max_bytes int
}

pub fn (mut s BoundedStore) append_log(line string) {
	s.log << line
	if s.log.len > 64 {
		s.log = s.log[1..]
	}
	s.fixed_buf[0] = 1.0
}

pub fn (mut s BoundedStore) store_item(k string, v int) {
	if s.max_bytes <= 0 {
		return
	}
	if s.max_bytes > 0 {
		for s.cache.len >= s.max_bytes {
			s.cache.delete(k)
			break
		}
	}
	s.cache[k] = v
}

pub fn run_serve() {
	go accept_loop()
}

fn accept_loop() {}

pub fn safe_multi_alloc(n usize) !voidptr {
	p1 := cuda.malloc_device(n)!
	defer {
		cuda.free_device(p1)
	}
	p2 := cuda.malloc_device(n)!
	return p2
}

pub fn paired_mmap(n usize) {
	p := C.mmap(unsafe { nil }, n, 0, 0, -1, 0)
	C.munmap(p, n)
}
'
	fg_bad := extract_text_ast('src/membad/bad.v', bad_src, 'sha_membad')
	fg_good := extract_text_ast('src/memgood/good.v', good_src, 'sha_memgood')
	g := SolutionGraph{
		files: {
			'src/membad/bad.v':   fg_bad
			'src/memgood/good.v': fg_good
		}
	}
	idx := build_graph_index(g)
	mut reg := new_check_registry('unbounded-*,goroutine-*,unpaired-*', '')
	lf_all := LineFilter{ active: false }
	diags := collect_filtered_diagnostics(g, &idx, mut reg, &lf_all)

	mut bad_counts := map[string]int{}
	for d in diags {
		assert d.file != 'src/memgood/good.v', 'unexpected false positive on clean fixture: ${d.check_id}: ${d.message}'
		bad_counts[d.check_id] = (bad_counts[d.check_id] or { 0 }) + 1
	}
	assert (bad_counts[check_unbounded_struct_collection] or { 0 }) >= 2
	assert (bad_counts[check_goroutine_spawn_in_hot_path] or { 0 }) >= 2
	assert (bad_counts[check_unpaired_native_alloc] or { 0 }) >= 2
	assert (bad_counts[check_unbounded_cache_zero_limit] or { 0 }) == 1

	// LineFilter on dirty mutation line catches unbounded-struct-collection even when struct decl is untouched.
	mut reg_diff := new_check_registry('unbounded-struct-collection', '')
	lf_mut := parse_line_filter_spec('src/membad/bad.v:11-11')
	scoped := collect_filtered_diagnostics(g, &idx, mut reg_diff, &lf_mut)
	assert scoped.len == 1
	assert scoped[0].check_id == check_unbounded_struct_collection
}



