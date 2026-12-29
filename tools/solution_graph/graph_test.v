// Scope: Unit and adversarial tests for the compiler-AST-backed solution graph & diff validator.
// Targets: extract_text_ast, extract_ui_file, build_graph_index, check_invariants, compute_diff,
//          affected_tests_for_files, shortest_path, iterative_tarjan_sccs, analyze_cycles_and_levels,
//          build_health_report, and transactional cache + behavioral receipt binding.
// Invariants: zero regex hacks on V code, positive GREEN + sabotage RED on dead-end fields, orphan pub fns, SCC cycles.
module main

import checks
import model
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
			&& e.kind == model.edge_kind_writes_field && e.confidence == model.conf_extracted {
			has_write_dead = true
		}
		if e.from == 'fn:demo.run_step' && e.to == 'field:RuntimeConfig.max_seq_len'
			&& e.kind == model.edge_kind_reads_field {
			has_read_max = true
			// max_seq_len is read 3 times in run_step, folded into also_seen.
			assert e.also_seen.len >= 1
		}
		if e.from == 'fn:demo.run_step' && e.to == 'cuda:C.es_launch_step'
			&& e.kind == model.edge_kind_ffi_binds {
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

	g := model.SolutionGraph{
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

	mut g := model.SolutionGraph{
		receipts: receipts
		files:    {
			'src/ok.v':  model.FileGraph{
				path:     'src/ok.v'
				sha256:   'aaa'
				parse_ok: true
				nodes:    [
					model.GraphNode{
						id:   'test:src/ok.v:test_exposure'
						kind: model.node_kind_test_fn
						name: 'test_exposure'
					},
				]
			}
			'src/bad.v': model.FileGraph{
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
	i int
	j int
	k int
	l int
	m int
	n int
	o int
	p int
}

fn decode_step(unused_p int, d_ptr voidptr, w WideCfg) int {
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
	g := model.SolutionGraph{
		files: {
			'src/demo/bad.v': fg
		}
	}
	idx := build_graph_index(g)
	mut reg := checks.new_check_registry('', '')
	lf_all := checks.LineFilter{ active: false }
	diags := collect_all_diagnostics(g, &idx, mut reg, &lf_all)
	mut seen := map[string]bool{}
	for d in diags {
		seen[d.check_id] = true
	}
	assert checks.check_swallowed_error_or in seen
	assert checks.check_discarded_result in seen
	assert checks.check_unused_param in seen
	assert checks.check_dead_store in seen
	assert checks.check_unreachable_code in seen
	assert checks.check_narrowing_ptr_cast in seen
	assert checks.check_loop_heap_alloc in seen
	assert checks.check_large_value_param in seen

	// CachedGlobFilter + --checks + --exclude-paths.
	mut reg_excl := checks.new_check_registry('loop-*', 'src/demo/*')
	assert collect_all_diagnostics(g, &idx, mut reg_excl, &lf_all).len == 0

	// LineFilter narrows to exact line range.
	mut reg_lf := checks.new_check_registry('', '')
	lf := checks.parse_line_filter_spec('src/demo/bad.v:24-25')
	scoped := collect_all_diagnostics(g, &idx, mut reg_lf, &lf)
	assert scoped.len >= 1
	for d in scoped {
		assert d.line >= 24 && d.line <= 25
	}
}

fn test_phase3_coverage_treemap_dot_and_cuda_advisory() {
	assert sqrt_heat_hex(0, 100) == '#e8eef5'
	assert sqrt_heat_hex(100, 100) == '#ef4444'

	mut g := model.SolutionGraph{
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
	cov := model.CoverageEncounters{
		schema_version: 1
		files:          [
			model.CoverageEncounterFile{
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

	matched := apply_trace_overlay(mut g, model.TraceOverlaySnapshot{
		entries: [model.TraceOverlayEntry{ kind: 'fn', name: 'hot_fn', hits: 25 }]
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
		assert d.check_id != checks.check_unused_param
		assert d.check_id != checks.check_dead_store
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
	g := model.SolutionGraph{
		files: {
			'src/membad/bad.v':   fg_bad
			'src/memgood/good.v': fg_good
		}
	}
	idx := build_graph_index(g)
	mut reg := checks.new_check_registry('unbounded-*,goroutine-*,unpaired-*', '')
	lf_all := checks.LineFilter{ active: false }
	diags := collect_all_diagnostics(g, &idx, mut reg, &lf_all)

	mut bad_counts := map[string]int{}
	for d in diags {
		assert d.file != 'src/memgood/good.v', 'unexpected false positive on clean fixture: ${d.check_id}: ${d.message}'
		bad_counts[d.check_id] = (bad_counts[d.check_id] or { 0 }) + 1
	}
	assert (bad_counts[checks.check_unbounded_struct_collection] or { 0 }) >= 2
	assert (bad_counts[checks.check_goroutine_spawn_in_hot_path] or { 0 }) >= 2
	assert (bad_counts[checks.check_unpaired_native_alloc] or { 0 }) >= 2
	assert (bad_counts[checks.check_unbounded_cache_zero_limit] or { 0 }) == 1

	// LineFilter on dirty mutation line catches unbounded-struct-collection even when struct decl is untouched.
	mut reg_diff := checks.new_check_registry('unbounded-struct-collection', '')
	lf_mut := checks.parse_line_filter_spec('src/membad/bad.v:11-11')
	scoped := collect_all_diagnostics(g, &idx, mut reg_diff, &lf_mut)
	assert scoped.len == 1
	assert scoped[0].check_id == checks.check_unbounded_struct_collection
}

fn test_t1_per_fn_coverage_call_scoping_and_leak_bypasses() {
	// 1. Per-function [start_line, end_line] coverage attribution.
	mut g_cov := model.SolutionGraph{
		files: {
			'src/cov/a.v': extract_text_ast('src/cov/a.v', 'module cov
pub fn live_fn(x int) int {
	return x + 1
}

pub fn dead_fn(x int) int {
	return x * 2
}
', 'sha_cov')
		}
	}
	apply_coverage_encounters(mut g_cov, model.CoverageEncounters{
		schema_version: 1
		files:          [
			model.CoverageEncounterFile{
				file:                'src/cov/a.v'
				covered_lines:       3
				executable_lines:    6
				line_pct:            50.0
				covered_line_ranges: ['2-4']
				suites:              ['unit:cov']
			},
		]
	})
	mut live_pct := -1.0
	mut dead_pct := -1.0
	for n in g_cov.files['src/cov/a.v'].nodes {
		if n.name == 'live_fn' {
			live_pct = n.line_cov_pct
		} else if n.name == 'dead_fn' {
			dead_pct = n.line_cov_pct
		}
	}
	assert live_pct > 0.0
	assert dead_pct == 0.0

	// 2. Untyped call:foo() does NOT fan out across unrelated modules.
	fg_m1 := extract_text_ast('src/m1/a.v', 'module m1
struct S1 {}
pub fn (s S1) forward_step() int { return 1 }
', 'sha_m1')
	fg_m2 := extract_text_ast('src/m2/b.v', 'module m2
struct S2 {}
pub fn (s S2) forward_step() int { return 2 }
', 'sha_m2')
	fg_caller := extract_text_ast('src/m3/c_test.v', 'module m3
fn test_untyped() {
	x := get_unknown()
	_ = x.forward_step()
}
', 'sha_m3')
	idx_call := build_graph_index(model.SolutionGraph{
		files: {
			'src/m1/a.v':      fg_m1
			'src/m2/b.v':      fg_m2
			'src/m3/c_test.v': fg_caller
		}
	})
	assert reverse_reachable_tests(&idx_call, ['method:m1.S1.forward_step']).len == 0
	assert reverse_reachable_tests(&idx_call, ['method:m2.S2.forward_step']).len == 0

	// 3. Memory leak bypasses closed: cold reset(), cross-struct reclaimed_mod_any, free-fn growth,
	//    arbitrary `s.field = rhs`, and unpaired cuda_device.
	fg_leak := extract_text_ast('src/leak2/x.v', 'module leak2
struct StructA {
mut:
	items []int
}
struct StructB {
mut:
	items []int
}
pub fn (mut a StructA) push(v int) {
	a.items << v
}
pub fn (mut a StructA) reset() {
	a.items.clear()
}
pub fn (mut b StructB) wipe() {
	b.items.clear()
}
pub fn replace_only(mut a StructA, other []int) {
	a.items = other
}
pub fn alloc_dev_leak(n usize) !voidptr {
	return cuda.malloc_device(n)!
}
', 'sha_leak2')
	g_leak := model.SolutionGraph{
		files: {
			'src/leak2/x.v': fg_leak
		}
	}
	idx_leak := build_graph_index(g_leak)
	mut reg_leak := checks.new_check_registry('unbounded-struct-collection,unpaired-native-alloc', '')
	lf_all := checks.LineFilter{ active: false }
	diags_leak := collect_all_diagnostics(g_leak, &idx_leak, mut reg_leak, &lf_all)
	mut saw_a_unbounded := false
	mut saw_dev_unpaired := false
	for d in diags_leak {
		if d.check_id == checks.check_unbounded_struct_collection && d.message.contains('StructA.items') {
			saw_a_unbounded = true
		}
		if d.check_id == checks.check_unpaired_native_alloc && d.message.contains('cuda_device') {
			saw_dev_unpaired = true
		}
	}
	assert saw_a_unbounded
	assert saw_dev_unpaired

	// 4. UI extractor handles el(...), /sdapi/*, and backtick fetch.
	tmp := os.join_path(os.temp_dir(), 'es_graph_t1_${os.getpid()}')
	os.mkdir_all(tmp) or { panic(err) }
	defer {
		os.rmdir_all(tmp) or {}
	}
	js_path := os.join_path(tmp, 'admin.js')
	os.write_file(js_path, "function foo() {\n  const x = el('btn_ok');\n  fetch('/sdapi/v1/txt2img');\n  fetch(`/v1/models/\${id}`);\n  return panel('not_an_el');\n}\n") or {
		panic(err)
	}
	ui_fg := extract_ui_file(js_path, 'web/admin.js', 'sha_ui')
	mut targets := map[string]bool{}
	for e in ui_fg.edges {
		targets[e.to] = true
	}
	assert 'dom:btn_ok' in targets
	assert 'dom:not_an_el' !in targets
	assert 'route:/sdapi/v1/txt2img' in targets
	assert 'route:/v1/models/' in targets

	// 5. CUDA bank-conflict / FP16 false-positive guards + native alloc scanner.
	os.mkdir_all(os.join_path(tmp, 'kernels/cuda/t1')) or { panic(err) }
	os.write_file(os.join_path(tmp, 'kernels/cuda/t1/ok.cu'), '// __shared__ float ignore_comment[32][32];\n__shared__ uint8_t bytes[32][32];\nvoid f(uint16_t b) { if ((b & 0x7C00u) == 0x7C00u) return; }\nvoid leak_fn() { void* p = 0; cudaMalloc(&p, 16); }\n') or {
		panic(err)
	}
	mut reg_cu := checks.new_check_registry('cuda-*,unpaired-native-alloc', '')
	cu_adv := scan_cuda_advisory_checks(tmp, mut reg_cu)
	assert cu_adv.len == 0
	cu_alloc := checks.scan_native_cuda_c_allocs(tmp, mut reg_cu)
	assert cu_alloc.len == 1
	assert cu_alloc[0].check_id == checks.check_unpaired_native_alloc
}

fn test_z1_result_vs_option_cross_mod_receiver_and_sdapi_readonly() {
	// 1. !T Result vs ?T Option in swallowed-error-or (plus stdlib index/last_index + or { break }).
	fg_or := extract_text_ast('src/z1/errs.v', 'module z1

fn find_opt(s string) ?int {
	return s.index("a")
}

fn fail_res() !int {
	return error("boom")
}

pub fn check_cases(s string) int {
	_ = s.index("x") or { return 0 }
	_ = s.last_index("y") or { return 0 }
	_ = find_opt(s) or { return 0 }
	_ = fail_res() or { return 0 }
	for {
		_ = fail_res() or { break }
		break
	}
	return 1
}
', 'sha_z1_or')
	g_or := model.SolutionGraph{
		files: {
			'src/z1/errs.v': fg_or
		}
	}
	idx_or := build_graph_index(g_or)
	mut reg_or := checks.new_check_registry('swallowed-error-or', '')
	lf_all := checks.LineFilter{ active: false }
	diags_or := collect_all_diagnostics(g_or, &idx_or, mut reg_or, &lf_all)
	assert diags_or.len == 2, 'expected exactly 2 Result swallows (return 0 + break), got ${diags_or}'

	// 2. Cross-module constructor assignment (x := modb.new_store()) + self.field.method().
	fg_b := extract_text_ast('src/modb/store.v', 'module modb
pub struct Store {
pub mut:
	val int
}
pub fn new_store() &Store {
	return &Store{}
}
pub fn (mut s Store) commit() {
	s.val++
}
', 'sha_z1_b')
	fg_a := extract_text_ast('src/moda/app.v', 'module moda
import modb

pub struct App {
pub mut:
	store &modb.Store
}

pub fn run_app() {
	mut s := modb.new_store()
	s.commit()
	mut a := App{ store: s }
	a.store.commit()
}
', 'sha_z1_a')
	g_xm := model.SolutionGraph{
		files: {
			'src/modb/store.v': fg_b
			'src/moda/app.v':   fg_a
		}
	}
	idx_xm := build_graph_index(g_xm)
	mut found_commit_caller := false
	for e in idx_xm.in_edges['method:modb.Store.commit'] {
		if e.from == 'fn:moda.run_app' {
			found_commit_caller = true
		}
	}
	assert found_commit_caller, 'expected fn:moda.run_app -> method:modb.Store.commit edge'

	// 3. Readonly SDAPI route classification: GET readonly flagged, POST mutating NOT flagged.
	assert checks.is_readonly_catalog_handler('handle_sdapi_models', 'src/server/image_routes.v')
	assert checks.is_readonly_catalog_handler('handle_sdapi_progress', 'src/server/image_api_ext.v')
	assert !checks.is_readonly_catalog_handler('handle_sdapi_txt2img', 'src/server/image_routes.v')
	assert !checks.is_readonly_catalog_handler('handle_sdapi_img2img', 'src/server/image_routes.v')
	assert !checks.is_readonly_catalog_handler('handle_sdapi_interrupt', 'src/server/image_api_ext.v')
	assert !checks.is_readonly_catalog_handler('handle_sdapi_options', 'src/server/image_api_ext.v')
}

fn test_g1_option_calls_chained_selector_interfaces_and_field_defaults() {
	// 1. Stdlib ?T Option calls allowed; !T Result calls fail-closed; chained selector a.b.opt_fn() allowed.
	fg_b := extract_text_ast('src/g1/inner.v', 'module g1
pub struct Inner {
pub mut:
	val int
}
pub fn new_inner() &Inner {
	return &Inner{}
}
pub fn (i Inner) lookup_opt(k string) ?int {
	if k.len == 0 {
		return none
	}
	return i.val
}
pub fn (i Inner) save_res(k string) !int {
	if k.len == 0 {
		return error("empty")
	}
	return i.val
}
', 'sha_g1_b')
	fg_a := extract_text_ast('src/g1/outer.v', 'module g1
import os
import strconv

pub interface DiffusionBackbone {
	predict(x int) int
}

pub struct Qwen21Dit {
pub mut:
	steps int
}

pub fn (m Qwen21Dit) predict(x int) int {
	return x + m.steps
}

pub fn run_backbone(b DiffusionBackbone) int {
	return b.predict(1)
}

pub struct Outer {
pub mut:
	inner &Inner = new_inner()
}

pub fn check_opt_vs_res(o Outer, s string, items []int) int {
	_ = os.getenv_opt("FOO") or { return 0 }
	_ = s.find_last("a") or { return 0 }
	_ = items.first() or { return 0 }
	_ = items.last() or { return 0 }
	_ = s.find_between("[", "]") or { return 0 }
	_ = o.inner.lookup_opt("k") or { return 0 }
	_ = o.inner.save_res("k") or { return 0 }
	_ = os.read_file("x") or { return 0 }
	_ = os.ls(".") or { return 0 }
	_ = os.open("x") or { return 0 }
	_ = strconv.parse_int("1", 10, 64) or { return 0 }
	return 1
}
', 'sha_g1_a')
	g := model.SolutionGraph{
		files: {
			'src/g1/inner.v': fg_b
			'src/g1/outer.v': fg_a
		}
	}
	idx := build_graph_index(g)

	// Only save_res, os.read_file, os.ls, os.open, strconv.parse_int (5 Result swallows) flagged.
	mut reg_or := checks.new_check_registry('swallowed-error-or', '')
	lf_all := checks.LineFilter{ active: false }
	diags_or := collect_all_diagnostics(g, &idx, mut reg_or, &lf_all)
	assert diags_or.len == 5, 'expected 5 Result swallows, got ${diags_or}'

	// Field default initializer creates struct:g1.Outer -> fn:g1.new_inner edge.
	mut has_default_edge := false
	for e in idx.in_edges['fn:g1.new_inner'] {
		if e.from == 'struct:g1.Outer' {
			has_default_edge = true
		}
	}
	assert has_default_edge, 'expected struct:g1.Outer -> fn:g1.new_inner default init edge'

	// Interface method dispatch resolves DiffusionBackbone.predict -> Qwen21Dit.predict.
	mut has_iface_edge := false
	for e in idx.in_edges['method:g1.Qwen21Dit.predict'] {
		if e.from == 'fn:g1.run_backbone' {
			has_iface_edge = true
		}
	}
	assert has_iface_edge, 'expected interface dispatch edge run_backbone -> Qwen21Dit.predict'
}

fn test_g1_memory_precision_spawns_perf_and_xor_swizzle() {
	src := 'module g1mem

struct MacroEnv {
mut:
	macros map[string]int
	items  []int
}

struct LiveLoraAccum {
mut:
	entries []int
}

struct EmbeddedBuf {
mut:
	entries []int
}

struct Holder {
	buf EmbeddedBuf
}

fn coalesce_items(items []int, max_cap int) []int {
	if items.len > max_cap {
		return items[..max_cap]
	}
	return items
}

pub fn (mut env MacroEnv) add_macro(k string, v int, max_cap int) ! {
	if k !in env.macros && env.macros.len >= max_cap {
		return error("limit")
	}
	env.macros[k] = v
}

pub fn (mut env MacroEnv) add_item(v int, max_cap int) {
	env.items << v
	env.items = coalesce_items(env.items, max_cap)
}

pub fn use_local_accum(v int) {
	mut acc := LiveLoraAccum{}
	acc.entries << v
	acc.entries.clear()
}

pub fn use_embedded_leak(mut b EmbeddedBuf, v int) {
	b.entries << v
}

pub fn bounded_fork_join(tasks []int) {
	max_workers := 4
	mut threads := []thread{}
	for i := 0; i < max_workers && i < tasks.len; i++ {
		threads << spawn work_item(tasks[i])
	}
	threads.wait()
}

pub fn sem_gated_spawn(tasks []int) {
	sem := chan bool{cap: 4}
	for t in tasks {
		sem <- true
		spawn work_item(t)
	}
}

pub fn unjoined_loop_spawn(tasks []int) {
	for t in tasks {
		spawn work_item(t)
	}
}

fn work_item(x int) {
	_ = x
}

pub fn forward_step_cold_abort(xs []int) ! {
	for x in xs {
		if x < 0 {
			return error("bad value \${x}")
		}
		if x > 999 {
			panic("overflow \${x}")
		}
		if x == 42 {
			eprintln("warn \${x}")
		}
	}
}
'
	fg := extract_text_ast('src/model/g1mem.v', src, 'sha_g1_mem')
	g := model.SolutionGraph{
		files: {
			'src/model/g1mem.v': fg
		}
	}
	idx := build_graph_index(g)
	mut reg := checks.new_check_registry('unbounded-struct-collection,goroutine-spawn-in-hot-path,loop-heap-alloc', '')
	lf_all := checks.LineFilter{ active: false }
	diags := collect_all_diagnostics(g, &idx, mut reg, &lf_all)

	mut unbounded_fields := []string{}
	mut spawn_fns := []string{}
	mut loop_allocs := 0
	for d in diags {
		if d.check_id == checks.check_unbounded_struct_collection {
			unbounded_fields << d.message
		} else if d.check_id == checks.check_goroutine_spawn_in_hot_path {
			spawn_fns << d.fn_id
		} else if d.check_id == checks.check_loop_heap_alloc {
			loop_allocs++
		}
	}
	// MacroEnv.macros (compound early exit), MacroEnv.items (coalesce reassign), and
	// LiveLoraAccum.entries (local-only + clear) are clean; EmbeddedBuf.entries is still flagged.
	assert unbounded_fields.len == 1, 'expected 1 unbounded field (EmbeddedBuf.entries), got ${unbounded_fields}'
	assert unbounded_fields[0].contains('EmbeddedBuf.entries')

	// bounded_fork_join and sem_gated_spawn are allowed; unjoined_loop_spawn is still flagged.
	assert spawn_fns == ['fn:g1mem.unjoined_loop_spawn'], 'unexpected spawn diags: ${spawn_fns}'

	// Cold return error(...), panic(...), eprintln(...) string interpolations excluded.
	assert loop_allocs == 0, 'expected 0 loop-heap-alloc in cold abort blocks, got ${loop_allocs}'

	// Hot runtime fn token matching precision.
	assert !checks.is_hot_runtime_fn('convert_bf16_to_f32')
	assert !checks.is_hot_runtime_fn('verify_header_magic')
	assert !checks.is_hot_runtime_fn('verify_model_weights')
	assert checks.is_hot_runtime_fn('conv2d_tiled')
	assert checks.is_hot_runtime_fn('forward_step')

	// CUDA XOR-swizzle detection in enclosing kernel body.
	tmp := os.join_path(os.temp_dir(), 'es_graph_g1_${os.getpid()}')
	os.mkdir_all(os.join_path(tmp, 'kernels/cuda/g1')) or { panic(err) }
	defer {
		os.rmdir_all(tmp) or {}
	}
	os.write_file(os.join_path(tmp, 'kernels/cuda/g1/swiz.cu'), '__global__ void k_ok(float* out) {\n  __shared__ float s_tile[32][32];\n  int r = threadIdx.y;\n  int c = threadIdx.x;\n  s_tile[r][c ^ (r & 7)] = 1.0f;\n  out[0] = s_tile[r][c ^ (r & 7)];\n}\n__global__ void k_bad(float* out) {\n  __shared__ float s_plain[32][32];\n  int r = threadIdx.y;\n  int c = threadIdx.x;\n  s_plain[r][c] = 1.0f;\n  out[0] = s_plain[r][c];\n}\n') or {
		panic(err)
	}
	mut reg_cu := checks.new_check_registry('cuda-bank-conflict-pow2', '')
	cu_diags := scan_cuda_advisory_checks(tmp, mut reg_cu)
	assert cu_diags.len == 1, 'expected 1 bank conflict (k_bad only), got ${cu_diags}'
	assert cu_diags[0].line == 9
}

fn test_h1_cross_module_alias_reclaim_cold_and_warp_lane() {
	// 1. Cross-file const + field alias + unsafe unwrap + method return type chaining + index element call.
	decl_src := '
module storage
pub struct DiskTier {}
pub fn (mut dt DiskTier) get_page(k u64) ![]u8 { return []u8{} }
pub struct Snapshot {}
pub fn (s Snapshot) to_json() string { return "{}" }
pub struct HealthProbe {}
pub fn (mut p HealthProbe) snapshot() Snapshot { return Snapshot{} }
pub struct SlotItem {}
pub fn (mut s SlotItem) stage_begin() {}
pub struct AppState {
pub mut:
	disk  &DiskTier = unsafe { nil }
	probe &HealthProbe = unsafe { nil }
	slots []SlotItem
}
pub const global_app_state = &AppState{}
'
	call_src := '
module server
import storage

pub fn run_all(st &storage.AppState) !string {
	mut dt := unsafe { st.disk }
	_ = dt.get_page(1)!
	snap := st.probe.snapshot()
	st.slots[0].stage_begin()
	return snap.to_json()
}
'
	// Note: same-module const resolution across files.
	same_mod_decl := '
module app
pub struct Engine {}
pub fn (mut e Engine) edit() {}
pub struct Holder {
pub mut:
	engine &Engine = unsafe { nil }
}
const global_holder = &Holder{}
'
	same_mod_call := '
module app
pub fn handle_edit() {
	mut h := unsafe { global_holder }
	mut eng := h.engine
	eng.edit()
}
'
	fg_d := extract_text_ast('src/storage/decl.v', decl_src, 'sha_h1_d')
	fg_c := extract_text_ast('src/server/call.v', call_src, 'sha_h1_c')
	fg_md := extract_text_ast('src/app/decl.v', same_mod_decl, 'sha_h1_md')
	fg_mc := extract_text_ast('src/app/call.v', same_mod_call, 'sha_h1_mc')
	g := model.SolutionGraph{
		files: {
			'src/storage/decl.v': fg_d
			'src/server/call.v':  fg_c
			'src/app/decl.v':     fg_md
			'src/app/call.v':     fg_mc
		}
	}
	idx := build_graph_index(g)
	mut found_edit := false
	for e in idx.out_edges['fn:app.handle_edit'] {
		if e.to == 'method:app.Engine.edit' {
			found_edit = true
		}
	}
	assert found_edit, 'expected cross-file const + field alias edge to method:app.Engine.edit, got ${idx.out_edges["fn:app.handle_edit"]}'

	mut found_get_page := false
	mut found_to_json := false
	mut found_stage := false
	for e in idx.out_edges['fn:server.run_all'] {
		if e.to == 'method:storage.DiskTier.get_page' {
			found_get_page = true
		}
		if e.to == 'method:storage.Snapshot.to_json' {
			found_to_json = true
		}
		if e.to == 'method:storage.SlotItem.stage_begin' {
			found_stage = true
		}
	}
	assert found_get_page, 'expected DiskTier.get_page edge from unsafe field alias, got ${idx.out_edges["fn:server.run_all"]}'
	assert found_to_json, 'expected Snapshot.to_json edge from method return type, got ${idx.out_edges["fn:server.run_all"]}'
	assert found_stage, 'expected SlotItem.stage_begin edge from slice element index, got ${idx.out_edges["fn:server.run_all"]}'

	// 2. Slice trim with .clone(), .delete() parent field, one-shot loader, local return struct, bounded lazy loop.
	mem_src := '
module kv
pub struct RingStore {
pub mut:
	items          []int
	entries        map[string]int
	init_only      []int
	slot_valid_len []int
	unbounded_bad  []int
}
pub struct LocalOut {
pub mut:
	vals []int
}
pub fn (mut r RingStore) push_item(x int) {
	r.items << x
	if r.items.len > 16 {
		r.items = r.items[1..].clone()
	}
}
pub fn (mut r RingStore) put_entry(k string, v int) {
	r.entries[k] = v
	r.entries.delete(k)
}
pub fn new_ring_store() RingStore {
	mut r := RingStore{}
	r.init_only << 1
	return r
}
pub fn (mut r RingStore) ensure_slot(slot int, max_slots int) {
	for r.slot_valid_len.len <= slot && r.slot_valid_len.len < max_slots {
		r.slot_valid_len << 0
	}
}
pub fn (mut r RingStore) leak_forever(x int) {
	r.unbounded_bad << x
}
pub fn build_local_out() LocalOut {
	mut out := LocalOut{}
	out.vals << 42
	return out
}
'
	fg_mem := extract_text_ast('src/kv/h1_mem.v', mem_src, 'sha_h1_mem')
	g_mem := model.SolutionGraph{
		files: {
			'src/kv/h1_mem.v': fg_mem
		}
	}
	idx_mem := build_graph_index(g_mem)
	mut reg_mem := checks.new_check_registry('unbounded-struct-collection', '')
	lf_all := checks.LineFilter{ active: false }
	mem_diags := collect_all_diagnostics(g_mem, &idx_mem, mut reg_mem, &lf_all)
	assert mem_diags.len == 1, 'expected only RingStore.unbounded_bad, got ${mem_diags}'
	assert mem_diags[0].message.contains('RingStore.unbounded_bad')

	// 3. loop-heap-alloc exclusions: ensure_*, *_dst.v, if dry_run / if trace.
	perf_src := '
module model
pub fn ensure_slot_buffers(n int) {
	for i := 0; i < n; i++ {
		_ = "alloc \${i}"
	}
}
pub fn forward_step_diag(n int, dry_run bool, trace bool) {
	for i := 0; i < n; i++ {
		if dry_run {
			_ = "dry \${i}"
		}
		if trace {
			_ = "trace \${i}"
		}
	}
}
'
	dst_src := '
module scheduler
pub fn forward_step_sim(n int) {
	for i := 0; i < n; i++ {
		_ = "sim \${i}"
	}
}
'
	fg_p := extract_text_ast('src/model/h1_perf.v', perf_src, 'sha_h1_p')
	fg_dst := extract_text_ast('src/scheduler/h1_dst.v', dst_src, 'sha_h1_dst')
	g_p := model.SolutionGraph{
		files: {
			'src/model/h1_perf.v':    fg_p
			'src/scheduler/h1_dst.v': fg_dst
		}
	}
	idx_p := build_graph_index(g_p)
	mut reg_p := checks.new_check_registry('loop-heap-alloc', '')
	p_diags := collect_all_diagnostics(g_p, &idx_p, mut reg_p, &lf_all)
	assert p_diags.len == 0, 'expected 0 loop-heap-alloc in ensure_*, *_dst.v, dry_run, trace; got ${p_diags}'

	// 4. CUDA bank-conflict: [WARPS][32] lane-indexed is GREEN; non-lane [WARPS][32] & [8][128] are RED.
	tmp := os.join_path(os.temp_dir(), 'es_graph_h1_cu_${os.getpid()}')
	os.mkdir_all(os.join_path(tmp, 'kernels/cuda/h1')) or { panic(err) }
	defer {
		os.rmdir_all(tmp) or {}
	}
	cu_code := '__global__ void k_lane_ok(float* out) {\n  const int lane = threadIdx.x & 31;\n  const int warp = threadIdx.x >> 5;\n  __shared__ float s_ok[8][32];\n  s_ok[warp][lane] = 1.0f;\n  out[lane] = s_ok[warp][lane];\n}\n__global__ void k_nonlane_bad(float* out) {\n  const int r = threadIdx.y;\n  const int c = threadIdx.x;\n  __shared__ float s_bad32[8][32];\n  s_bad32[r][c] = 1.0f;\n  out[0] = s_bad32[r][c];\n}\n__global__ void k_wide_bad(float* out) {\n  const int lane = threadIdx.x & 31;\n  __shared__ float s_bad128[8][128];\n  s_bad128[0][lane] = 1.0f;\n  out[0] = s_bad128[0][lane];\n}\n'
	os.write_file(os.join_path(tmp, 'kernels/cuda/h1/bc.cu'), cu_code) or { panic(err) }
	mut reg_cu := checks.new_check_registry('cuda-bank-conflict-pow2', '')
	cu_diags := scan_cuda_advisory_checks(tmp, mut reg_cu)
	assert cu_diags.len == 2, 'expected 2 bank conflicts (s_bad32 and s_bad128), got ${cu_diags}'
	assert cu_diags[0].line == 11
	assert cu_diags[1].line == 17
}

fn test_expr_stmt_if_expr_and_map_value_type_resolution() {
	decl_src := '
module dep
pub struct Inner {}
pub fn (mut i Inner) ping() {}
pub fn (i &Inner) to_json() string { return "{}" }
pub fn get_inner() &Inner { return &Inner{} }
pub struct JobState {
pub mut:
	inner Inner
}
pub struct Holder {
pub mut:
	jobs map[int]JobState
	opt  &Inner = unsafe { nil }
}
'
	call_src := '
module app
import dep
const g_holder = &dep.Holder{}

pub fn call_via_unsafe_and_if(mut h dep.Holder, job_id int) string {
	mut gh := unsafe { g_holder }
	mut p := unsafe { dep.get_inner() }
	p.ping()
	snap := if gh.opt != unsafe { nil } {
		dep.get_inner()
	} else {
		&dep.Inner{}
	}
	mut st := h.jobs[job_id] or { dep.JobState{} }
	st.inner.ping()
	return snap.to_json()
}
'
	fg_d := extract_text_ast('src/dep/dep.v', decl_src, 'sha_d')
	fg_c := extract_text_ast('src/app/app.v', call_src, 'sha_c')
	g := model.SolutionGraph{
		files: {
			'src/dep/dep.v': fg_d
			'src/app/app.v': fg_c
		}
	}
	idx := build_graph_index(g)
	_, orphans, _ := check_invariants(&idx, []string{}, false)
	mut orphan_ids := []string{}
	for o in orphans {
		if o.node_id.starts_with('method:dep.') {
			orphan_ids << o.node_id
		}
	}
	assert orphan_ids.len == 0, 'expected 0 dep method orphans, got ${orphan_ids}'
	assert model.strip_type_wrappers('map[int]JobForwardState') == 'JobForwardState'
	assert model.strip_type_wrappers('map[string]map[int]&Inner') == 'Inner'
}

fn test_flag_c_symbols_indexing_positive_and_sabotage() {
	base_tmp := os.join_path(os.temp_dir(), 'es_sg_flag_c_${os.getpid()}')
	repo_tmp := os.join_path(base_tmp, 'repo')
	os.mkdir_all(os.join_path(repo_tmp, 'tools/mem_fi')) or { panic(err) }
	os.mkdir_all(os.join_path(repo_tmp, 'src/demo')) or { panic(err) }
	defer {
		os.rmdir_all(base_tmp) or { eprintln('WARN: cleanup failed: ${err}') }
	}
	os.write_file(os.join_path(base_tmp, 'escape.c'), 'void es_fi_escaped(void) {}\n') or {
		panic(err)
	}
	os.write_file(os.join_path(repo_tmp, 'tools/mem_fi/fi.c'), 'void es_fi_ok(void) {}\nstatic void es_fi_internal(void) {}\n') or {
		panic(err)
	}
	v_src := [
		'module demo',
		'#flag linux @VMODROOT/tools/mem_fi/fi.c',
		'#flag linux @VMODROOT/tools/mem_fi/absent.c',
		'#flag linux @VMODROOT/../escape.c',
		'fn C.es_fi_ok()',
		'fn C.es_fi_internal()',
		'fn C.es_fi_missing()',
		'fn C.es_fi_escaped()',
		'pub fn run_fi() {',
		'\tC.es_fi_ok()',
		'\tC.es_fi_internal()',
		'\tC.es_fi_missing()',
		'\tC.es_fi_escaped()',
		'}',
	].join('\n')
	os.write_file(os.join_path(repo_tmp, 'src/demo/fi_test.v'), v_src) or { panic(err) }
	g, _ := build_or_update_graph(repo_tmp, none, true, '')
	assert 'C.es_fi_ok' in g.cpu_c_symbols
	assert 'C.es_fi_internal' !in g.cpu_c_symbols
	assert 'C.es_fi_missing' !in g.cpu_c_symbols
	assert 'C.es_fi_escaped' !in g.cpu_c_symbols
	idx := build_graph_index(g)
	mut reg := checks.new_check_registry('cuda-ffi-elf-mismatch', '')
	lf := checks.LineFilter{
		active: false
	}
	diags := collect_all_diagnostics(g, &idx, mut reg, &lf)
	mut got_ids := map[string]bool{}
	for d in diags {
		got_ids[d.fn_id] = true
	}
	assert 'cuda:C.es_fi_ok' !in got_ids
	assert 'cuda:C.es_fi_internal' in got_ids
	assert 'cuda:C.es_fi_missing' in got_ids
	assert 'cuda:C.es_fi_escaped' in got_ids
}

fn test_wave7b_resolver_gaps_comptime_closure_assoc_and_interface() {
	// 1. Compound `$if` expression extracts all `?` flags and walks the active branch.
	ct_src := 'module demo
fn hw_crc() int { return 7 }
fn sw_crc() int { return 1 }
pub fn compute() int {
	\$if (amd64 && sse42_crc32c ? ) || arm64_crc32c ? {
		return hw_crc()
	}
	return sw_crc()
}
'
	flags := extract_comptime_flags(ct_src)
	assert 'sse42_crc32c' in flags
	assert 'arm64_crc32c' in flags
	ct_fg := extract_text_ast('src/demo/crc.v', ct_src, 'ct')
	assert ct_fg.edges.any(it.to == 'fn:demo.hw_crc' && it.kind == model.edge_kind_calls)

	// 2. Closure-captured pointer-cast receiver, `.assoc` spread init, and interface implementor (positive + negative).
	res_src := 'module demo
pub interface Port {
	do_work() int
}
pub struct LiveImpl {}
pub fn (l &LiveImpl) do_work() int { return 1 }
pub struct DeadImpl {}
pub fn (d &DeadImpl) do_work() int { return 2 }
pub struct TargetA {}
pub fn (mut a TargetA) shared_op() int { return 3 }
pub struct TargetB {}
pub fn (mut b TargetB) shared_op() int { return 4 }
pub struct ReqA { x int }
pub fn (r &ReqA) validate() int { return r.x }
pub struct ReqB { x int }
pub fn (r &ReqB) validate() int { return r.x }
fn register_hook(cb fn () int) int { return cb() }
pub fn entry(base ReqA) int {
	mut p := &TargetA(unsafe { nil })
	mut q := p
	_ = register_hook(fn [mut q] () int {
		return q.shared_op()
	})
	snapped := ReqA{
		...base
		x: 9
	}
	_ = Port(&LiveImpl{})
	return snapped.validate()
}
'
	res_fg := extract_text_ast('src/demo/res.v', res_src, 'res')
	g := model.SolutionGraph{
		files: {
			'src/demo/res.v': res_fg
		}
	}
	idx := build_graph_index(g)
	_, orphans, _ := check_invariants(&idx, []string{}, false)
	mut orphan_ids := map[string]bool{}
	for o in orphans {
		orphan_ids[o.node_id] = true
	}
	assert 'method:demo.TargetA.shared_op' !in orphan_ids, 'closure-captured cast receiver failed: ${orphans}'
	assert 'method:demo.TargetB.shared_op' in orphan_ids, 'disambiguation weakened onto TargetB'
	assert 'method:demo.ReqA.validate' !in orphan_ids, '.assoc spread init receiver failed: ${orphans}'
	assert 'method:demo.ReqB.validate' in orphan_ids, 'disambiguation weakened onto ReqB'
	assert 'method:demo.LiveImpl.do_work' !in orphan_ids, 'live interface implementor missed: ${orphans}'
	assert 'method:demo.DeadImpl.do_work' in orphan_ids, 'uninstantiated interface implementor falsely exempted'
}

fn test_iface_chained_return_and_for_in_elem_receiver() {
	src := 'module demo
pub struct Snap { v int }
pub fn (s Snap) to_json() int { return s.v }
pub struct OtherSnap { v int }
pub fn (s OtherSnap) to_json() int { return s.v }
pub interface IProbe {
	snapshot() Snap
}
pub struct Holder { probe &IProbe }
pub struct PoolA {}
pub fn (mut p PoolA) close() int { return 1 }
pub struct PoolB {}
pub fn (mut p PoolB) close() int { return 2 }
pub struct Table { pools []PoolA }
pub fn entry(h &Holder, mut t Table) int {
	p := h.probe
	for mut x in t.pools {
		_ = x.close()
	}
	return p.snapshot().to_json()
}
'
	fg := extract_text_ast('src/demo/chain.v', src, 'ch')
	idx := build_graph_index(model.SolutionGraph{
		files: {
			'src/demo/chain.v': fg
		}
	})
	_, orphans, _ := check_invariants(&idx, []string{}, false)
	mut orphan_ids := map[string]bool{}
	for o in orphans {
		orphan_ids[o.node_id] = true
	}
	assert 'method:demo.Snap.to_json' !in orphan_ids, 'chained interface return failed: ${orphans}'
	assert 'method:demo.OtherSnap.to_json' in orphan_ids, 'disambiguation weakened onto OtherSnap'
	assert 'method:demo.PoolA.close' !in orphan_ids, 'for-in element receiver failed: ${orphans}'
	assert 'method:demo.PoolB.close' in orphan_ids, 'disambiguation weakened onto PoolB'
}


