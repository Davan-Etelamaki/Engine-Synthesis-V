module main

import checks
import model
import crypto.sha256
import os

pub fn run_self_test() int {
	println('=== es-solution-graph --self-test ===')
	tmp_dir := os.join_path(os.temp_dir(), 'es_solution_graph_selftest_${os.getpid()}')
	os.mkdir_all(os.join_path(tmp_dir, 'src/demo')) or {
		eprintln('FAIL: mkdir temp dir: ${err}')
		return 1
	}
	defer {
		os.rmdir_all(tmp_dir) or {}
	}
	cache_path := os.join_path(tmp_dir, '.v3cache/solution_graph.json')

	// 1. Positive GREEN fixture: all parsed fields read, all pub fns called, test covers execute_step.
	os.write_file(os.join_path(tmp_dir, 'src/demo/cfg.v'), 'module demo

pub struct RuntimeConfig {
pub mut:
	active_knob int
}

pub fn parse_config(mut cfg RuntimeConfig) {
	cfg.active_knob = 42
}

pub fn execute_step(cfg RuntimeConfig) int {
	if cfg.active_knob > 0 {
		return cfg.active_knob
	}
	return 0
}

fn main() {
	mut cfg := RuntimeConfig{}
	parse_config(mut cfg)
	_ = execute_step(cfg)
}
') or {
		eprintln('FAIL: write cfg.v: ${err}')
		return 1
	}
	os.write_file(os.join_path(tmp_dir, 'src/demo/cfg_test.v'), 'module demo

fn test_execute_step() {
	mut cfg := RuntimeConfig{}
	parse_config(mut cfg)
	assert execute_step(cfg) == 42
}
') or {
		eprintln('FAIL: write cfg_test.v: ${err}')
		return 1
	}

	g1, s1 := build_or_update_graph(tmp_dir, none, true, '')
	save_cached_graph(cache_path, g1) or {
		eprintln('FAIL: save cache: ${err}')
		return 1
	}
	idx1 := build_graph_index(g1)
	dead1, orphan1, _ := check_invariants(&idx1, []string{}, true)
	if dead1.len != 0 || orphan1.len != 0 {
		eprintln('FAIL [positive GREEN]: expected 0 dead_end_fields and 0 orphan_pub_fns, got dead=${dead1.len} orphan=${orphan1.len}')
		return 1
	}
	aff1 := affected_tests_for_files(&idx1, ['src/demo/cfg.v'])
	if 'src/demo/cfg_test.v' !in aff1 {
		eprintln('FAIL [positive GREEN]: expected src/demo/cfg_test.v in affected tests, got ${aff1}')
		return 1
	}
	path1 := shortest_path(&idx1, 'main', 'execute_step')
	if path1.len < 2 {
		eprintln('FAIL [positive GREEN]: expected shortest_path(main -> execute_step) >= 2, got ${path1}')
		return 1
	}
	println('PASS [1/4] Positive GREEN: parsed=${s1.parsed_files} dead_end=0 orphan_pub=0 affected=${aff1} path=${path1}')

	// 2. Sabotage 1 (RED): dead_end_field written in parse_config with 0 downstream readers.
	os.write_file(os.join_path(tmp_dir, 'src/demo/cfg.v'), 'module demo

pub struct RuntimeConfig {
pub mut:
	active_knob int
	dead_knob   int
}

pub fn parse_config(mut cfg RuntimeConfig) {
	cfg.active_knob = 42
	cfg.dead_knob = 99
}

pub fn execute_step(cfg RuntimeConfig) int {
	if cfg.active_knob > 0 {
		return cfg.active_knob
	}
	return 0
}

fn main() {
	mut cfg := RuntimeConfig{}
	parse_config(mut cfg)
	_ = execute_step(cfg)
}
') or { return 1 }
	cached1 := load_cached_graph(cache_path)
	g2, s2 := build_or_update_graph(tmp_dir, cached1, false, '')
	if s2.parsed_files != 1 || s2.cached_files != 1 {
		eprintln('FAIL [incremental]: expected parsed=1 cached=1, got parsed=${s2.parsed_files} cached=${s2.cached_files}')
		return 1
	}
	idx2 := build_graph_index(g2)
	dead2, _, _ := check_invariants(&idx2, ['src/demo/cfg.v'], true)
	if dead2.len != 1 || dead2[0].node_id != 'field:RuntimeConfig.dead_knob' {
		eprintln('FAIL [sabotage dead_end_field]: expected RuntimeConfig.dead_knob RED, got ${dead2}')
		return 1
	}
	println('PASS [2/4] Sabotage RED (dead_end_field) + Incremental cache (parsed=1 cached=1): caught ${dead2[0].node_id}')

	// 3. Sabotage 2 (RED): orphan pub fn with 0 non-test callers.
	os.write_file(os.join_path(tmp_dir, 'src/demo/cfg.v'), 'module demo

pub struct RuntimeConfig {
pub mut:
	active_knob int
}

pub fn parse_config(mut cfg RuntimeConfig) {
	cfg.active_knob = 42
}

pub fn execute_step(cfg RuntimeConfig) int {
	return cfg.active_knob
}

pub fn orphaned_public_api() int {
	return 7
}

fn main() {
	mut cfg := RuntimeConfig{}
	parse_config(mut cfg)
	_ = execute_step(cfg)
}
') or { return 1 }
	g3, _ := build_or_update_graph(tmp_dir, g2, false, '')
	idx3 := build_graph_index(g3)
	_, orphan3, _ := check_invariants(&idx3, ['src/demo/cfg.v'], true)
	if orphan3.len != 1 || orphan3[0].node_id != 'fn:demo.orphaned_public_api' {
		eprintln('FAIL [sabotage orphan_pub_fn]: expected fn:demo.orphaned_public_api RED, got ${orphan3}')
		return 1
	}
	println('PASS [3/4] Sabotage RED (orphan_pub_fn): caught ${orphan3[0].node_id}')

	// 4. Sabotage 3 (RED): mutual recursion symbol SCC cycle detected by iterative Tarjan.
	os.write_file(os.join_path(tmp_dir, 'src/demo/cfg.v'), 'module demo

fn ping(n int) int {
	if n <= 0 { return 0 }
	return pong(n - 1)
}

fn pong(n int) int {
	if n <= 0 { return 0 }
	return ping(n - 1)
}

fn main() {
	_ = ping(3)
}
') or { return 1 }
	g4, _ := build_or_update_graph(tmp_dir, g3, false, '')
	idx4 := build_graph_index(g4)
	cyc := analyze_cycles_and_levels(g4, &idx4)
	if cyc.symbol_sccs.len != 1 || cyc.symbol_sccs[0].len != 2 {
		eprintln('FAIL [sabotage SCC cycle]: expected 1 symbol SCC of size 2, got ${cyc.symbol_sccs}')
		return 1
	}
	println('PASS [4/6] Sabotage RED (Tarjan SCC cycle): caught ${cyc.symbol_sccs[0]}')

	// 5. Sabotage 4 (RED): deep intraprocedural CFG, flow & perf-tier AST checks.
	os.mkdir_all(os.join_path(tmp_dir, 'src/server')) or { return 1 }
	os.mkdir_all(os.join_path(tmp_dir, 'web')) or { return 1 }
	os.write_file(os.join_path(tmp_dir, 'web/admin.html'), '<div id="ok_btn"></div>\n') or {
		return 1
	}
	os.write_file(os.join_path(tmp_dir, 'web/admin.js'), "function clickBad() { document.getElementById('ghost_dom_id'); fetch('/v1/nonexistent_endpoint'); }\n") or {
		return 1
	}
	os.write_file(os.join_path(tmp_dir, 'src/server/ro.v'), 'module server

pub struct BigPayloadReq {
	f1 int
	f2 int
	f3 int
	f4 int
	f5 int
	f6 int
	f7 int
	f8 int
	f9 int
	f10 int
	f11 int
	f12 int
	f13 int
	f14 int
	f15 int
	f16 int
	dead_param int
}

pub fn handle_health(unused_arg int, d_buf voidptr, big BigPayloadReq) int {
	mut mu := 0
	mu.lock()
	mut req := BigPayloadReq{ dead_param: 1 }
	_ = req
	dead_local := 123
	_ = C.es_launch_bad(d_buf)
	_ = parse_thing() or {}
	trunc := int(d_buf)
	return trunc + big.f1
	dead_after := 999
}

fn forward_step(big BigPayloadReq) int {
	return big.f1
}

fn parse_thing() !int {
	return 1
}
') or { return 1 }
	os.write_file(os.join_path(tmp_dir, 'src/demo/cfg.v'), 'module demo

fn hot_alloc() int {
	for i := 0; i < 4; i++ {
		mut tmp := []int{len: 8}
		_ = tmp
	}
	return 0
}
') or { return 1 }
	g5, _ := build_or_update_graph(tmp_dir, g4, false, '')
	idx5 := build_graph_index(g5)
	mut reg := checks.new_check_registry('', '')
	all_lf := checks.LineFilter{ active: false }
	diags5 := collect_all_diagnostics(g5, &idx5, mut reg, &all_lf)
	mut got_ids := map[string]bool{}
	for d in diags5 {
		got_ids[d.check_id] = true
	}
	for req_id in [checks.check_unused_param, checks.check_dead_store, checks.check_swallowed_error_or,
		checks.check_discarded_result, checks.check_unreachable_code, checks.check_narrowing_ptr_cast,
		checks.check_http_param_dead_end, checks.check_ui_server_mismatch, checks.check_lock_in_readonly_route,
		checks.check_loop_heap_alloc, checks.check_large_value_param] {
		if req_id !in got_ids {
			eprintln('FAIL [sabotage deep checks]: missing expected check ${req_id}; got ${got_ids.keys()}')
			return 1
		}
	}
	println('PASS [5/6] Sabotage RED (all 11 CFG/flow/perf checks): ${got_ids.keys()}')

	// 6. Diff-filtered line scoping (--line-filter + --checks glob filter).
	mut reg_cfg := checks.new_check_registry('swallowed-*,discarded-*', '')
	lf_narrow := checks.parse_line_filter_spec('src/server/ro.v:28-31')
	diags6 := collect_all_diagnostics(g5, &idx5, mut reg_cfg, &lf_narrow)
	if diags6.len < 2 {
		eprintln('FAIL [line-filter]: expected >=2 diagnostics on lines 28-31, got ${diags6.len}')
		return 1
	}
	for d in diags6 {
		if d.line < 28 || d.line > 31 {
			eprintln('FAIL [line-filter]: unexpected diagnostic outside filter: ${d}')
			return 1
		}
	}
	println('PASS [6/9] LineFilter + CheckRegistry glob scoping: ${diags6.len} scoped diagnostics')

	// 7. Coverage Encounter Correlation + Treemap JSON + Uncovered-Complexity Risk Weighting.
	os.mkdir_all(os.join_path(tmp_dir, '.v3cache')) or { return 1 }
	os.write_file(os.join_path(tmp_dir, '.v3cache/coverage_encounters.json'), '{"schema_version":1,"generated_at_ms":1700000000000,"suite":"unit","files":[{"file":"src/demo/cfg.v","covered_lines":8,"executable_lines":10,"line_pct":80.0,"covered_branches":4,"total_branches":5,"branch_pct":80.0,"uncovered_ranges":["9-10"],"covered_line_ranges":["1-8"],"suites":["unit:demo"],"last_hit_ms":1700000000123}]}') or {
		return 1
	}
	g7, _ := build_or_update_graph(tmp_dir, g5, false, '')
	idx7 := build_graph_index(g7)
	mut cov_applied := false
	for n in g7.files['src/demo/cfg.v'].nodes {
		if n.line_cov_pct == 80.0 && 'unit:demo' in n.covering_suites {
			cov_applied = true
			break
		}
	}
	if !cov_applied {
		eprintln('FAIL [coverage correlation]: expected line_cov_pct=80.0 and covering_suites=[unit:demo]')
		return 1
	}
	tm := build_treemap_payload(g7, &idx7, []string{})
	tm_path := os.join_path(tmp_dir, '.v3cache/treemap_test.json')
	write_treemap_json(tm_path, tm) or {
		eprintln('FAIL [treemap]: write failed: ${err}')
		return 1
	}
	tm_raw := os.read_file(tm_path) or { return 1 }
	if !tm.available || tm.nodes.len == 0 || !tm_raw.contains('"module":')
		|| !tm_raw.contains('"line_cov_pct":') || tm.nodes[0].line_cov_pct <= 0.0 {
		eprintln('FAIL [treemap]: invalid treemap JSON payload')
		return 1
	}
	println('PASS [7/9] Coverage encounter correlation + Treemap JSON (${tm.nodes.len} nodes)')

	// 8. CPU-C + CUDA-ELF FFI verification (positive GREEN for defined CPU C symbol, sabotage RED for missing symbol).
	os.mkdir_all(os.join_path(tmp_dir, 'kernels/cpu')) or { return 1 }
	os.write_file(os.join_path(tmp_dir, 'kernels/cpu/es_demo_cpu.c'), 'int es_cpu_ok(int x) {\n  return x + 1;\n}\n') or {
		return 1
	}
	os.mkdir_all(os.join_path(tmp_dir, 'tools/demo_fi')) or { return 1 }
	os.write_file(os.join_path(tmp_dir, 'tools/demo_fi/fi.c'), 'void es_fi_demo_ok(void) {}\nstatic void es_fi_demo_static(void) {}\n') or {
		return 1
	}
	os.write_file(os.join_path(tmp_dir, 'src/demo/ffi_test_case.v'), 'module demo
#flag linux @VMODROOT/tools/demo_fi/fi.c
#flag linux @VMODROOT/tools/demo_fi/missing.c
#flag linux @VMODROOT/../escape.c
fn call_both() {
	C.es_cpu_ok(1)
	C.es_fi_demo_ok()
	C.es_fi_demo_static()
	C.es_fi_missing()
	C.es_missing_everywhere(2)
}
') or { return 1 }
	g8, _ := build_or_update_graph(tmp_dir, none, true, '')
	idx8 := build_graph_index(g8)
	mut reg_ffi := checks.new_check_registry('cuda-ffi-elf-mismatch', '')
	diags8 := collect_all_diagnostics(g8, &idx8, mut reg_ffi, &all_lf)
	mut caught_missing := false
	mut caught_fi_missing := false
	mut caught_fi_static := false
	mut false_pos_ok := false
	mut false_pos_fi := false
	for d in diags8 {
		if d.fn_id == 'cuda:C.es_missing_everywhere' {
			caught_missing = true
		}
		if d.fn_id == 'cuda:C.es_fi_missing' {
			caught_fi_missing = true
		}
		if d.fn_id == 'cuda:C.es_fi_demo_static' {
			caught_fi_static = true
		}
		if d.fn_id == 'cuda:C.es_cpu_ok' {
			false_pos_ok = true
		}
		if d.fn_id == 'cuda:C.es_fi_demo_ok' {
			false_pos_fi = true
		}
	}
	if !caught_missing || !caught_fi_missing || !caught_fi_static || false_pos_ok || false_pos_fi {
		eprintln('FAIL [C+CUDA FFI]: missing=${caught_missing} fi_missing=${caught_fi_missing} fi_static=${caught_fi_static} fp_ok=${false_pos_ok} fp_fi=${false_pos_fi}')
		return 1
	}
	println('PASS [8/9] CPU-C + #flag C + CUDA-ELF FFI: es_cpu_ok/es_fi_demo_ok=GREEN, missing/static=RED')

	// 9. Weighted Trace Overlay + DOT export + CUDA advisory checks.
	os.mkdir_all(os.join_path(tmp_dir, 'kernels/cuda/demo')) or { return 1 }
	os.write_file(os.join_path(tmp_dir, 'kernels/cuda/demo/bad.cu'), '__global__ void k() {\n  __shared__ float tile[32][32];\n  unsigned int m = x & 0x7c00;\n}\n') or {
		return 1
	}
	mut g9 := g8
	snap := model.TraceOverlaySnapshot{
		total_symbols: 1
		total_hits:    42
		entries:       [
			model.TraceOverlayEntry{
				kind: 'fn'
				name: 'call_both'
				hits: 42
			},
		]
	}
	matched := apply_trace_overlay(mut g9, snap)
	idx9 := build_graph_index(g9)
	dot_path := os.join_path(tmp_dir, 'out.dot')
	export_weighted_dot(dot_path, g9, &idx9, ['demo']) or { return 1 }
	dot_raw := os.read_file(dot_path) or { return 1 }
	mut reg_cu := checks.new_check_registry('cuda-*', '')
	cu_diags := scan_cuda_advisory_checks(tmp_dir, mut reg_cu)
	if matched < 1 || !dot_raw.contains('hits=42') || !dot_raw.contains('#ef4444')
		|| cu_diags.len < 2 {
		eprintln('FAIL [overlay/DOT/CUDA]: matched=${matched} cu_diags=${cu_diags.len}')
		return 1
	}
	println('PASS [9/10] Trace overlay + sqrt-heat DOT export + CUDA advisory checks (${cu_diags.len} caught)')

	// 10. Positive GREEN def-use: for-in iterable, fn-typed cb, if-guard, LHS index/selector, and $if cuda ? / $else branches.
	fg_pos := extract_text_ast('src/demo/pos_defuse.v', 'module demo
struct Box { mut: val int }
fn clean_iter_and_cb(items []int, idx int, mut out []int, mut boxes []Box, cb fn(int) int, opt ?fn(int) int, cuda_only int, cpu_only int) int {
	local_slice := items
	mut total := 0
	for x in local_slice {
		total += cb(x)
	}
	out[idx] = total
	boxes[idx].val = total
	if g := opt {
		total += g(1)
	}
	\$if cuda ? {
		total += C.es_cuda_only(cuda_only)
	} \$else {
		total += cpu_only
	}
	return total
}
', 'sha_pos')
	mut has_cuda_edge := false
	for e in fg_pos.edges {
		if e.to == 'cuda:C.es_cuda_only' {
			has_cuda_edge = true
		}
	}
	if !has_cuda_edge {
		eprintln('FAIL [positive GREEN \$if cuda ?]: missing C.es_cuda_only edge')
		return 1
	}
	for d in fg_pos.diagnostics {
		if d.check_id in [checks.check_unused_param, checks.check_dead_store] {
			eprintln('FAIL [positive GREEN def-use]: false positive ${d.check_id}: ${d.message}')
			return 1
		}
	}
	println('PASS [10/11] Positive GREEN def-use (for-in, fn-cb, if-guard, LHS index, \$if cuda ?/\$else): 0 false positives')

	// 11. Memory Allocation & Leak Graph Checks: positive GREEN + sabotage RED for all 4 checks.
	os.mkdir_all(os.join_path(tmp_dir, 'src/memleak')) or { return 1 }
	os.mkdir_all(os.join_path(tmp_dir, 'src/memclean')) or { return 1 }
	os.write_file(os.join_path(tmp_dir, 'src/memleak/bad_mem.v'), 'module memleak

struct LeakTracker {
mut:
	events  []int
	entries map[string]int
	max_bytes int
}

pub fn (mut t LeakTracker) record_event(v int) {
	t.events << v
	go bg_emit(v)
}

pub fn (mut t LeakTracker) put_entry(k string, v int) {
	if t.max_bytes > 0 {
		if t.entries.len > t.max_bytes {
			_ = k
		}
	}
	t.entries[k] = v
}

fn bg_emit(v int) {
	_ = v
}

pub fn loop_spawner(n int) {
	for i := 0; i < n; i++ {
		go bg_emit(i)
	}
}

pub fn alloc_two(n usize) !voidptr {
	a := cuda.malloc_device(n)!
	b := cuda.malloc_device(n)!
	_ = a
	return b
}

pub fn raw_c_leak(n usize) voidptr {
	return C.malloc(n)
}
') or { return 1 }
	os.write_file(os.join_path(tmp_dir, 'src/memclean/good_mem.v'), 'module memclean

struct CleanCache {
mut:
	items     map[string]int
	ring      []int
	weights   []f32
	max_bytes int
}

pub fn (mut c CleanCache) put_safe(k string, v int) {
	if c.max_bytes <= 0 {
		return
	}
	if c.max_bytes > 0 {
		for c.items.len >= c.max_bytes {
			c.items.delete(k)
			break
		}
	}
	c.items[k] = v
}

pub fn (mut c CleanCache) push_ring(v int) {
	c.ring << v
	if c.ring.len > 8 {
		c.ring = c.ring[1..]
	}
	c.weights[0] = f32(v)
}

pub fn start_daemon() {
	go worker_fn()
}

fn worker_fn() {}

pub fn alloc_safe(n usize) !voidptr {
	a := cuda.malloc_device(n)!
	defer {
		cuda.free_device(a)
	}
	b := cuda.malloc_device(n)!
	return b
}

pub fn raw_c_paired(n usize) {
	p := C.malloc(n)
	C.free(p)
}
') or { return 1 }
	g11, _ := build_or_update_graph(tmp_dir, none, true, '')
	idx11 := build_graph_index(g11)
	mut reg_mem := checks.new_check_registry('unbounded-*,goroutine-*,unpaired-*', '')
	diags11 := collect_all_diagnostics(g11, &idx11, mut reg_mem, &all_lf)
	mut bad_seen := map[string]bool{}
	for d in diags11 {
		if d.file.starts_with('src/memclean/') {
			eprintln('FAIL [positive GREEN memory]: false positive on clean fixture: ${d.check_id} ${d.file}:${d.line} ${d.message}')
			return 1
		}
		if d.file.starts_with('src/memleak/') {
			bad_seen[d.check_id] = true
		}
	}
	for req_id in [checks.check_unbounded_struct_collection, checks.check_goroutine_spawn_in_hot_path,
		checks.check_unpaired_native_alloc, checks.check_unbounded_cache_zero_limit] {
		if req_id !in bad_seen {
			eprintln('FAIL [sabotage RED memory]: missing expected check ${req_id}; got ${bad_seen.keys()}')
			return 1
		}
	}
	println('PASS [11/11] Memory leak checks (positive GREEN + sabotage RED): ${bad_seen.keys()}')
	println('VERDICT: SELF-TEST GREEN (11/11)')
	return 0
}

const test_commit_sha = '0c555c18f4af1b6fbc9a88b8a26b94b3e9561abfd51499e0c8a41e94be97b9b7'

fn write_test_denylist(path string, rows []string, sha_override string) ! {
	payload := if rows.len > 0 { rows.join('\n') + '\n' } else { '' }
	digest := if sha_override.len > 0 { sha_override } else { sha256.hexhash(payload) }
	content := '# baseline_id: TEST-DENYLIST\n# commit_sha: ${test_commit_sha}\n# tool_version: test-v2\n# scanned_count: ${rows.len}\n# entries_sha256: ${digest}\n${payload}'
	os.write_file(path, content)!
}

fn has_err_prefix(errs []string, prefix string) bool {
	for e in errs {
		if e.starts_with(prefix) {
			return true
		}
	}
	return false
}

pub fn run_arch_dag_selftest() int {
	println('=== es-solution-graph --arch-dag-selftest ===')
	tmp := os.join_path(os.temp_dir(), 'es_arch_dag_selftest_${os.getpid()}')
	os.mkdir_all(tmp) or {
		eprintln('FAIL: mkdir ${tmp}: ${err}')
		return 1
	}
	defer {
		os.rmdir_all(tmp) or {}
	}
	today := '2026-12-28'
	make_cfg := fn [tmp, today] (name string) ArchDagConfig {
		root := os.join_path(tmp, name)
		return ArchDagConfig{
			repo_root:     root
			allowed_edges: os.join_path(root, 'scripts/gates/data/allowed_edges.manifest')
			edge_denylist: os.join_path(root, 'scripts/gates/data/edge_denylist.baseline')
			debt_register: os.join_path(root, 'docs/architecture/debt_register.tsv')
			debt_meta:     os.join_path(root, 'docs/architecture/debt_register.meta.json')
			adr_dir:       os.join_path(root, 'docs/adr')
			today:         today
		}
	}
	init_clean := fn (cfg ArchDagConfig) ! {
		for d in ['src/config', 'src/cuda', 'src/contracts', 'src/draft', 'src/cognition',
			'src/integration', 'scripts/gates/data', 'docs/architecture', 'docs/adr'] {
			os.mkdir_all(os.join_path(cfg.repo_root, d))!
		}
		os.write_file(os.join_path(cfg.repo_root, 'src/main.v'), 'module main\nimport config\nfn main() {}\n')!
		os.write_file(os.join_path(cfg.repo_root, 'src/contracts/c.v'), 'module contracts\npub struct X {}\n')!
		os.write_file(os.join_path(cfg.repo_root, 'src/config/cfg.v'), 'module config\npub const k = 1\n')!
		os.write_file(os.join_path(cfg.repo_root, 'src/cuda/cu.v'), 'module cuda\nimport contracts\npub fn ok() int { return 0 }\n')!
		os.write_file(os.join_path(cfg.repo_root, 'src/draft/d.v'), 'module draft\npub fn ok() int { return 0 }\n')!
		os.write_file(os.join_path(cfg.repo_root, 'src/cognition/cg.v'), 'module cognition\npub fn ok() int { return 0 }\n')!
		os.write_file(os.join_path(cfg.repo_root, 'src/integration/it.v'), 'module integration\nimport config\nimport cuda\npub fn run() {}\n')!
		os.write_file(cfg.allowed_edges, 'main\tconfig\ncuda\tcontracts\n')!
		write_test_denylist(cfg.edge_denylist, [
			'legacy\tcuda\told edge\tArch-Owner\tPHASE-2\t2027-02-07\t${test_commit_sha}',
		], '')!
		hdr := canonical_debt_header.join('\t')
		row := 'DEBT-T-001\tlayer_edge\tlegacy_audit\tLAY-DAG-01\ta->b\tedge_count\t1\t0\tHIGH\tbad\tref\tfix\tArch-Owner\tPHASE-2\t2027-02-07\tgate\tabsent\tnone\t${test_commit_sha}\tOPEN'
		debt_raw := '${hdr}\n${row}\n'
		os.write_file(cfg.debt_register, debt_raw)!
		debt_sha := sha256.hexhash(debt_raw)
		os.write_file(cfg.debt_meta, '{"baseline_id":"T","commit_sha":"${test_commit_sha}","tool_version":"test-v2","scanned_count":1,"entries_sha256":"${debt_sha}"}\n')!
		adr := '---\nid: ADR-0001\ntype: waiver\ntitle: "Test waiver #1"\nstatus: Accepted # active\nowner: Alice\napprover: Bob\ndecision_date: 2026-12-28\neffective_date: 2026-12-28\nreview_cadence: 30d\nexpires_on: 2027-01-20\nvalidated_against_standard_version: 1.0.0\naffected_rules: [LAY-DAG-01]\naffected_gates: [solution_graph_gate]\ndebt_ids: [DEBT-T-001]\ninvalidation_triggers:\n  - rule change # check\n---\n# Test ADR\n'
		os.write_file(os.join_path(cfg.adr_dir, 'ADR-0001-test.md'), adr)!
	}

	// 1. Clean compliant fixture (incl. main->config and integration->config/cuda exempt) -> GREEN.
	c1 := make_cfg('clean')
	init_clean(c1) or { eprintln('FAIL init clean: ${err}'); return 1 }
	r1 := evaluate_arch_dag(c1)
	if r1.errors.len != 0 || r1.shrink_ready != 1 {
		eprintln('FAIL [1/12 clean]: errors=${r1.errors} shrink_ready=${r1.shrink_ready}')
		return 1
	}
	println('PASS [1/12] Clean compliant fixture (incl. main + integration exempt): GREEN (shrink_ready=1)')

	// 2. Upward edge (config -> cuda unlisted) -> RED.
	c2 := make_cfg('upward')
	init_clean(c2) or { return 1 }
	os.write_file(os.join_path(c2.repo_root, 'src/config/cfg.v'), 'module config\nimport cuda\npub const k = 1\n') or { return 1 }
	r2 := evaluate_arch_dag(c2)
	if !has_err_prefix(r2.errors, 'ILLEGAL_EDGE: config -> cuda') {
		eprintln('FAIL [2/12 upward]: got ${r2.errors}')
		return 1
	}
	println('PASS [2/12] Sabotage RED: upward edge config -> cuda caught')

	// 3. Sideways edge (draft -> cognition unlisted) -> RED.
	c3 := make_cfg('sideways')
	init_clean(c3) or { return 1 }
	os.write_file(os.join_path(c3.repo_root, 'src/draft/d.v'), 'module draft\nimport cognition\npub fn ok() int { return 0 }\n') or { return 1 }
	r3 := evaluate_arch_dag(c3)
	if !has_err_prefix(r3.errors, 'ILLEGAL_EDGE: draft -> cognition') {
		eprintln('FAIL [3/12 sideways]: got ${r3.errors}')
		return 1
	}
	println('PASS [3/12] Sabotage RED: sideways edge draft -> cognition caught')

	// 4. Package cycle (a -> b -> a, even if listed in allowed_edges) -> RED.
	c4 := make_cfg('cycle')
	init_clean(c4) or { return 1 }
	os.mkdir_all(os.join_path(c4.repo_root, 'src/a')) or { return 1 }
	os.mkdir_all(os.join_path(c4.repo_root, 'src/b')) or { return 1 }
	os.write_file(os.join_path(c4.repo_root, 'src/a/a.v'), 'module a\nimport b\npub fn f() {}\n') or { return 1 }
	os.write_file(os.join_path(c4.repo_root, 'src/b/b.v'), 'module b\nimport a\npub fn g() {}\n') or { return 1 }
	os.write_file(c4.allowed_edges, 'main\tconfig\ncuda\tcontracts\na\tb\nb\ta\n') or { return 1 }
	r4 := evaluate_arch_dag(c4)
	if !has_err_prefix(r4.errors, 'PKG_CYCLE:') {
		eprintln('FAIL [4/12 cycle]: got ${r4.errors}')
		return 1
	}
	println('PASS [4/12] Sabotage RED: package cycle a <-> b caught')

	// 5. Lexer hardening: backtick escapes, raw string backslash, /*...*/ space separator -> RED.
	c5 := make_cfg('lexer')
	init_clean(c5) or { return 1 }
	lexer_src := 'module config\npub const bt = `\\``\npub const bs = `\\\\`\npub const rs = r\'tail\\\'\nimport/*sep*/cuda\n'
	os.write_file(os.join_path(c5.repo_root, 'src/config/cfg.v'), lexer_src) or { return 1 }
	r5 := evaluate_arch_dag(c5)
	if !has_err_prefix(r5.errors, 'ILLEGAL_EDGE: config -> cuda') {
		eprintln('FAIL [5/12 lexer]: got ${r5.errors}')
		return 1
	}
	println('PASS [5/12] Sabotage RED: lexer parsed import across backtick/raw-string/comment')

	// 6. Root main edge enforcement + prod -> integration forbidden + longest prefix match -> RED.
	c6 := make_cfg('scope_prefix')
	init_clean(c6) or { return 1 }
	os.mkdir_all(os.join_path(c6.repo_root, 'src/server/protocols/openai')) or { return 1 }
	os.write_file(os.join_path(c6.repo_root, 'src/server/s.v'), 'module server\n') or { return 1 }
	os.write_file(os.join_path(c6.repo_root, 'src/server/protocols/p.v'), 'module protocols\n') or { return 1 }
	os.write_file(os.join_path(c6.repo_root, 'src/server/protocols/openai/o.v'), 'module openai\n') or { return 1 }
	os.write_file(os.join_path(c6.repo_root, 'src/main.v'), 'module main\nimport cuda\nfn main() {}\n') or { return 1 }
	os.write_file(os.join_path(c6.repo_root, 'src/config/cfg.v'), 'module config\nimport integration\n') or { return 1 }
	os.write_file(os.join_path(c6.repo_root, 'src/draft/d.v'), 'module draft\nimport server.protocols.openai\n') or { return 1 }
	r6 := evaluate_arch_dag(c6)
	if !has_err_prefix(r6.errors, 'ILLEGAL_EDGE: main -> cuda')
		|| !has_err_prefix(r6.errors, 'ILLEGAL_EDGE: config -> integration')
		|| !has_err_prefix(r6.errors, 'ILLEGAL_EDGE: draft -> server/protocols/openai') {
		eprintln('FAIL [6/12 scope_prefix]: got ${r6.errors}')
		return 1
	}
	println('PASS [6/12] Sabotage RED: main edge + prod->integration + longest prefix match caught')

	// 7. Missing/empty/range/self/dup manifest & conflict edge -> RED.
	c7 := make_cfg('manifest_fail')
	init_clean(c7) or { return 1 }
	os.rm(c7.allowed_edges) or { return 1 }
	r7a := evaluate_arch_dag(c7)
	os.write_file(c7.allowed_edges, '   \n') or { return 1 }
	r7b := evaluate_arch_dag(c7)
	os.write_file(c7.allowed_edges, 'cuda\t*\n') or { return 1 }
	r7c := evaluate_arch_dag(c7)
	os.write_file(c7.allowed_edges, 'cuda\tcuda\n') or { return 1 }
	r7d := evaluate_arch_dag(c7)
	os.write_file(c7.allowed_edges, 'cuda\tcontracts\ncuda\tcontracts\n') or { return 1 }
	r7e := evaluate_arch_dag(c7)
	os.write_file(c7.allowed_edges, 'main\tconfig\ncuda\tcontracts\nlegacy\tcuda\n') or { return 1 }
	r7f := evaluate_arch_dag(c7)
	if !has_err_prefix(r7a.errors, 'MANIFEST_MISSING:')
		|| !has_err_prefix(r7b.errors, 'MANIFEST_EMPTY:')
		|| !has_err_prefix(r7c.errors, 'MANIFEST_RANGE_GRANT:')
		|| !has_err_prefix(r7d.errors, 'MANIFEST_SELF_EDGE:')
		|| !has_err_prefix(r7e.errors, 'MANIFEST_DUP_EDGE:')
		|| !has_err_prefix(r7f.errors, 'CONFLICT_EDGE:') {
		eprintln('FAIL [7/12 manifest]: a=${r7a.errors} b=${r7b.errors} c=${r7c.errors} d=${r7d.errors} e=${r7e.errors} f=${r7f.errors}')
		return 1
	}
	println('PASS [7/12] Sabotage RED: missing/empty/range/self/dup manifest + conflict edge caught')

	// 8. Denylist missing/empty/tampered/bad-count/dup/bad-commit/stale -> RED.
	c8 := make_cfg('denylist_fail')
	init_clean(c8) or { return 1 }
	os.rm(c8.edge_denylist) or { return 1 }
	r8a := evaluate_arch_dag(c8)
	os.write_file(c8.edge_denylist, '') or { return 1 }
	r8b := evaluate_arch_dag(c8)
	write_test_denylist(c8.edge_denylist, [
		'legacy\tcuda\told\tArch-Owner\tPHASE-2\t2026-01-01\t${test_commit_sha}',
	], '0000000000000000000000000000000000000000000000000000000000000000') or { return 1 }
	r8c := evaluate_arch_dag(c8)
	write_test_denylist(c8.edge_denylist, [
		'legacy\tcuda\told\tArch-Owner\tPHASE-2\t2026-01-01\t${test_commit_sha}',
	], '') or { return 1 }
	r8d := evaluate_arch_dag(c8)
	bad_cnt_dl := '# baseline_id: T\n# commit_sha: ${test_commit_sha}\n# tool_version: t\n# scanned_count: abc\n# entries_sha256: e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855\n'
	os.write_file(c8.edge_denylist, bad_cnt_dl) or { return 1 }
	r8e := evaluate_arch_dag(c8)
	write_test_denylist(c8.edge_denylist, [
		'legacy\tcuda\told\tArch-Owner\tPHASE-2\t2027-02-07\tbadsha',
	], '') or { return 1 }
	r8f := evaluate_arch_dag(c8)
	if !has_err_prefix(r8a.errors, 'DENYLIST_MISSING:')
		|| !has_err_prefix(r8b.errors, 'DENYLIST_EMPTY:')
		|| !has_err_prefix(r8c.errors, 'DENYLIST_SHA_MISMATCH:')
		|| !has_err_prefix(r8d.errors, 'STALE_BASELINE:')
		|| !has_err_prefix(r8e.errors, 'DENYLIST_BAD_COUNT:')
		|| !has_err_prefix(r8f.errors, 'DENYLIST_BAD_COMMIT:') {
		eprintln('FAIL [8/12 denylist]: a=${r8a.errors} b=${r8b.errors} c=${r8c.errors} d=${r8d.errors} e=${r8e.errors} f=${r8f.errors}')
		return 1
	}
	println('PASS [8/12] Sabotage RED: denylist missing/empty/tampered/stale/bad-count/bad-commit caught')

	// 9. Debt register & meta missing -> FAIL CLOSED.
	c9 := make_cfg('debt_missing')
	init_clean(c9) or { return 1 }
	os.rm(c9.debt_register) or { return 1 }
	r9a := evaluate_arch_dag(c9)
	init_clean(c9) or { return 1 }
	os.rm(c9.debt_meta) or { return 1 }
	r9b := evaluate_arch_dag(c9)
	if !has_err_prefix(r9a.errors, 'DEBT_MISSING:') || !has_err_prefix(r9b.errors, 'DEBT_META_MISSING:') {
		eprintln('FAIL [9/12 debt missing]: a=${r9a.errors} b=${r9b.errors}')
		return 1
	}
	println('PASS [9/12] Sabotage RED: missing debt_register.tsv and debt_register.meta.json fail closed')

	// 10. Debt wrong column count -> RED.
	c10 := make_cfg('debt_cols')
	init_clean(c10) or { return 1 }
	hdr := canonical_debt_header.join('\t')
	bad_cols := 'DEBT-T-001\tlayer_edge\tlegacy_audit\tLAY-DAG-01\ta->b\tedge_count\t1\t0\tHIGH\tbad\tref\tfix\tArch-Owner\tPHASE-2\t2027-02-07\tgate\tabsent\tnone\tOPEN'
	os.write_file(c10.debt_register, '${hdr}\n${bad_cols}\n') or { return 1 }
	r10 := evaluate_arch_dag(c10)
	if !has_err_prefix(r10.errors, 'DEBT_BAD_COLS:') {
		eprintln('FAIL [10/12 debt cols]: got ${r10.errors}')
		return 1
	}
	println('PASS [10/12] Sabotage RED: debt_register.tsv wrong column count caught')

	// 11. Debt bad status, dup ID, empty, overdue, bad meta fields/sha/strict int -> RED.
	c11 := make_cfg('debt_meta')
	init_clean(c11) or { return 1 }
	r11_1 := 'DEBT-T-001\tlayer_edge\tlegacy_audit\tLAY-DAG-01\ta->b\tedge_count\t1\t0\tHIGH\tbad\tref\tfix\tArch-Owner\tPHASE-2\t2026-01-01\tgate\tabsent\tnone\t${test_commit_sha}\tOPEN'
	r11_2 := 'DEBT-T-001\tlayer_edge\tlegacy_audit\tLAY-DAG-01\ta->c\tedge_count\t1\t0\tHIGH\tbad\tref\tfix\tArch-Owner\tPHASE-2\t2027-02-07\tgate\tabsent\tnone\t${test_commit_sha}\topen'
	r11_3 := 'DEBT-T-002\tlayer_edge\tlegacy_audit\tLAY-DAG-01\ta->d\tedge_count\t1\t0\tHIGH\tbad\tref\tfix\tArch-Owner\tPHASE-2\t2027-02-07\tgate\t\tnone\t${test_commit_sha}\tOPEN'
	os.write_file(c11.debt_register, '${hdr}\n${r11_1}\n${r11_2}\n${r11_3}\n') or { return 1 }
	os.write_file(c11.debt_meta, '{"baseline_id":"","commit_sha":"bad","tool_version":"","scanned_count":-1,"entries_sha256":"0000000000000000000000000000000000000000000000000000000000000000"}\n') or { return 1 }
	r11 := evaluate_arch_dag(c11)
	os.write_file(c11.debt_meta, '{"baseline_id":"T","commit_sha":"${test_commit_sha}","tool_version":"test-v2","scanned_count":"1","entries_sha256":"0000000000000000000000000000000000000000000000000000000000000000"}\n') or { return 1 }
	r11_str := evaluate_arch_dag(c11)
	if !has_err_prefix(r11.errors, 'DEBT_META_SHA_MISMATCH:')
		|| !has_err_prefix(r11.errors, 'DEBT_META_BAD_COMMIT:')
		|| !has_err_prefix(r11.errors, 'DEBT_META_MISSING_FIELD:')
		|| !has_err_prefix(r11.errors, 'DEBT_META_BAD_COUNT:')
		|| !has_err_prefix(r11.errors, 'DEBT_OVERDUE:')
		|| !has_err_prefix(r11.errors, 'DEBT_BAD_STATUS:')
		|| !has_err_prefix(r11.errors, 'DEBT_DUP_ID:')
		|| !has_err_prefix(r11.errors, 'DEBT_EMPTY_FIELD:')
		|| (!has_err_prefix(r11_str.errors, 'DEBT_META_BAD_COUNT:')
			&& !has_err_prefix(r11_str.errors, 'DEBT_META_JSON_ERROR:')) {
		eprintln('FAIL [11/12 debt meta]: r11=${r11.errors} r11_str=${r11_str.errors}')
		return 1
	}
	println('PASS [11/12] Sabotage RED: debt status/dup/empty/overdue + meta fields/sha/strict-int caught')

	// 12. ADR dup key, inline comment status, ci self-approval, missing §0.4 fields, duration caps -> RED.
	c12 := make_cfg('adr_fail')
	init_clean(c12) or { return 1 }
	bad_adr := '---\nid: ADR-0002\nid: ADR-0002\ntype: waiver\nstatus: Accepted\nowner: bob\napprover: Bob\neffective_date: 2026-09-01\nexpires_on: 2026-12-20\naffected_rules: [SEC-AUTH-01]\n---\n# Bad ADR\n'
	bad_st := '---\nid: ADR-0003\ntype: security\ntitle: "Sec"\nstatus: Bogus # inline\nowner: Sam\napprover: sam\ndecision_date: 2026-12-28\neffective_date: 2026-12-28\nreview_cadence: 30d\nvalidated_against_standard_version: 1.0.0\naffected_rules: [SEC-AUTH-01]\naffected_gates: [security_and_tool_gates]\ndebt_ids: [none]\ninvalidation_triggers: [drift]\n---\n# Sec\n'
	no_exp := '---\nid: ADR-0004\ntype: waiver\ntitle: "No exp"\nstatus: Proposed\nowner: Alice\napprover: Bob\ndecision_date: 2026-12-28\neffective_date: 2026-12-28\nreview_cadence: 30d\nvalidated_against_standard_version: 1.0.0\naffected_rules: [LAY-DAG-01]\naffected_gates: [solution_graph_gate]\ndebt_ids: [none]\ninvalidation_triggers: [drift]\n---\n# No exp\n'
	os.write_file(os.join_path(c12.adr_dir, 'ADR-0002-bad.md'), bad_adr) or { return 1 }
	os.write_file(os.join_path(c12.adr_dir, 'ADR-0003-sec.md'), bad_st) or { return 1 }
	os.write_file(os.join_path(c12.adr_dir, 'ADR-0004-noexp.md'), no_exp) or { return 1 }
	r12 := evaluate_arch_dag(c12)
	if !has_err_prefix(r12.errors, 'ADR_DUP_KEY:')
		|| !has_err_prefix(r12.errors, 'ADR_MISSING_FIELD:')
		|| !has_err_prefix(r12.errors, 'ADR_MISSING_TRIGGERS:')
		|| !has_err_prefix(r12.errors, 'ADR_SELF_APPROVAL:')
		|| !has_err_prefix(r12.errors, 'ADR_WAIVER_EXPIRED:')
		|| !has_err_prefix(r12.errors, 'ADR_WAIVER_TOO_LONG:')
		|| !has_err_prefix(r12.errors, 'ADR_BAD_STATUS:')
		|| !has_err_prefix(r12.errors, 'ADR_WAIVER_NO_EXPIRY:') {
		eprintln('FAIL [12/12 adr]: got ${r12.errors}')
		return 1
	}
	println('PASS [12/12] Sabotage RED: ADR dup/comment/status/ci-self-approval/missing-§0.4/waiver-cap caught')
	println('VERDICT: ARCH-DAG SELF-TEST GREEN (12/12)')
	return 0
}
