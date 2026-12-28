module main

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
	mut reg := new_check_registry('', '')
	all_lf := LineFilter{ active: false }
	diags5 := collect_filtered_diagnostics(g5, &idx5, mut reg, &all_lf)
	mut got_ids := map[string]bool{}
	for d in diags5 {
		got_ids[d.check_id] = true
	}
	for req_id in [check_unused_param, check_dead_store, check_swallowed_error_or,
		check_discarded_result, check_unreachable_code, check_narrowing_ptr_cast,
		check_http_param_dead_end, check_ui_server_mismatch, check_lock_in_readonly_route,
		check_loop_heap_alloc, check_large_value_param] {
		if req_id !in got_ids {
			eprintln('FAIL [sabotage deep checks]: missing expected check ${req_id}; got ${got_ids.keys()}')
			return 1
		}
	}
	println('PASS [5/6] Sabotage RED (all 11 CFG/flow/perf checks): ${got_ids.keys()}')

	// 6. Diff-filtered line scoping (--line-filter + --checks glob filter).
	mut reg_cfg := new_check_registry('swallowed-*,discarded-*', '')
	lf_narrow := parse_line_filter_spec('src/server/ro.v:28-31')
	diags6 := collect_filtered_diagnostics(g5, &idx5, mut reg_cfg, &lf_narrow)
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
	mut reg_ffi := new_check_registry('cuda-ffi-elf-mismatch', '')
	diags8 := collect_filtered_diagnostics(g8, &idx8, mut reg_ffi, &all_lf)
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
	snap := TraceOverlaySnapshot{
		total_symbols: 1
		total_hits:    42
		entries:       [
			TraceOverlayEntry{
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
	mut reg_cu := new_check_registry('cuda-*', '')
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
		if d.check_id in [check_unused_param, check_dead_store] {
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
	mut reg_mem := new_check_registry('unbounded-*,goroutine-*,unpaired-*', '')
	diags11 := collect_filtered_diagnostics(g11, &idx11, mut reg_mem, &all_lf)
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
	for req_id in [check_unbounded_struct_collection, check_goroutine_spawn_in_hot_path,
		check_unpaired_native_alloc, check_unbounded_cache_zero_limit] {
		if req_id !in bad_seen {
			eprintln('FAIL [sabotage RED memory]: missing expected check ${req_id}; got ${bad_seen.keys()}')
			return 1
		}
	}
	println('PASS [11/11] Memory leak checks (positive GREEN + sabotage RED): ${bad_seen.keys()}')
	println('VERDICT: SELF-TEST GREEN (11/11)')
	return 0
}
