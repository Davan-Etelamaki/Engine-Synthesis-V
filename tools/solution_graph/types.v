module main

pub const graph_schema_version = 19

pub const conf_extracted = 'EXTRACTED'
pub const conf_inferred = 'INFERRED'

pub const node_kind_file = 'file'
pub const node_kind_fn = 'fn'
pub const node_kind_method = 'method'
pub const node_kind_struct = 'struct'
pub const node_kind_field = 'field'
pub const node_kind_cuda_kernel = 'cuda_kernel'
pub const node_kind_http_route = 'http_route'
pub const node_kind_ui_dom = 'ui_dom'
pub const node_kind_ui_handler = 'ui_handler'
pub const node_kind_test_fn = 'test_fn'

pub const edge_kind_contains = 'contains'
pub const edge_kind_method = 'method'
pub const edge_kind_imports = 'imports'
pub const edge_kind_ffi_binds = 'ffi_binds'
pub const edge_kind_calls = 'calls'
pub const edge_kind_fn_ref = 'fn_ref'
pub const edge_kind_reads_field = 'reads_field'
pub const edge_kind_writes_field = 'writes_field'
pub const edge_kind_knob_desc = 'knob_desc'
pub const edge_kind_handles_route = 'handles_route'
pub const edge_kind_covers_test = 'covers_test'
pub const edge_kind_runtime_verified = 'runtime_verified'

pub struct GraphNode {
pub mut:
	id               string
	kind             string
	name             string
	module_name      string
	receiver         string
	type_name        string
	file             string
	line             int
	end_line         int
	is_pub           bool
	is_test          bool
	returns_result   bool
	returns_option   bool
	cc               int
	body_hash        string
	elf_verified     bool
	runtime_verified bool
	covered_lines    int
	executable_lines int
	line_cov_pct     f64
	branch_cov_pct   f64
	covering_suites  []string
	last_traced_ms   i64
	trace_hits       i64
}

pub struct GraphEdge {
pub mut:
	from       string
	to         string
	kind       string
	confidence string
	file       string
	line       int
	also_seen  []int
}

pub struct ValueParamInfo {
pub mut:
	fn_id       string
	param_name  string
	struct_name string
	line        int
}

pub struct CollectionMutation {
pub mut:
	struct_name   string
	field_name    string
	op            string // 'append' | 'map_put' | 'reclaim'
	bounded       bool
	local_cleared bool
	local_init    bool
	fn_id         string
	fn_name       string
	is_method     bool
	file          string
	line          int
}

pub struct InterfaceDecl {
pub mut:
	name        string
	module_name string
	methods     []string
	file        string
	line        int
}

pub struct SpawnSite {
pub mut:
	fn_id       string
	fn_name     string
	loop_depth  int
	has_sem_acq bool
	file        string
	line        int
}

pub struct SwallowedOrSite {
pub mut:
	fn_id       string
	callee_raw  string
	callee_key  string
	callee_name string
	reason      string
	file        string
	line        int
}

pub struct NativeAllocEvent {
pub mut:
	fn_id       string
	fn_name     string
	module_name string
	receiver    string
	kind        string // 'alloc' | 'free' | 'cleanup_call'
	family      string // 'c_heap' | 'c_mmap' | 'cuda_device' | 'cuda_host_pinned' | 'any'
	call_name   string
	in_defer    bool
	in_or_block bool
	propagates  bool
	file        string
	line        int
}

pub struct FileGraph {
pub mut:
	path                 string
	sha256               string
	api_sig_sha256       string
	module_name          string
	imports              []string
	is_test              bool
	parse_ok             bool
	nodes                []GraphNode
	edges                []GraphEdge
	diagnostics          []CheckDiagnostic
	val_params           []ValueParamInfo
	collection_muts      []CollectionMutation
	native_allocs        []NativeAllocEvent
	swallowed_ors        []SwallowedOrSite
	interfaces           []InterfaceDecl
	spawn_sites          []SpawnSite
	embedded_field_types []string
	global_types         []string
	const_types          map[string]string
	check_timings        map[string]i64
}

pub struct ReceiptEntry {
pub mut:
	kind      string
	target    string
	test_name string
}

pub struct SolutionGraph {
pub mut:
	schema_version int = graph_schema_version
	repo_root      string
	elf_lib_sig    string
	elf_kernels    map[string]bool
	cpu_c_symbols  map[string]bool
	receipts       []ReceiptEntry
	files          map[string]FileGraph
}

pub struct CoverageEncounterFile {
pub mut:
	file                string
	covered_lines       int
	executable_lines    int
	line_pct            f64
	covered_branches    int
	total_branches      int
	branch_pct          f64
	uncovered_ranges    []string
	covered_line_ranges []string
	suites              []string
	last_hit_ms         i64
}

pub struct CoverageEncounters {
pub mut:
	schema_version  int
	generated_at_ms i64
	suite           string
	files           []CoverageEncounterFile
}

pub struct TreemapNode {
pub mut:
	id              string
	name            string
	mod_name        string @[json: 'module']
	file            string
	kind            string
	loc             int
	cc              int
	line_cov_pct    f64
	branch_cov_pct  f64
	is_surface      bool
	covering_suites []string
	hits            i64
}

pub struct TreemapPayload {
pub mut:
	available       bool
	generated_at_ms i64
	nodes           []TreemapNode
}

pub struct TraceOverlayEntry {
pub mut:
	id            int
	kind          string
	name          string
	hits          i64
	first_hit_ms  i64
	last_hit_ms   i64
	active_recent bool
}

pub struct TraceOverlaySnapshot {
pub mut:
	total_symbols  int
	total_hits     i64
	dropped_events i64
	window_ms      i64
	mode           string
	entries        []TraceOverlayEntry
}

pub struct InvariantViolation {
pub mut:
	kind    string
	node_id string
	file    string
	line    int
	detail  string
}

pub struct DiffReport {
pub mut:
	changed_files            []string
	added_files              []string
	removed_files            []string
	dependent_files          []string
	added_nodes              []string
	removed_nodes            []string
	added_edges              []string
	removed_edges            []string
	dead_end_fields          []InvariantViolation
	orphan_pub_fns           []InvariantViolation
	unverified_changed_nodes []InvariantViolation
	diagnostics              []CheckDiagnostic
}

pub struct GraphStats {
pub mut:
	total_files            int
	parsed_files           int
	cached_files           int
	failed_parses          int
	total_nodes            int
	file_nodes             int
	fn_nodes               int
	method_nodes           int
	struct_nodes           int
	field_nodes            int
	http_route_nodes       int
	ui_nodes               int
	test_nodes             int
	cuda_kernel_nodes      int
	elf_verified_kernels   int
	runtime_verified_nodes int
	total_edges            int
	call_edges             int
	ffi_binds_edges        int
	reads_field_edges      int
	writes_field_edges     int
	knob_desc_edges        int
	handles_route_edges    int
	covers_test_edges      int
	elapsed_ms             f64
}

pub struct RiskEntry {
pub mut:
	node_id string
	file    string
	line    int
	cc      int
	fan_in  int
	risk    int
}

pub struct DuplicateGroup {
pub mut:
	body_hash string
	node_ids  []string
}

pub struct CpuCSymbolInfo {
pub:
	name      string
	is_static bool
	is_inline bool
	is_extern bool
	is_proto  bool
	file      string
	line      int
}

pub struct AffectedReport {
pub mut:
	affected       []string
	unmapped_files []string
}

pub const exit_seed_not_found = 3
pub const exit_seed_ambiguous = 4

pub enum CacheValidationKind {
	clean
	stale_name
	stale_structure
	missing
}

pub struct CacheLoadResult {
pub:
	kind          CacheValidationKind
	graph         ?SolutionGraph
	stale_entries []string
	detail        string
}

pub struct SeedMatch {
pub:
	node_id   string
	via_file  string
	via_lines string
	reason    string
}

pub struct SeedResolution {
pub:
	query   string
	matches []SeedMatch
	exit_rc int
	detail  string
}

pub struct SuppressionSite {
pub:
	file    string
	line    int
	kind    string // 'seen_guard' | 'inline_ignore' | 'silent_or'
	snippet string
}

pub struct BranchGuard {
pub:
	file       string
	line       int
	fn_name    string
	condition  string
	is_negated bool
}

pub struct HeaderIncludeReport {
pub:
	file             string
	included_headers []string
	missing_headers  []string
	unused_headers   []string
}

pub struct FixitRecord {
pub:
	file        string
	line        int
	end_line    int
	rule        string
	expect      string
	replacement string
	applies     bool
	reason      string
}

pub struct RefGraphEdge {
pub:
	from_file string
	to_file   string
	token     string
	hits      int
}

pub struct ImpactRankEntry {
pub:
	node_id   string
	score     f64
	file      string
	line      int
	via_file  string
	via_lines string
}

pub enum GitRepoState {
	fresh
	dirty
	stale
	unknown
}

pub enum GitStaleKind {
	none
	behind
	ahead
	diverged
}

pub struct GitStatusProbe {
pub:
	state       GitRepoState
	stale_kind  GitStaleKind
	dirty_files []string
	ahead       int
	behind      int
	detail      string
}

pub struct AffectedTestsReport {
pub mut:
	tests          []string
	unmapped_files []string
}

pub struct ModuleMainSeqMetric {
pub mut:
	module_name     string
	ca              int
	ce              int
	instability     f64
	abstractness    f64
	distance        f64
	excluded_stable bool
}

pub struct DsmReport {
pub mut:
	modules          []string
	matrix           [][]int
	graph_edge_count int
	matrix_edge_sum  int
	conserved        bool
}

pub struct CycleReport {
pub mut:
	module_sccs                [][]string
	symbol_sccs                [][]string
	max_lakos_level            int
	lakos_levels               map[string]int
	upward_deps                int
	ccd                        int
	directed_modularity        f64
	avg_main_seq_distance      f64
	main_seq_evaluated_modules int
	main_seq_excluded_modules  int
	module_main_seq            []ModuleMainSeqMetric
	dsm_edge_count             int
	dsm_matrix_sum             int
	dsm_conserved              bool
}

pub struct HealthReport {
pub mut:
	stats                 GraphStats
	module_cycles         int
	symbol_cycles         int
	max_lakos_level       int
	upward_deps           int
	ccd                   int
	directed_modularity   f64
	avg_main_seq_distance f64
	dsm_edge_count        int
	dsm_matrix_sum        int
	dsm_conserved         bool
	avg_cc                f64
	max_cc                int
	max_cc_node           string
	duplicate_groups      int
	top_duplicates        []DuplicateGroup
	top_risk_gaps         []RiskEntry
	dead_end_count        int
	orphan_pub_count      int
	health_score          int
}

pub struct ExplainReport {
pub mut:
	query          string
	found          bool
	node           GraphNode
	callers        []string
	callees        []string
	reads_fields   []string
	writes_fields  []string
	cuda_bindings  []string
	routes_handled []string
	covering_tests []string
	fan_in         int
	fan_out        int
	risk_score     int
}

pub fn edge_key(e GraphEdge) string {
	return '${e.from}|${e.kind}|${e.to}'
}

pub fn is_tracked_config_struct(name string) bool {
	return name in ['RuntimeConfig', 'ImageGenRequest', 'ImageEditRequest', 'WorkflowPlan',
		'RequestForwardExtras', 'SubmitReq']
}
