// Positive GREEN and sabotage RED unit tests for deep cross-surface graph checks:
// agent tool schema/dispatcher parity, built-in skill tool/action refs, HTML DOM
// duplicate/missing IDs, DiffusionArch non-mock CPU/GPU test coverage, canonical
// role-asset lookup call edges, and CSS viewport cap / overlay z-index stacking.
module main

import checks
import model
import os

fn test_agent_tool_dispatch_parity_green_and_red() {
	schema_src := '
fn image_agent_tool_schemas_json_ex(enable_web_search bool, enable_web_fetch bool) string {
	return "[" +
		"{\"type\":\"function\",\"function\":{\"name\":\"list_assets\"}}," +
		"{\"type\":\"function\",\"function\":{\"name\":\"control_studio\",\"parameters\":{\"properties\":{\"action\":{\"type\":\"string\",\"enum\":[\"clear_mask\",\"undo\"]}}}}}" +
		"]"
}'
	schema := checks.extract_agent_tool_schema_surface(schema_src, 'src/server/image_agent_schemas.v')
	assert schema.tool_names == ['list_assets', 'control_studio']
	assert schema.control_studio_actions == ['clear_mask', 'undo']

	tools_ok := {
		'src/server/image_agent_tools.v': "
fn exec_tool(tool_name string) {
	match tool_name {
		'list_assets' { return }
		'control_studio' { return }
		else {}
	}
}"
	}
	disp_ok := checks.extract_agent_dispatched_tools(tools_ok)
	assert checks.check_agent_tool_dispatch_parity_data(schema, []string{}, disp_ok).len == 0

	// Sabotage RED: missing dispatcher arm for control_studio + undeclared ghost tool.
	tools_bad := {
		'src/server/image_agent_tools.v': "
fn exec_tool(tool_name string) {
	match tool_name {
		'list_assets' { return }
		'ghost_unschemaed_tool' { return }
		else {}
	}
}"
	}
	disp_bad := checks.extract_agent_dispatched_tools(tools_bad)
	diags := checks.check_agent_tool_dispatch_parity_data(schema, []string{}, disp_bad)
	assert diags.len == 2
	assert diags.any(it.fn_id == 'tool:control_studio')
	assert diags.any(it.fn_id == 'tool:ghost_unschemaed_tool')
}

fn test_agent_skill_tool_refs_green_and_red() {
	schema := checks.AgentSchemaSurface{
		tool_names:             ['control_studio', 'run_selection_mask', 'inspect_result']
		control_studio_actions: ['clear_mask', 'undo']
		schema_file:            'src/server/image_agent_schemas.v'
	}
	skill_ok := '
fn builtin_image_agent_skills() []ImageAgentSkill {
	return [
		ImageAgentSkill{
			id: \'ok_skill\'
			body: \'Call run_selection_mask(x=1), inspect_result(grid=true), and control_studio(action="clear_mask").\'
		},
	]
}'
	tr_ok, ar_ok := checks.extract_skill_tool_refs(skill_ok, 'src/server/image_agent_skills.v')
	assert checks.check_agent_skill_tool_refs_data(schema, []string{}, tr_ok, ar_ok).len == 0

	// Sabotage RED: stale tool name + invalid control_studio action.
	skill_bad := '
fn builtin_image_agent_skills() []ImageAgentSkill {
	return [
		ImageAgentSkill{
			id: \'stale_skill\'
			body: \'Call run_deleted_tool() and control_studio(action="teleport_canvas").\'
		},
	]
}'
	tr_bad, ar_bad := checks.extract_skill_tool_refs(skill_bad, 'src/server/image_agent_skills.v')
	diags := checks.check_agent_skill_tool_refs_data(schema, []string{}, tr_bad, ar_bad)
	assert diags.len == 2
	assert diags.any(it.message.contains('run_deleted_tool'))
	assert diags.any(it.message.contains('teleport_canvas'))
}

fn test_ui_dom_integrity_green_and_red() {
	html_ok := '<html><body><div id="app"></div><button id="run_btn"></button><script>const s = \'<div id="app"></div>\';</script></body></html>'
	decls_ok, dups_ok := checks.extract_html_dom_ids_with_dups(html_ok, 'web/admin.html')
	js_ok := 'document.getElementById(\'app\'); document.getElementById("run_btn");'
	refs_ok := checks.extract_js_get_element_by_id_refs(js_ok, 'web/admin.js')
	assert dups_ok.len == 0
	assert checks.check_ui_dom_integrity_data(decls_ok, dups_ok, refs_ok).len == 0

	// Sabotage RED: duplicate HTML id + broken JS getElementById reference.
	html_bad := '<html><body><div id="dup_box"></div><span id="dup_box"></span></body></html>'
	decls_bad, dups_bad := checks.extract_html_dom_ids_with_dups(html_bad, 'web/admin.html')
	js_bad := "document.getElementById('missing_node_xyz');"
	refs_bad := checks.extract_js_get_element_by_id_refs(js_bad, 'web/admin.js')
	diags := checks.check_ui_dom_integrity_data(decls_bad, dups_bad, refs_bad)
	assert diags.len == 2
	assert diags.any(it.message.contains('duplicate HTML id="dup_box"'))
	assert diags.any(it.message.contains('missing_node_xyz'))
}

fn test_diffusion_arch_test_coverage_green_and_red() {
	types_src := '
pub enum DiffusionArch {
	flux1
	sdxl
	unknown
}'
	arches := checks.extract_diffusion_arch_variants(types_src)
	assert arches == ['flux1', 'sdxl']

	// Green: both arches have non-mock CPU parity and GPU forward tests.
	tests_ok := {
		'src/diffusion/dit_flux_test.v':  '
fn test_flux1_forward_parity() {
	rel_l2 := 0.01
	assert rel_l2 < 0.02
}
fn test_sdxl_forward_parity() {
	max_abs := 0.01
	assert max_abs < 0.05
}'
		'src/diffusion/multi_gpu_test.v': '
fn test_flux1_load_gpu_forward() {
	_ = flux1_forward()
}
fn test_sdxl_load_gpu_forward() {
	_ = sdxl_forward()
}'
	}
	assert checks.check_diffusion_arch_test_cov_data(arches, tests_ok, 'src/diffusion/types.v').len == 0

	// Sabotage RED: sdxl only has TinyTest mock refs and no GPU test.
	tests_bad := {
		'src/diffusion/dit_flux_test.v':  '
fn test_flux1_forward_parity() {
	rel_l2 := 0.01
	assert rel_l2 < 0.02
}
fn test_sdxl_mock_pipeline() {
	bb := TinyTestBackbone{ arch_val: .sdxl }
	_ = bb.predict()
}'
		'src/diffusion/multi_gpu_test.v': '
fn test_flux1_load_gpu_forward() {
	_ = flux1_forward()
}'
	}
	diags := checks.check_diffusion_arch_test_cov_data(arches, tests_bad, 'src/diffusion/types.v')
	assert diags.len == 1
	assert diags[0].fn_id == 'arch:sdxl'
	assert diags[0].message.contains('TinyTest mock')
}

fn test_asset_lookup_canonical_green_and_red() {
	mut g := model.SolutionGraph{
		files: {
			'src/server/image_agent_tools_edit.v': model.FileGraph{
				path:        'src/server/image_agent_tools_edit.v'
				module_name: 'server'
				parse_ok:    true
				nodes:       [
					model.GraphNode{
						id:          'fn:server.resolve_agent_lora_catalog_names'
						kind:        model.node_kind_fn
						name:        'resolve_agent_lora_catalog_names'
						module_name: 'server'
						file:        'src/server/image_agent_tools_edit.v'
						line:        39
					},
					model.GraphNode{
						id:          'fn:server.resolve_agent_controlnet_catalog_names'
						kind:        model.node_kind_fn
						name:        'resolve_agent_controlnet_catalog_names'
						module_name: 'server'
						file:        'src/server/image_agent_tools_edit.v'
						line:        10
					},
				]
				edges:       [
					model.GraphEdge{
						from:       'fn:server.resolve_agent_lora_catalog_names'
						to:         'fn:diffusion.match_role_asset_entry'
						kind:       model.edge_kind_calls
						confidence: model.conf_extracted
					},
				]
			}
		}
	}
	idx := build_graph_index(g)
	diags := checks.check_asset_lookup_canonical_data(&idx)
	assert diags.len == 1
	assert diags[0].fn_id == 'fn:server.resolve_agent_controlnet_catalog_names'
}

fn test_ui_css_layout_stacking_green_and_red() {
	html_ok := '<style>
.topbar { position: sticky; z-index: 40; }
.workspace { max-width: none; padding: 12px; }
@media (max-width: 1280px) { .workspace { max-width: 1200px; } }
.img-studio-lightbox { position: fixed; inset: 0; z-index: 120; }
</style>'
	rules_ok := checks.extract_css_rules(html_ok, 'web/admin.html')
	assert checks.check_ui_css_layout_stacking_data(rules_ok).len == 0

	// Sabotage RED: .workspace max-width cap 1680px + preview/modal z-index <= topbar (40).
	html_bad := '<style>
.topbar { position: sticky; z-index: 40; }
.workspace { max-width: 1680px; }
.img-studio-modal { position: fixed; inset: 0; z-index: 20; }
.img-studio-popover { position: absolute; }
</style>'
	rules_bad := checks.extract_css_rules(html_bad, 'web/admin.html')
	diags := checks.check_ui_css_layout_stacking_data(rules_bad)
	assert diags.len == 3
	assert diags.any(it.message.contains('max-width: 1680px'))
	assert diags.any(it.message.contains('z-index: 20'))
	assert diags.any(it.message.contains('lacks explicit `z-index`'))
}

fn test_visibility_downgrade_blocker_green_and_red() {
	head_src := '
module demo
pub const max_items = 8
pub enum Mode {
	fast
}
pub struct Config {
	x int
}
pub type Alias = int
pub fn compute(a int) int {
	return a + 1
}
pub fn (c &Config) reset() {}
'
	// GREEN: all declarations retain pub visibility.
	assert checks.compare_visibility_downgrades(head_src, head_src, 'src/demo/a.v').len == 0

	// RED: every pub declaration downgraded to private must fail with severity error.
	work_bad := '
module demo
const max_items = 8
enum Mode {
	fast
}
struct Config {
	x int
}
type Alias = int
fn compute(a int) int {
	return a + 1
}
fn (c &Config) reset() {}
'
	diags := checks.compare_visibility_downgrades(head_src, work_bad, 'src/demo/a.v')
	assert diags.len == 6
	assert diags.all(it.check_id == checks.check_visibility_downgrade && it.severity == 'error')
	assert diags.any(it.fn_id == 'const:max_items')
	assert diags.any(it.fn_id == 'enum:Mode')
	assert diags.any(it.fn_id == 'struct:Config')
	assert diags.any(it.fn_id == 'type:Alias')
	assert diags.any(it.fn_id == 'fn:compute')
	assert diags.any(it.fn_id == 'method:Config.reset')
}

fn test_orphan_pub_and_private_and_receiver_isolation() {
	g := model.SolutionGraph{
		files: {
			'src/demo/app.v': model.FileGraph{
				path:        'src/demo/app.v'
				module_name: 'demo'
				parse_ok:    true
				nodes:       [
					model.GraphNode{
						id:          'fn:demo.main'
						kind:        model.node_kind_fn
						name:        'main'
						module_name: 'demo'
						file:        'src/demo/app.v'
						line:        1
					},
					model.GraphNode{
						id:          'fn:demo.wired_pub'
						kind:        model.node_kind_fn
						name:        'wired_pub'
						module_name: 'demo'
						is_pub:      true
						file:        'src/demo/app.v'
						line:        5
					},
					model.GraphNode{
						id:          'fn:demo.wired_priv'
						kind:        model.node_kind_fn
						name:        'wired_priv'
						module_name: 'demo'
						is_pub:      false
						file:        'src/demo/app.v'
						line:        10
					},
					model.GraphNode{
						id:          'fn:demo.orphan_pub'
						kind:        model.node_kind_fn
						name:        'orphan_pub'
						module_name: 'demo'
						is_pub:      true
						file:        'src/demo/app.v'
						line:        15
					},
					model.GraphNode{
						id:          'fn:demo.orphan_priv'
						kind:        model.node_kind_fn
						name:        'orphan_priv'
						module_name: 'demo'
						is_pub:      false
						file:        'src/demo/app.v'
						line:        20
					},
					model.GraphNode{
						id:          'method:demo.Bar.reset'
						kind:        model.node_kind_method
						name:        'reset'
						receiver:    'Bar'
						module_name: 'demo'
						is_pub:      false
						file:        'src/demo/app.v'
						line:        25
					},
					model.GraphNode{
						id:          'method:demo.Foo.reset'
						kind:        model.node_kind_method
						name:        'reset'
						receiver:    'Foo'
						module_name: 'demo'
						is_pub:      false
						file:        'src/demo/app.v'
						line:        30
					},
				]
				edges:       [
					model.GraphEdge{
						from:       'fn:demo.main'
						to:         'fn:demo.wired_pub'
						kind:       model.edge_kind_calls
						confidence: model.conf_extracted
					},
					model.GraphEdge{
						from:       'fn:demo.main'
						to:         'fn:demo.wired_priv'
						kind:       model.edge_kind_calls
						confidence: model.conf_extracted
					},
					// Call Bar.reset() explicitly: must NOT satisfy Foo.reset().
					model.GraphEdge{
						from:       'fn:demo.main'
						to:         'method:*.Bar.reset'
						kind:       model.edge_kind_calls
						confidence: model.conf_extracted
					},
				]
			}
		}
	}
	idx := build_graph_index(g)
	_, orphans, _ := check_invariants(&idx, []string{}, false)
	assert orphans.len == 3
	assert orphans.any(it.node_id == 'fn:demo.orphan_pub' && it.kind == 'orphan_pub_fn')
	assert orphans.any(it.node_id == 'fn:demo.orphan_priv' && it.kind == 'orphan_private_fn')
	assert orphans.any(it.node_id == 'method:demo.Foo.reset' && it.kind == 'orphan_private_fn')
	assert !orphans.any(it.node_id == 'fn:demo.wired_pub')
	assert !orphans.any(it.node_id == 'fn:demo.wired_priv')
	assert !orphans.any(it.node_id == 'method:demo.Bar.reset')

	// Verify [CRITICAL/SEVERE] alert banner formatting for visibility-downgrade and orphan-private-fn.
	crit_diags := [
		model.CheckDiagnostic{
			check_id: checks.check_visibility_downgrade
			severity: 'error'
			category: 'flow'
			file:     'src/demo/a.v'
			line:     10
			fn_id:    'fn:compute'
			message:  'visibility downgraded'
		},
		model.CheckDiagnostic{
			check_id: checks.check_orphan_private_fn
			severity: 'error'
			category: 'flow'
			file:     'src/demo/app.v'
			line:     20
			fn_id:    'fn:demo.orphan_priv'
			message:  'private fn orphan_priv has 0 incoming non-test call edges'
		},
	]
	banner := checks.format_critical_alert_banner(crit_diags)
	assert banner.len > 0
	assert banner.any(it.contains('[CRITICAL/SEVERE]'))
	assert banner.any(it.contains('src/demo/a.v:10:fn:compute'))
	assert banner.any(it.contains('src/demo/app.v:20:fn:demo.orphan_priv'))
	assert banner.any(it.contains('AUDIT ALL CODE CHANGED AROUND THIS SYMBOL'))
	assert checks.format_critical_alert_banner([]model.CheckDiagnostic{}).len == 0
}

fn test_web_tool_def_and_css_var_resolution() {
	web_src := "
fn canonical_web_tool_schema_entries(include_search bool, include_fetch bool) []string {
	mut entries := []string{}
	entries << build_tool_def('web_search', desc, schema, 'openai').json_str()
	entries << build_tool_def('web_fetch', desc, schema, 'openai').json_str()
	return entries
}"
	assert checks.extract_web_tool_names(web_src) == ['web_search', 'web_fetch']

	html := '<style>
:root { --z-header: 40; --z-lightbox: 120; --z-bad: 30; }
.topbar { position: sticky; z-index: var(--z-header); }
.img-studio-lightbox { position: fixed; z-index: var(--z-lightbox); }
.img-studio-modal { position: fixed; z-index: var(--z-bad); }
</style>'
	rules := checks.extract_css_rules(html, 'web/admin.html')
	diags := checks.check_ui_css_layout_stacking_data(rules)
	assert diags.len == 1
	assert diags[0].fn_id == 'css:.img-studio-modal'
	assert diags[0].message.contains('z-index: 30')
}

fn test_const_init_fn_value_and_iface_reg_edges() {
	tmp := os.join_path(os.temp_dir(), 'es_sg_edges_${os.getpid()}')
	os.mkdir_all(tmp) or { panic(err) }
	defer {
		os.rmdir_all(tmp) or {}
	}
	src_dir := os.join_path(tmp, 'src/demo')
	os.mkdir_all(src_dir) or { panic(err) }
	v_src := 'module demo

pub interface Hook {
	name() string
	on_event()
}

struct MyHook {}

fn (_ MyHook) name() string {
	return "h"
}

fn (_ MyHook) on_event() {}

fn init_table() int {
	return 42
}

fn default_cb() int {
	return 1
}

fn branch_cb() int {
	return 2
}

fn selector_cb() int {
	return 3
}

const global_val = init_table()

struct Holder {
mut:
	cb fn () int = unsafe { nil }
	b  fn () int = unsafe { nil }
}

fn register_hook(h Hook) {
	_ = h.name()
}

fn main() {
	mut h := Holder{
		b: if true { branch_cb } else { unsafe { nil } }
	}
	h.cb = selector_cb
	mut cb := fn () int {
		return 0
	}
	cb = default_cb
	_ = cb
	_ = h
	register_hook(MyHook{})
}
'
	abs := os.join_path(src_dir, 'edges.v')
	os.write_file(abs, v_src) or { panic(err) }
	fg := extract_file_ast(abs, 'src/demo/edges.v', 'deadbeef')
	g := model.SolutionGraph{
		files: {
			'src/demo/edges.v': fg
		}
	}
	idx := build_graph_index(g)
	_, orphans, _ := check_invariants(&idx, []string{}, false)
	for o in orphans {
		assert o.node_id !in [
			'fn:demo.init_table',
			'fn:demo.default_cb',
			'fn:demo.branch_cb',
			'fn:demo.selector_cb',
			'method:demo.MyHook.name',
			'method:demo.MyHook.on_event',
		], 'unexpected orphan: ${o.node_id}'
	}
}

fn test_synthetic_probe_caller_excluded_from_orphan_check() {
	g := model.SolutionGraph{
		files: {
			'src/server/runtime_integrations.v': model.FileGraph{
				path:        'src/server/runtime_integrations.v'
				module_name: 'server'
				parse_ok:    true
				nodes:       [
					model.GraphNode{
						id:          'method:server.Handler.handle_runtime_cognition'
						kind:        model.node_kind_method
						name:        'handle_runtime_cognition'
						receiver:    'Handler'
						module_name: 'server'
						file:        'src/server/runtime_integrations.v'
						line:        122
					},
				]
				edges:       [
					model.GraphEdge{
						from:       'method:server.Handler.handle_runtime_cognition'
						to:         'method:cognition.JsonSchemaPda.forced_bytes'
						kind:       model.edge_kind_calls
						confidence: model.conf_extracted
					},
					model.GraphEdge{
						from:       'method:server.Handler.handle_runtime_cognition'
						to:         'fn:cognition.probe_only_pub'
						kind:       model.edge_kind_calls
						confidence: model.conf_extracted
					},
				]
			}
			'src/cognition/pda.v':               model.FileGraph{
				path:        'src/cognition/pda.v'
				module_name: 'cognition'
				parse_ok:    true
				nodes:       [
					model.GraphNode{
						id:          'method:cognition.JsonSchemaPda.forced_bytes'
						kind:        model.node_kind_method
						name:        'forced_bytes'
						receiver:    'JsonSchemaPda'
						module_name: 'cognition'
						is_pub:      false
						file:        'src/cognition/pda.v'
						line:        10
					},
					model.GraphNode{
						id:          'fn:cognition.probe_only_pub'
						kind:        model.node_kind_fn
						name:        'probe_only_pub'
						module_name: 'cognition'
						is_pub:      true
						file:        'src/cognition/pda.v'
						line:        20
					},
					model.GraphNode{
						id:          'fn:cognition.real_wired_fn'
						kind:        model.node_kind_fn
						name:        'real_wired_fn'
						module_name: 'cognition'
						is_pub:      false
						file:        'src/cognition/pda.v'
						line:        30
					},
					model.GraphNode{
						id:          'fn:cognition.decode_step'
						kind:        model.node_kind_fn
						name:        'decode_step'
						module_name: 'cognition'
						is_pub:      true
						file:        'src/cognition/pda.v'
						line:        40
					},
				]
				edges:       [
					model.GraphEdge{
						from:       'fn:cognition.decode_step'
						to:         'fn:cognition.real_wired_fn'
						kind:       model.edge_kind_calls
						confidence: model.conf_extracted
					},
				]
			}
		}
	}
	idx := build_graph_index(g)
	_, orphans, _ := check_invariants(&idx, []string{}, false)
	// Sabotage RED: probe-only callers MUST fail orphan-private-fn / orphan-pub-fn.
	assert orphans.any(it.node_id == 'method:cognition.JsonSchemaPda.forced_bytes'
		&& it.kind == 'orphan_private_fn')
	assert orphans.any(it.node_id == 'fn:cognition.probe_only_pub' && it.kind == 'orphan_pub_fn')
	// Positive GREEN: real decoding caller MUST satisfy orphan check.
	assert !orphans.any(it.node_id == 'fn:cognition.real_wired_fn')
}
