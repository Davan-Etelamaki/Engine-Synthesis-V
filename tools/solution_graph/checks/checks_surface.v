// Deep cross-surface graph invariant checks:
// 1. agent-tool-dispatch-parity: OpenAI tool schemas <-> dispatcher arms
// 2. agent-skill-tool-ref: builtin_image_agent_skills() <-> declared tools/actions
// 3. ui-dom-integrity: web/admin.js getElementById <-> unique web/admin.html ids + dup ids
// 4. diffusion-arch-test-coverage: DiffusionArch variants <-> non-mock CPU & GPU tests
// 5. asset-lookup-canonical: role-asset lookup fns <-> match_role_asset_entry / strip_asset_quant_and_ext
// 6. ui-css-layout-stacking: .workspace max-width cap & preview/modal/lightbox/popover z-index
module checks

import model
import os
import time

pub const check_agent_tool_dispatch_parity = 'agent-tool-dispatch-parity'
pub const check_agent_skill_tool_ref = 'agent-skill-tool-ref'
pub const check_ui_dom_integrity = 'ui-dom-integrity'
pub const check_diffusion_arch_test_cov = 'diffusion-arch-test-coverage'
pub const check_asset_lookup_canonical = 'asset-lookup-canonical'
pub const check_ui_css_layout_stacking = 'ui-css-layout-stacking'

pub fn check_agent_tool_dispatch_parity_data(schema AgentSchemaSurface, web_tools []string, dispatched map[string]string) []model.CheckDiagnostic {
	mut out := []model.CheckDiagnostic{}
	mut declared := map[string]bool{}
	for t in schema.tool_names {
		declared[t] = true
	}
	if schema.has_web_search_tail || schema.has_web_fetch_tail {
		for wt in web_tools {
			declared[wt] = true
		}
	}
	// Declared tool missing dispatcher arm.
	mut decl_list := declared.keys()
	decl_list.sort()
	for t in decl_list {
		if t !in dispatched {
			out << model.CheckDiagnostic{
				check_id: check_agent_tool_dispatch_parity
				severity: 'error'
				category: 'flow'
				file:     schema.schema_file
				line:     1
				fn_id:    'tool:${t}'
				message:  'declared agent tool `${t}` has no matching dispatcher arm in image_agent_tools*.v'
			}
		}
	}
	// Dispatched tool missing schema declaration.
	mut disp_list := dispatched.keys()
	disp_list.sort()
	for t in disp_list {
		if t !in declared {
			loc := dispatched[t]
			f := loc.all_before(':')
			ln := loc.all_after(':').int()
			out << model.CheckDiagnostic{
				check_id: check_agent_tool_dispatch_parity
				severity: 'error'
				category: 'flow'
				file:     f
				line:     if ln > 0 { ln } else { 1 }
				fn_id:    'tool:${t}'
				message:  'dispatched agent tool `${t}` is missing from image_agent_tool_schemas_json_ex'
			}
		}
	}
	return out
}

pub fn check_agent_skill_tool_refs_data(schema AgentSchemaSurface, web_tools []string, tool_refs []SkillToolRef, action_refs []SkillActionRef) []model.CheckDiagnostic {
	mut out := []model.CheckDiagnostic{}
	mut declared := map[string]bool{}
	for t in schema.tool_names {
		declared[t] = true
	}
	if schema.has_web_search_tail || schema.has_web_fetch_tail {
		for wt in web_tools {
			declared[wt] = true
		}
	}
	mut valid_actions := map[string]bool{}
	for a in schema.control_studio_actions {
		valid_actions[a] = true
	}
	mut seen := map[string]bool{}
	for tr in tool_refs {
		if tr.tool !in declared {
			key := 't|${tr.skill_id}|${tr.tool}|${tr.line}'
			if key in seen {
				continue
			}
			seen[key] = true
			out << model.CheckDiagnostic{
				check_id: check_agent_skill_tool_ref
				severity: 'error'
				category: 'flow'
				file:     tr.file
				line:     tr.line
				fn_id:    'skill:${tr.skill_id}'
				message:  'skill `${tr.skill_id}` references undeclared agent tool `${tr.tool}(...)`'
			}
		}
	}
	if valid_actions.len > 0 {
		for ar in action_refs {
			if ar.action !in valid_actions {
				key := 'a|${ar.skill_id}|${ar.action}|${ar.line}'
				if key in seen {
					continue
				}
				seen[key] = true
				out << model.CheckDiagnostic{
					check_id: check_agent_skill_tool_ref
					severity: 'error'
					category: 'flow'
					file:     ar.file
					line:     ar.line
					fn_id:    'skill:${ar.skill_id}'
					message:  'skill `${ar.skill_id}` references invalid ${ar.tool}(action="${ar.action}")'
				}
			}
		}
	}
	return out
}

pub fn check_ui_dom_integrity_data(html_decls []HtmlDomDecl, html_dups []HtmlDomDup, js_refs []HtmlDomDecl) []model.CheckDiagnostic {
	mut out := []model.CheckDiagnostic{}
	mut declared := map[string]bool{}
	for d in html_decls {
		declared[d.id] = true
	}
	for dup in html_dups {
		out << model.CheckDiagnostic{
			check_id: check_ui_dom_integrity
			severity: 'error'
			category: 'flow'
			file:     dup.file
			line:     dup.dup_line
			fn_id:    'dom:${dup.id}'
			message:  'duplicate HTML id="${dup.id}" (first declared at line ${dup.first_line})'
		}
	}
	mut seen_missing := map[string]bool{}
	for r in js_refs {
		if r.id !in declared {
			key := '${r.id}|${r.line}'
			if key in seen_missing {
				continue
			}
			seen_missing[key] = true
			out << model.CheckDiagnostic{
				check_id: check_ui_dom_integrity
				severity: 'error'
				category: 'flow'
				file:     r.file
				line:     r.line
				fn_id:    'dom:${r.id}'
				message:  'JS getElementById("${r.id}") does not resolve to any unique id in web/admin.html'
			}
		}
	}
	return out
}

fn is_arch_token_match(text string, arch string) bool {
	if arch.len == 0 {
		return false
	}
	mut pos := 0
	for {
		hit := text.index_after(arch, pos) or { return false }
		left_ok := hit == 0 || (!text[hit - 1].is_letter() && !text[hit - 1].is_digit())
		right_pos := hit + arch.len
		right_ok := right_pos >= text.len
			|| (!text[right_pos].is_letter() && !text[right_pos].is_digit())
		if left_ok && right_ok {
			return true
		}
		pos = hit + arch.len
	}
	return false
}

fn arch_search_aliases(arch string) []string {
	return match arch {
		'qwen_image_21' { ['qwen_image_21', 'qwen21'] }
		'qwen_image_v1' { ['qwen_image_v1', 'qwen_v1'] }
		'flux3_klein' { ['flux3_klein', 'flux3'] }
		'flux1' { ['flux1', 'flux_1'] }
		'flux2' { ['flux2', 'flux_2'] }
		else { [arch] }
	}
}

pub fn check_diffusion_arch_test_cov_data(arches []string, test_files map[string]string, types_file string) []model.CheckDiagnostic {
	mut out := []model.CheckDiagnostic{}
	mut fpaths := test_files.keys()
	fpaths.sort()
	for arch in arches {
		if arch == 'unknown' || arch.len == 0 {
			continue
		}
		aliases := arch_search_aliases(arch)
		mut has_cpu_real := false
		mut has_gpu_real := false
		mut has_mock_only := false
		for rel in fpaths {
			if !rel.ends_with('_test.v') {
				continue
			}
			content := test_files[rel]
			is_gpu := rel.ends_with('_gpu_test.v') || rel.ends_with('_gpu_integration_test.v')
			// Check each test function individually so TinyTest mocks inside one test
			// don't mask real tests in another function or file.
			lines := content.split_into_lines()
			mut cur_fn := ''
			mut cur_body := []string{}
			for raw in lines {
				tr := raw.trim_space()
				if tr.starts_with('fn test_') && tr.contains('(') {
					if cur_fn.len > 0 {
						cpu_hit, gpu_hit, mock_hit := classify_arch_test_fn(cur_fn, cur_body.join('\n'), aliases, is_gpu)
						if cpu_hit {
							has_cpu_real = true
						}
						if gpu_hit {
							has_gpu_real = true
						}
						if mock_hit {
							has_mock_only = true
						}
					}
					cur_fn = tr.all_after('fn ').all_before('(').trim_space()
					cur_body = []string{}
				} else if cur_fn.len > 0 {
					cur_body << raw
				}
			}
			if cur_fn.len > 0 {
				cpu_hit, gpu_hit, mock_hit := classify_arch_test_fn(cur_fn, cur_body.join('\n'), aliases, is_gpu)
				if cpu_hit {
					has_cpu_real = true
				}
				if gpu_hit {
					has_gpu_real = true
				}
				if mock_hit {
					has_mock_only = true
				}
			}
		}
		if !has_cpu_real || !has_gpu_real {
			mut missing := []string{}
			if !has_cpu_real {
				missing << 'non-mock CPU forward/parity test'
			}
			if !has_gpu_real {
				missing << 'non-mock GPU test (*_gpu_test.v)'
			}
			mock_note := if has_mock_only { ' (only TinyTest mock references found)' } else { '' }
			out << model.CheckDiagnostic{
				check_id: check_diffusion_arch_test_cov
				severity: 'error'
				category: 'flow'
				file:     types_file
				line:     1
				fn_id:    'arch:${arch}'
				message:  'DiffusionArch.${arch} missing ${missing.join(' and ')}${mock_note}'
			}
		}
	}
	return out
}

fn classify_arch_test_fn(fn_name string, body string, aliases []string, is_gpu_file bool) (bool, bool, bool) {
	mut mentions := false
	for al in aliases {
		if is_arch_token_match(fn_name, al) || is_arch_token_match(body, al) {
			mentions = true
			break
		}
	}
	if !mentions {
		return false, false, false
	}
	low_fn := fn_name.to_lower()
	is_forward_or_parity := low_fn.contains('parity') || low_fn.contains('forward')
		|| low_fn.contains('pipeline') || low_fn.contains('block')
		|| low_fn.contains('denois') || low_fn.contains('load_gpu')
		|| body.contains('rel_l2') || body.contains('max_abs') || body.contains('.forward(')
		|| body.contains('predict(')
	if !is_forward_or_parity {
		return false, false, false
	}
	uses_tiny_mock := body.contains('TinyTestBackbone') || body.contains('TinyTestTE')
		|| body.contains('TinyTestVae')
	if uses_tiny_mock {
		return false, false, true
	}
	if is_gpu_file {
		return false, true, false
	}
	return true, false, false
}

fn is_role_asset_lookup_fn(n model.GraphNode) bool {
	if n.is_test || n.kind !in [model.node_kind_fn, model.node_kind_method] {
		return false
	}
	if !n.file.starts_with('src/diffusion/') && !n.file.starts_with('src/server/') {
		return false
	}
	// Exact role-asset catalog name matchers / resolvers.
	return n.name in [
		'resolve_controlnet_safetensors_path',
		'match_agent_diffusion_model',
		'resolve_agent_controlnet_catalog_names',
		'resolve_agent_lora_catalog_names',
		'resolve_role_asset_path',
	]
}

fn fn_reaches_canonical_asset_helper(idx &model.GraphIndex, start_id string) bool {
	targets := ['match_role_asset_entry', 'strip_asset_quant_and_ext']
	mut visited := map[string]bool{}
	mut queue := [start_id]
	visited[start_id] = true
	mut depth_map := map[string]int{}
	depth_map[start_id] = 0
	mut head := 0
	for head < queue.len {
		cur := queue[head]
		head++
		cur_d := depth_map[cur]
		if cur_d >= 2 {
			continue
		}
		for e in idx.out_edges[cur] {
			if e.kind !in [model.edge_kind_calls, model.edge_kind_fn_ref] {
				continue
			}
			for t in targets {
				if e.to.ends_with('.${t}') || e.to == 'call:${t}' || e.to == 'fn:${t}'
					|| e.to.ends_with(':${t}') {
					return true
				}
			}
			if tn := idx.nodes[e.to] {
				if tn.name in targets {
					return true
				}
			}
			if e.to !in visited && e.to in idx.nodes {
				visited[e.to] = true
				depth_map[e.to] = cur_d + 1
				queue << e.to
			}
		}
	}
	return false
}

pub fn check_asset_lookup_canonical_data(idx &model.GraphIndex) []model.CheckDiagnostic {
	mut out := []model.CheckDiagnostic{}
	mut ids := idx.nodes.keys()
	ids.sort()
	for id in ids {
		n := idx.nodes[id]
		if !is_role_asset_lookup_fn(n) {
			continue
		}
		if !fn_reaches_canonical_asset_helper(idx, id) {
			out << model.CheckDiagnostic{
				check_id: check_asset_lookup_canonical
				severity: 'error'
				category: 'flow'
				file:     n.file
				line:     n.line
				fn_id:    id
				message:  'role-asset lookup `${n.name}` lacks call-graph edge to canonical `match_role_asset_entry` or `strip_asset_quant_and_ext`'
			}
		}
	}
	return out
}

pub fn check_ui_css_layout_stacking_data(rules []CssRuleBlock) []model.CheckDiagnostic {
	mut out := []model.CheckDiagnostic{}
	// Determine sticky header / topbar z-index floor (default 40).
	mut header_z := 40
	for r in rules {
		for sel in r.selectors {
			if sel == '.topbar' || sel.ends_with(' .topbar') {
				if r.has_z_index && r.z_index > header_z {
					header_z = r.z_index
				}
			}
		}
	}
	for r in rules {
		for sel in r.selectors {
			// 1. Flag `.workspace` fixed max-width caps < 2560px in non-mobile rules.
			if sel == '.workspace' && !r.media_context.contains('max-width') {
				if r.has_max_width && !r.max_width_none && r.max_width_px > 0
					&& r.max_width_px < 2560.0 {
					out << model.CheckDiagnostic{
						check_id: check_ui_css_layout_stacking
						severity: 'error'
						category: 'flow'
						file:     r.file
						line:     r.line
						fn_id:    'css:${sel}'
						message:  'selector `${sel}` caps `max-width: ${r.max_width_raw}` (< 2560px; starves ultrawide/edge displays)'
					}
				}
			}
			// 2. Flag preview/modal/lightbox/popover selectors behind sticky header z-index
			//    or missing stacking-context separation when positioned overlay.
			low_sel := sel.to_lower()
			is_overlay_sel := (low_sel.contains('modal') || low_sel.contains('lightbox')
				|| low_sel.contains('popover') || low_sel.contains('preview-overlay'))
				&& !low_sel.contains('backdrop')
			is_backdrop := low_sel.contains('modal-backdrop')
			if (is_overlay_sel || is_backdrop)
				&& r.position in ['fixed', 'absolute', 'sticky'] {
				if !r.has_z_index {
					out << model.CheckDiagnostic{
						check_id: check_ui_css_layout_stacking
						severity: 'error'
						category: 'flow'
						file:     r.file
						line:     r.line
						fn_id:    'css:${sel}'
						message:  'overlay selector `${sel}` (position: ${r.position}) lacks explicit `z-index` stacking separation above sticky header (${header_z})'
					}
				} else if r.z_index <= header_z {
					out << model.CheckDiagnostic{
						check_id: check_ui_css_layout_stacking
						severity: 'error'
						category: 'flow'
						file:     r.file
						line:     r.line
						fn_id:    'css:${sel}'
						message:  'overlay selector `${sel}` has `z-index: ${r.z_index}` <= sticky header layer (${header_z})'
					}
				}
			}
		}
	}
	return out
}

// run_surface_checks executes all 6 deep cross-surface checks against the live repo root
// and GraphIndex. Kept fast (< 50ms) and outside the cached solution_graph.json schema.
pub fn run_surface_checks(g model.SolutionGraph, idx &model.GraphIndex, mut reg CheckRegistry) []model.CheckDiagnostic {
	mut out := []model.CheckDiagnostic{}
	if g.repo_root.len == 0 {
		return out
	}
	need_agent := reg.is_check_enabled(check_agent_tool_dispatch_parity)
		|| reg.is_check_enabled(check_agent_skill_tool_ref)
	if need_agent {
		schema_src := read_repo_file(g.repo_root, 'src/server/image_agent/image_agent_schemas.v')
		web_src := read_repo_file(g.repo_root, 'src/server/web_tools/web_tools.v')
		if schema_src.len == 0 {
			out << model.CheckDiagnostic{
				check_id: check_agent_tool_dispatch_parity
				severity: 'error'
				category: 'flow'
				file:     'src/server/image_agent/image_agent_schemas.v'
				line:     1
				fn_id:    'agent_tool_schemas'
				message:  'fail-closed: required surface file src/server/image_agent/image_agent_schemas.v is missing or empty'
			}
		} else {
			schema := extract_agent_tool_schema_surface(schema_src, 'src/server/image_agent/image_agent_schemas.v')
			web_tools := extract_web_tool_names(web_src)
			if reg.is_check_enabled(check_agent_tool_dispatch_parity) {
				t0 := time.sys_mono_now()
				mut tool_srcs := map[string]string{}
				agent_dir := os.join_path(g.repo_root, 'src/server/image_agent')
				if os.is_dir(agent_dir) {
					for name in os.ls(agent_dir) or { []string{} } {
						if name.starts_with('image_agent_tools') && name.ends_with('.v')
							&& !name.ends_with('_test.v') {
							rel := 'src/server/image_agent/${name}'
							tool_srcs[rel] = read_repo_file(g.repo_root, rel)
						}
					}
				}
				dispatched := extract_agent_dispatched_tools(tool_srcs)
				out << check_agent_tool_dispatch_parity_data(schema, web_tools, dispatched)
				reg.add_timing(check_agent_tool_dispatch_parity, (time.sys_mono_now() - t0) / 1000)
			}
			if reg.is_check_enabled(check_agent_skill_tool_ref) {
				t0 := time.sys_mono_now()
				skill_src := read_repo_file(g.repo_root, 'src/server/image_agent/image_agent_skills.v')
				if skill_src.len > 0 {
					t_refs, a_refs := extract_skill_tool_refs(skill_src, 'src/server/image_agent/image_agent_skills.v')
					out << check_agent_skill_tool_refs_data(schema, web_tools, t_refs, a_refs)
				}
				reg.add_timing(check_agent_skill_tool_ref, (time.sys_mono_now() - t0) / 1000)
			}
		}
	}
	if reg.is_check_enabled(check_ui_dom_integrity)
		|| reg.is_check_enabled(check_ui_css_layout_stacking) {
		html_src := read_repo_file(g.repo_root, 'web/admin.html')
		if html_src.len == 0 {
			out << model.CheckDiagnostic{
				check_id: check_ui_dom_integrity
				severity: 'error'
				category: 'flow'
				file:     'web/admin.html'
				line:     1
				fn_id:    'ui_dom_integrity'
				message:  'fail-closed: required UI file web/admin.html is missing or empty'
			}
		} else {
			if reg.is_check_enabled(check_ui_dom_integrity) {
				t0 := time.sys_mono_now()
				js_src := read_repo_file(g.repo_root, 'web/admin.js')
				decls, dups := extract_html_dom_ids_with_dups(html_src, 'web/admin.html')
				refs := extract_js_get_element_by_id_refs(js_src, 'web/admin.js')
				out << check_ui_dom_integrity_data(decls, dups, refs)
				reg.add_timing(check_ui_dom_integrity, (time.sys_mono_now() - t0) / 1000)
			}
			if reg.is_check_enabled(check_ui_css_layout_stacking) {
				t0 := time.sys_mono_now()
				rules := extract_css_rules(html_src, 'web/admin.html')
				out << check_ui_css_layout_stacking_data(rules)
				reg.add_timing(check_ui_css_layout_stacking, (time.sys_mono_now() - t0) / 1000)
			}
		}
	}
	if reg.is_check_enabled(check_diffusion_arch_test_cov) {
		t0 := time.sys_mono_now()
		types_src := read_repo_file(g.repo_root, 'src/diffusion/core/types.v')
		if types_src.len == 0 {
			out << model.CheckDiagnostic{
				check_id: check_diffusion_arch_test_cov
				severity: 'error'
				category: 'flow'
				file:     'src/diffusion/core/types.v'
				line:     1
				fn_id:    'diffusion_arch_test_cov'
				message:  'fail-closed: required file src/diffusion/core/types.v is missing or empty'
			}
		} else {
			arches := extract_diffusion_arch_variants(types_src)
			mut test_srcs := map[string]string{}
			diff_dir := os.join_path(g.repo_root, 'src/diffusion')
			if os.is_dir(diff_dir) {
				for p in os.walk_ext(diff_dir, '.v') {
					if p.ends_with('_test.v') {
						rel := model.rel_path_from(g.repo_root, p)
						test_srcs[rel] = read_repo_file(g.repo_root, rel)
					}
				}
			}
			out << check_diffusion_arch_test_cov_data(arches, test_srcs, 'src/diffusion/core/types.v')
		}
		reg.add_timing(check_diffusion_arch_test_cov, (time.sys_mono_now() - t0) / 1000)
	}
	if reg.is_check_enabled(check_asset_lookup_canonical) {
		t0 := time.sys_mono_now()
		out << check_asset_lookup_canonical_data(idx)
		reg.add_timing(check_asset_lookup_canonical, (time.sys_mono_now() - t0) / 1000)
	}
	return out
}
