module main

import model
import os

// extract_ui_file extracts DOM IDs from HTML and JS handler/route/DOM edges from web/admin.{html,js}.
pub fn extract_ui_file(abs_path string, rel_path string, file_sha string) model.FileGraph {
	content := os.read_file(abs_path) or {
		return model.FileGraph{
			path:     rel_path
			sha256:   file_sha
			parse_ok: false
		}
	}
	file_id := 'file:${rel_path}'
	mut nodes := [
		model.GraphNode{
			id:          file_id
			kind:        model.node_kind_file
			name:        rel_path
			module_name: 'web'
			file:        rel_path
			line:        1
		},
	]
	mut edges := []model.GraphEdge{}
	mut seen_nodes := map[string]bool{}
	seen_nodes[file_id] = true
	mut seen_edges := map[string]bool{}

	lines := content.split_into_lines()
	is_html := rel_path.ends_with('.html')
	mut cur_fn := file_id
	for idx, raw_line in lines {
		line_no := idx + 1
		if is_html {
			mut pos := 0
			for {
				hit := raw_line.index_after('id="', pos) or { break }
				start := hit + 4
				end := raw_line.index_after('"', start) or { break }
				dom_id := raw_line[start..end]
				if dom_id.len > 0 {
					nid := 'dom:${dom_id}'
					if nid !in seen_nodes {
						seen_nodes[nid] = true
						nodes << model.GraphNode{
							id:          nid
							kind:        model.node_kind_ui_dom
							name:        dom_id
							module_name: 'web'
							file:        rel_path
							line:        line_no
						}
					}
					ek := '${file_id}|${model.edge_kind_contains}|${nid}'
					if ek !in seen_edges {
						seen_edges[ek] = true
						edges << model.GraphEdge{
							from:       file_id
							to:         nid
							kind:       model.edge_kind_contains
							confidence: model.conf_extracted
							file:       rel_path
							line:       line_no
						}
					}
				}
				pos = end + 1
			}
		} else {
			trimmed := raw_line.trim_space()
			if trimmed.starts_with('function ') || trimmed.starts_with('async function ') {
				after := trimmed.all_after('function ').all_before('(').trim_space()
				if after.len > 0 {
					hid := 'ui_fn:${after}'
					cur_fn = hid
					if hid !in seen_nodes {
						seen_nodes[hid] = true
						nodes << model.GraphNode{
							id:          hid
							kind:        model.node_kind_ui_handler
							name:        after
							module_name: 'web'
							file:        rel_path
							line:        line_no
						}
					}
					ek := '${file_id}|${model.edge_kind_contains}|${hid}'
					if ek !in seen_edges {
						seen_edges[ek] = true
						edges << model.GraphEdge{
							from:       file_id
							to:         hid
							kind:       model.edge_kind_contains
							confidence: model.conf_extracted
							file:       rel_path
							line:       line_no
						}
					}
				}
			}
			// Bind getElementById('...') / el('...') references to dom:<id>.
			for marker in ["getElementById('", 'getElementById("', "el('", 'el("'] {
				q := marker[marker.len - 1]
				is_short_el := marker.starts_with('el(')
				mut pos := 0
				for {
					hit := raw_line.index_after(marker, pos) or { break }
					if is_short_el && hit > 0 {
						prev := raw_line[hit - 1]
						if prev.is_letter() || prev.is_digit() || prev == `_` || prev == `$` {
							pos = hit + marker.len
							continue
						}
					}
					start := hit + marker.len
					end := raw_line.index_after(q.ascii_str(), start) or { break }
					dom_id := raw_line[start..end]
					if dom_id.len > 0 && !dom_id.contains('\${') {
						ek := '${cur_fn}|${model.edge_kind_reads_field}|dom:${dom_id}'
						if ek !in seen_edges {
							seen_edges[ek] = true
							edges << model.GraphEdge{
								from:       cur_fn
								to:         'dom:${dom_id}'
								kind:       model.edge_kind_reads_field
								confidence: model.conf_extracted
								file:       rel_path
								line:       line_no
							}
						}
					}
					pos = end + 1
				}
			}
			// Bind fetch('/v1/...' | '/api/...' | '/admin...' | '/sdapi/...' | `/...`) calls to route:<path>.
			for q in ["'", '"', '`'] {
				for prefix in ['/v1/', '/api/', '/admin', '/sdapi/', '/health'] {
					needle := '${q}${prefix}'
					mut pos := 0
					for {
						hit := raw_line.index_after(needle, pos) or { break }
						start := hit + 1
						end := raw_line.index_after(q, start) or { break }
						route := raw_line[start..end].all_before('?').all_before('\${')
						if is_http_route_literal(route) {
							ek := '${cur_fn}|${model.edge_kind_calls}|route:${route}'
							if ek !in seen_edges {
								seen_edges[ek] = true
								edges << model.GraphEdge{
									from:       cur_fn
									to:         'route:${route}'
									kind:       model.edge_kind_calls
									confidence: model.conf_extracted
									file:       rel_path
									line:       line_no
								}
							}
						}
						pos = end + 1
					}
				}
			}
		}
	}
	return model.FileGraph{
		path:        rel_path
		sha256:      file_sha
		module_name: 'web'
		is_test:     false
		parse_ok:    true
		nodes:       nodes
		edges:       edges
	}
}
