module checks

import model
import time
import v.flat

pub fn is_readonly_catalog_handler(fn_name string, rel_path string) bool {
	if !rel_path.starts_with('src/server/') {
		return false
	}
	return fn_name in ['handle_health', 'handle_models', 'handle_image_models', 'handle_image_catalog',
		'handle_image_preprocessors', 'handle_image_loras', 'handle_tokenize', 'handle_prompt_assist',
		'handle_metrics', 'handle_admin_catalog', 'handle_sdapi_models', 'handle_sdapi_loras',
		'handle_sdapi_samplers', 'handle_sdapi_schedulers', 'handle_sdapi_upscalers',
		'handle_sdapi_options_get', 'handle_sdapi_progress', 'handle_sdapi_memory',
		'handle_sdapi_cmd_flags', 'handle_sdapi_extra_networks']
		|| (fn_name.starts_with('handle_')
			&& (fn_name.contains('catalog') || fn_name.contains('metadata')
				|| fn_name.contains('preprocessors') || fn_name.contains('tokenize')))
}

// check_lock_in_readonly_call flags mu.@lock() / mu.@rlock() / .lock() in read-only HTTP routes.
pub fn (mut ctx CheckCtx) check_lock_in_readonly_call(call_node &flat.Node) {
	if !is_readonly_catalog_handler(ctx.current_fn_name, ctx.rel_path) {
		return
	}
	t0 := time.sys_mono_now()
	cname := extract_callee_short_name(ctx.ast, call_node)
	if cname in ['lock', 'rlock', '@lock', '@rlock'] {
		ctx.diagnostics << model.CheckDiagnostic{
			check_id: check_lock_in_readonly_route
			severity: 'error'
			category: 'flow'
			file:     ctx.rel_path
			line:     ctx.line_of(call_node.pos)
			fn_id:    ctx.current_fn_id
			message:  'mutex `${cname}()` inside read-only HTTP handler `${ctx.current_fn_name}`'
		}
	}
	ctx.check_timings[check_lock_in_readonly_route] += (time.sys_mono_now() - t0) / 1000
}

fn is_request_or_config_struct(name string) bool {
	if model.is_tracked_config_struct(name) {
		return true
	}
	return name.ends_with('Req') || name.ends_with('Request') || name.ends_with('Params')
		|| name.ends_with('Payload') || name.ends_with('Body') || name.ends_with('Options')
}

// run_flow_checks executes cross-boundary dataflow & contract checks over the full GraphIndex.
pub fn run_flow_checks(g model.SolutionGraph, idx &model.GraphIndex, mut reg CheckRegistry, orphans_fn fn (&model.GraphIndex) []model.InvariantViolation) []model.CheckDiagnostic {
	mut out := []model.CheckDiagnostic{}

	// 1. http-param-dead-end: fields on *Req/*Request/*Params/*Payload/*Body/*Options/RuntimeConfig
	//    written in parsers/handlers with 0 downstream non-test, non-parser readers.
	if reg.is_check_enabled(check_http_param_dead_end) {
		t0 := time.sys_mono_now()
		for id, node in idx.nodes {
			if node.kind != model.node_kind_field || node.is_test {
				continue
			}
			if !is_request_or_config_struct(node.receiver) {
				continue
			}
			mut written_in_parser := false
			mut read_in_exec := false
			for e in idx.in_edges[id] {
				src := idx.nodes[e.from] or { continue }
				if src.is_test {
					continue
				}
				if e.kind == model.edge_kind_knob_desc
					|| (e.kind == model.edge_kind_writes_field
						&& (model.is_parser_or_knob_fn(src) || src.file.starts_with('src/server/'))) {
					written_in_parser = true
				}
				if e.kind == model.edge_kind_reads_field && !model.is_parser_or_knob_fn(src) {
					read_in_exec = true
				}
			}
			if written_in_parser && !read_in_exec {
				out << model.CheckDiagnostic{
					check_id: check_http_param_dead_end
					severity: 'error'
					category: 'flow'
					file:     node.file
					line:     node.line
					fn_id:    id
					message:  'field `${node.receiver}.${node.name}` written in parser/server with 0 downstream readers'
				}
			}
		}
		reg.add_timing(check_http_param_dead_end, (time.sys_mono_now() - t0) / 1000)
	}

	// 2. ui-server-key-mismatch: DOM IDs referenced in web/admin.js missing from web/admin.html,
	//    and API routes fetched in web/admin.js missing from src/server/ route handlers.
	if reg.is_check_enabled(check_ui_server_mismatch) {
		t0 := time.sys_mono_now()
		mut html_doms := map[string]bool{}
		mut server_routes := map[string]bool{}
		for id, n in idx.nodes {
			if n.kind == model.node_kind_ui_dom {
				html_doms[id] = true
			} else if n.kind == model.node_kind_http_route {
				server_routes[id] = true
			}
		}
		if js_fg := g.files['web/admin.js'] {
			if html_doms.len > 0 {
				for e in js_fg.edges {
					if e.to.starts_with('dom:') && e.to !in html_doms {
						out << model.CheckDiagnostic{
							check_id: check_ui_server_mismatch
							severity: 'error'
							category: 'flow'
							file:     js_fg.path
							line:     e.line
							fn_id:    e.from
							message:  'UI JS references missing HTML DOM id `${e.to['dom:'.len..]}`'
						}
					} else if e.to.starts_with('route:') && server_routes.len > 0
						&& e.to !in server_routes {
						// Allow prefix-matched dynamic routes (e.g. /v1/models/<id>).
						rpath := e.to['route:'.len..]
						mut prefix_ok := false
						for sr, _ in server_routes {
							sp := sr['route:'.len..]
							if (sp.ends_with('/') && rpath.starts_with(sp))
								|| (rpath.ends_with('/') && sp.starts_with(rpath))
								|| rpath.starts_with(sp + '/')
								|| sp.starts_with(rpath + '/') {
								prefix_ok = true
								break
							}
						}
						if !prefix_ok {
							out << model.CheckDiagnostic{
								check_id: check_ui_server_mismatch
								severity: 'error'
								category: 'flow'
								file:     js_fg.path
								line:     e.line
								fn_id:    e.from
								message:  'UI JS fetches route `${rpath}` with no matching server handler'
							}
						}
					}
				}
			}
		}
		reg.add_timing(check_ui_server_mismatch, (time.sys_mono_now() - t0) / 1000)
	}

	// 3. cuda-ffi-elf-mismatch: C.es_* kernels referenced in src/ absent from BOTH libes_kernels.so AND CPU C defs.
	if reg.is_check_enabled(check_cuda_ffi_elf_mismatch)
		&& (g.elf_kernels.len > 0 || g.cpu_c_symbols.len > 0) {
		t0 := time.sys_mono_now()
		for id, n in idx.nodes {
			if n.kind == model.node_kind_cuda_kernel && !n.elf_verified {
				out << model.CheckDiagnostic{
					check_id: check_cuda_ffi_elf_mismatch
					severity: 'error'
					category: 'flow'
					file:     n.file
					line:     n.line
					fn_id:    id
					message:  'C/CUDA FFI symbol `${n.name}` not found in libes_kernels.so or CPU C definitions'
				}
			}
		}
		reg.add_timing(check_cuda_ffi_elf_mismatch, (time.sys_mono_now() - t0) / 1000)
	}

	// 4. orphan-pub-fn & orphan-private-fn: ALL non-test fn/method under src/ with 0 incoming non-test call edges.
	if reg.is_check_enabled(check_orphan_pub_fn) || reg.is_check_enabled(check_orphan_private_fn) {
		t0 := time.sys_mono_now()
		if !isnil(orphans_fn) {
			for o in orphans_fn(idx) {
				cid := if o.kind == 'orphan_private_fn' {
					check_orphan_private_fn
				} else {
					check_orphan_pub_fn
				}
				if !reg.is_check_enabled(cid) {
					continue
				}
				out << model.CheckDiagnostic{
					check_id: cid
					severity: 'error'
					category: 'flow'
					file:     o.file
					line:     o.line
					fn_id:    o.node_id
					message:  o.detail
				}
			}
		}
		elapsed_us := (time.sys_mono_now() - t0) / 1000
		if reg.is_check_enabled(check_orphan_pub_fn) {
			reg.add_timing(check_orphan_pub_fn, elapsed_us)
		}
		if reg.is_check_enabled(check_orphan_private_fn) {
			reg.add_timing(check_orphan_private_fn, elapsed_us)
		}
	}

	return out
}
