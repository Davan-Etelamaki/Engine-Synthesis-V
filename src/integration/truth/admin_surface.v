module truth

import config
import json2
import kv.core
import net.http as nhttp
import server.http as server_http

// verify_admin_surface_conformance pins the day-1 management plane: GET /admin serves
// the console shell unauthenticated (static, no engine data), GET /admin/app.js serves
// the compiled client bundle, every knob/loop/benchmark/reallocate data endpoint stays
// Bearer-guarded, an invalid knob value answers 400 carrying the machine-usable reason
// and param the console renders inline beside the offending knob, a valid knob write is
// hot-applied and observable via GET without any restart, transactional rollback leaves
// state untouched on error, and the descriptor table is bidirectionally complete.
pub fn verify_admin_surface_conformance() ConformanceResult {
	mut cs := config.new_config_store(config.RuntimeConfig{})
	mut pt := core.new_page_table(16, 256, true, true)
	mut h := server_http.new_handler(mut cs, mut pt, server_http.ServerOptions{
		api_key:    'secret-k'
		cache_mode: 'NVFP4'
		infer_fn:   mock_infer_fn
	})
	defer {
		if h.owner != unsafe { nil } {
			h.owner.stop()
		}
	}
	auth_hdr := nhttp.new_header(key: .authorization, value: 'Bearer secret-k')

	// Page + bundle open; non-GET on the static routes rejected with 405.
	r_page := h.handle(nhttp.Request{ method: .get, url: '/admin' })
	r_js := h.handle(nhttp.Request{ method: .get, url: '/admin/app.js' })
	r_knobs_js := h.handle(nhttp.Request{ method: .get, url: '/admin/assets/js/tabs/settings-knobs.js' })
	r_page_post := h.handle(nhttp.Request{ method: .post, url: '/admin', header: auth_hdr, data: '{}' })
	r_js_post := h.handle(nhttp.Request{ method: .post, url: '/admin/app.js', header: auth_hdr, data: '{}' })

	// Data endpoints stay guarded; snapshot readable with the key.
	r_knobs_unauth := h.handle(nhttp.Request{ method: .get, url: '/admin/knobs' })
	r_knobs_get := h.handle(nhttp.Request{ method: .get, url: '/admin/knobs', header: auth_hdr })

	// Hot effect: a valid write must be observable on the next GET (no restart).
	r_knobs_set := h.handle(nhttp.Request{
		method: .post
		url:    '/admin/knobs'
		header: auth_hdr
		data:   '{"chunk_size":999}'
	})
	r_knobs_rb := h.handle(nhttp.Request{ method: .get, url: '/admin/knobs', header: auth_hdr })

	// Transactional rollback: a mixed valid+invalid batch must fail 400 and leave
	// chunk_size (999) and epoch untouched.
	epoch_before_rb := cs.snapshot().epoch
	r_rollback := h.handle(nhttp.Request{
		method: .post
		url:    '/admin/knobs'
		header: auth_hdr
		data:   '{"chunk_size":2048,"moe_conf_thresh":9.9}'
	})
	snap_after_rb := cs.snapshot()
	rollback_ok := r_rollback.status_code == 400 && snap_after_rb.chunk_size == 999
		&& snap_after_rb.epoch == epoch_before_rb

	// Invalid values on isolated handler instance h2 so partial state can never mask assertions.
	mut cs2 := config.new_config_store(config.RuntimeConfig{})
	mut pt2 := core.new_page_table(16, 256, true, true)
	mut h2 := server_http.new_handler(mut cs2, mut pt2, server_http.ServerOptions{
		api_key:    'secret-k'
		cache_mode: 'NVFP4'
		infer_fn:   mock_infer_fn
	})
	defer {
		if h2.owner != unsafe { nil } {
			h2.owner.stop()
		}
	}
	r_bad_int := h2.handle(nhttp.Request{
		method: .post
		url:    '/admin/knobs'
		header: auth_hdr
		data:   '{"chunk_size":"banana"}'
	})
	r_bad_float := h2.handle(nhttp.Request{
		method: .post
		url:    '/admin/knobs'
		header: auth_hdr
		data:   '{"moe_conf_thresh":"not_a_float"}'
	})

	// Console/esctl loop-count, benchmark, and reallocate contracts.
	r_lc_post := h.handle(nhttp.Request{
		method: .post
		url:    '/admin/loop_count'
		header: auth_hdr
		data:   '{"loop_count":3}'
	})
	r_lc_get := h.handle(nhttp.Request{ method: .get, url: '/admin/loop_count', header: auth_hdr })
	r_bench := h.handle(nhttp.Request{ method: .get, url: '/admin/benchmark', header: auth_hdr })
	r_realloc := h.handle(nhttp.Request{
		method: .post
		url:    '/admin/reallocate'
		header: auth_hdr
		data:   '{"max_batch_size":4,"max_seq_len":32768,"total_kv_tokens":131072,"vram_reserve_gib":4.5}'
	})

	// ---- Truly bidirectional descriptor-table contract via json2.decode ----
	root_any := json2.decode[json2.Any](r_knobs_get.body) or { json2.Any(map[string]json2.Any{}) }
	root_map := root_any.as_map()
	has_ds := 'descriptors' in root_map
	ds_map := if has_ds { (root_map['descriptors'] or { json2.Any(map[string]json2.Any{}) }).as_map() } else { map[string]json2.Any{} }

	mut ds_missing := ''
	for nm in config.knob_names_sorted() {
		if nm !in ds_map {
			ds_missing += '${nm} '
		}
	}
	mut flat_missing := ''
	for nm, dv in ds_map {
		dm := dv.as_map()
		wo := (dm['write_only'] or { json2.Any(false) }).bool()
		if wo {
			if nm in root_map {
				flat_missing += 'leaked:${nm} '
			}
		} else {
			if nm !in root_map {
				flat_missing += '${nm} '
			}
		}
	}
	mut flat_orphans := ''
	for key, _ in root_map {
		if key == 'descriptors' {
			continue
		}
		mut is_meta := false
		for m in config.admin_snapshot_meta_names {
			if m == key {
				is_meta = true
			}
		}
		if !is_meta && key !in ds_map {
			flat_orphans += '${key} '
		}
	}

	// Boundary pairing with real samples against h2.
	r_lt_min := h2.handle(nhttp.Request{
		method: .post
		url:    '/admin/knobs'
		header: auth_hdr
		data:   '{"chunk_size":63}'
	})
	r_over := h2.handle(nhttp.Request{
		method: .post
		url:    '/admin/knobs'
		header: auth_hdr
		data:   '{"moe_conf_thresh":1.01}'
	})
	live_msl := (root_map['max_seq_len'] or { json2.Any(-1) }).int()
	r_coupled := h2.handle(nhttp.Request{
		method: .post
		url:    '/admin/knobs'
		header: auth_hdr
		data:   '{"chunk_size":${live_msl + 1}}'
	})
	r_unknown := h2.handle(nhttp.Request{
		method: .post
		url:    '/admin/knobs'
		header: auth_hdr
		data:   '{"bogus_knob":1}'
	})
	r_bool := h2.handle(nhttp.Request{
		method: .post
		url:    '/admin/knobs'
		header: auth_hdr
		data:   '{"gdn_staged":"banana"}'
	})
	r_sname := h2.handle(nhttp.Request{
		method: .post
		url:    '/admin/knobs'
		header: auth_hdr
		data:   '{"served_name":"   "}'
	})

	ds_body := r_knobs_get.body
	ds_region := if ds_body.contains('"descriptors":') { ds_body.all_after('"descriptors":') } else { '' }
	json_schema := config.config_json_schema()
	schema_ok := json_schema.contains('https://json-schema.org/draft/2020-12/schema')
		&& json_schema.contains('"additionalProperties":false')
		&& json_schema.contains('"api_key":{"type":"string","x-hot":true,"writeOnly":true}')
		&& json_schema.contains('"served_name":{"type":"string"')

	ok := r_page.status_code == 200 && r_page.body.contains('<title>ESV Console</title>')
		&& schema_ok
		&& r_page.body.contains('/admin/assets/js/core/boot.js')
		&& r_js.status_code == 200
		&& r_knobs_js.status_code == 200 && r_knobs_js.body.contains('applyKnobs')
		&& r_knobs_js.body.contains('descriptors') && r_knobs_js.body.contains('/admin/reallocate')
		&& r_page_post.status_code == 405 && r_page_post.body.contains('method_not_allowed')
		&& r_js_post.status_code == 405 && r_js_post.body.contains('method_not_allowed')
		&& r_knobs_unauth.status_code == 401
		&& r_knobs_get.status_code == 200 && r_knobs_get.body.contains('"chunk_size":')
		&& r_knobs_set.status_code == 200 && r_knobs_set.body.contains('"ok":true')
		&& r_knobs_rb.body.contains('"chunk_size":999')
		&& rollback_ok
		&& r_bad_int.status_code == 400 && r_bad_int.body.contains('"param":"chunk_size"')
		&& r_bad_int.body.contains('"reason":"parse"') && r_bad_int.body.contains('invalid_knob')
		&& r_bad_float.status_code == 400 && r_bad_float.body.contains('"param":"moe_conf_thresh"')
		&& r_bad_float.body.contains('"reason":"parse"') && r_bad_float.body.contains('invalid_knob')
		&& r_lc_post.status_code == 200
		&& r_lc_get.body.contains('"loop_passes":3')
		&& r_bench.status_code == 200 && r_bench.body.contains('"radix_prefix_hits":')
		&& r_bench.body.contains('"stages":')
		&& r_realloc.status_code == 200 && r_realloc.body.contains('"ok":true')
		&& r_realloc.body.contains('"effective_kv_tokens":131072')
		&& has_ds && ds_body.contains('"descriptors":{"api_key":{"type":"string"')
		&& ds_region.contains('"api_key":{"type":"string"') && ds_region.contains('"write_only":true')
		&& !('api_key' in root_map)
		&& 'epoch' in root_map
		&& ds_missing == '' && flat_missing == '' && flat_orphans == ''
		&& ds_region.contains('"chunk_size":{"type":"int","unit":"tokens","min":64,"max":393216,"step":1,"hot":true,"max_ref":"max_seq_len"')
		&& ds_region.contains('"port":{"type":"int","min":1,"max":65535,"step":1,"hot":false')
		&& ds_region.contains('"total_kv_tokens":{"type":"int","unit":"tokens","min":0,')
		&& ds_region.contains('"dual_stream_dma":{"type":"bool","hot":true')
		&& !ds_region.contains('"dual_stream_dma":{"type":"bool","unit"')
		&& ds_region.contains('"graph_buckets":{"type":"list_int"')
		&& ds_region.contains('"off_values":["","0","off","false","no"]')
		&& ds_region.contains('"moe_conf_thresh":{"type":"float"')
		&& r_lt_min.status_code == 400 && r_lt_min.body.contains('"code":"invalid_knob"')
		&& r_lt_min.body.contains('"param":"chunk_size"') && r_lt_min.body.contains('"min":64')
		&& r_over.status_code == 400 && r_over.body.contains('"param":"moe_conf_thresh"')
		&& r_over.body.contains('"max":1')
		&& live_msl > 0 && r_coupled.status_code == 400
		&& r_coupled.body.contains('"param":"chunk_size"') && r_coupled.body.contains('"max":${live_msl}')
		&& r_unknown.status_code == 400 && r_unknown.body.contains('unknown knob: bogus_knob')
		&& r_unknown.body.contains('"valid_knobs":[') && r_unknown.body.contains('"chunk_size"')
		&& r_lt_min.body.contains('"reason":"range"') && r_unknown.body.contains('"reason":"unknown_knob"')
		&& r_bool.status_code == 400 && r_bool.body.contains('"param":"gdn_staged"')
		&& r_bool.body.contains('"reason":"parse"') && r_bool.body.contains('"enum_values":["true","false"]')
		&& r_sname.status_code == 400 && r_sname.body.contains('"param":"served_name"')
		&& r_sname.body.contains('"reason":"not_empty"')

	return ConformanceResult{
		vector_name: 'admin_surface_pages_knobs_hotapply'
		passed:      ok
		max_abs_err: if ok { 0.0 } else { 1.0 }
		detail:      'page=${r_page.status_code} js=${r_js.status_code} knobs_js=${r_knobs_js.status_code}(ds=${r_knobs_js.body.contains('descriptors')}) p405=${r_page_post.status_code}/${r_js_post.status_code} unauth=${r_knobs_unauth.status_code} hot999=${r_knobs_rb.body.contains('"chunk_size":999')} rb=${rollback_ok} bad_i=${r_bad_int.status_code} bad_f=${r_bad_float.status_code} bench=${r_bench.status_code} realloc=${r_realloc.status_code} ds=${has_ds} ds_miss=${ds_missing} flat_miss=${flat_missing} flat_orph=${flat_orphans}'
	}
}
