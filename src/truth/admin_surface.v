module truth

import config
import kv
import net.http
import strconv
import server

// verify_admin_surface_conformance pins the day-1 management plane: GET /admin serves
// the console shell unauthenticated (static, no engine data), GET /admin/app.js serves
// the compiled client bundle, every knob/loop data endpoint stays Bearer-guarded,
// an invalid knob value answers 400 carrying the machine-usable reason the console
// renders inline beside the offending knob, a valid knob write is hot-applied and
// observable via GET without any restart, and the loop_count contract used by the
// console and esctl behaves.
pub fn verify_admin_surface_conformance() ConformanceResult {
	mut cs := config.new_config_store(config.RuntimeConfig{})
	mut pt := kv.new_page_table(16, 256, true, true)
	mut h := server.new_handler(mut cs, mut pt, server.ServerOptions{
		api_key:    'secret-k'
		cache_mode: 'NVFP4'
		infer_fn:   mock_infer_fn
	})
	auth_hdr := http.new_header(key: .authorization, value: 'Bearer secret-k')

	// Page + bundle open; non-GET on the static routes rejected.
	r_page := h.handle(http.Request{ method: .get, url: '/admin' })
	r_js := h.handle(http.Request{ method: .get, url: '/admin/app.js' })
	r_page_post := h.handle(http.Request{ method: .post, url: '/admin', header: auth_hdr, data: '{}' })

	// Data endpoints stay guarded; snapshot readable with the key.
	r_knobs_unauth := h.handle(http.Request{ method: .get, url: '/admin/knobs' })
	r_knobs_get := h.handle(http.Request{ method: .get, url: '/admin/knobs', header: auth_hdr })

	// Hot effect: a valid write must be observable on the next GET (no restart).
	r_knobs_set := h.handle(http.Request{
		method: .post
		url:    '/admin/knobs'
		header: auth_hdr
		data:   '{"chunk_size":999}'
	})
	r_knobs_rb := h.handle(http.Request{ method: .get, url: '/admin/knobs', header: auth_hdr })

	// Invalid value: 400 with reason text on its own handler instance, so ordering of
	// partial application can never mask the asserted body.
	mut cs2 := config.new_config_store(config.RuntimeConfig{})
	mut pt2 := kv.new_page_table(16, 256, true, true)
	mut h2 := server.new_handler(mut cs2, mut pt2, server.ServerOptions{
		api_key:    'secret-k'
		cache_mode: 'NVFP4'
		infer_fn:   mock_infer_fn
	})
	r_bad := h2.handle(http.Request{
		method: .post
		url:    '/admin/knobs'
		header: auth_hdr
		data:   '{"chunk_size":"banana"}'
	})

	// Console/esctl loop-count contract.
	r_lc_post := h.handle(http.Request{
		method: .post
		url:    '/admin/loop_count'
		header: auth_hdr
		data:   '{"loop_count":3}'
	})
	r_lc_get := h.handle(http.Request{ method: .get, url: '/admin/loop_count', header: auth_hdr })

	// ---- Descriptor-table contract (task:77f5b870; rubric message:cf7b3af3 +
	// message:7c7da2fb). The table rides GET /admin/knobs under "descriptors",
	// appended AFTER the unchanged flat/meta prefix (wire-shape regression:
	// pre-existing readers must ignore it cleanly). Every boundary sample below
	// is REJECTED, so h2's config stays pristine and partial application can
	// never mask an assertion.
	ds_body := r_knobs_get.body
	has_ds := ds_body.contains(',"descriptors":{')
	flat_prefix := if has_ds { ds_body.all_before(',"descriptors":') } else { ds_body }
	ds_region := if has_ds { ds_body.all_after('"descriptors":') } else { '' }

	// (i) Bidirectional completeness derived from the payloads, not from prose:
	// every registered knob name has a row, and every flat value key is a
	// descriptor row or a sanctioned meta key (epoch, graph_buckets_empty).
	mut ds_missing := ''
	for nm in config.knob_names_sorted() {
		if !ds_region.contains('"${nm}":{') {
			ds_missing += '${nm} '
		}
	}
	mut flat_orphans := ''
	for tok in flat_prefix.split(',') {
		if !tok.contains('"') {
			continue
		}
		key := tok.all_after('"').all_before('"')
		if key.len == 0 {
			continue
		}
		mut is_meta := false
		for m in config.admin_snapshot_meta_names {
			if m == key {
				is_meta = true
			}
		}
		if !is_meta && !ds_region.contains('"${key}":{') {
			flat_orphans += '${key} '
		}
	}

	// (ii) Boundary pairing with real samples: int at min-1, float just over its
	// bound, one COUPLED sample taking live max_seq_len from this same GET, and
	// the unknown-knob row (descriptor table is the single source of the valid
	// list). All must answer 400 with the structured invalid_knob envelope.
	r_lt_min := h2.handle(http.Request{
		method: .post
		url:    '/admin/knobs'
		header: auth_hdr
		data:   '{"chunk_size":63}'
	})
	r_over := h2.handle(http.Request{
		method: .post
		url:    '/admin/knobs'
		header: auth_hdr
		data:   '{"moe_conf_thresh":1.01}'
	})
	msl_parts := ds_body.split('"max_seq_len":')
	mut msl_end := 0
	msl_tail := if msl_parts.len >= 2 { msl_parts[1] } else { '' }
	for i, b in msl_tail.bytes() {
		if b < u8(48) || b > u8(57) {
			break
		}
		msl_end = i + 1
	}
	live_msl := strconv.atoi(msl_tail[0..msl_end]) or { -1 }
	r_coupled := h2.handle(http.Request{
		method: .post
		url:    '/admin/knobs'
		header: auth_hdr
		data:   '{"chunk_size":${live_msl + 1}}'
	})
	r_unknown := h2.handle(http.Request{
		method: .post
		url:    '/admin/knobs'
		header: auth_hdr
		data:   '{"bogus_knob":1}'
	})
	r_bool := h2.handle(http.Request{
		method: .post
		url:    '/admin/knobs'
		header: auth_hdr
		data:   '{"gdn_staged":"banana"}'
	})
	r_sname := h2.handle(http.Request{
		method: .post
		url:    '/admin/knobs'
		header: auth_hdr
		data:   '{"served_name":"   "}'
	})

	ok := r_page.status_code == 200 && r_page.body.contains('<title>ESV Console</title>')
		&& r_page.body.contains('/admin/app.js')
		&& r_js.status_code == 200 && r_js.body.contains('applyKnobs')
		&& r_page_post.status_code == 400 && r_page_post.body.contains('method_not_allowed')
		&& r_knobs_unauth.status_code == 401
		&& r_knobs_get.status_code == 200 && r_knobs_get.body.contains('"chunk_size":')
		&& r_knobs_set.status_code == 200 && r_knobs_set.body.contains('"ok":true')
		&& r_knobs_rb.body.contains('"chunk_size":999')
		&& r_bad.status_code == 400 && r_bad.body.contains('invalid integer for chunk_size')
		&& r_bad.body.contains('invalid_knob')
		&& r_lc_post.status_code == 200
		&& r_lc_get.body.contains('"loop_passes":3')
		// Descriptor table: present, deterministic leading row, api_key write-only
		// (row present, value never echoed in the flat prefix), meta keys stay flat.
		&& has_ds && ds_body.contains('"descriptors":{"api_key":{"type":"string"')
		&& ds_region.contains('"api_key":{"type":"string"') && ds_region.contains('"write_only":true')
		&& !flat_prefix.contains('"api_key":')
		&& flat_prefix.contains('"epoch":')
		&& ds_missing == '' && flat_orphans == ''
		// Schema spot-checks: unit-bearing int + coupled max_ref, hot=false row,
		// list_int + off_values, bool row carries no unit and no numeric bounds.
		&& ds_region.contains('"chunk_size":{"type":"int","unit":"tokens","min":64,"max":393216,"step":1,"hot":true,"max_ref":"max_seq_len"')
		&& ds_region.contains('"port":{"type":"int","min":1,"max":65535,"step":1,"hot":false')
		&& ds_region.contains('"dual_stream_dma":{"type":"bool","hot":true')
		&& !ds_region.contains('"dual_stream_dma":{"type":"bool","unit"')
		&& ds_region.contains('"graph_buckets":{"type":"list_int"')
		&& ds_region.contains('"off_values":["","0","off","false","no"]')
		&& ds_region.contains('"moe_conf_thresh":{"type":"float"')
		// Real-sample boundary pairing: each 400 carries the structured envelope
		// (code, param, live constraint) naming the violated bound.
		&& r_lt_min.status_code == 400 && r_lt_min.body.contains('"code":"invalid_knob"')
		&& r_lt_min.body.contains('"param":"chunk_size"') && r_lt_min.body.contains('"min":64')
		&& r_over.status_code == 400 && r_over.body.contains('"param":"moe_conf_thresh"')
		&& r_over.body.contains('"max":1')
		&& live_msl > 0 && r_coupled.status_code == 400
		&& r_coupled.body.contains('"param":"chunk_size"') && r_coupled.body.contains('"max":${live_msl}')
		&& r_unknown.status_code == 400 && r_unknown.body.contains('unknown knob: bogus_knob')
		&& r_unknown.body.contains('"valid_knobs":[') && r_unknown.body.contains('"chunk_size"')
		&& r_lt_min.body.contains('"reason":"range"') && r_unknown.body.contains('"reason":"unknown_knob"')
		// Parse rejects are attributed too (FE-A follow-up 1): bool parse and
		// not-empty violations carry param + fine-grained reason, and the
		// graded subclass rides the envelope as `reason` (follow-up 2).
		&& r_bool.status_code == 400 && r_bool.body.contains('"param":"gdn_staged"')
		&& r_bool.body.contains('"reason":"parse"') && r_bool.body.contains('"enum_values":["true","false"]')
		&& r_sname.status_code == 400 && r_sname.body.contains('"param":"served_name"')
		&& r_sname.body.contains('"reason":"not_empty"')

	return ConformanceResult{
		vector_name: 'admin_surface_pages_knobs_hotapply'
		passed:      ok
		max_abs_err: if ok { 0.0 } else { 1.0 }
		detail:      'page=${r_page.status_code} js=${r_js.status_code} unauth=${r_knobs_unauth.status_code} hot999=${r_knobs_rb.body.contains('"chunk_size":999')} bad400=${r_bad.status_code} lc3=${r_lc_get.body.contains('"loop_passes":3')} ds=${has_ds} ds_miss=${ds_missing} flat_orph=${flat_orphans} lt400=${r_lt_min.status_code} over400=${r_over.status_code} coup400=${r_coupled.status_code}(msl=${live_msl}) unk400=${r_unknown.status_code} bool400=${r_bool.status_code}(pr=${r_bool.body.contains('"reason":"parse"')}) sname400=${r_sname.status_code}(nr=${r_sname.body.contains('"reason":"not_empty"')})'
	}
}
