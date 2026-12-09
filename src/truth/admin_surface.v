module truth

import config
import kv
import net.http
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

	return ConformanceResult{
		vector_name: 'admin_surface_pages_knobs_hotapply'
		passed:      ok
		max_abs_err: if ok { 0.0 } else { 1.0 }
		detail:      'page=${r_page.status_code} js=${r_js.status_code} unauth=${r_knobs_unauth.status_code} hot999=${r_knobs_rb.body.contains('"chunk_size":999')} bad400=${r_bad.status_code} lc3=${r_lc_get.body.contains('"loop_passes":3')}'
	}
}
