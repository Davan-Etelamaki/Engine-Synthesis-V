module infra

import net.http
import tokenizer

// Runtime integration route dispatcher wired from Handler.try_handle_p3_route.
pub fn (mut infra_st ServerInfraState) try_handle_runtime_integration_route(req http.Request, path string, query map[string]string) ?http.Response {
	match path {
		'/v1/runtime/multimodal' {
			return infra_st.handle_runtime_multimodal(req)
		}
		'/v1/runtime/tokenizer' {
			return infra_st.handle_runtime_tokenizer(req)
		}
		'/v1/runtime/cognition' {
			return infra_st.handle_runtime_cognition(req)
		}
		'/v1/runtime/cognition/parser-splade' {
			return infra_st.handle_runtime_parser_splade(req)
		}
		'/v1/runtime/kv' {
			return infra_st.handle_runtime_kv(req)
		}
		'/v1/runtime/storage' {
			return infra_st.handle_runtime_storage(req)
		}
		'/v1/runtime/observability' {
			return infra_st.handle_runtime_observability(req, query)
		}
		'/v1/runtime/stream-draft' {
			return infra_st.handle_runtime_stream_draft(req)
		}
		'/v1/runtime/scheduler' {
			return infra_st.handle_runtime_scheduler(req)
		}
		else {
			return none
		}
	}
}

fn (mut infra_st ServerInfraState) handle_runtime_multimodal(req http.Request) http.Response {
	if req.method != .post && req.method != .get {
		return err_resp(.method_not_allowed, 'GET or POST required', 'method_not_allowed')
	}
	if req.method == .post && req.data.trim_space().len > 0 {
		_ = decode_json_object(req.data) or {
			return err_resp(.bad_request, 'Invalid JSON body', 'invalid_json')
		}
	}
	mm_snap := if infra_st.multimodal_snapshot_fn != unsafe { nil } {
		infra_st.multimodal_snapshot_fn()
	} else {
		InfraMultimodalSnapshot{}
	}
	if !mm_snap.vision_attached {
		return err_resp(.service_unavailable, 'runtime multimodal state is unavailable',
			'unsupported_operation')
	}
	return json_resp(.ok, '{"model_attached":${mm_snap.model_attached},"vision_attached":${mm_snap.vision_attached},"mm_enabled":${mm_snap.mm_enabled},"mm_cache_mb":${mm_snap.mm_cache_mb},"mm_used_bytes":${mm_snap.mm_used_bytes},"cached_images":${mm_snap.cached_images},"cached_embeds":${mm_snap.cached_embeds},"cached_videos":${mm_snap.cached_videos},"ve_entries":${mm_snap.ve_entries},"ve_max_entries":${mm_snap.ve_max_entries},"ve_used_bytes":${mm_snap.ve_used_bytes},"ve_max_bytes":${mm_snap.ve_max_bytes},"ve_hits":${mm_snap.ve_hits},"ve_misses":${mm_snap.ve_misses},"ve_evictions":${mm_snap.ve_evictions},"is_pixtral":${mm_snap.is_pixtral},"patch_size":${mm_snap.patch_size},"max_pixels":${mm_snap.max_pixels},"max_tokens":${mm_snap.max_tokens}}')
}

fn (mut infra_st ServerInfraState) handle_runtime_tokenizer(req http.Request) http.Response {
	if req.method != .post && req.method != .get {
		return err_resp(.method_not_allowed, 'GET or POST required', 'method_not_allowed')
	}
	mut text := ''
	if req.method == .post && req.data.trim_space().len > 0 {
		m := decode_json_object(req.data) or {
			return err_resp(.bad_request, 'Invalid JSON body', 'invalid_json')
		}
		if tv := m['text'] {
			text = tv.str()
		}
	}
	tok_attached := infra_st.tok != none
	vocab_size := infra_st.vocab_strs.len
	if !tok_attached && vocab_size == 0 {
		return err_resp(.service_unavailable, 'runtime tokenizer state is unavailable',
			'unsupported_operation')
	}
	mut seg_ids := []u32{}
	mut decoded := ''
	if tok := infra_st.tok {
		if text.len > 0 {
			segs := [
				tokenizer.EncodeSegment{
					text:          text
					allow_special: false
				},
			]
			seg_ids = tok.encode_segments(segs)
			if seg_ids.len > 0 {
				decoded = tok.decode(seg_ids)
			}
		}
	}
	return json_resp(.ok, '{"tok_attached":${tok_attached},"vocab_size":${vocab_size},"vocab_sig":${infra_st.vocab_sig},"stop_ids_count":${infra_st.stop_ids.len},"segment_tokens":${seg_ids.len},"decoded":${jstr(decoded)}}')
}

fn (mut infra_st ServerInfraState) handle_runtime_cognition(req http.Request) http.Response {
	if req.method != .post && req.method != .get {
		return err_resp(.method_not_allowed, 'GET or POST required', 'method_not_allowed')
	}
	if infra_st.runtime_cognition_fn == unsafe { nil } {
		return err_resp(.service_unavailable, 'runtime cognition handler is unavailable',
			'unsupported_operation')
	}
	return infra_st.runtime_cognition_fn(req)
}

fn (mut infra_st ServerInfraState) handle_runtime_parser_splade(req http.Request) http.Response {
	if req.method != .post && req.method != .get {
		return err_resp(.method_not_allowed, 'GET or POST required', 'method_not_allowed')
	}
	if infra_st.runtime_parser_splade_fn == unsafe { nil } {
		return err_resp(.service_unavailable, 'runtime parser/splade handler is unavailable',
			'unsupported_operation')
	}
	return infra_st.runtime_parser_splade_fn(req)
}

fn (mut infra_st ServerInfraState) handle_runtime_kv(req http.Request) http.Response {
	if req.method != .post && req.method != .get {
		return err_resp(.method_not_allowed, 'GET or POST required', 'method_not_allowed')
	}
	mut session_id := ''
	if req.method == .post && req.data.trim_space().len > 0 {
		m := decode_json_object(req.data) or {
			return err_resp(.bad_request, 'Invalid JSON body', 'invalid_json')
		}
		if sv := m['session_id'] {
			session_id = sv.str()
		}
	}

	kv_snap := if infra_st.kv_snapshot_fn != unsafe { nil } {
		infra_st.kv_snapshot_fn(session_id)
	} else {
		InfraKvSnapshot{}
	}
	sched_snap := if infra_st.sched_snapshot_fn != unsafe { nil } {
		infra_st.sched_snapshot_fn()
	} else {
		InfraSchedSnapshot{}
	}
	pt_attached := kv_snap.pt_attached
	sched_attached := sched_snap.attached
	guest_guard_attached := kv_snap.guest_guard_attached
	if !pt_attached && !sched_attached && !guest_guard_attached {
		return err_resp(.service_unavailable, 'runtime kv state is unavailable',
			'unsupported_operation')
	}

	total_pages := if pt_attached { kv_snap.total_pages } else { 0 }
	free_pages := if pt_attached { kv_snap.free_pages } else { 0 }
	page_size := if pt_attached { kv_snap.page_size } else { 0 }
	ram_prefix_pages := if pt_attached { kv_snap.ram_prefix_pages } else { 0 }
	disk_prefix_pages := if pt_attached { kv_snap.disk_prefix_pages } else { 0 }
	photon_eff := if pt_attached { kv_snap.photon_effective_tokens } else { 0 }
	photon_save := if pt_attached { kv_snap.photon_bandwidth_savings } else { f32(0.0) }
	pinned_ok := if pt_attached { kv_snap.pinned_ok } else { false }
	radix_cached_pages := if sched_attached { sched_snap.metrics.radix_cached_pages } else { 0 }
	radix_prefix_tokens := if sched_attached { sched_snap.radix_prefix_tokens } else { u64(0) }
	active_in_flight_prefixes := if sched_attached { sched_snap.active_in_flight_prefixes } else { 0 }

	return json_resp(.ok, '{"pt_attached":${pt_attached},"sched_attached":${sched_attached},"guest_guard_attached":${guest_guard_attached},"total_pages":${total_pages},"free_pages":${free_pages},"page_size":${page_size},"ram_prefix_pages":${ram_prefix_pages},"disk_prefix_pages":${disk_prefix_pages},"host_kv_resident_pages":${kv_snap.host_kv_resident_pages},"host_kv_stored_pages":${kv_snap.host_kv_stored_pages},"host_kv_used_bytes":${kv_snap.host_kv_used_bytes},"host_kv_max_bytes":${kv_snap.host_kv_max_bytes},"host_kv_hits":${kv_snap.host_kv_hits},"host_kv_misses":${kv_snap.host_kv_misses},"photon_effective_tokens":${photon_eff},"photon_bandwidth_savings":${photon_save:.4f},"pinned_ok":${pinned_ok},"radix_cached_pages":${radix_cached_pages},"radix_prefix_tokens":${radix_prefix_tokens},"active_in_flight_prefixes":${active_in_flight_prefixes}}')
}

fn (mut infra_st ServerInfraState) handle_runtime_storage(req http.Request) http.Response {
	if req.method != .post && req.method != .get {
		return err_resp(.method_not_allowed, 'GET or POST required', 'method_not_allowed')
	}
	if req.method == .post && req.data.trim_space().len > 0 {
		_ = decode_json_object(req.data) or {
			return err_resp(.bad_request, 'Invalid JSON body', 'invalid_json')
		}
	}
	kv_snap := if infra_st.kv_snapshot_fn != unsafe { nil } {
		infra_st.kv_snapshot_fn('')
	} else {
		InfraKvSnapshot{}
	}
	disk_snap := if infra_st.disk_snapshot_fn != unsafe { nil } {
		infra_st.disk_snapshot_fn()
	} else {
		InfraDiskSnapshot{}
	}
	sched_snap := if infra_st.sched_snapshot_fn != unsafe { nil } {
		infra_st.sched_snapshot_fn()
	} else {
		InfraSchedSnapshot{}
	}
	pt_attached := kv_snap.pt_attached
	disk_attached := disk_snap.attached
	sched_attached := sched_snap.attached
	if !pt_attached && !disk_attached && !sched_attached {
		return err_resp(.service_unavailable, 'runtime storage state is unavailable',
			'unsupported_operation')
	}

	ram_prefix_pages := if pt_attached { kv_snap.ram_prefix_pages } else { 0 }
	disk_prefix_pages := if pt_attached { kv_snap.disk_prefix_pages } else { 0 }
	radix_prefix_tokens := if sched_attached { sched_snap.radix_prefix_tokens } else { u64(0) }

	return json_resp(.ok, '{"pt_attached":${pt_attached},"disk_attached":${disk_attached},"sched_attached":${sched_attached},"ram_prefix_pages":${ram_prefix_pages},"disk_prefix_pages":${disk_prefix_pages},"host_kv_resident_pages":${kv_snap.host_kv_resident_pages},"host_kv_stored_pages":${kv_snap.host_kv_stored_pages},"host_kv_used_bytes":${kv_snap.host_kv_used_bytes},"host_kv_max_bytes":${kv_snap.host_kv_max_bytes},"host_kv_puts":${kv_snap.host_kv_puts},"host_kv_hits":${kv_snap.host_kv_hits},"host_kv_misses":${kv_snap.host_kv_misses},"host_kv_restores":${kv_snap.host_kv_restores},"host_kv_gdsf_evictions":${kv_snap.host_kv_gdsf_evictions},"disk_total_pages":${disk_snap.total_pages},"disk_used_bytes":${disk_snap.used_bytes},"disk_max_bytes":${disk_snap.max_bytes},"disk_segments":${disk_snap.segment_count},"disk_hits":${disk_snap.hits},"disk_misses":${disk_snap.misses},"disk_writes":${disk_snap.writes},"disk_evictions":${disk_snap.evictions},"disk_flushes":${disk_snap.flushes},"disk_admit_after":${disk_snap.admit_after},"disk_admission_admitted":${disk_snap.admission_admitted},"disk_admission_rejected":${disk_snap.admission_rejected},"disk_branch_anchor_admits":${disk_snap.branch_anchor_admits},"disk_io_uring_reads":${disk_snap.io_uring_reads},"disk_io_uring_fallbacks":${disk_snap.io_uring_fallbacks},"radix_prefix_tokens":${radix_prefix_tokens}}')
}
