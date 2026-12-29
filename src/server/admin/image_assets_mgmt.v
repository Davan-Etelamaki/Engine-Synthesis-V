module admin
import server.image_routes
import server.infra

import crypto.rand
import diffusion.engine
import encoding.binary
import json2
import net.http
import os
import sys.telemetry
import time

const image_upload_max_chunk_bytes = 8 * 1024 * 1024
const image_upload_max_asset_bytes = u64(64) * 1024 * 1024 * 1024
const image_upload_max_sf_header_bytes = u64(64 * 1024 * 1024)
const image_upload_max_json_bytes = u64(16 * 1024 * 1024)
const image_upload_disk_headroom_bytes = u64(16 * 1024 * 1024)
const image_upload_session_ttl_ns = i64(30) * 60 * 1_000_000_000
const image_upload_max_active_sessions = 16

// configure_image_asset_dirs registers explicit asset directories for models,
// LoRAs, embeddings, and ControlNets so uploads and deletes work even when a
// directory starts empty.
pub fn configure_image_asset_dirs_on(mut st image_routes.ImageServerState, models_dir string, lora_dir string, embeddings_dir string, controlnet_dir string) {
	st.mu.@lock()
	st.models_dir = models_dir.trim_space()
	st.lora_dir = lora_dir.trim_space()
	st.embeddings_dir = embeddings_dir.trim_space()
	st.controlnet_dir = controlnet_dir.trim_space()
	st.mu.unlock()
	_ = image_routes.reap_stale_upload_tmps_on(mut st)
}

fn parse_asset_kind(raw string) !string {
	k := raw.trim_space().to_lower()
	return match k {
		'model', 'lora', 'embedding', 'controlnet' { k }
		else {
			error('invalid asset kind: ${raw} (expected model, lora, embedding, or controlnet)')
		}
	}
}

pub fn validate_safe_asset_basename(raw string) !string {
	if raw.len == 0 {
		return error('filename must not be empty')
	}
	if raw.len > 255 {
		return error('filename exceeds 255 byte limit')
	}
	if raw != raw.trim_space() {
		return error('filename must not have leading or trailing whitespace')
	}
	if raw.starts_with('-') {
		return error('filename must not start with a hyphen')
	}
	if raw == '.' || raw == '..' || raw.starts_with('.') {
		return error('hidden dotfiles and relative names are not allowed')
	}
	if raw.contains('..') || raw.contains('/') || raw.contains('\\') {
		return error('path separators and traversal sequences are not allowed in filename')
	}
	for ch in raw.bytes() {
		if ch == 0 || ch < 0x20 || ch == 0x7f {
			return error('control or NUL bytes are not allowed in filename')
		}
		if ch >= 0x80 {
			return error('non-ASCII characters and Unicode confusables are not allowed in filename')
		}
		allowed := (ch >= `a` && ch <= `z`) || (ch >= `A` && ch <= `Z`)
			|| (ch >= `0` && ch <= `9`) || ch == `.` || ch == `_` || ch == `-`
			|| ch == `+` || ch == ` `
		if !allowed {
			return error('filename contains disallowed character; only ASCII [A-Za-z0-9._+- ] allowed')
		}
	}
	if os.file_name(raw) != raw {
		return error('filename must be a single path component')
	}
	return raw
}

fn validate_upload_id(raw string) !string {
	t := raw.trim_space()
	if t.len == 0 {
		return ''
	}
	if t.len > 64 {
		return error('upload_id exceeds 64 character limit')
	}
	for ch in t.bytes() {
		ok := (ch >= `a` && ch <= `z`) || (ch >= `A` && ch <= `Z`) || (ch >= `0` && ch <= `9`)
			|| ch == `_` || ch == `-`
		if !ok {
			return error('invalid upload_id: only [A-Za-z0-9_-] allowed')
		}
	}
	return t
}

fn new_opaque_upload_id() !string {
	b := rand.bytes(16) or { return error('failed to generate upload_id: ${err}') }
	return b.hex()
}

fn cleanup_upload_tmp(mut st image_routes.ImageServerState, upload_id string, tmp_path string) {
	if os.exists(tmp_path) && !os.is_link(tmp_path) {
		os.rm(tmp_path) or {
			eprintln('[admin] warning: failed to remove upload tmp ${tmp_path}: ${err}')
		}
	}
	if upload_id.len > 0 {
		st.upload_tmp_by_id.delete(upload_id)
		st.upload_ts_by_id.delete(upload_id)
	}
	mut stale_keys := []string{}
	for k, v in st.upload_tmp_by_id {
		if v == tmp_path {
			stale_keys << k
		}
	}
	for k in stale_keys {
		st.upload_tmp_by_id.delete(k)
		st.upload_ts_by_id.delete(k)
	}
}

fn has_symlink_ancestor(path string) bool {
	mut cur := path.trim_right(os.path_separator)
	for cur.len > 1 {
		if os.is_link(cur) {
			return true
		}
		parent := os.dir(cur)
		if parent == cur {
			break
		}
		cur = parent
	}
	return false
}

fn reap_expired_upload_sessions_locked(mut st image_routes.ImageServerState, now_ns i64) {
	mut expired := []string{}
	for id, tmp_path in st.upload_tmp_by_id {
		if !os.exists(tmp_path) || os.is_link(tmp_path) {
			expired << id
			continue
		}
		last_ns := st.upload_ts_by_id[id] or {
			st.upload_ts_by_id[id] = now_ns
			now_ns
		}
		if now_ns - last_ns > image_upload_session_ttl_ns {
			expired << id
		}
	}
	for id in expired {
		tmp_path := st.upload_tmp_by_id[id] or { '' }
		if tmp_path.len > 0 && os.exists(tmp_path) && !os.is_link(tmp_path) {
			os.rm(tmp_path) or {
				eprintln('[image_assets] failed to reap expired upload tmp: ${err}')
			}
		}
		st.upload_tmp_by_id.delete(id)
		st.upload_ts_by_id.delete(id)
	}
}

fn format_string_array_json(items []string) string {
	mut encoded := []string{cap: items.len}
	for s in items {
		encoded << infra.jstr(s)
	}
	return '[${encoded.join(',')}]'
}

fn extract_upload_id(req http.Request, query map[string]string) !string {
	if raw := query['upload_id'] {
		if raw.trim_space().len > 0 {
			return validate_upload_id(raw)
		}
	}
	hdr := infra.header_get_custom_opt(req.header, 'X-Upload-Id')
	return validate_upload_id(hdr)
}

fn resolve_upload_tmp_path(st &image_routes.ImageServerState, target_dir string, filename string, upload_id string) string {
	real_target := os.real_path(target_dir).trim_right(os.path_separator)
	if upload_id.len > 0 {
		if mapped := st.upload_tmp_by_id[upload_id] {
			real_parent := os.real_path(os.dir(mapped)).trim_right(os.path_separator)
			if real_target.len > 0 && real_parent == real_target {
				return mapped
			}
		}
		return os.join_path(target_dir, '.upload_${upload_id}_${filename}.tmp')
	}
	return os.join_path(target_dir, '.upload_${filename}.tmp')
}

fn sanitize_asset_filename(raw string) !string {
	name := validate_safe_asset_basename(raw)!
	if !image_routes.has_allowed_asset_ext(name) {
		return error('disallowed file extension for ${name} (allowed: .safetensors, .pt, .bin, .json)')
	}
	return name
}

fn parse_strict_u64_param(raw string, field string) !u64 {
	t := raw.trim_space()
	if t.len == 0 {
		return error('${field} must not be empty')
	}
	for ch in t.bytes() {
		if ch < `0` || ch > `9` {
			return error('invalid unsigned integer for ${field}: ${raw}')
		}
	}
	return t.u64()
}

fn parse_strict_bool_flag(raw string, field string, default_val bool) !bool {
	t := raw.trim_space().to_lower()
	if t.len == 0 {
		return default_val
	}
	return match t {
		'1', 'true' { true }
		'0', 'false' { false }
		else { error('invalid boolean flag for ${field}: ${raw} (expected 0 or 1)') }
	}
}

fn asset_free_disk_bytes(dir string) u64 {
	mut cur := if dir.trim_space().len > 0 { dir.trim_space() } else { '.' }
	for i := 0; i < 32; i++ {
		if os.exists(cur) {
			break
		}
		parent := os.dir(cur)
		if parent == cur || parent.len == 0 {
			cur = '.'
			break
		}
		cur = parent
	}
	gib := telemetry.probe_nvme_free_gib(cur)
	if gib <= 0.0 {
		return 0
	}
	return u64(gib * f64(u64(1) << 30))
}

fn path_is_strictly_inside(base_dir string, candidate string) bool {
	real_base := os.real_path(base_dir).trim_right(os.path_separator)
	real_cand := os.real_path(candidate).trim_right(os.path_separator)
	if real_base.len == 0 || real_cand.len == 0 {
		return false
	}
	if real_cand == real_base {
		return false
	}
	return real_cand.starts_with(real_base + os.path_separator)
}

fn write_exact_bytes(mut f os.File, data string) ! {
	if data.len == 0 {
		return
	}
	written := unsafe { f.write_ptr(voidptr(data.str), data.len) }
	if written != data.len {
		return error('short write (${written}/${data.len} bytes)')
	}
}

fn validate_safetensors_file(path string, file_size u64) ! {
	if file_size < 10 {
		return error('safetensors file too small (${file_size} bytes)')
	}
	mut f := os.open(path) or { return error('failed to open uploaded safetensors: ${err}') }
	defer {
		f.close()
	}
	len_buf := f.read_bytes_at(8, 0)
	if len_buf.len != 8 {
		return error('failed to read 8-byte safetensors header length')
	}
	header_len := binary.little_endian_u64(len_buf)
	if header_len == 0 {
		return error('safetensors header length must be > 0')
	}
	if header_len > image_upload_max_sf_header_bytes {
		return error('safetensors header length ${header_len} exceeds 64 MiB limit')
	}
	if header_len > file_size - 8 {
		return error('safetensors header length ${header_len} exceeds file size ${file_size}')
	}
	hdr_bytes := f.read_bytes_at(int(header_len), 8)
	if u64(hdr_bytes.len) != header_len {
		return error('truncated safetensors header (${hdr_bytes.len}/${header_len} bytes)')
	}
	hdr_str := hdr_bytes.bytestr()
	decoded := json2.decode[json2.Any](hdr_str) or {
		return error('invalid JSON in safetensors header: ${err}')
	}
	if decoded !is map[string]json2.Any {
		return error('safetensors header must be a JSON object')
	}
	data_len := file_size - 8 - header_len
	for key, val in decoded.as_map() {
		if key == '__metadata__' {
			continue
		}
		if val !is map[string]json2.Any {
			return error('safetensors tensor entry ${key} must be an object')
		}
		entry := val.as_map()
		offs_any := entry['data_offsets'] or {
			return error('safetensors tensor entry ${key} missing data_offsets')
		}
		if offs_any !is []json2.Any {
			return error('safetensors tensor entry ${key} data_offsets must be an array')
		}
		offs := offs_any.as_array()
		if offs.len != 2 {
			return error('safetensors tensor entry ${key} data_offsets must have 2 elements')
		}
		if !infra.json_is_numeric(offs[0]) || !infra.json_is_numeric(offs[1]) {
			return error('safetensors tensor entry ${key} data_offsets elements must be numeric')
		}
		s_raw := offs[0].i64()
		e_raw := offs[1].i64()
		if s_raw < 0 || e_raw < 0 || s_raw > e_raw {
			return error('safetensors tensor entry ${key} has invalid data_offsets [${s_raw}, ${e_raw}]')
		}
		if u64(e_raw) > data_len {
			return error('safetensors tensor entry ${key} data_offsets end ${e_raw} exceeds payload size ${data_len}')
		}
	}
}

fn validate_json_asset_file(path string, file_size u64) ! {
	if file_size > image_upload_max_json_bytes {
		return error('json asset exceeds 16 MiB limit (${file_size} bytes)')
	}
	txt := os.read_file(path) or { return error('failed to read json asset: ${err}') }
	_ = json2.decode[json2.Any](txt) or { return error('invalid JSON asset: ${err}') }
}

pub fn (mut a AdminHandler) handle_image_assets(req http.Request, query map[string]string) http.Response {
	return match req.method {
		.get { a.handle_image_assets_get() }
		.delete { a.handle_image_assets_delete(query) }
		else {
			infra.image_err_resp(.method_not_allowed, 'GET or DELETE required on /v1/image/assets', 'method_not_allowed')
		}
	}
}

fn (mut a AdminHandler) handle_image_assets_get() http.Response {
	snap := image_routes.read_image_catalog_snapshot(mut a.image_st)
	if !snap.enabled {
		return infra.image_err_resp(.service_unavailable, 'Image engine not configured', 'image_engine_unavailable')
	}
	return infra.image_json_resp(.ok, snap.assets_json)
}

fn (mut a AdminHandler) handle_image_asset_upload_cancel(req http.Request, query map[string]string) http.Response {
	kind := parse_asset_kind(query['kind'] or { '' }) or {
		return infra.image_err_resp(.bad_request, err.msg(), 'invalid_asset_kind')
	}
	filename := sanitize_asset_filename(query['filename'] or { '' }) or {
		return infra.image_err_resp(.bad_request, err.msg(), 'invalid_filename')
	}
	upload_id := extract_upload_id(req, query) or {
		return infra.image_err_resp(.bad_request, err.msg(), 'invalid_upload_id')
	}
	mut st := a.image_st.image_state
	st.upload_mu.@lock()
	defer {
		st.upload_mu.unlock()
	}
	st.mu.@lock()
	if !st.enabled || st.engine == unsafe { nil } {
		st.mu.unlock()
		return infra.image_err_resp(.service_unavailable, 'Image engine not configured', 'image_engine_unavailable')
	}
	target_dir := image_routes.resolve_asset_dir_locked(st, kind)
	st.mu.unlock()
	if target_dir.len == 0 || !os.is_dir(target_dir) {
		return infra.image_err_resp(.bad_request, 'Target directory is not configured for asset kind=${kind}', 'asset_dir_not_configured')
	}
	tmp_path := resolve_upload_tmp_path(st, target_dir, filename, upload_id)
	if os.exists(tmp_path) && !os.is_link(tmp_path) && path_is_strictly_inside(target_dir, tmp_path) {
		cleanup_upload_tmp(mut st, upload_id, tmp_path)
		return infra.image_json_resp(.ok, '{"ok":true,"cancelled":true,"kind":${infra.jstr(kind)},"filename":${infra.jstr(filename)},"upload_id":${infra.jstr(upload_id)}}')
	}
	if upload_id.len > 0 {
		st.upload_tmp_by_id.delete(upload_id)
		st.upload_ts_by_id.delete(upload_id)
	}
	return infra.image_json_resp(.ok, '{"ok":true,"cancelled":false,"kind":${infra.jstr(kind)},"filename":${infra.jstr(filename)},"upload_id":${infra.jstr(upload_id)}}')
}

pub fn (mut a AdminHandler) handle_image_asset_upload(req http.Request, query map[string]string) http.Response {
	if req.method == .delete {
		return a.handle_image_asset_upload_cancel(req, query)
	}
	if req.method != .post {
		return infra.image_err_resp(.method_not_allowed, 'POST or DELETE required on /v1/image/assets/upload', 'method_not_allowed')
	}
	if req.data.len > image_upload_max_chunk_bytes {
		return infra.image_err_resp(.request_entity_too_large, 'Upload chunk exceeds 8 MiB limit (${req.data.len} bytes)', 'payload_too_large')
	}
	kind := parse_asset_kind(query['kind'] or { '' }) or {
		return infra.image_err_resp(.bad_request, err.msg(), 'invalid_asset_kind')
	}
	filename := sanitize_asset_filename(query['filename'] or { '' }) or {
		return infra.image_err_resp(.bad_request, err.msg(), 'invalid_filename')
	}
	req_upload_id := extract_upload_id(req, query) or {
		return infra.image_err_resp(.bad_request, err.msg(), 'invalid_upload_id')
	}
	offset := if raw_off := query['offset'] {
		parse_strict_u64_param(raw_off, 'offset') or {
			return infra.image_err_resp(.bad_request, err.msg(), 'invalid_offset')
		}
	} else {
		u64(0)
	}
	total_bytes := if raw_tot := query['total_bytes'] {
		if raw_tot.trim_space().len == 0 {
			u64(0)
		} else {
			parse_strict_u64_param(raw_tot, 'total_bytes') or {
				return infra.image_err_resp(.bad_request, err.msg(), 'invalid_total_bytes')
			}
		}
	} else {
		u64(0)
	}
	is_last := parse_strict_bool_flag(query['is_last'] or { '' }, 'is_last', true) or {
		return infra.image_err_resp(.bad_request, err.msg(), 'invalid_is_last')
	}
	chunk_len := u64(req.data.len)
	if total_bytes > image_upload_max_asset_bytes {
		return infra.image_err_resp(.bad_request, 'total_bytes ${total_bytes} exceeds 64 GiB max asset size', 'asset_too_large')
	}
	if offset > image_upload_max_asset_bytes || chunk_len > image_upload_max_asset_bytes - offset {
		return infra.image_err_resp(.bad_request, 'Upload exceeds 64 GiB max asset size', 'asset_too_large')
	}

	mut st := a.image_st.image_state
	st.upload_mu.@lock()
	defer {
		st.upload_mu.unlock()
	}

	st.mu.@lock()
	if !st.enabled || st.engine == unsafe { nil } {
		st.mu.unlock()
		return infra.image_err_resp(.service_unavailable, 'Image engine not configured', 'image_engine_unavailable')
	}
	target_dir := image_routes.resolve_asset_dir_locked(st, kind)
	st.mu.unlock()

	if target_dir.len == 0 {
		return infra.image_err_resp(.bad_request, 'Target directory is not configured for asset kind=${kind}', 'asset_dir_not_configured')
	}
	if os.is_link(target_dir) || has_symlink_ancestor(target_dir) {
		return infra.image_err_resp(.bad_request, 'Symlink target directory paths are not allowed for upload', 'invalid_target_path')
	}
	os.mkdir_all(target_dir) or {
		return infra.image_err_resp(.internal_server_error, 'Failed to prepare target directory: ${err}', 'mkdir_failed')
	}
	now_ns := time.sys_mono_now()
	reap_expired_upload_sessions_locked(mut st, now_ns)

	mut session_id := req_upload_id
	tmp_path := resolve_upload_tmp_path(st, target_dir, filename, req_upload_id)
	final_path := os.join_path(target_dir, filename)
	if os.is_link(target_dir) || os.is_link(tmp_path) || os.is_link(final_path) {
		return infra.image_err_resp(.bad_request, 'Symlink target paths are not allowed for upload', 'invalid_target_path')
	}
	real_chk_target := os.real_path(target_dir).trim_right(os.path_separator)
	real_chk_tmp_parent := os.real_path(os.dir(tmp_path)).trim_right(os.path_separator)
	if real_chk_target.len == 0 || real_chk_tmp_parent != real_chk_target {
		return infra.image_err_resp(.bad_request, 'Upload temp path escapes target directory', 'invalid_target_path')
	}
	if os.exists(tmp_path) && !path_is_strictly_inside(target_dir, tmp_path) {
		return infra.image_err_resp(.bad_request, 'Upload temp path escapes target directory', 'invalid_target_path')
	}
	if os.exists(final_path) && os.is_dir(final_path) {
		return infra.image_err_resp(.conflict, 'Cannot overwrite existing directory ${filename}', 'target_is_directory')
	}
	if offset > 0 && os.is_file(tmp_path) {
		cur_sz := os.file_size(tmp_path)
		if cur_sz != offset {
			return infra.image_err_resp(.conflict, 'Upload offset mismatch: expected ${cur_sz}, got ${offset}', 'offset_mismatch')
		}
	}
	if total_bytes > 0 && (offset > total_bytes || chunk_len > total_bytes - offset) {
		return infra.image_err_resp(.bad_request, 'Upload chunk (offset=${offset}, len=${chunk_len}) exceeds total_bytes=${total_bytes}', 'offset_out_of_bounds')
	}

	free_bytes := asset_free_disk_bytes(target_dir)
	mut required_extra := chunk_len
	if offset == 0 && total_bytes > required_extra {
		required_extra = total_bytes
	} else if offset > 0 && total_bytes > offset {
		rem := total_bytes - offset
		if rem > required_extra {
			required_extra = rem
		}
	}
	if required_extra > max_u64 - image_upload_disk_headroom_bytes {
		return infra.image_err_resp(.bad_request, 'Upload size overflows disk headroom check', 'invalid_upload_size')
	}
	needed_bytes := required_extra + image_upload_disk_headroom_bytes
	if free_bytes < needed_bytes {
		return infra.image_err_resp(.insufficient_storage, 'Insufficient disk space (free=${free_bytes}, required=${needed_bytes})', 'insufficient_disk_space')
	}

	if offset == 0 {
		if os.exists(tmp_path) {
			return infra.image_err_resp(.conflict, 'Upload already in progress for ${filename}; supply a unique upload_id or cancel first', 'upload_in_progress')
		}
		if session_id.len == 0 && !is_last {
			if st.upload_tmp_by_id.len >= image_upload_max_active_sessions {
				return infra.image_err_resp(.too_many_requests, 'Too many concurrent chunked uploads (max ${image_upload_max_active_sessions})', 'upload_limit_exceeded')
			}
			session_id = new_opaque_upload_id() or {
				return infra.image_err_resp(.internal_server_error, err.msg(), 'upload_id_failed')
			}
			st.upload_tmp_by_id[session_id] = tmp_path
			st.upload_ts_by_id[session_id] = now_ns
		} else if session_id.len > 0 && !is_last {
			if session_id !in st.upload_tmp_by_id
				&& st.upload_tmp_by_id.len >= image_upload_max_active_sessions {
				return infra.image_err_resp(.too_many_requests, 'Too many concurrent chunked uploads (max ${image_upload_max_active_sessions})', 'upload_limit_exceeded')
			}
			st.upload_tmp_by_id[session_id] = tmp_path
			st.upload_ts_by_id[session_id] = now_ns
		}
		mut f := os.create(tmp_path) or {
			cleanup_upload_tmp(mut st, session_id, tmp_path)
			return infra.image_err_resp(.internal_server_error, 'Failed to create temp upload file: ${err}', 'tmp_create_failed')
		}
		write_exact_bytes(mut f, req.data) or {
			f.close()
			cleanup_upload_tmp(mut st, session_id, tmp_path)
			return infra.image_err_resp(.internal_server_error, 'Failed to write upload chunk: ${err}', 'chunk_write_failed')
		}
		f.close()
	} else {
		if !os.is_file(tmp_path) {
			return infra.image_err_resp(.conflict, 'Upload temp file missing for offset ${offset}', 'offset_mismatch')
		}
		cur_sz := os.file_size(tmp_path)
		if cur_sz != offset {
			return infra.image_err_resp(.conflict, 'Upload offset mismatch: expected ${cur_sz}, got ${offset}', 'offset_mismatch')
		}
		mut f := os.open_append(tmp_path) or {
			cleanup_upload_tmp(mut st, session_id, tmp_path)
			return infra.image_err_resp(.internal_server_error, 'Failed to open temp upload file: ${err}', 'tmp_open_failed')
		}
		write_exact_bytes(mut f, req.data) or {
			f.close()
			cleanup_upload_tmp(mut st, session_id, tmp_path)
			return infra.image_err_resp(.internal_server_error, 'Failed to append upload chunk: ${err}', 'chunk_write_failed')
		}
		f.close()
	}

	if offset > 0 && session_id.len > 0 {
		st.upload_ts_by_id[session_id] = now_ns
	}
	new_size := os.file_size(tmp_path)
	if !is_last {
		return infra.image_json_resp(.ok, '{"ok":true,"complete":false,"kind":${infra.jstr(kind)},"name":${infra.jstr(filename)},"filename":${infra.jstr(filename)},"upload_id":${infra.jstr(session_id)},"offset":${new_size},"size_bytes":${new_size},"total_bytes":${total_bytes}}')
	}

	if new_size == 0 {
		cleanup_upload_tmp(mut st, session_id, tmp_path)
		return infra.image_err_resp(.bad_request, 'Uploaded file is empty', 'empty_file')
	}
	if total_bytes > 0 && new_size != total_bytes {
		cleanup_upload_tmp(mut st, session_id, tmp_path)
		return infra.image_err_resp(.bad_request, 'Uploaded size mismatch: expected ${total_bytes}, got ${new_size}', 'size_mismatch')
	}

	low_name := filename.to_lower()
	if low_name.ends_with('.safetensors') {
		validate_safetensors_file(tmp_path, new_size) or {
			cleanup_upload_tmp(mut st, session_id, tmp_path)
			return infra.image_err_resp(.bad_request, err.msg(), 'invalid_safetensors')
		}
	} else if low_name.ends_with('.json') {
		validate_json_asset_file(tmp_path, new_size) or {
			cleanup_upload_tmp(mut st, session_id, tmp_path)
			return infra.image_err_resp(.bad_request, err.msg(), 'invalid_json_asset')
		}
	}

	real_target := os.real_path(target_dir).trim_right(os.path_separator)
	final_parent := os.dir(final_path)
	real_parent := os.real_path(final_parent).trim_right(os.path_separator)
	if os.is_link(target_dir) || os.is_link(final_parent) || os.is_link(final_path)
		|| !path_is_strictly_inside(target_dir, tmp_path)
		|| real_target.len == 0 || real_parent != real_target
		|| (os.exists(final_path) && !path_is_strictly_inside(target_dir, final_path)) {
		cleanup_upload_tmp(mut st, session_id, tmp_path)
		return infra.image_err_resp(.bad_request, 'Upload target path escapes asset directory', 'invalid_target_path')
	}
	os.mv(tmp_path, final_path) or {
		cleanup_upload_tmp(mut st, session_id, tmp_path)
		return infra.image_err_resp(.internal_server_error, 'Failed to finalize uploaded asset: ${err}', 'move_failed')
	}
	cleanup_upload_tmp(mut st, session_id, tmp_path)

	mut detect_err := ''
	detected_arch := if kind == 'model' {
		engine.detect_diffusion_arch_name(final_path) or {
			detect_err = 'arch detection failed: ${err}'
			'unknown'
		}
	} else {
		''
	}

	mut refresh_errs := []string{}
	if detect_err.len > 0 {
		refresh_errs << detect_err
	}
	mut models_count := 0
	mut loras_count := 0
	mut embeddings_count := 0
	mut controlnets_count := 0
	st.mu.@lock()
	if !st.enabled || st.engine == unsafe { nil } {
		refresh_errs << 'image engine unavailable after commit'
	} else if rep := st.engine.refresh_assets() {
		models_count = rep.models_count
		loras_count = rep.loras_count
		embeddings_count = rep.embeddings_count
		controlnets_count = rep.controlnets_count
		refresh_errs = rep.errors.clone()
		image_routes.update_image_health_snapshot_locked(st)
		image_routes.update_image_catalog_snapshot_locked(st)
	} else {
		refresh_errs << 'Asset committed but refresh failed: ${err}'
		image_routes.update_image_health_snapshot_locked(st)
		image_routes.update_image_catalog_snapshot_locked(st)
	}
	st.mu.unlock()

	return infra.image_json_resp(.ok, '{"ok":true,"complete":true,"committed":true,"kind":${infra.jstr(kind)},"name":${infra.jstr(filename)},"filename":${infra.jstr(filename)},"upload_id":${infra.jstr(session_id)},"size_bytes":${new_size},"arch":${infra.jstr(detected_arch)},"models_count":${models_count},"loras_count":${loras_count},"embeddings_count":${embeddings_count},"controlnets_count":${controlnets_count},"refresh_errors":${format_string_array_json(refresh_errs)}}')
}

fn find_asset_delete_candidate(target_dir string, kind string, name string) (string, string, bool) {
	direct := os.join_path(target_dir, name)
	if os.exists(direct) || os.is_link(direct) {
		return direct, name, true
	}
	if kind in ['lora', 'embedding', 'controlnet'] && !image_routes.has_allowed_asset_ext(name) {
		for ext in ['.safetensors', '.pt', '.bin'] {
			cand_name := '${name}${ext}'
			cand := os.join_path(target_dir, cand_name)
			if os.exists(cand) || os.is_link(cand) {
				return cand, cand_name, true
			}
		}
	}
	return '', '', false
}

fn (mut a AdminHandler) handle_image_assets_delete(query map[string]string) http.Response {
	kind := parse_asset_kind(query['kind'] or { '' }) or {
		return infra.image_err_resp(.bad_request, err.msg(), 'invalid_asset_kind')
	}
	name := validate_safe_asset_basename(query['name'] or { '' }) or {
		return infra.image_err_resp(.bad_request, err.msg(), 'invalid_filename')
	}

	mut st := a.image_st.image_state
	st.upload_mu.@lock()
	defer {
		st.upload_mu.unlock()
	}

	mut target_dir := ''
	mut cand_name := ''
	mut trash_path := ''
	mut unloaded_active := false
	mut refresh_errs := []string{}
	mut models_count := 0
	mut loras_count := 0
	mut embeddings_count := 0
	mut controlnets_count := 0

	// Hold st.mu across active check, unload, atomic move-to-trash, refresh, and
	// health snapshot update so no concurrent load/generate races with DELETE.
	st.mu.@lock()
	if !st.enabled || st.engine == unsafe { nil } {
		st.mu.unlock()
		return infra.image_err_resp(.service_unavailable, 'Image engine not configured', 'image_engine_unavailable')
	}
	target_dir = image_routes.resolve_asset_dir_locked(st, kind)
	if target_dir.len == 0 || !os.is_dir(target_dir) {
		st.mu.unlock()
		return infra.image_err_resp(.bad_request, 'Target directory is not configured for asset kind=${kind}', 'asset_dir_not_configured')
	}
	cand_path, found_name, found := find_asset_delete_candidate(target_dir, kind, name)
	if !found {
		st.mu.unlock()
		return infra.image_err_resp(.not_found, 'Asset not found: ${kind}/${name}', 'asset_not_found')
	}
	cand_name = found_name
	if os.is_link(cand_path) {
		st.mu.unlock()
		return infra.image_err_resp(.bad_request, 'Refusing to delete symlink asset path', 'invalid_target_path')
	}
	if !path_is_strictly_inside(target_dir, cand_path) {
		st.mu.unlock()
		return infra.image_err_resp(.bad_request, 'Target path escapes asset directory', 'invalid_target_path')
	}
	real_target := os.real_path(target_dir).trim_right(os.path_separator)
	real_parent := os.real_path(os.dir(cand_path)).trim_right(os.path_separator)
	if os.is_link(target_dir) || real_target.len == 0 || real_parent != real_target {
		st.mu.unlock()
		return infra.image_err_resp(.bad_request, 'Target parent escapes asset directory', 'invalid_target_path')
	}

	if kind == 'model' {
		sum := st.engine.health_summary()
		stem := cand_name.all_before_last('.safetensors')
		if sum.active_model.len > 0 && (sum.active_model == name || sum.active_model == cand_name
			|| sum.active_model == stem) {
			st.engine.unload_model(sum.active_model) or {
				image_routes.update_image_health_snapshot_locked(st)
				image_routes.update_image_catalog_snapshot_locked(st)
				st.mu.unlock()
				return infra.image_err_resp(.internal_server_error, 'Failed to unload active model before delete: ${err}', 'unload_before_delete_failed')
			}
			unloaded_active = true
		}
	}

	trash_path = os.join_path(target_dir, '.trash_${os.getpid()}_${time.now().unix_nano()}_${cand_name}')
	os.mv(cand_path, trash_path) or {
		st.mu.unlock()
		return infra.image_err_resp(.internal_server_error, 'Failed to remove asset: ${err}', 'delete_failed')
	}

	if kind in ['lora', 'embedding', 'controlnet'] {
		st.engine.evict_adapter(kind, cand_name)
		if name != cand_name {
			st.engine.evict_adapter(kind, name)
		}
	}

	if rep := st.engine.refresh_assets() {
		models_count = rep.models_count
		loras_count = rep.loras_count
		embeddings_count = rep.embeddings_count
		controlnets_count = rep.controlnets_count
		refresh_errs = rep.errors.clone()
	} else {
		refresh_errs << 'Asset removed but refresh failed: ${err}'
	}
	image_routes.update_image_health_snapshot_locked(st)
	image_routes.update_image_catalog_snapshot_locked(st)
	st.mu.unlock()

	if os.is_link(trash_path) || os.is_file(trash_path) {
		os.rm(trash_path) or {
			refresh_errs << 'trash cleanup failed: ${err}'
		}
	} else if os.is_dir(trash_path) {
		os.rmdir_all(trash_path) or {
			refresh_errs << 'trash cleanup failed: ${err}'
		}
	}

	free_bytes := asset_free_disk_bytes(target_dir)
	return infra.image_json_resp(.ok, '{"ok":true,"deleted":true,"kind":${infra.jstr(kind)},"name":${infra.jstr(cand_name)},"unloaded_active":${unloaded_active},"models_count":${models_count},"loras_count":${loras_count},"embeddings_count":${embeddings_count},"controlnets_count":${controlnets_count},"free_disk_bytes":${free_bytes},"refresh_errors":${format_string_array_json(refresh_errs)}}')
}
