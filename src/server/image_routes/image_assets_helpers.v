// Shared image asset inventory, extension allowlist, path confinement, LoRA
// trigger extraction, and stale upload temp reaping helpers owned by
// server/image_routes so server/admin imports downward without cycles.
module image_routes

import diffusion.engine
import json2
import os
import server.wire
import time

const image_upload_session_ttl_ns = i64(30) * 60 * 1_000_000_000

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

fn reap_stale_upload_tmps_in_dir(dir string, active map[string]bool) int {
	clean_dir := dir.trim_space()
	if clean_dir.len == 0 || os.is_link(clean_dir) || !os.is_dir(clean_dir) {
		return 0
	}
	real_root := os.real_path(clean_dir).trim_right(os.path_separator)
	if real_root.len == 0 {
		return 0
	}
	entries := os.ls(clean_dir) or {
		eprintln('[image_assets] warn=upload_dir_ls_failed code=${err.code()}')
		return 0
	}
	mut reaped := 0
	for name in entries {
		if !name.starts_with('.upload_') || !name.ends_with('.tmp') {
			continue
		}
		if name.contains('/') || name.contains('\\') || name == '.' || name == '..' {
			continue
		}
		full := os.join_path(clean_dir, name)
		if full in active || os.is_link(full) || !os.is_file(full) {
			continue
		}
		real_parent := os.real_path(os.dir(full)).trim_right(os.path_separator)
		if real_parent != real_root || !path_is_strictly_inside(clean_dir, full) {
			continue
		}
		os.rm(full) or {
			eprintln('[image_assets] failed to reap stale upload temp file: ${err}')
			continue
		}
		reaped++
	}
	return reaped
}

// reap_stale_upload_tmps_on removes orphaned .upload_*.tmp files directly inside
// the configured asset roots while preserving any actively tracked uploads and
// refusing symlinks or paths escaping a configured root.
pub fn reap_stale_upload_tmps_on(mut st ImageServerState) int {
	st.upload_mu.@lock()
	defer {
		st.upload_mu.unlock()
	}
	st.mu.@lock()
	dirs := [st.models_dir, st.lora_dir, st.embeddings_dir, st.controlnet_dir]
	st.mu.unlock()
	now_ns := time.sys_mono_now()
	mut active := map[string]bool{}
	mut dead_ids := []string{}
	for id, tmp_path in st.upload_tmp_by_id {
		if !os.exists(tmp_path) || os.is_link(tmp_path) {
			dead_ids << id
			continue
		}
		last_ns := st.upload_ts_by_id[id] or {
			st.upload_ts_by_id[id] = now_ns
			now_ns
		}
		if now_ns - last_ns > image_upload_session_ttl_ns {
			dead_ids << id
			continue
		}
		active[tmp_path] = true
	}
	for id in dead_ids {
		st.upload_tmp_by_id.delete(id)
		st.upload_ts_by_id.delete(id)
	}
	mut seen_roots := map[string]bool{}
	mut total := 0
	for d in dirs {
		if d.trim_space().len == 0 || os.is_link(d) || !os.is_dir(d) {
			continue
		}
		real_d := os.real_path(d).trim_right(os.path_separator)
		if real_d.len == 0 || real_d in seen_roots {
			continue
		}
		seen_roots[real_d] = true
		total += reap_stale_upload_tmps_in_dir(d, active)
	}
	return total
}

pub fn has_allowed_asset_ext(name string) bool {
	low := name.to_lower()
	return low.ends_with('.safetensors') || low.ends_with('.pt') || low.ends_with('.bin')
		|| low.ends_with('.json')
}

fn read_cli_flag_value(flag string) string {
	args := os.args
	prefix := '${flag}='
	for i := 1; i < args.len; i++ {
		a := args[i]
		if a.starts_with(prefix) {
			return a[prefix.len..].trim_space()
		}
		if a == flag && i + 1 < args.len {
			return args[i + 1].trim_space()
		}
	}
	return ''
}

fn infer_dir_from_existing_asset(kind string, eng &engine.DiffusionEngine) string {
	if eng == unsafe { nil } {
		return ''
	}
	match kind {
		'model' {
			for m in eng.list_models() {
				if m.path.len > 0 && os.exists(m.path) {
					d := os.dir(m.path.trim_right('/'))
					if d.len > 0 && os.is_dir(d) {
						return d
					}
				}
			}
		}
		'lora' {
			for l in eng.list_loras() {
				if l.path.len > 0 && os.exists(l.path) {
					d := os.dir(l.path.trim_right('/'))
					if d.len > 0 && os.is_dir(d) {
						return d
					}
				}
			}
		}
		'embedding' {
			for e in eng.list_embeddings() {
				if e.path.len > 0 && os.exists(e.path) {
					d := os.dir(e.path.trim_right('/'))
					if d.len > 0 && os.is_dir(d) {
						return d
					}
				}
			}
		}
		'controlnet' {
			for c in eng.list_controlnets() {
				if c.path.len > 0 && os.exists(c.path) {
					d := os.dir(c.path.trim_right('/'))
					if d.len > 0 && os.is_dir(d) {
						return d
					}
				}
			}
		}
		else {}
	}
	return ''
}

// resolve_asset_dir_locked resolves the configured target directory for kind.
// Caller must hold st.mu.
pub fn resolve_asset_dir_locked(st &ImageServerState, kind string) string {
	explicit := match kind {
		'model' { st.models_dir }
		'lora' { st.lora_dir }
		'embedding' { st.embeddings_dir }
		'controlnet' { st.controlnet_dir }
		else { '' }
	}
	if explicit.len > 0 {
		return explicit
	}
	flag := match kind {
		'model' { '--image-models-dir' }
		'lora' { '--lora-dir' }
		'embedding' { '--embeddings-dir' }
		'controlnet' { '--controlnet-dir' }
		else { '' }
	}
	if flag.len > 0 {
		from_cli := read_cli_flag_value(flag)
		if from_cli.len > 0 {
			return from_cli
		}
	}
	return infer_dir_from_existing_asset(kind, st.engine)
}

pub fn extract_lora_trigger_words(path string) []string {
	if path.len == 0 || !path.ends_with('.safetensors') || !os.is_file(path) {
		return []string{}
	}
	file_size := os.file_size(path)
	if file_size < 10 {
		return []string{}
	}
	mut f := os.open(path) or { return []string{} }
	defer { f.close() }
	len_bytes := f.read_bytes_at(8, 0)
	if len_bytes.len != 8 {
		return []string{}
	}
	mut header_len := u64(0)
	for i := 0; i < 8; i++ {
		header_len |= u64(len_bytes[i]) << u64(i * 8)
	}
	if header_len == 0 || header_len > u64(1024 * 1024) || header_len + 8 > file_size {
		return []string{}
	}
	hdr_bytes := f.read_bytes_at(int(header_len), 8)
	if u64(hdr_bytes.len) != header_len {
		return []string{}
	}
	decoded := json2.decode[json2.Any](hdr_bytes.bytestr()) or { return []string{} }
	if decoded !is map[string]json2.Any {
		return []string{}
	}
	meta_any := decoded.as_map()['__metadata__'] or { return []string{} }
	if meta_any !is map[string]json2.Any {
		return []string{}
	}
	meta := meta_any.as_map()
	mut out := []string{}
	mut seen := map[string]bool{}
	for key in ['trigger_words', 'modelspec.trigger_words', 'ss_activation_text', 'activation_text'] {
		if v := meta[key] {
			if v is []json2.Any {
				for elem in v.as_array() {
					t := elem.str().trim_space()
					if t.len > 0 && t !in seen {
						seen[t] = true
						out << t
					}
				}
			} else if v !is json2.Null {
				raw := v.str().trim_space()
				if raw.starts_with('[') {
					if arr_any := json2.decode[json2.Any](raw) {
						if arr_any is []json2.Any {
							for elem in arr_any.as_array() {
								t := elem.str().trim_space()
								if t.len > 0 && t !in seen {
									seen[t] = true
									out << t
								}
							}
							continue
						}
					}
				}
				for part in raw.split(',') {
					t := part.trim_space()
					if t.len > 0 && t !in seen {
						seen[t] = true
						out << t
					}
				}
			}
		}
	}
	return out
}

fn asset_free_disk_bytes_for_state(st &ImageServerState, dir string) u64 {
	if st.free_disk_bytes_fn == unsafe { nil } {
		return 0
	}
	mut cur := if dir.trim_space().len > 0 { dir.trim_space() } else { '.' }
	for _ in 0 .. 32 {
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
	return st.free_disk_bytes_fn(cur)
}

pub fn format_assets_inventory_json(st &ImageServerState) string {
	has_engine := st != unsafe { nil } && st.engine != unsafe { nil }
	sum := if has_engine {
		st.engine.health_summary()
	} else {
		engine.EngineHealthSummary{}
	}
	models := if has_engine { st.engine.list_models() } else { []engine.ModelInfo{} }
	mut m_rows := []string{cap: models.len}
	for m in models {
		defs := recommended_image_defaults(m.name, m.arch)
		rec := recommended_defaults_json(&defs)
		m_rows << '{"name":${wire.jstr(m.name)},"arch":${wire.jstr(m.arch)},"size_bytes":${m.size_bytes},"mtime_sec":${m.mtime_sec},"loaded":${m.loaded},"supports_rgba":${m.supports_rgba},"supports_edit":${m.supports_edit},"supports_controlnet":${m.supports_controlnet},"recommended":${rec}}'
	}
	loras := if has_engine { st.engine.list_loras() } else { []engine.LoraInfo{} }
	mut l_rows := []string{cap: loras.len}
	for l in loras {
		tws := extract_lora_trigger_words(l.path)
		mut tw_json := []string{cap: tws.len}
		for tw in tws {
			tw_json << wire.jstr(tw)
		}
		l_rows << '{"name":${wire.jstr(l.name)},"arch":${wire.jstr(l.arch)},"trigger_words":[${tw_json.join(',')}],"size_bytes":${l.size_bytes},"mtime_sec":${l.mtime_sec},"cached":${l.cached}}'
	}
	embs := if has_engine { st.engine.list_embeddings() } else { []engine.EmbeddingInfo{} }
	mut e_rows := []string{cap: embs.len}
	for e in embs {
		e_rows << '{"name":${wire.jstr(e.name)},"trigger":${wire.jstr(e.trigger)},"size_bytes":${e.size_bytes},"mtime_sec":${e.mtime_sec},"num_tokens":${e.num_tokens},"loaded":${e.loaded}}'
	}
	cns := if has_engine { st.engine.list_controlnets() } else { []engine.ControlNetInfo{} }
	mut c_rows := []string{cap: cns.len}
	for c in cns {
		c_rows << '{"name":${wire.jstr(c.name)},"arch":${wire.jstr(c.arch)},"size_bytes":${c.size_bytes},"mtime_sec":${c.mtime_sec},"cached":${c.cached}}'
	}
	m_dir := resolve_asset_dir_locked(st, 'model')
	l_dir := resolve_asset_dir_locked(st, 'lora')
	e_dir := resolve_asset_dir_locked(st, 'embedding')
	c_dir := resolve_asset_dir_locked(st, 'controlnet')
	disk_probe_dir := if m_dir.len > 0 {
		m_dir
	} else if l_dir.len > 0 {
		l_dir
	} else if c_dir.len > 0 {
		c_dir
	} else if e_dir.len > 0 {
		e_dir
	} else {
		'.'
	}
	free_bytes := asset_free_disk_bytes_for_state(st, disk_probe_dir)
	return '{"models":[${m_rows.join(',')}],"loras":[${l_rows.join(',')}],"embeddings":[${e_rows.join(',')}],"controlnets":[${c_rows.join(',')}],"active_model":${wire.jstr(sum.active_model)},"active_arch":${wire.jstr(sum.active_arch)},"resident_bytes":${sum.resident_bytes},"budget_bytes":${sum.budget_bytes},"free_disk_bytes":${free_bytes},"dirs":{"model":${m_dir.len > 0},"lora":${l_dir.len > 0},"embedding":${e_dir.len > 0},"controlnet":${c_dir.len > 0}}}'
}
