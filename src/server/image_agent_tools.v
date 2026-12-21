// Fail-closed tool allowlist, OpenAI tool schemas, and bounded session store
// for the Agentic Image Edit Session (/v1/image/agent/edit & /commit).
module server

import diffusion
import encoding.base64
import json2
import math
import sync
import time

const image_agent_max_sessions = 16
const image_agent_session_ttl_ms = i64(15) * 60 * 1000
const image_agent_max_staged_layers_per_session = 64
const image_agent_max_staged_bytes_per_session = i64(96) * 1024 * 1024
const image_agent_max_thumb_dim = 256
const image_agent_per_turn_timeout_ms = i64(60_000)
const image_agent_total_deadline_ms = i64(24) * 60 * 60 * 1000
const image_agent_max_messages = 64
const image_agent_allowed_ui_actions = ['set_params', 'set_prompt', 'set_controlnet',
	'apply_scan_to_art', 'toggle_compare', 'undo', 'redo', 'flatten', 'clear_mask',
	'open_export']

struct ImageAgentStagedLayer {
	layer_id         string
	parent_id        string
	label            string
	kind             string // 'image' | 'mask' | 'preview'
	png_b64          string
	thumb_b64        string
	width            int
	height           int
	size_bytes       i64
	diff_vs_base     f64
	diff_base_status string // 'ok' | 'dimension_mismatch' | 'no_reference' | 'no_image'
	diff_vs_prev     f64
	diff_prev_status string // 'ok' | 'dimension_mismatch' | 'no_previous_layer' | 'no_reference' | 'no_image'
	prev_width       int
	prev_height      int
	committed        bool
}

struct ImageAgentAttachment {
	b64   string
	label string
}

struct ImageAgentMessage {
	role         string
	content      string
	reasoning    string
	tool_call_id string
	tool_calls   []ImageAgentToolCall
	images       []ImageAgentAttachment
}

struct ImageAgentToolCall {
	id        string
	name      string
	arguments string
}

struct ImageAgentSession {
mut:
	mu                sync.Mutex
	in_flight         int // guarded strictly by ImageAgentSessionStore.mu
	session_id        string
	status            string // 'running' | 'waiting_user' | 'completed' | 'cancelled' | 'error'
	created_ms        i64
	last_access_ms    i64
	active_model      string
	base_image_b64    string
	base_thumb_b64    string
	base_width        int
	base_height       int
	base_rgba         []u8
	mask_b64          string
	selection_b64     string
	client_layers_sum string
	messages          []ImageAgentMessage
	staged            []ImageAgentStagedLayer
	staged_seq        int
	staged_bytes      i64
	turns_used            int
	diffusion_calls       int
	edits_since_inspect   int
	turns_since_inspect   int
	grounding_every_edits int
	grounding_every_turns int
	pending_question      string
	pending_options       []string
}

@[heap]
struct ImageAgentSessionStore {
mut:
	mu       sync.Mutex
	sessions map[string]&ImageAgentSession
	order    []string
}

const global_image_agent_store = &ImageAgentSessionStore{}

fn (mut store ImageAgentSessionStore) reap_expired_locked(now_ms i64) {
	mut keep := []string{cap: store.order.len}
	for id in store.order {
		if s := store.sessions[id] {
			if s.in_flight > 0 || now_ms - s.last_access_ms <= image_agent_session_ttl_ms {
				keep << id
			} else {
				store.sessions.delete(id)
			}
		}
	}
	store.order = keep
}

fn (mut store ImageAgentSessionStore) evict_lru_idle_locked() bool {
	for i := 0; i < store.order.len; i++ {
		evict_id := store.order[i]
		if s := store.sessions[evict_id] {
			if s.in_flight > 0 {
				continue
			}
		}
		store.order.delete(i)
		store.sessions.delete(evict_id)
		return true
	}
	return false
}

fn (mut store ImageAgentSessionStore) touch_locked(id string, now_ms i64) {
	if mut s := store.sessions[id] {
		s.last_access_ms = now_ms
	}
	mut next := []string{cap: store.order.len + 1}
	for k in store.order {
		if k != id {
			next << k
		}
	}
	next << id
	store.order = next
}

fn (mut store ImageAgentSessionStore) acquire_or_create(id string, now_ms i64) !&ImageAgentSession {
	store.mu.@lock()
	defer {
		store.mu.unlock()
	}
	store.reap_expired_locked(now_ms)
	if mut existing := store.sessions[id] {
		existing.in_flight++
		store.touch_locked(id, now_ms)
		return existing
	}
	for store.order.len >= image_agent_max_sessions {
		if !store.evict_lru_idle_locked() {
			return error('session_store_busy')
		}
	}
	s := &ImageAgentSession{
		session_id:     id
		status:         'running'
		in_flight:      1
		created_ms:     now_ms
		last_access_ms: now_ms
	}
	store.sessions[id] = s
	store.order << id
	return s
}

fn (mut store ImageAgentSessionStore) acquire_existing(id string, now_ms i64) ?&ImageAgentSession {
	store.mu.@lock()
	defer {
		store.mu.unlock()
	}
	store.reap_expired_locked(now_ms)
	if mut existing := store.sessions[id] {
		existing.in_flight++
		store.touch_locked(id, now_ms)
		return existing
	}
	return none
}

fn (mut store ImageAgentSessionStore) release(id string, now_ms i64) {
	store.mu.@lock()
	defer {
		store.mu.unlock()
	}
	if mut existing := store.sessions[id] {
		if existing.in_flight > 0 {
			existing.in_flight--
		}
		existing.last_access_ms = now_ms
	}
}

fn (mut store ImageAgentSessionStore) get(id string, now_ms i64) ?&ImageAgentSession {
	store.mu.@lock()
	defer {
		store.mu.unlock()
	}
	store.reap_expired_locked(now_ms)
	if existing := store.sessions[id] {
		store.touch_locked(id, now_ms)
		return existing
	}
	return none
}

fn sanitize_agent_session_id(raw string) string {
	tr := raw.trim_space()
	if tr.len == 0 {
		return 'img_${time.now().unix_milli()}'
	}
	mut out := []u8{cap: if tr.len < 96 { tr.len } else { 96 }}
	for b in tr.bytes() {
		if out.len >= 96 {
			break
		}
		if (b >= `a` && b <= `z`) || (b >= `A` && b <= `Z`) || (b >= `0` && b <= `9`)
			|| b == `-` || b == `_` || b == `.` {
			out << b
		}
	}
	if out.len == 0 {
		return 'img_${time.now().unix_milli()}'
	}
	return out.bytestr()
}

fn clamp_agent_max_turns(raw int) int {
	if raw <= 0 {
		return 0
	}
	return raw
}

fn normalize_reasoning_effort(raw string) string {
	return match raw.trim_space().to_lower() {
		'low' { 'low' }
		'high' { 'high' }
		else { 'medium' }
	}
}

fn compute_rgba_diff_info(a []u8, aw int, ah int, b []u8, bw int, bh int) (f64, string) {
	if b.len == 0 || bw <= 0 || bh <= 0 {
		return -1.0, 'no_reference'
	}
	if a.len == 0 || aw <= 0 || ah <= 0 {
		return -1.0, 'no_image'
	}
	if aw != bw || ah != bh || a.len != b.len {
		return -1.0, 'dimension_mismatch'
	}
	mut sum := i64(0)
	n_px := aw * ah
	for i := 0; i < n_px; i++ {
		idx := i * 4
		dr := int(a[idx]) - int(b[idx])
		dg := int(a[idx + 1]) - int(b[idx + 1])
		db := int(a[idx + 2]) - int(b[idx + 2])
		sum += i64(if dr < 0 { -dr } else { dr }) + i64(if dg < 0 { -dg } else { dg }) +
			i64(if db < 0 { -db } else { db })
	}
	return f64(sum) / f64(i64(n_px) * 3), 'ok'
}

fn format_diff_value_and_status(diff f64, status string) (string, string) {
	if status == 'ok' && diff >= 0.0 {
		return '${diff:.3f}', '${diff / 255.0:.4f}'
	}
	return 'null', 'null'
}

fn format_staged_diff_fields_json(st ImageAgentStagedLayer, base_w int, base_h int) string {
	base_status := if st.diff_base_status.len > 0 {
		st.diff_base_status
	} else if st.diff_vs_base >= 0.0 {
		'ok'
	} else {
		'dimension_mismatch'
	}
	prev_status := if st.diff_prev_status.len > 0 {
		st.diff_prev_status
	} else if st.diff_vs_prev >= 0.0 {
		'ok'
	} else {
		'no_previous_layer'
	}
	base_val, base_norm := format_diff_value_and_status(st.diff_vs_base, base_status)
	prev_val, prev_norm := format_diff_value_and_status(st.diff_vs_prev, prev_status)
	overall := if base_status != 'ok' {
		base_status
	} else if prev_status != 'ok' {
		prev_status
	} else {
		'ok'
	}
	mut extra := ''
	if base_status == 'dimension_mismatch' {
		extra += ',"dims_a":"${st.width}x${st.height}","dims_b":"${base_w}x${base_h}"'
	} else if prev_status == 'dimension_mismatch' && st.prev_width > 0 && st.prev_height > 0 {
		extra += ',"dims_a":"${st.width}x${st.height}","dims_b":"${st.prev_width}x${st.prev_height}"'
	}
	return '"mean_abs_diff_vs_base":${base_val},"mean_abs_diff_vs_base_norm":${base_norm},"mean_abs_diff_vs_prev":${prev_val},"mean_abs_diff_vs_prev_norm":${prev_norm},"diff_status":${jstr(overall)},"prev_diff_status":${jstr(prev_status)}${extra}'
}

fn make_thumb_b64(rgba []u8, w int, h int) string {
	if w <= 0 || h <= 0 || rgba.len < w * h * 4 {
		return ''
	}
	mut tw := w
	mut th := h
	if tw > image_agent_max_thumb_dim || th > image_agent_max_thumb_dim {
		if tw >= th {
			th = int(math.max(1.0, math.round(f64(h) * f64(image_agent_max_thumb_dim) / f64(w))))
			tw = image_agent_max_thumb_dim
		} else {
			tw = int(math.max(1.0, math.round(f64(w) * f64(image_agent_max_thumb_dim) / f64(h))))
			th = image_agent_max_thumb_dim
		}
	}
	mut src := diffusion.DecodedPixels{
		pixels:   rgba
		width:    w
		height:   h
		channels: 4
	}
	resized := if tw != w || th != h {
		diffusion.resize_pixels_with_mode(&src, tw, th, .just_resize)
	} else {
		src
	}
	png := diffusion.encode_png(resized.pixels, resized.width, resized.height, resized.channels) or {
		return ''
	}
	return base64.encode(png)
}

fn (mut s ImageAgentSession) current_working_image() (string, []u8, int, int, string) {
	for i := s.staged.len - 1; i >= 0; i-- {
		st := s.staged[i]
		if !st.committed && st.kind == 'image' && st.png_b64.len > 0 {
			px := decode_bounded_image_b64(st.png_b64, 'agent_staged') or { break }
			rgba := to_rgba_u8(px) or { break }
			return st.png_b64, rgba, px.width, px.height, st.layer_id
		}
	}
	return s.base_image_b64, s.base_rgba, s.base_width, s.base_height, 'base'
}

fn (mut s ImageAgentSession) compact_staged_for_budget(incoming_bytes i64) {
	for s.staged.len >= image_agent_max_staged_layers_per_session
		|| s.staged_bytes + incoming_bytes > image_agent_max_staged_bytes_per_session {
		mut evict_idx, mut committed_n, mut first_c, mut last_u := -1, 0, -1, -1
		for i, st in s.staged {
			if st.committed {
				committed_n++
				if first_c < 0 { first_c = i }
			} else {
				last_u = i
			}
		}
		if first_c >= 0 && committed_n > 1 {
			evict_idx = first_c
		} else {
			for i, st in s.staged {
				if !st.committed && i != last_u {
					evict_idx = i
					break
				}
			}
			if evict_idx < 0 && first_c >= 0
				&& (s.staged.len >= image_agent_max_staged_layers_per_session
					|| s.staged[first_c].size_bytes > 0) {
				evict_idx = first_c
			}
		}
		if evict_idx < 0 { break }
		s.staged.delete(evict_idx)
		mut total := i64(0)
		for st in s.staged { total += st.size_bytes }
		s.staged_bytes = total
	}
}

fn (mut s ImageAgentSession) stage_layer(label string, kind string, rgba []u8, w int, h int, parent_id string) !ImageAgentStagedLayer {
	png := diffusion.encode_png(rgba, w, h, 4) or {
		return error('encode_png_failed')
	}
	png_b64 := base64.encode(png)
	sz := i64(png_b64.len)
	if sz > image_agent_max_staged_bytes_per_session {
		return error('staged_bytes_limit_reached')
	}
	s.compact_staged_for_budget(sz)
	if s.staged.len >= image_agent_max_staged_layers_per_session {
		return error('staged_layer_limit_reached')
	}
	if s.staged_bytes + sz > image_agent_max_staged_bytes_per_session {
		return error('staged_bytes_limit_reached')
	}
	_, prev_rgba, prev_w, prev_h, prev_id := s.current_working_image()
	diff_base, diff_base_status := compute_rgba_diff_info(rgba, w, h, s.base_rgba, s.base_width,
		s.base_height)
	mut diff_prev := -1.0
	mut diff_prev_status := 'no_previous_layer'
	if prev_id != 'base' {
		diff_prev, diff_prev_status = compute_rgba_diff_info(rgba, w, h, prev_rgba, prev_w, prev_h)
	}
	thumb := make_thumb_b64(rgba, w, h)
	s.staged_seq++
	lid := 'S${s.staged_seq}'
	clean_label := if label.trim_space().len > 0 {
		label.trim_space()
	} else {
		'${kind}_${lid}'
	}
	entry := ImageAgentStagedLayer{
		layer_id:         lid
		parent_id:        parent_id
		label:            clean_label
		kind:             kind
		png_b64:          png_b64
		thumb_b64:        thumb
		width:            w
		height:           h
		size_bytes:       sz
		diff_vs_base:     diff_base
		diff_base_status: diff_base_status
		diff_vs_prev:     diff_prev
		diff_prev_status: diff_prev_status
		prev_width:       prev_w
		prev_height:      prev_h
		committed:        false
	}
	s.staged << entry
	s.staged_bytes += sz
	return entry
}

struct ImageAgentToolOutcome {
	ok                    bool
	result_json           string
	staged_layer          ?ImageAgentStagedLayer
	preview_thumb_b64     string
	preview_layer_id      string
	preview_dims          string
	preview_ref_thumb_b64 string
	ui_action_json        string
	error_code            string
	summary               string
	pause_for_user        bool
	ask_question          string
	ask_options           []string
	allow_free_text       bool = true
}

fn canonical_agent_op_names(sel_only bool) []string {
	mut out := []string{}
	for spec in diffusion.canonical_image_op_schemas() {
		if !spec.server_exec {
			continue
		}
		if sel_only && !spec.op.starts_with('sel.') {
			continue
		}
		out << spec.op
	}
	return out
}

fn canonical_agent_op_enum_json(sel_only bool) string {
	names := canonical_agent_op_names(sel_only)
	mut quoted := []string{cap: names.len}
	for name in names {
		quoted << jstr(name)
	}
	return '[${quoted.join(',')}]'
}

fn canonical_agent_op_reference_text(sel_only bool) string {
	mut parts := []string{}
	for spec in diffusion.canonical_image_op_schemas() {
		if !spec.server_exec {
			continue
		}
		if sel_only && !spec.op.starts_with('sel.') {
			continue
		}
		mut meta := []string{}
		if spec.modes.len > 0 {
			meta << 'modes=${spec.modes.join('|')}'
		}
		if spec.numeric_params.len > 0 {
			meta << 'params=${spec.numeric_params.join(',')}'
		}
		if meta.len > 0 {
			parts << '${spec.op}(${meta.join(';')})'
		} else {
			parts << spec.op
		}
	}
	return parts.join(', ')
}

fn image_agent_tool_schemas_json() string {
	det_enum := canonical_agent_op_enum_json(false)
	sel_enum := canonical_agent_op_enum_json(true)
	det_desc := 'Apply deterministic server pixel ops via the canonical op batch executor and stage a new layer. Valid ops: ' +
		canonical_agent_op_reference_text(false) +
		'. Each item requires {"op":"<name>"} and accepts optional "mode" and numeric fields either inside "params" or at top level (e.g. {"op":"tone.hsl","params":{"saturation":0.2}}).'
	sel_desc := 'Build or refine a selection mask using canonical sel.* ops and stage the mask layer. Valid ops: ' +
		canonical_agent_op_reference_text(true) +
		'. Each item requires {"op":"<name>"} and accepts optional "mode" and numeric fields either inside "params" or at top level.'
	return '[' +
		'{"type":"function","function":{"name":"list_assets","description":"List available diffusion models, ControlNets, LoRAs, and preprocessors with readiness flags.","parameters":{"type":"object","properties":{}}}},' +
		'{"type":"function","function":{"name":"inspect_layer_stack","description":"Inspect the base image dimensions, mask status, client layer summary, and all staged layers in this session.","parameters":{"type":"object","properties":{}}}},' +
		'{"type":"function","function":{"name":"analyze_image_region","description":"Compute RGB/luma mean, std, min, and max statistics for a normalized [x1,y1,x2,y2] region.","parameters":{"type":"object","properties":{"x1":{"type":"number"},"y1":{"type":"number"},"x2":{"type":"number"},"y2":{"type":"number"},"layer_id":{"type":"string"}}}}},' +
		'{"type":"function","function":{"name":"run_deterministic_ops","description":${jstr(det_desc)},"parameters":{"type":"object","required":["ops"],"properties":{"label":{"type":"string"},"ops":{"type":"array","minItems":1,"items":{"type":"object","required":["op"],"additionalProperties":true,"properties":{"op":{"type":"string","enum":${det_enum}},"mode":{"type":"string"},"params":{"type":"object"}}}}}}}},' +
		'{"type":"function","function":{"name":"run_selection_mask","description":${jstr(sel_desc)},"parameters":{"type":"object","required":["ops"],"properties":{"label":{"type":"string"},"ops":{"type":"array","minItems":1,"items":{"type":"object","required":["op"],"additionalProperties":true,"properties":{"op":{"type":"string","enum":${sel_enum}},"mode":{"type":"string"},"params":{"type":"object"}}}}}}}},' +
		'{"type":"function","function":{"name":"run_preprocessor_preview","description":"Run a ControlNet preprocessor (canny, depth, normal, lineart, openpose, seg, etc.) and stage a preview layer.","parameters":{"type":"object","required":["preprocessor"],"properties":{"preprocessor":{"type":"string"},"label":{"type":"string"},"invert":{"type":"boolean"}}}}},' +
		'{"type":"function","function":{"name":"run_diffusion_edit","description":"Run a diffusion edit/inpaint pass using the active or specified model and stage the output layer.","parameters":{"type":"object","required":["prompt"],"properties":{"prompt":{"type":"string"},"negative_prompt":{"type":"string"},"model":{"type":"string"},"label":{"type":"string"},"strength":{"type":"number"},"steps":{"type":"integer"},"cfg_scale":{"type":"number"},"seed":{"type":"integer"}}}}},' +
		'{"type":"function","function":{"name":"run_upscale_detail","description":"Upscale and optionally apply auto-levels, unsharp-mask, CAS sharpening, or film grain, then stage the output layer.","parameters":{"type":"object","properties":{"scale":{"type":"number"},"resampler":{"type":"string","enum":["lanczos3","bicubic"]},"auto_levels":{"type":"boolean"},"sharpen_amount":{"type":"number","minimum":0,"maximum":4},"cas_amount":{"type":"number","minimum":0,"maximum":1},"grain_intensity":{"type":"number","minimum":0,"maximum":1},"grain_saturation_mix":{"type":"number","minimum":0,"maximum":1},"grain_seed":{"type":"integer"},"label":{"type":"string"}}}}},' +
		'{"type":"function","function":{"name":"control_studio","description":"Emit a structured interactive studio UI action to update controls, prompts, ControlNet settings, compare view, history, mask, or export dialog.","parameters":{"type":"object","required":["action"],"properties":{"action":{"type":"string","enum":["set_params","set_prompt","set_controlnet","apply_scan_to_art","toggle_compare","undo","redo","flatten","clear_mask","open_export"]},"params":{"type":"object"}}}}},' +
		'{"type":"function","function":{"name":"inspect_result","description":"Inspect metadata and mean absolute pixel diff vs base and previous layer so you can verify your edit.","parameters":{"type":"object","properties":{"layer_id":{"type":"string"}}}}},' +
		'{"type":"function","function":{"name":"ask_user","description":"Pause the session and ask the user a clarifying question with optional quick-reply choices.","parameters":{"type":"object","required":["question"],"properties":{"question":{"type":"string"},"options":{"type":"array","items":{"type":"string"}},"allow_free_text":{"type":"boolean"}}}}}' +
		']'
}

fn clamp_unit_f64(v f64, fallback f64) f64 {
	if math.is_nan(v) || math.is_inf(v, 0) {
		return fallback
	}
	if v < 0.0 {
		return 0.0
	}
	if v > 1.0 {
		return 1.0
	}
	return v
}

fn execute_agent_tool_call(mut s ImageAgentSession, tool_name string, args_json string, entry_epoch i64) ImageAgentToolOutcome {
	args_map := if args_json.trim_space().len > 0 {
		decode_json_object(args_json) or {
			return ImageAgentToolOutcome{
				ok:          false
				error_code:  'invalid_tool_args'
				result_json: '{"ok":false,"error_code":"invalid_tool_args"}'
				summary:     '${tool_name} invalid JSON args'
			}
		}
	} else {
		map[string]json2.Any{}
	}
	match tool_name {
		'list_assets' {
			snap := read_image_catalog_snapshot()
			res := '{"ok":true,"enabled":${snap.enabled},"active_model":${jstr(snap.active_model)},"active_arch":${jstr(snap.active_arch)},"models":${if snap.models_json.len > 0 {
				snap.models_json
			} else {
				'{"models":[]}'
			}},"controlnets":${if snap.controlnets_json.len > 0 {
				snap.controlnets_json
			} else {
				'{"controlnets":[]}'
			}},"loras":${if snap.loras_json.len > 0 {
				snap.loras_json
			} else {
				'{"loras":[]}'
			}},"preprocessors":${if snap.preprocessors_json.len > 0 {
				snap.preprocessors_json
			} else {
				'{"preprocessors":[]}'
			}}}'
			return ImageAgentToolOutcome{
				ok:          true
				result_json: res
				summary:     'Listed image studio assets'
			}
		}
		'inspect_layer_stack' {
			s.mu.@lock()
			mut rows := []string{cap: s.staged.len}
			for st in s.staged {
				rows << '{"layer_id":${jstr(st.layer_id)},"parent_id":${jstr(st.parent_id)},"label":${jstr(st.label)},"kind":${jstr(st.kind)},"width":${st.width},"height":${st.height},"committed":${st.committed}}'
			}
			res := '{"ok":true,"base_width":${s.base_width},"base_height":${s.base_height},"has_mask":${s.mask_b64.len > 0},"has_selection":${s.selection_b64.len > 0},"active_model":${jstr(s.active_model)},"staged_layers":[${rows.join(',')}],"client_layers_summary":${jstr(s.client_layers_sum)}}'
			staged_len := s.staged.len
			s.mu.unlock()
			return ImageAgentToolOutcome{
				ok:          true
				result_json: res
				summary:     'Inspected ${staged_len} staged layers'
			}
		}
		'analyze_image_region' {
			s.mu.@lock()
			_, rgba, w, h, lid := s.current_working_image()
			s.mu.unlock()
			if w <= 0 || h <= 0 || rgba.len < w * h * 4 {
				return ImageAgentToolOutcome{
					ok:          false
					error_code:  'no_image'
					result_json: '{"ok":false,"error_code":"no_image"}'
					summary:     'No image available to analyze'
				}
			}
			x1 := clamp_unit_f64(if v := args_map['x1'] { v.f64() } else { 0.0 }, 0.0)
			y1 := clamp_unit_f64(if v := args_map['y1'] { v.f64() } else { 0.0 }, 0.0)
			x2 := clamp_unit_f64(if v := args_map['x2'] { v.f64() } else { 1.0 }, 1.0)
			y2 := clamp_unit_f64(if v := args_map['y2'] { v.f64() } else { 1.0 }, 1.0)
			px0 := int(math.floor(math.min(x1, x2) * f64(w)))
			py0 := int(math.floor(math.min(y1, y2) * f64(h)))
			px1 := int(math.min(f64(w), math.max(f64(px0 + 1), math.ceil(math.max(x1, x2) * f64(w)))))
			py1 := int(math.min(f64(h), math.max(f64(py0 + 1), math.ceil(math.max(y1, y2) * f64(h)))))
			mut sr, mut sg, mut sb, mut sl := 0.0, 0.0, 0.0, 0.0
			mut sl2 := 0.0
			mut mn := 255
			mut mx := 0
			mut cnt := 0
			for y := py0; y < py1; y++ {
				for x := px0; x < px1; x++ {
					idx := (y * w + x) * 4
					r := int(rgba[idx])
					g := int(rgba[idx + 1])
					b := int(rgba[idx + 2])
					l := f64(r * 77 + g * 150 + b * 29) / 256.0
					sr += f64(r)
					sg += f64(g)
					sb += f64(b)
					sl += l
					sl2 += l * l
					li := int(l)
					if li < mn {
						mn = li
					}
					if li > mx {
						mx = li
					}
					cnt++
				}
			}
			if cnt == 0 {
				return ImageAgentToolOutcome{
					ok:          false
					error_code:  'empty_region'
					result_json: '{"ok":false,"error_code":"empty_region"}'
					summary:     'Region had zero pixels'
				}
			}
			fc := f64(cnt)
			ml := sl / fc
			variance := math.max(0.0, (sl2 / fc) - (ml * ml))
			std_l := math.sqrt(variance)
			res := '{"ok":true,"layer_id":${jstr(lid)},"pixels":${cnt},"mean_r":${sr / fc:.2f},"mean_g":${sg / fc:.2f},"mean_b":${sb / fc:.2f},"mean_luma":${ml:.2f},"std_luma":${std_l:.2f},"min_luma":${mn},"max_luma":${mx}}'
			thumb := make_thumb_b64(rgba, w, h)
			return ImageAgentToolOutcome{
				ok:                true
				result_json:       res
				preview_thumb_b64: thumb
				preview_layer_id:  lid
				preview_dims:      '${w}x${h}'
				summary:           'Analyzed region (${px1 - px0}x${py1 - py0}) on ${lid}'
			}
		}
		'run_deterministic_ops' {
			return exec_agent_deterministic_ops(mut s, args_map, false)
		}
		'run_selection_mask' {
			return exec_agent_deterministic_ops(mut s, args_map, true)
		}
		'run_preprocessor_preview' {
			return exec_agent_preprocessor_preview(mut s, args_map, entry_epoch)
		}
		'run_diffusion_edit' {
			return exec_agent_diffusion_edit(mut s, args_map, entry_epoch)
		}
		'run_upscale_detail' {
			return exec_agent_upscale_detail(mut s, args_map)
		}
		'control_studio' {
			action := (if v := args_map['action'] { v.str() } else { '' }).trim_space().to_lower()
			if action !in image_agent_allowed_ui_actions {
				return ImageAgentToolOutcome{
					ok:          false
					error_code:  'invalid_ui_action'
					result_json: '{"ok":false,"error_code":"invalid_ui_action","action":${jstr(action)}}'
					summary:     'Rejected unknown studio UI action'
				}
			}
			mut params_json := '{}'
			if pv := args_map['params'] {
				if pv is map[string]json2.Any {
					params_json = pv.json_str()
				} else if pv !is json2.Null {
					return ImageAgentToolOutcome{
						ok:          false
						error_code:  'invalid_ui_params'
						result_json: '{"ok":false,"error_code":"invalid_ui_params"}'
						summary:     'control_studio params must be an object'
					}
				}
			}
			ui_payload := '{"action":${jstr(action)},"params":${params_json}}'
			return ImageAgentToolOutcome{
				ok:             true
				ui_action_json: ui_payload
				result_json:    '{"ok":true,"action":${jstr(action)},"emitted":true}'
				summary:        'Emitted studio UI action ${action}'
			}
		}
		'inspect_result' {
			target_id := if v := args_map['layer_id'] { v.str().trim_space() } else { '' }
			mut found := ?ImageAgentStagedLayer(none)
			mut base_w := 0
			mut base_h := 0
			mut base_thumb := ''
			s.mu.@lock()
			base_w = s.base_width
			base_h = s.base_height
			base_thumb = s.base_thumb_b64
			if base_thumb.len == 0 && s.base_rgba.len >= base_w * base_h * 4 && base_w > 0
				&& base_h > 0 {
				base_thumb = make_thumb_b64(s.base_rgba, base_w, base_h)
				s.base_thumb_b64 = base_thumb
			}
			if target_id.len > 0 {
				for st in s.staged {
					if st.layer_id == target_id {
						found = st
						break
					}
				}
			} else if s.staged.len > 0 {
				found = s.staged[s.staged.len - 1]
			}
			if found != none || (target_id.len == 0 && base_w > 0 && base_h > 0) {
				s.edits_since_inspect = 0
				s.turns_since_inspect = 0
			}
			s.mu.unlock()
			if st := found {
				diff_fields := format_staged_diff_fields_json(st, base_w, base_h)
				res := '{"ok":true,"layer_id":${jstr(st.layer_id)},"parent_id":${jstr(st.parent_id)},"label":${jstr(st.label)},"kind":${jstr(st.kind)},"width":${st.width},"height":${st.height},${diff_fields},"committed":${st.committed}}'
				sum_diff := if st.diff_base_status == 'ok' && st.diff_vs_base >= 0.0 {
					'diff=${st.diff_vs_base:.2f}'
				} else {
					st.diff_base_status
				}
				ref_thumb := if base_thumb.len > 0 && st.thumb_b64.len > 0
					&& base_thumb != st.thumb_b64 {
					base_thumb
				} else {
					''
				}
				return ImageAgentToolOutcome{
					ok:                    true
					result_json:           res
					preview_thumb_b64:     st.thumb_b64
					preview_layer_id:      st.layer_id
					preview_dims:          '${st.width}x${st.height}'
					preview_ref_thumb_b64: ref_thumb
					summary:               'Inspected ${st.layer_id} (${sum_diff})'
				}
			}
			if target_id.len == 0 && base_w > 0 && base_h > 0 {
				res := '{"ok":true,"layer_id":"base","label":"base","kind":"image","width":${base_w},"height":${base_h},"mean_abs_diff_vs_base":0.000,"mean_abs_diff_vs_base_norm":0.0000,"mean_abs_diff_vs_prev":null,"mean_abs_diff_vs_prev_norm":null,"diff_status":"no_staged_layer","committed":true}'
				return ImageAgentToolOutcome{
					ok:                true
					result_json:       res
					preview_thumb_b64: base_thumb
					preview_layer_id:  'base'
					preview_dims:      '${base_w}x${base_h}'
					summary:           'Inspected base canvas (no staged layer)'
				}
			}
			return ImageAgentToolOutcome{
				ok:          false
				error_code:  'layer_not_found'
				result_json: '{"ok":false,"error_code":"layer_not_found"}'
				summary:     'Staged layer not found'
			}
		}
		'ask_user' {
			q := (if v := args_map['question'] { v.str().trim_space() } else { '' })
			if q.len == 0 {
				return ImageAgentToolOutcome{
					ok:          false
					error_code:  'missing_question'
					result_json: '{"ok":false,"error_code":"missing_question"}'
					summary:     'ask_user missing question'
				}
			}
			mut opts := []string{}
			if ov := args_map['options'] {
				if ov is []json2.Any {
					for item in ov.as_array() {
						if opts.len >= 8 {
							break
						}
						txt := item.str().trim_space()
						if txt.len > 0 {
							opts << txt
						}
					}
				}
			}
			allow_ft := if v := args_map['allow_free_text'] {
				if v is bool { v } else { true }
			} else {
				true
			}
			return ImageAgentToolOutcome{
				ok:              true
				result_json:     '{"ok":true,"status":"waiting_user"}'
				summary:         'Asking user for clarification'
				pause_for_user:  true
				ask_question:    q
				ask_options:     opts
				allow_free_text: allow_ft
			}
		}
		else {
			return ImageAgentToolOutcome{
				ok:          false
				error_code:  'unknown_tool'
				result_json: '{"ok":false,"error_code":"unknown_tool","tool":${jstr(tool_name)}}'
				summary:     'Rejected unknown tool'
			}
		}
	}
}

fn exec_agent_deterministic_ops(mut s ImageAgentSession, args_map map[string]json2.Any, sel_only bool) ImageAgentToolOutcome {
	s.mu.@lock()
	_, rgba, w, h, parent_id := s.current_working_image()
	sel_b64 := s.selection_b64
	s.mu.unlock()
	if w <= 0 || h <= 0 || rgba.len < w * h * 4 {
		return ImageAgentToolOutcome{
			ok:          false
			error_code:  'no_image'
			result_json: '{"ok":false,"error_code":"no_image"}'
			summary:     'No image available'
		}
	}
	ops_raw := args_map['ops'] or {
		return ImageAgentToolOutcome{
			ok:          false
			error_code:  'missing_ops'
			result_json: '{"ok":false,"error_code":"missing_ops"}'
			summary:     'Missing ops array'
		}
	}
	if ops_raw !is []json2.Any {
		return ImageAgentToolOutcome{
			ok:          false
			error_code:  'invalid_ops'
			result_json: '{"ok":false,"error_code":"invalid_ops"}'
			summary:     'ops must be an array'
		}
	}
	arr := ops_raw.as_array()
	if arr.len == 0 || arr.len > image_ops_max_ops {
		return ImageAgentToolOutcome{
			ok:          false
			error_code:  'ops_count_out_of_bounds'
			result_json: '{"ok":false,"error_code":"ops_count_out_of_bounds"}'
			summary:     'ops count out of bounds'
		}
	}
	mut ops := []diffusion.ImageOpItem{cap: arr.len}
	mut needs_subject := false
	for i, raw_item in arr {
		parsed := parse_image_op_item(raw_item, w, h) or {
			valid_enum := canonical_agent_op_enum_json(sel_only)
			reason := err.msg()
			return ImageAgentToolOutcome{
				ok:          false
				error_code:  'invalid_op'
				result_json: '{"ok":false,"error_code":"invalid_op","index":${i},"reason":${jstr(reason)},"valid_ops":${valid_enum}}'
				summary:     'Invalid op[${i}]: ${reason}'
			}
		}
		if sel_only && !parsed.op.to_lower().starts_with('sel.') {
			valid_enum := canonical_agent_op_enum_json(true)
			return ImageAgentToolOutcome{
				ok:          false
				error_code:  'non_selection_op'
				result_json: '{"ok":false,"error_code":"non_selection_op","index":${i},"op":${jstr(parsed.op)},"valid_ops":${valid_enum}}'
				summary:     'op[${i}] (${parsed.op}) is not a sel.* op'
			}
		}
		if parsed.op.to_lower() == 'sel.subject' {
			needs_subject = true
		}
		ops << parsed
	}
	sel := if sel_b64.len > 0 {
		decode_selection_mask_b64(sel_b64, w, h) or {
			return ImageAgentToolOutcome{
				ok:          false
				error_code:  'selection_mask_mismatch'
				result_json: '{"ok":false,"error_code":"selection_mask_mismatch","reason":${jstr(err.msg())}}'
				summary:     'Selection mask dimension mismatch'
			}
		}
	} else {
		[]u8{}
	}
	res := diffusion.execute_image_ops_batch(diffusion.ImageOpBatchRequest{
		rgba:       rgba
		width:      w
		height:     h
		selection:  sel
		ops:        ops
		subject_fn: if needs_subject { try_neural_subject_mask } else { unsafe { nil } }
	})
	if !res.ok {
		err_op := sanitize_agent_error_detail(res.error_op, 'unknown')
		err_reason := sanitize_agent_error_detail(res.error_reason, 'op execution failed')
		idx_str := if res.error_op_index >= 0 { '[${res.error_op_index}]' } else { '' }
		return ImageAgentToolOutcome{
			ok:          false
			error_code:  'ops_exec_failed'
			result_json: '{"ok":false,"error_code":"ops_exec_failed","index":${res.error_op_index},"op":${jstr(err_op)},"reason":${jstr(err_reason)}}'
			summary:     'Op${idx_str} (${err_op}) failed: ${err_reason}'
		}
	}
	label := if v := args_map['label'] { v.str() } else { if sel_only { 'Selection Mask' } else { 'Ops Edit' } }
	if sel_only {
		if !res.selection_active || res.selection_coverage <= 0.0 {
			return ImageAgentToolOutcome{ ok: false, error_code: 'empty_selection', result_json: '{"ok":false,"error_code":"empty_selection","selection_coverage":0}', summary: 'Selection matched 0 pixels' }
		}
		new_sel_b64 := encode_selection_mask_b64(res.selection, res.width, res.height) or { '' }
		mut mask_rgba := []u8{len: res.width * res.height * 4}
		for i := 0; i < res.width * res.height; i++ {
			v := if i < res.selection.len { res.selection[i] } else { u8(0) }
			mask_rgba[i * 4] = v
			mask_rgba[i * 4 + 1] = v
			mask_rgba[i * 4 + 2] = v
			mask_rgba[i * 4 + 3] = 255
		}
		s.mu.@lock()
		s.selection_b64 = new_sel_b64
		staged := s.stage_layer(label, 'mask', mask_rgba, res.width, res.height, parent_id) or {
			s.mu.unlock()
			return ImageAgentToolOutcome{
				ok:          false
				error_code:  err.msg()
				result_json: '{"ok":false,"error_code":${jstr(err.msg())}}'
				summary:     'Failed to stage mask'
			}
		}
		s.mu.unlock()
		return ImageAgentToolOutcome{
			ok:           true
			staged_layer: staged
			result_json:  '{"ok":true,"staged_layer_id":${jstr(staged.layer_id)},"kind":"mask","selection_active":${res.selection_active},"selection_coverage":${res.selection_coverage:.6f},"applied_count":${res.applied_count}}'
			summary:      'Staged mask ${staged.layer_id} (${res.applied_count} ops)'
		}
	}
	s.mu.@lock()
	base_w := s.base_width
	base_h := s.base_height
	if res.selection.len == res.width * res.height {
		s.selection_b64 = encode_selection_mask_b64(res.selection, res.width, res.height) or { s.selection_b64 }
	}
	staged := s.stage_layer(label, 'image', res.rgba, res.width, res.height, parent_id) or {
		s.mu.unlock()
		return ImageAgentToolOutcome{
			ok:          false
			error_code:  err.msg()
			result_json: '{"ok":false,"error_code":${jstr(err.msg())}}'
			summary:     'Failed to stage layer'
		}
	}
	s.mu.unlock()
	diff_fields := format_staged_diff_fields_json(staged, base_w, base_h)
	return ImageAgentToolOutcome{
		ok:           true
		staged_layer: staged
		result_json:  '{"ok":true,"staged_layer_id":${jstr(staged.layer_id)},"width":${staged.width},"height":${staged.height},"applied_count":${res.applied_count},${diff_fields}}'
		summary:      'Staged ${staged.layer_id} (${res.applied_count} ops)'
	}
}

fn exec_agent_preprocessor_preview(mut s ImageAgentSession, args_map map[string]json2.Any, entry_epoch i64) ImageAgentToolOutcome {
	s.mu.@lock()
	img_b64, _, _, _, parent_id := s.current_working_image()
	s.mu.unlock()
	if img_b64.len == 0 {
		return ImageAgentToolOutcome{
			ok:          false
			error_code:  'no_image'
			result_json: '{"ok":false,"error_code":"no_image"}'
			summary:     'No image available'
		}
	}
	pre_str := (if v := args_map['preprocessor'] { v.str() } else { '' }).trim_space().to_lower()
	kind := diffusion.parse_preprocessor_kind(pre_str) or {
		return ImageAgentToolOutcome{
			ok:          false
			error_code:  'invalid_preprocessor'
			result_json: '{"ok":false,"error_code":"invalid_preprocessor"}'
			summary:     'Invalid preprocessor'
		}
	}
	params := diffusion.PreprocParams{
		invert: if v := args_map['invert'] { v.bool() } else { false }
	}
	mut st := unsafe { global_image_state }
	st.mu.@lock()
	if get_image_interrupt_epoch() != entry_epoch {
		st.mu.unlock()
		return ImageAgentToolOutcome{
			ok:          false
			error_code:  'cancelled'
			result_json: '{"ok":false,"error_code":"cancelled"}'
			summary:     'Cancelled before preprocess'
		}
	}
	if !st.enabled || st.engine == unsafe { nil } {
		st.mu.unlock()
		return ImageAgentToolOutcome{
			ok:          false
			error_code:  'image_engine_unavailable'
			result_json: '{"ok":false,"error_code":"image_engine_unavailable"}'
			summary:     'Image engine unavailable'
		}
	}
	enc := st.engine.preprocess_image(img_b64, kind, params) or {
		update_image_health_snapshot_locked(st)
		st.mu.unlock()
		return ImageAgentToolOutcome{
			ok:          false
			error_code:  'preprocess_failed'
			result_json: '{"ok":false,"error_code":"preprocess_failed"}'
			summary:     'Preprocessor failed'
		}
	}
	update_image_health_snapshot_locked(st)
	st.mu.unlock()
	dec := diffusion.decode_image(enc.data) or {
		return ImageAgentToolOutcome{
			ok:          false
			error_code:  'decode_failed'
			result_json: '{"ok":false,"error_code":"decode_failed"}'
			summary:     'Decode preview failed'
		}
	}
	rgba := to_rgba_u8(dec) or {
		return ImageAgentToolOutcome{
			ok:          false
			error_code:  'decode_failed'
			result_json: '{"ok":false,"error_code":"decode_failed"}'
			summary:     'Convert preview RGBA failed'
		}
	}
	label := if v := args_map['label'] { v.str() } else { 'Preview: ${pre_str}' }
	s.mu.@lock()
	staged := s.stage_layer(label, 'preview', rgba, dec.width, dec.height, parent_id) or {
		s.mu.unlock()
		return ImageAgentToolOutcome{
			ok:          false
			error_code:  err.msg()
			result_json: '{"ok":false,"error_code":${jstr(err.msg())}}'
			summary:     'Failed to stage preview'
		}
	}
	s.mu.unlock()
	return ImageAgentToolOutcome{
		ok:           true
		staged_layer: staged
		result_json:  '{"ok":true,"staged_layer_id":${jstr(staged.layer_id)},"kind":"preview","preprocessor":${jstr(pre_str)},"width":${staged.width},"height":${staged.height}}'
		summary:      'Staged ${pre_str} preview ${staged.layer_id}'
	}
}

fn sanitize_agent_error_detail(raw string, fallback string) string {
	tr := raw.trim_space()
	if tr.len == 0 {
		return fallback
	}
	low := tr.to_lower()
	if low.contains('data:image') || low.contains('base64,') {
		return fallback
	}
	mut out := []u8{cap: if tr.len < 240 { tr.len } else { 240 }}
	for b in tr.bytes() {
		if out.len >= 240 {
			break
		}
		if b >= 0x20 && b != 0x7f {
			out << b
		} else {
			out << ` `
		}
	}
	cleaned := out.bytestr().trim_space()
	return if cleaned.len > 0 { cleaned } else { fallback }
}

fn resolve_agent_edit_dims(w int, h int, arch_name string) (int, int) {
	stride := match arch_name.trim_space().to_lower() {
		'sd35' { diffusion.arch_pixel_stride(.sd35) }
		'flux', 'flux1', 'flux2', 'flux3_klein' { diffusion.arch_pixel_stride(.flux1) }
		'qwen_image', 'qwen_image_21', 'qwen_image_v1' { diffusion.arch_pixel_stride(.qwen_image_21) }
		'sd15' { diffusion.arch_pixel_stride(.sd15) }
		'sdxl' { diffusion.arch_pixel_stride(.sdxl) }
		else { diffusion.arch_pixel_stride(.sdxl) }
	}
	return diffusion.snap_dim_to_stride(w, stride), diffusion.snap_dim_to_stride(h, stride)
}

fn exec_agent_diffusion_edit(mut s ImageAgentSession, args_map map[string]json2.Any, entry_epoch i64) ImageAgentToolOutcome {
	s.mu.@lock()
	if agent_grounding_required(s) {
		blocked := agent_grounding_block_outcome(s)
		s.mu.unlock()
		return blocked
	}
	img_b64, _, w, h, parent_id := s.current_working_image()
	active_model := s.active_model
	chosen_mask := if s.selection_b64.len > 0 { s.selection_b64 } else { s.mask_b64 }
	s.mu.unlock()
	if img_b64.len == 0 {
		return ImageAgentToolOutcome{
			ok:          false
			error_code:  'no_image'
			result_json: '{"ok":false,"error_code":"no_image"}'
			summary:     'No image available'
		}
	}
	if chosen_mask.len > 0 {
		_ = decode_selection_mask_b64(chosen_mask, w, h) or {
			return ImageAgentToolOutcome{
				ok:          false
				error_code:  'mask_dimension_mismatch'
				result_json: '{"ok":false,"error_code":"mask_dimension_mismatch","reason":${jstr(err.msg())}}'
				summary:     'Mask dimensions do not match working image'
			}
		}
	}
	prompt := (if v := args_map['prompt'] { v.str() } else { '' }).trim_space()
	if prompt.len == 0 {
		return ImageAgentToolOutcome{
			ok:          false
			error_code:  'missing_prompt'
			result_json: '{"ok":false,"error_code":"missing_prompt"}'
			summary:     'Diffusion edit missing prompt'
		}
	}
	model_name := if v := args_map['model'] {
		m := v.str().trim_space()
		if m.len > 0 { m } else { active_model }
	} else {
		active_model
	}
	defs := resolve_request_image_defaults(model_name)
	edit_w, edit_h := resolve_agent_edit_dims(w, h, lookup_image_model_arch(model_name))
	steps := if v := args_map['steps'] {
		sv := v.int()
		if sv >= 1 && sv <= 100 { sv } else { defs.steps }
	} else {
		defs.steps
	}
	cfg_sc := if v := args_map['cfg_scale'] {
		cv := f32(v.f64())
		if !math.is_nan(f64(cv)) && !math.is_inf(f64(cv), 0) && cv >= 0.0 && cv <= 30.0 {
			cv
		} else {
			defs.cfg_scale
		}
	} else {
		defs.cfg_scale
	}
	strength := if v := args_map['strength'] {
		sv := f32(v.f64())
		if !math.is_nan(f64(sv)) && !math.is_inf(f64(sv), 0) && sv > 0.0 && sv <= 1.0 {
			sv
		} else {
			f32(0.70)
		}
	} else {
		f32(0.70)
	}
	seed := if v := args_map['seed'] { v.i64() } else { i64(-1) }
	neg := if v := args_map['negative_prompt'] { v.str() } else { '' }
	edit_req := diffusion.ImageEditRequest{
		base: diffusion.ImageGenRequest{
			model:           model_name
			prompt:          prompt
			negative_prompt: neg
			n:               1
			width:           edit_w
			height:          edit_h
			steps:           steps
			cfg_scale:       cfg_sc
			sampler:         defs.sampler
			scheduler:       defs.scheduler
			seed:            seed
			output_format:   .png
		}
		image_b64: img_b64
		mask_b64:  chosen_mask
		strength:  strength
	}
	mut st := unsafe { global_image_state }
	st.mu.@lock()
	if get_image_interrupt_epoch() != entry_epoch {
		st.mu.unlock()
		return ImageAgentToolOutcome{
			ok:          false
			error_code:  'cancelled'
			result_json: '{"ok":false,"error_code":"cancelled"}'
			summary:     'Cancelled before diffusion edit'
		}
	}
	if !st.enabled || st.engine == unsafe { nil } {
		st.mu.unlock()
		return ImageAgentToolOutcome{
			ok:          false
			error_code:  'image_engine_unavailable'
			result_json: '{"ok":false,"error_code":"image_engine_unavailable"}'
			summary:     'Image engine unavailable'
		}
	}
	timeout_ms := get_image_gen_timeout_ms()
	begin_image_gen_watchdog(timeout_ms)
	res := st.engine.edit(edit_req) or {
		raw_err := err.msg()
		timed_out, cancelled := end_image_gen_watchdog(true, raw_err)
		update_image_health_snapshot_locked(st)
		st.mu.unlock()
		code := if timed_out {
			'image_generation_timeout'
		} else if cancelled {
			'image_generation_cancelled'
		} else {
			'image_edit_failed'
		}
		detail := sanitize_agent_error_detail(raw_err, code)
		return ImageAgentToolOutcome{
			ok:          false
			error_code:  code
			result_json: '{"ok":false,"error_code":${jstr(code)},"detail":${jstr(detail)},"reason":${jstr(detail)}}'
			summary:     'Diffusion edit failed (${code}): ${detail}'
		}
	}
	timed_out, _ := end_image_gen_watchdog(false, '')
	update_image_health_snapshot_locked(st)
	st.mu.unlock()
	if timed_out || res.images.len == 0 {
		code := if timed_out { 'image_generation_timeout' } else { 'empty_image_result' }
		return ImageAgentToolOutcome{
			ok:          false
			error_code:  code
			result_json: '{"ok":false,"error_code":${jstr(code)}}'
			summary:     'Diffusion edit returned no output'
		}
	}
	s.mu.@lock()
	s.diffusion_calls++
	s.edits_since_inspect++
	diff_calls_used := s.diffusion_calls
	s.mu.unlock()
	dec := diffusion.decode_image(res.images[0].data) or {
		return ImageAgentToolOutcome{
			ok:          false
			error_code:  'decode_failed'
			result_json: '{"ok":false,"error_code":"decode_failed"}'
			summary:     'Failed to decode diffusion output'
		}
	}
	rgba := to_rgba_u8(dec) or {
		return ImageAgentToolOutcome{
			ok:          false
			error_code:  'decode_failed'
			result_json: '{"ok":false,"error_code":"decode_failed"}'
			summary:     'Failed to convert diffusion output'
		}
	}
	label := if v := args_map['label'] { v.str() } else { 'Diffusion Edit' }
	s.mu.@lock()
	base_w := s.base_width
	base_h := s.base_height
	staged := s.stage_layer(label, 'image', rgba, dec.width, dec.height, parent_id) or {
		s.mu.unlock()
		return ImageAgentToolOutcome{
			ok:          false
			error_code:  err.msg()
			result_json: '{"ok":false,"error_code":${jstr(err.msg())}}'
			summary:     'Failed to stage diffusion output'
		}
	}
	s.mu.unlock()
	diff_fields := format_staged_diff_fields_json(staged, base_w, base_h)
	return ImageAgentToolOutcome{
		ok:           true
		staged_layer: staged
		result_json:  '{"ok":true,"staged_layer_id":${jstr(staged.layer_id)},"width":${staged.width},"height":${staged.height},"seed":${res.seed},"diffusion_calls_used":${diff_calls_used},${diff_fields}}'
		summary:      'Staged diffusion edit ${staged.layer_id}'
	}
}

fn exec_agent_upscale_detail(mut s ImageAgentSession, args_map map[string]json2.Any) ImageAgentToolOutcome {
	s.mu.@lock()
	_, rgba, w, h, parent_id := s.current_working_image()
	s.mu.unlock()
	if w <= 0 || h <= 0 || rgba.len < w * h * 4 {
		return ImageAgentToolOutcome{
			ok:          false
			error_code:  'no_image'
			result_json: '{"ok":false,"error_code":"no_image"}'
			summary:     'No image available'
		}
	}
	scale := if v := args_map['scale'] { f32(v.f64()) } else { f32(1.5) }
	if math.is_nan(f64(scale)) || math.is_inf(f64(scale), 0) || scale <= 0.0 || scale > 4.0 {
		return ImageAgentToolOutcome{
			ok:          false
			error_code:  'invalid_scale'
			result_json: '{"ok":false,"error_code":"invalid_scale"}'
			summary:     'Invalid upscale scale'
		}
	}
	dst_w := int(math.round(f64(w) * f64(scale)))
	dst_h := int(math.round(f64(h) * f64(scale)))
	if dst_w <= 0 || dst_h <= 0 || dst_w > max_postproc_api_dim || dst_h > max_postproc_api_dim
		|| i64(dst_w) * i64(dst_h) > max_postproc_api_pixels {
		return ImageAgentToolOutcome{
			ok:          false
			error_code:  'target_dims_out_of_bounds'
			result_json: '{"ok":false,"error_code":"target_dims_out_of_bounds"}'
			summary:     'Upscale target dims out of bounds'
		}
	}
	resampler := (if v := args_map['resampler'] { v.str() } else { 'lanczos3' }).trim_space().to_lower()
	if resampler != 'lanczos3' && resampler != 'bicubic' {
		return ImageAgentToolOutcome{
			ok:          false
			error_code:  'invalid_resampler'
			result_json: '{"ok":false,"error_code":"invalid_resampler"}'
			summary:     'Unsupported resampler'
		}
	}
	mut cur := diffusion.DecodedPixels{
		pixels:   rgba
		width:    w
		height:   h
		channels: 4
	}
	if dst_w != w || dst_h != h {
		cur = if resampler == 'bicubic' {
			diffusion.resize_bicubic(&cur, dst_w, dst_h) or {
				return ImageAgentToolOutcome{
					ok:          false
					error_code:  'resize_failed'
					result_json: '{"ok":false,"error_code":"resize_failed"}'
					summary:     'Upscale resize failed'
				}
			}
		} else {
			diffusion.resize_lanczos3(&cur, dst_w, dst_h) or {
				return ImageAgentToolOutcome{
					ok:          false
					error_code:  'resize_failed'
					result_json: '{"ok":false,"error_code":"resize_failed"}'
					summary:     'Upscale resize failed'
				}
			}
		}
	}
	if auto_lv := args_map['auto_levels'] {
		if auto_lv.bool() {
			cur = diffusion.apply_auto_levels(&cur) or {
				return ImageAgentToolOutcome{
					ok:          false
					error_code:  'auto_levels_failed'
					result_json: '{"ok":false,"error_code":"auto_levels_failed"}'
					summary:     'Auto levels failed'
				}
			}
		}
	}
	if sh := args_map['sharpen_amount'] {
		amt := f32(sh.f64())
		if math.is_nan(f64(amt)) || math.is_inf(f64(amt), 0) || amt < 0.0 || amt > 4.0 {
			return ImageAgentToolOutcome{
				ok:          false
				error_code:  'invalid_sharpen_amount'
				result_json: '{"ok":false,"error_code":"invalid_sharpen_amount"}'
				summary:     'Invalid sharpen_amount'
			}
		}
		if amt > 0.0 {
			cur = diffusion.apply_unsharp_mask(&cur, amt, 1, 0) or {
				return ImageAgentToolOutcome{
					ok:          false
					error_code:  'sharpen_failed'
					result_json: '{"ok":false,"error_code":"sharpen_failed"}'
					summary:     'Unsharp mask failed'
				}
			}
		}
	}
	if ca := args_map['cas_amount'] {
		amt := f32(ca.f64())
		if math.is_nan(f64(amt)) || math.is_inf(f64(amt), 0) || amt < 0.0 || amt > 1.0 {
			return ImageAgentToolOutcome{
				ok:          false
				error_code:  'invalid_cas_amount'
				result_json: '{"ok":false,"error_code":"invalid_cas_amount"}'
				summary:     'Invalid cas_amount'
			}
		}
		if amt > 0.0 {
			cur = diffusion.apply_cas_sharpen(&cur, amt) or {
				return ImageAgentToolOutcome{
					ok:          false
					error_code:  'cas_sharpen_failed'
					result_json: '{"ok":false,"error_code":"cas_sharpen_failed"}'
					summary:     'CAS sharpen failed'
				}
			}
		}
	}
	if gi := args_map['grain_intensity'] {
		intensity := f32(gi.f64())
		if math.is_nan(f64(intensity)) || math.is_inf(f64(intensity), 0) || intensity < 0.0
			|| intensity > 1.0 {
			return ImageAgentToolOutcome{
				ok:          false
				error_code:  'invalid_grain_intensity'
				result_json: '{"ok":false,"error_code":"invalid_grain_intensity"}'
				summary:     'Invalid grain_intensity'
			}
		}
		if intensity > 0.0 {
			mut sat_mix := f32(0.5)
			if sm := args_map['grain_saturation_mix'] {
				sv := f32(sm.f64())
				if math.is_nan(f64(sv)) || math.is_inf(f64(sv), 0) || sv < 0.0 || sv > 1.0 {
					return ImageAgentToolOutcome{
						ok:          false
						error_code:  'invalid_grain_saturation_mix'
						result_json: '{"ok":false,"error_code":"invalid_grain_saturation_mix"}'
						summary:     'Invalid grain_saturation_mix'
					}
				}
				sat_mix = sv
			}
			grain_seed := if gs := args_map['grain_seed'] { u64(gs.i64()) } else { u64(42) }
			cur = diffusion.apply_film_grain(&cur, intensity, sat_mix, grain_seed) or {
				return ImageAgentToolOutcome{
					ok:          false
					error_code:  'film_grain_failed'
					result_json: '{"ok":false,"error_code":"film_grain_failed"}'
					summary:     'Film grain failed'
				}
			}
		}
	}
	label := if v := args_map['label'] { v.str() } else { 'Upscale ${dst_w}x${dst_h}' }
	s.mu.@lock()
	staged := s.stage_layer(label, 'image', cur.pixels, cur.width, cur.height, parent_id) or {
		s.mu.unlock()
		return ImageAgentToolOutcome{
			ok:          false
			error_code:  err.msg()
			result_json: '{"ok":false,"error_code":${jstr(err.msg())}}'
			summary:     'Failed to stage upscale'
		}
	}
	s.mu.unlock()
	return ImageAgentToolOutcome{
		ok:           true
		staged_layer: staged
		result_json:  '{"ok":true,"staged_layer_id":${jstr(staged.layer_id)},"width":${staged.width},"height":${staged.height}}'
		summary:      'Staged upscale ${staged.layer_id} (${staged.width}x${staged.height})'
	}
}
