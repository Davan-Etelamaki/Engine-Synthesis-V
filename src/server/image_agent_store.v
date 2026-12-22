// Core state types, limits, and request-parsing helpers for the stateless
// Agentic Image Edit Session (/v1/image/agent/edit & /commit).
module server

import crypto.sha256
import json2
import sync
import time

const image_agent_max_staged_layers_per_session = 64
const image_agent_max_staged_bytes_per_session = i64(96) * 1024 * 1024
const image_agent_max_thumb_dim = 512
const image_agent_max_ref_attachments = 8
const image_agent_max_ref_b64_bytes = 20 * 1024 * 1024
const image_agent_per_turn_timeout_ms = i64(60_000)
const image_agent_total_deadline_ms = i64(10) * 60 * 1000
const image_agent_default_max_turns = 12
const image_agent_max_turns_cap = 16
const image_agent_max_diffusion_calls = 4
const image_agent_max_messages = 64
const image_agent_max_history_seed = 20
const image_agent_max_history_item_chars = 2000
const image_agent_allowed_ui_actions = ['set_params', 'set_prompt', 'set_controlnet',
	'apply_scan_to_art', 'toggle_compare', 'undo', 'redo', 'flatten', 'clear_mask', 'open_export',
	'run_layer_ops', 'save_skill', 'delete_skill']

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
	b64    string
	label  string
	pinned bool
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
	mu                    sync.Mutex
	in_flight             int
	edit_active           bool
	session_id            string
	status                string // 'running' | 'waiting_user' | 'completed' | 'cancelled' | 'error'
	created_ms            i64
	last_access_ms        i64
	active_model          string
	base_image_b64        string
	base_thumb_b64        string
	base_width            int
	base_height           int
	base_rgba             []u8
	mask_b64              string
	selection_b64         string
	client_layers_sum     string
	client_layers_json    string
	client_skills_json    string
	original_goal         string
	messages              []ImageAgentMessage
	staged                []ImageAgentStagedLayer
	staged_seq            int
	staged_bytes          i64
	turns_used            int
	diffusion_calls       int
	edits_since_inspect   int
	turns_since_inspect   int
	grounding_every_edits int
	grounding_every_turns int
	pending_question      string
	pending_options       []string
	seen_mutating_calls   map[string]bool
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
		return image_agent_default_max_turns
	}
	if raw > image_agent_max_turns_cap {
		return image_agent_max_turns_cap
	}
	return raw
}

fn is_dedup_guarded_agent_tool(tool_name string) bool {
	return tool_name in ['run_diffusion_edit', 'run_layer_ops']
}

fn canonical_json_any(v json2.Any) string {
	if v is map[string]json2.Any {
		m := v.as_map()
		mut keys := m.keys()
		keys.sort()
		mut parts := []string{cap: keys.len}
		for k in keys {
			parts << '${jstr(k)}:${canonical_json_any(m[k] or { json2.Null{} })}'
		}
		return '{${parts.join(',')}}'
	}
	if v is []json2.Any {
		arr := v.as_array()
		mut parts := []string{cap: arr.len}
		for item in arr {
			parts << canonical_json_any(item)
		}
		return '[${parts.join(',')}]'
	}
	return v.json_str()
}

fn agent_tool_call_fingerprint(tool_name string, args_json string) string {
	trimmed := args_json.trim_space()
	canonical := if trimmed.len == 0 {
		'{}'
	} else if dec := json2.decode[json2.Any](trimmed) {
		canonical_json_any(dec)
	} else {
		trimmed
	}
	return sha256.hexhash('${tool_name}:${canonical}')
}

fn check_agent_tool_guards(mut s ImageAgentSession, tool_name string, args_json string, turn_diffusion_calls int) ?ImageAgentToolOutcome {
	if tool_name == 'run_diffusion_edit' && turn_diffusion_calls >= 1 {
		msg := 'Only one run_diffusion_edit call is allowed per turn. Inspect the result of the first edit before deciding whether another pass is needed.'
		return ImageAgentToolOutcome{
			ok:          false
			error_code:  'parallel_diffusion_rejected'
			result_json: '{"ok":false,"error_code":"parallel_diffusion_rejected","message":${jstr(msg)}}'
			summary:     msg
		}
	}
	if is_dedup_guarded_agent_tool(tool_name) {
		fp := agent_tool_call_fingerprint(tool_name, args_json)
		s.mu.@lock()
		seen := s.seen_mutating_calls[fp]
		s.mu.unlock()
		if seen {
			msg := 'Duplicate identical ${tool_name} call rejected. Change your strategy or parameters, or stop and report your best result to the user.'
			return ImageAgentToolOutcome{
				ok:          false
				error_code:  'duplicate_tool_call'
				result_json: '{"ok":false,"error_code":"duplicate_tool_call","tool":${jstr(tool_name)},"message":${jstr(msg)}}'
				summary:     msg
			}
		}
	}
	return none
}

fn record_agent_mutating_call_fingerprint(mut s ImageAgentSession, tool_name string, args_json string) {
	if !is_dedup_guarded_agent_tool(tool_name) {
		return
	}
	fp := agent_tool_call_fingerprint(tool_name, args_json)
	s.mu.@lock()
	s.seen_mutating_calls[fp] = true
	s.mu.unlock()
}

fn normalize_reasoning_effort(raw string) string {
	return match raw.trim_space().to_lower() {
		'low' { 'low' }
		'high' { 'high' }
		else { 'medium' }
	}
}

fn sanitize_agent_attachment_label(raw string) string {
	tr := raw.trim_space()
	if tr.len == 0 {
		return ''
	}
	mut out := []u8{cap: if tr.len < 64 { tr.len } else { 64 }}
	for b in tr.bytes() {
		if out.len >= 64 {
			break
		}
		if b >= 0x20 && b != 0x7f {
			out << b
		}
	}
	return out.bytestr().trim_space()
}

fn parse_agent_reference_images(req_map map[string]json2.Any) ![]ImageAgentAttachment {
	raw_any := req_map['reference_images'] or { return []ImageAgentAttachment{} }
	if raw_any is json2.Null {
		return []ImageAgentAttachment{}
	}
	if raw_any !is []json2.Any {
		return error('reference_images must be an array')
	}
	arr := raw_any.as_array()
	if arr.len == 0 {
		return []ImageAgentAttachment{}
	}
	if arr.len > image_agent_max_ref_attachments {
		return error('reference_images exceeds max ${image_agent_max_ref_attachments} attachments')
	}
	mut out := []ImageAgentAttachment{cap: arr.len}
	for i, item in arr {
		if item !is map[string]json2.Any {
			return error('reference_images[${i}] must be an object')
		}
		im := item.as_map()
		raw_b64 := if v := im['image_b64'] {
			if v is json2.Null { '' } else { v.str().trim_space() }
		} else {
			''
		}
		if raw_b64.len == 0 {
			return error('reference_images[${i}].image_b64 is required')
		}
		if raw_b64.len > image_agent_max_ref_b64_bytes {
			return error('reference_images[${i}].image_b64 exceeds ${image_agent_max_ref_b64_bytes} bytes')
		}
		px := decode_bounded_image_b64(raw_b64, 'reference_image')!
		rgba := to_rgba_u8(px)!
		png_b64 := make_thumb_b64(rgba, px.width, px.height)
		if png_b64.len == 0 {
			return error('reference_images[${i}] failed PNG normalization')
		}
		raw_label := if lv := im['label'] {
			if lv is json2.Null { '' } else { lv.str() }
		} else {
			''
		}
		clean_label := sanitize_agent_attachment_label(raw_label)
		label := if clean_label.len > 0 {
			'User reference ${i + 1}: ${clean_label}'
		} else {
			'User reference ${i + 1}'
		}
		out << ImageAgentAttachment{
			b64:    png_b64
			label:  label
			pinned: true
		}
	}
	return out
}

fn sanitize_agent_history_text(raw string, max_chars int) string {
	tr := raw.trim_space()
	if tr.len == 0 || max_chars <= 0 {
		return ''
	}
	if tr.len <= max_chars {
		return tr
	}
	mut end := max_chars
	// Back up off UTF-8 continuation bytes so we never split a multi-byte character.
	for end > 0 && (tr[end] & 0xc0) == 0x80 {
		end--
	}
	return tr[..end].trim_space()
}

fn parse_agent_chat_history(req_map map[string]json2.Any) []ImageAgentMessage {
	raw_any := req_map['chat_history'] or { return []ImageAgentMessage{} }
	if raw_any is json2.Null || raw_any !is []json2.Any {
		return []ImageAgentMessage{}
	}
	arr := raw_any.as_array()
	if arr.len == 0 {
		return []ImageAgentMessage{}
	}
	mut valid := []ImageAgentMessage{cap: arr.len}
	for item in arr {
		if item !is map[string]json2.Any {
			continue
		}
		im := item.as_map()
		role := if rv := im['role'] {
			if rv is json2.Null { '' } else { rv.str().trim_space().to_lower() }
		} else {
			''
		}
		if role !in ['user', 'assistant'] {
			continue
		}
		raw_content := if cv := im['content'] {
			if cv is json2.Null { '' } else { cv.str() }
		} else {
			''
		}
		content := sanitize_agent_history_text(raw_content, image_agent_max_history_item_chars)
		if content.len == 0 {
			continue
		}
		if valid.len > 0 && valid[valid.len - 1].role == role {
			merged := '${valid[valid.len - 1].content}\n\n${content}'
			valid[valid.len - 1] = ImageAgentMessage{
				role:    role
				content: sanitize_agent_history_text(merged, image_agent_max_history_item_chars)
			}
		} else {
			valid << ImageAgentMessage{
				role:    role
				content: content
			}
		}
	}
	if valid.len > image_agent_max_history_seed {
		return valid[valid.len - image_agent_max_history_seed..].clone()
	}
	return valid
}

fn parse_agent_client_layers_json(req_map map[string]json2.Any) (string, string) {
	raw_any := req_map['layers'] or { return '', '[]' }
	if raw_any is json2.Null || raw_any !is []json2.Any {
		return '', '[]'
	}
	arr := raw_any.as_array()
	if arr.len == 0 {
		return '', '[]'
	}
	max_items := 64
	mut rows := []string{cap: if arr.len < max_items { arr.len } else { max_items }}
	for item in arr {
		if rows.len >= max_items {
			break
		}
		if item !is map[string]json2.Any {
			continue
		}
		im := item.as_map()
		id := sanitize_agent_attachment_label(if v := im['id'] {
			if v is json2.Null { '' } else { v.str() }
		} else {
			''
		})
		label := sanitize_agent_attachment_label(if v := im['label'] {
			if v is json2.Null { '' } else { v.str() }
		} else {
			''
		})
		kind := sanitize_agent_attachment_label(if v := im['kind'] {
			if v is json2.Null { '' } else { v.str() }
		} else {
			''
		})
		visible := if v := im['visible'] {
			if v is bool { v } else { true }
		} else {
			true
		}
		opacity := if v := im['opacity'] {
			if v is json2.Null { 1.0 } else { clamp_unit_f64(v.f64(), 1.0) }
		} else {
			1.0
		}
		blend_mode := sanitize_agent_attachment_label(if v := im['blend_mode'] {
			if v is json2.Null { '' } else { v.str() }
		} else {
			''
		})
		width := if v := im['width'] {
			if v is json2.Null {
				0
			} else {
				w := v.int()
				if w > 0 { w } else { 0 }
			}
		} else {
			0
		}
		height := if v := im['height'] {
			if v is json2.Null {
				0
			} else {
				h := v.int()
				if h > 0 { h } else { 0 }
			}
		} else {
			0
		}
		rows << '{"id":${jstr(id)},"label":${jstr(label)},"kind":${jstr(kind)},"visible":${visible},"opacity":${opacity:.3f},"blend_mode":${jstr(blend_mode)},"width":${width},"height":${height}}'
	}
	if rows.len == 0 {
		return '', '[]'
	}
	return '${rows.len} client layer(s)', '[${rows.join(',')}]'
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
