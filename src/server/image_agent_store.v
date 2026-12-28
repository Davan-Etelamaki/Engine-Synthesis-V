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
const image_agent_total_deadline_ms = i64(24) * 60 * 60 * 1000
const image_agent_max_messages = 64
const image_agent_max_history_seed = 20
const image_agent_max_history_item_chars = 2000
const image_agent_allowed_ui_actions = ['set_params', 'set_prompt', 'set_controlnet',
	'apply_scan_to_art', 'toggle_compare', 'undo', 'redo', 'flatten', 'clear_mask', 'open_export',
	'run_layer_ops', 'save_skill', 'delete_skill', 'snapshot_save', 'snapshot_restore', 'snapshot_list']

fn is_allowed_agent_ui_action_payload(payload_json string) bool {
	m := decode_json_object(payload_json) or {
		eprintln('[image-agent] warn=ui_action_json_decode_failed len=${payload_json.len}')
		return false
	}
	act := (if v := m['action'] { v.str() } else { '' }).trim_space().to_lower()
	return act.len > 0 && act in image_agent_allowed_ui_actions
}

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

struct ImageAgentClientLayer {
	id             string
	name           string
	kind           string
	visible        bool
	opacity        f64
	blend          string
	width          int
	height         int
	active         bool
	is_base        bool
	is_base_mask   bool
	clip           bool
	has_mask       bool
	agent_layer_id string
}

struct ImageAgentSession {
mut:
	mu                      sync.Mutex
	in_flight               int
	edit_active             bool
	session_id              string
	status                  string // 'running' | 'waiting_user' | 'completed' | 'cancelled' | 'error'
	created_ms              i64
	last_access_ms          i64
	active_model            string
	original_image_b64      string
	original_thumb_b64      string
	base_image_b64          string
	base_thumb_b64          string
	base_width              int
	base_height             int
	base_rgba               []u8
	mask_b64                string
	selection_b64           string
	selection_coverage      f64
	client_layers_sum       string
	client_layers_json      string
	client_skills_json      string
	client_undo_depth       int
	client_redo_depth       int
	client_active_layer_id  string
	client_loras_json       string
	client_controlnets_json string
	client_snapshot_names   []string
	batch_staged_layers     []ImageAgentStagedLayer
	original_goal           string
	messages                []ImageAgentMessage
	staged                  []ImageAgentStagedLayer
	staged_seq              int
	staged_bytes            i64
	turns_used              int
	canvas_epoch            int
	diffusion_calls         int
	edits_since_inspect     int
	turns_since_inspect     int
	grounding_every_edits   int
	grounding_every_turns   int
	pending_question        string
	pending_options         []string
	seen_mutating_calls     map[string]bool
	last_failed_op_sig      string
	frozen_system_prompt    string
	prev_layers_json        string
	verify_debt             AgentVerifyDebtState
	loop_guards             AgentLoopGuards
	compactor               AgentContextCompactor
	token_ledger            AgentTokenLedger
	stale_tracker           AgentStaleRenderTracker
	op_cache                AgentOpCache
	splice_gen              u64
	sse_ring                &AgentSseEventRing = unsafe { nil }
}

fn (s &ImageAgentSession) canvas_state_id() string {
	return 'canvas_v${s.canvas_epoch}'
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

fn is_dedup_guarded_agent_tool(tool_name string) bool {
	return tool_name in ['run_diffusion_edit', 'run_layer_ops', 'run_upscale_detail']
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

fn agent_active_mask_hash_locked(s &ImageAgentSession) string {
	if s.selection_b64.len > 0 {
		return 'sel:' + sha256.hexhash(s.selection_b64)[..16]
	}
	if s.mask_b64.len > 0 {
		return 'mask:' + sha256.hexhash(s.mask_b64)[..16]
	}
	return 'nomask'
}

fn agent_tool_call_fingerprint_with_state(tool_name string, args_json string, canvas_epoch int, mask_hash string) string {
	base_fp := agent_tool_call_fingerprint(tool_name, args_json)
	return sha256.hexhash('${base_fp}|ep:${canvas_epoch}|${mask_hash}')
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
		s.mu.@lock()
		fp := agent_tool_call_fingerprint_with_state(tool_name, args_json, s.canvas_epoch,
			agent_active_mask_hash_locked(s))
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

const image_agent_max_seen_mutating_calls = 512

fn record_agent_mutating_call_fingerprint(mut s ImageAgentSession, tool_name string, args_json string) {
	if !is_dedup_guarded_agent_tool(tool_name) {
		return
	}
	s.mu.@lock()
	fp := agent_tool_call_fingerprint_with_state(tool_name, args_json, s.canvas_epoch,
		agent_active_mask_hash_locked(s))
	if s.seen_mutating_calls.len >= image_agent_max_seen_mutating_calls && fp !in s.seen_mutating_calls {
		s.seen_mutating_calls.clear()
	}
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
		png_b64 := make_agent_preview_b64(rgba, px.width, px.height)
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

fn parse_single_agent_client_layer(im map[string]json2.Any) ImageAgentClientLayer {
	id := sanitize_agent_attachment_label(if v := im['id'] {
		if v is json2.Null { '' } else { v.str() }
	} else {
		''
	})
	raw_name := if v := im['name'] {
		if v is json2.Null { '' } else { v.str() }
	} else if v := im['label'] {
		if v is json2.Null { '' } else { v.str() }
	} else {
		''
	}
	name := sanitize_agent_attachment_label(raw_name)
	kind := sanitize_agent_attachment_label(if v := im['kind'] {
		if v is json2.Null { '' } else { v.str() }
	} else {
		''
	})
	visible := if v := im['visible'] {
		if v is bool { v } else { true }
	} else if v := im['vis'] {
		if v is bool { v } else { true }
	} else {
		true
	}
	opacity := if v := im['opacity'] {
		if v is json2.Null { 1.0 } else { clamp_unit_f64(v.f64(), 1.0) }
	} else if v := im['opac'] {
		if v is json2.Null { 1.0 } else { clamp_unit_f64(v.f64(), 1.0) }
	} else {
		1.0
	}
	raw_blend := if v := im['blend'] {
		if v is json2.Null { '' } else { v.str() }
	} else if v := im['blend_mode'] {
		if v is json2.Null { '' } else { v.str() }
	} else {
		''
	}
	blend := sanitize_agent_attachment_label(raw_blend)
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
	active := if v := im['active'] {
		if v is bool { v } else { false }
	} else {
		false
	}
	is_base := if v := im['is_base'] {
		if v is bool { v } else { false }
	} else if v := im['isBase'] {
		if v is bool { v } else { false }
	} else {
		false
	}
	is_base_mask := if v := im['is_base_mask'] {
		if v is bool { v } else { false }
	} else if v := im['isBaseMask'] {
		if v is bool { v } else { false }
	} else {
		false
	}
	clip := if v := im['clip'] {
		if v is bool { v } else { false }
	} else {
		false
	}
	has_mask := if v := im['has_mask'] {
		if v is bool { v } else { false }
	} else if v := im['hasMask'] {
		if v is bool { v } else { false }
	} else {
		false
	}
	raw_agent_lid := if v := im['agent_layer_id'] {
		if v is json2.Null { '' } else { v.str() }
	} else if v := im['agentLayerId'] {
		if v is json2.Null { '' } else { v.str() }
	} else {
		''
	}
	return ImageAgentClientLayer{
		id:             id
		name:           name
		kind:           kind
		visible:        visible
		opacity:        opacity
		blend:          blend
		width:          width
		height:         height
		active:         active
		is_base:        is_base
		is_base_mask:   is_base_mask
		clip:           clip
		has_mask:       has_mask
		agent_layer_id: sanitize_agent_attachment_label(raw_agent_lid)
	}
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
		l := parse_single_agent_client_layer(item.as_map())
		rows << '{"id":${jstr(l.id)},"name":${jstr(l.name)},"label":${jstr(l.name)},"kind":${jstr(l.kind)},"visible":${l.visible},"opacity":${l.opacity:.3f},"blend":${jstr(l.blend)},"blend_mode":${jstr(l.blend)},"width":${l.width},"height":${l.height},"active":${l.active},"is_base":${l.is_base},"is_base_mask":${l.is_base_mask},"clip":${l.clip},"has_mask":${l.has_mask},"agent_layer_id":${jstr(l.agent_layer_id)}}'
	}
	if rows.len == 0 {
		return '', '[]'
	}
	return '${rows.len} client layer(s)', '[${rows.join(',')}]'
}

fn sanitize_agent_snapshot_name(raw string) string {
	tr := raw.trim_space()
	if tr.len == 0 {
		return ''
	}
	mut out := []u8{cap: if tr.len < 48 { tr.len } else { 48 }}
	for b in tr.bytes() {
		if out.len >= 48 {
			break
		}
		if (b >= `a` && b <= `z`) || (b >= `A` && b <= `Z`) || (b >= `0` && b <= `9`)
			|| b == `.` || b == `_` || b == `-` {
			out << b
		} else {
			out << `_`
		}
	}
	return out.bytestr()
}

fn parse_agent_snapshot_names(req_map map[string]json2.Any) []string {
	raw_any := req_map['snapshot_names'] or { return []string{} }
	if raw_any is json2.Null || raw_any !is []json2.Any {
		return []string{}
	}
	arr := raw_any.as_array()
	if arr.len == 0 {
		return []string{}
	}
	max_items := 32
	mut out := []string{cap: if arr.len < max_items { arr.len } else { max_items }}
	mut seen := map[string]bool{}
	for item in arr {
		if out.len >= max_items {
			break
		}
		if item is json2.Null {
			continue
		}
		clean := sanitize_agent_snapshot_name(item.str())
		if clean.len == 0 || seen[clean] {
			continue
		}
		seen[clean] = true
		out << clean
	}
	return out
}

fn parse_agent_request_client_state(req_map map[string]json2.Any, mut sess ImageAgentSession) {
	if v := req_map['undo_depth'] {
		if v !is json2.Null {
			n := v.int()
			if n >= 0 {
				sess.client_undo_depth = n
			}
		}
	}
	if v := req_map['redo_depth'] {
		if v !is json2.Null {
			n := v.int()
			if n >= 0 {
				sess.client_redo_depth = n
			}
		}
	}
	if v := req_map['active_layer_id'] {
		if v !is json2.Null {
			lid := sanitize_agent_attachment_label(v.str())
			if lid.len > 0 {
				sess.client_active_layer_id = lid
			}
		}
	}
	if v := req_map['loras'] {
		if v is []json2.Any || v is map[string]json2.Any {
			sess.client_loras_json = v.json_str()
		} else if v is string {
			sess.client_loras_json = v.str().trim_space()
		}
	}
	if v := req_map['controlnets'] {
		if v is []json2.Any || v is map[string]json2.Any {
			sess.client_controlnets_json = v.json_str()
		} else if v is string {
			sess.client_controlnets_json = v.str().trim_space()
		}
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
		da := int(a[idx + 3]) - int(b[idx + 3])
		sum += i64(if dr < 0 { -dr } else { dr }) + i64(if dg < 0 { -dg } else { dg }) +
			i64(if db < 0 { -db } else { db }) + i64(if da < 0 { -da } else { da })
	}
	return f64(sum) / f64(i64(n_px) * 4), 'ok'
}

fn format_diff_value_and_status(diff f64, status string) (string, string) {
	if status == 'ok' && diff >= 0.0 {
		return '${diff:.3f}', '${diff / 255.0:.4f}'
	}
	return 'null', 'null'
}

fn format_staged_diff_fields_json(st &ImageAgentStagedLayer, base_w int, base_h int) string {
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

const image_agent_known_tool_names = [
	'list_assets',
	'inspect_layer_stack',
	'analyze_image_region',
	'run_deterministic_ops',
	'run_selection_mask',
	'run_layer_ops',
	'run_preprocessor_preview',
	'run_diffusion_edit',
	'run_upscale_detail',
	'control_studio',
	'inspect_result',
	'ask_user',
	'list_skills',
	'read_skill',
	'save_skill',
	'delete_skill',
	'batch',
	'web_search',
	'web_fetch',
]

fn is_known_agent_tool_name(name string) bool {
	return name in image_agent_known_tool_names
}

fn is_setup_only_agent_tool(name string) bool {
	return name in ['list_assets', 'inspect_layer_stack', 'list_skills', 'read_skill',
		'analyze_image_region', 'run_selection_mask', 'run_preprocessor_preview', 'control_studio']
}

fn original_anchor_thumb_b64(s &ImageAgentSession) string {
	if s.original_thumb_b64.len > 0 {
		return s.original_thumb_b64
	}
	return s.base_thumb_b64
}

fn latest_working_image_thumb_b64(s &ImageAgentSession) string {
	for i := s.staged.len - 1; i >= 0; i-- {
		st := s.staged[i]
		if !st.committed && st.kind == 'image' && st.thumb_b64.len > 0 {
			return st.thumb_b64
		}
	}
	return s.base_thumb_b64
}

fn latest_inspectable_staged_layer(s &ImageAgentSession) ?ImageAgentStagedLayer {
	for i := s.staged.len - 1; i >= 0; i-- {
		st := s.staged[i]
		if !st.committed && st.kind == 'image' {
			return st
		}
	}
	if s.staged.len > 0 {
		return s.staged[s.staged.len - 1]
	}
	return none
}

fn trim_agent_messages_locked(mut s ImageAgentSession) {
	if s.messages.len <= image_agent_max_messages {
		return
	}
	orig_b64 := original_anchor_thumb_b64(s)
	latest_b64 := latest_working_image_thumb_b64(s)
	mut anchor_idx := -1
	if orig_b64.len > 0 {
		for i, m in s.messages {
			if m.role == 'user' && m.images.len > 0 {
				for img in m.images {
					if img.b64 == orig_b64 {
						anchor_idx = i
						break
					}
				}
				if anchor_idx >= 0 {
					break
				}
			}
		}
	}
	if anchor_idx < 0 && s.messages[0].role == 'user' {
		anchor_idx = 0
	}
	if anchor_idx >= 0 {
		budget := image_agent_max_messages - 1
		if budget <= 0 {
			s.messages = [s.messages[anchor_idx]]
			return
		}
		mut start := s.messages.len - budget
		if start < 0 {
			return
		}
		for start < s.messages.len && s.messages[start].role != 'user' {
			start++
		}
		if start >= s.messages.len {
			start = s.messages.len - budget
			for start < s.messages.len && s.messages[start].role == 'tool' {
				start++
			}
		}
		if anchor_idx < start {
			mut anchor := s.messages[anchor_idx]
			mut seen_pinned := map[string]bool{}
			mut anchor_imgs := anchor.images.clone()
			mut has_latest := latest_b64.len == 0 || latest_b64 == orig_b64
			mut rescued_bytes := 0
			for img in anchor_imgs {
				rescued_bytes += img.b64.len
				if img.pinned && img.b64.len > 0 {
					seen_pinned[img.b64] = true
				}
				if !has_latest && img.b64 == latest_b64 {
					has_latest = true
				}
			}
			const_max_rescue_bytes := 8 * 1024 * 1024
			if !has_latest {
				for i := start; i < s.messages.len; i++ {
					for img in s.messages[i].images {
						if img.b64 == latest_b64 {
							has_latest = true
							break
						}
					}
					if has_latest {
						break
					}
				}
			}
			if !has_latest && latest_b64.len > 0
				&& rescued_bytes + latest_b64.len <= const_max_rescue_bytes {
				mut found_att := ImageAgentAttachment{
					b64:   latest_b64
					label: 'LATEST current image (preserved across history trim):'
				}
				for i := start - 1; i >= 0; i-- {
					mut matched := false
					for img in s.messages[i].images {
						if img.b64 == latest_b64 {
							found_att = img
							matched = true
							break
						}
					}
					if matched {
						break
					}
				}
				anchor_imgs << found_att
				rescued_bytes += found_att.b64.len
			}
			for i := 0; i < start; i++ {
				if i == anchor_idx || s.messages[i].role != 'user' {
					continue
				}
				for img in s.messages[i].images {
					if img.pinned && img.b64.len > 0 && !seen_pinned[img.b64] {
						if rescued_bytes + img.b64.len > const_max_rescue_bytes {
							continue
						}
						seen_pinned[img.b64] = true
						anchor_imgs << img
						rescued_bytes += img.b64.len
					}
				}
			}
			anchor = ImageAgentMessage{
				role:    anchor.role
				content: anchor.content
				images:  anchor_imgs
			}
			mut trimmed := []ImageAgentMessage{cap: 1 + (s.messages.len - start)}
			trimmed << anchor
			trimmed << s.messages[start..]
			s.messages.clear()
			s.messages = merge_adjacent_agent_user_messages(trimmed)
			return
		}
	}
	mut start := s.messages.len - image_agent_max_messages
	for start < s.messages.len && s.messages[start].role != 'user' {
		start++
	}
	if start >= s.messages.len {
		start = s.messages.len - image_agent_max_messages
		for start < s.messages.len && s.messages[start].role == 'tool' {
			start++
		}
	}
	mut kept_slice := s.messages[start..].clone()
	if latest_b64.len > 0 && latest_b64 != orig_b64 {
		mut in_kept := false
		for m in kept_slice {
			for img in m.images {
				if img.b64 == latest_b64 {
					in_kept = true
					break
				}
			}
			if in_kept {
				break
			}
		}
		if !in_kept {
			for i, m in kept_slice {
				if m.role == 'user' {
					mut imgs := m.images.clone()
					imgs << ImageAgentAttachment{
						b64:   latest_b64
						label: 'LATEST current image (preserved across history trim):'
					}
					kept_slice[i] = ImageAgentMessage{
						role:    m.role
						content: m.content
						images:  imgs
					}
					break
				}
			}
		}
	}
	s.messages = merge_adjacent_agent_user_messages(kept_slice)
}

fn is_synthetic_vision_message(content string) bool {
	t := content.trim_space()
	return t.starts_with('Downscaled preview thumbnail') || t.starts_with('Visual preview')
		|| t.starts_with('Grounding check') || t.starts_with('LATEST current image')
}

fn strip_synthetic_vision_paragraphs(content string) string {
	trimmed := content.trim_space()
	if trimmed.len == 0 {
		return ''
	}
	parts := trimmed.split('\n\n')
	mut kept := []string{cap: parts.len}
	for part in parts {
		p := part.trim_space()
		if p.len == 0 || is_synthetic_vision_message(p) {
			continue
		}
		kept << p
	}
	return kept.join('\n\n')
}

fn compact_client_layers_summary(client_layers_json string) string {
	raw := client_layers_json.trim_space()
	if raw.len == 0 || raw == '[]' {
		return ''
	}
	dec := json2.decode[json2.Any](raw) or { return '' }
	if dec !is []json2.Any {
		return ''
	}
	arr := dec.as_array()
	if arr.len == 0 {
		return ''
	}
	max_items := 24
	mut parts := []string{cap: if arr.len < max_items { arr.len } else { max_items }}
	for item in arr {
		if parts.len >= max_items {
			parts << '+${arr.len - max_items} more'
			break
		}
		if item !is map[string]json2.Any {
			continue
		}
		im := item.as_map()
		id := (if v := im['id'] {
			if v is json2.Null { '' } else { v.str() }
		} else {
			''
		}).trim_space()
		label := (if v := im['label'] {
			if v is json2.Null { '' } else { v.str() }
		} else {
			''
		}).trim_space()
		kind := (if v := im['kind'] {
			if v is json2.Null { '' } else { v.str() }
		} else {
			''
		}).trim_space()
		visible := if v := im['visible'] {
			if v is bool { v } else { true }
		} else {
			true
		}
		head := if id.len > 0 && label.len > 0 && label != id {
			'${id}:${label}'
		} else if id.len > 0 {
			id
		} else if label.len > 0 {
			label
		} else {
			'layer'
		}
		vis_str := if visible { 'visible' } else { 'hidden' }
		meta := if kind.len > 0 { '${kind},${vis_str}' } else { vis_str }
		parts << '${head}(${meta})'
	}
	return parts.join(', ')
}

fn should_count_diffusion_attempt(tool_name string, outcome &ImageAgentToolOutcome) bool {
	if tool_name != 'run_diffusion_edit' {
		return false
	}
	if outcome.ok {
		return true
	}
	return outcome.error_code !in ['grounding_required', 'missing_prompt', 'model_not_loaded',
		'invalid_dimensions', 'invalid_loras', 'duplicate_tool_call', 'parallel_diffusion_rejected']
}

fn summarize_agent_tool_call(tool_name string, args_json string) string {
	args_map := if args_json.trim_space().len > 0 {
		decode_json_object(args_json) or { return 'Running ${tool_name}' }
	} else {
		map[string]json2.Any{}
	}
	match tool_name {
		'list_assets' {
			return 'Listing available models, ControlNets, LoRAs, and preprocessors'
		}
		'inspect_layer_stack' {
			return 'Inspecting canvas and staged layer stack'
		}
		'analyze_image_region' {
			if rv := args_map['region'] {
				if rv is []json2.Any && rv.as_array().len == 4 {
					ra := rv.as_array()
					return 'analyze_image_region [${ra[0].f64():.2f},${ra[1].f64():.2f},${ra[2].f64():.2f},${ra[3].f64():.2f}]'
				}
			}
			x1 := if v := args_map['x1'] { v.f64() } else { 0.0 }
			y1 := if v := args_map['y1'] { v.f64() } else { 0.0 }
			x2 := if v := args_map['x2'] { v.f64() } else { 1.0 }
			y2 := if v := args_map['y2'] { v.f64() } else { 1.0 }
			return 'analyze_image_region [${x1:.2f},${y1:.2f},${x2:.2f},${y2:.2f}]'
		}
		'run_deterministic_ops', 'run_selection_mask' {
			ops_any := args_map['ops'] or { return 'Running ${tool_name}' }
			if ops_any !is []json2.Any {
				return 'Running ${tool_name}'
			}
			arr := ops_any.as_array()
			if arr.len == 0 {
				return 'Running ${tool_name}'
			}
			mut parts := []string{cap: if arr.len < 4 { arr.len } else { 4 }}
			for i, item in arr {
				if i >= 4 {
					parts << '+${arr.len - 4} more'
					break
				}
				if item !is map[string]json2.Any {
					continue
				}
				om := item.as_map()
				op_name := (if v := om['op'] { v.str() } else { '' }).trim_space()
				if op_name.len == 0 {
					continue
				}
				pm := if pv := om['params'] {
					if pv is map[string]json2.Any { pv.as_map() } else { map[string]json2.Any{} }
				} else {
					map[string]json2.Any{}
				}
				mut kvs := []string{}
				for key in ['blur', 'blur_radius', 'white', 'white_point', 'black', 'gamma', 'lightness',
					'saturation', 'hue', 'amount', 'strength', 'scale', 'degrees', 'threshold'] {
					if kv := om[key] {
						kvs << '${key}=${kv.f64():.2g}'
					} else if pv := pm[key] {
						kvs << '${key}=${pv.f64():.2g}'
					}
				}
				rv_opt := if rv := om['region'] {
					?json2.Any(rv)
				} else if pv := pm['region'] {
					?json2.Any(pv)
				} else {
					none
				}
				if rv := rv_opt {
					if rv is []json2.Any && rv.as_array().len == 4 {
						ra := rv.as_array()
						kvs << '[${ra[0].f64():.2g},${ra[1].f64():.2g},${ra[2].f64():.2g},${ra[3].f64():.2g}]'
					}
				}
				if kvs.len > 0 {
					parts << '${op_name} (${kvs.join(', ')})'
				} else {
					parts << op_name
				}
			}
			if parts.len > 0 {
				return parts.join('; ')
			}
			return 'Running ${tool_name}'
		}
		'run_layer_ops' {
			ops_any := args_map['ops'] or { return 'Applying layer ops' }
			if ops_any !is []json2.Any {
				return 'Applying layer ops'
			}
			return 'Applying ${ops_any.as_array().len} layer op(s)'
		}
		'run_preprocessor_preview' {
			pre := (if v := args_map['preprocessor'] { v.str() } else { '' }).trim_space().to_lower()
			inv := if v := args_map['invert'] { v.bool() } else { false }
			if inv {
				return 'preprocessor: ${pre} (invert)'
			}
			return 'preprocessor: ${pre}'
		}
		'run_diffusion_edit' {
			mut details := []string{}
			if v := args_map['model'] {
				ms := v.str().trim_space()
				if ms.len > 0 && ms.len <= 48 {
					details << 'model=${ms}'
				}
			}
			if v := args_map['steps'] {
				details << 'steps=${v.int()}'
			}
			if v := args_map['cfg_scale'] {
				details << 'cfg=${v.f64():.1f}'
			}
			if v := args_map['strength'] {
				details << 'strength=${v.f64():.2f}'
			}
			if details.len > 0 {
				return 'run_diffusion_edit (${details.join(', ')})'
			}
			return 'run_diffusion_edit'
		}
		'run_upscale_detail' {
			mut details := []string{}
			if v := args_map['scale'] {
				details << 'scale=${v.f64():.2f}x'
			}
			if v := args_map['resampler'] {
				rs := v.str().trim_space().to_lower()
				if rs.len > 0 && rs.len <= 16 {
					details << rs
				}
			}
			if v := args_map['sharpen_amount'] {
				if v.f64() > 0.0 {
					details << 'sharpen=${v.f64():.2f}'
				}
			}
			if v := args_map['cas_amount'] {
				if v.f64() > 0.0 {
					details << 'cas=${v.f64():.2f}'
				}
			}
			if v := args_map['grain_intensity'] {
				if v.f64() > 0.0 {
					details << 'grain=${v.f64():.2f}'
				}
			}
			if details.len > 0 {
				return 'run_upscale_detail (${details.join(', ')})'
			}
			return 'run_upscale_detail'
		}
		'control_studio' {
			act := (if v := args_map['action'] { v.str() } else { '' }).trim_space().to_lower()
			return if act.len > 0 { 'control_studio: ${act}' } else { 'control_studio' }
		}
		'inspect_result' {
			if lids_v := args_map['layer_ids'] {
				if lids_v is []json2.Any && lids_v.as_array().len > 0 {
					return 'Sweeping ${lids_v.as_array().len} layer(s)'
				}
			}
			lid := (if v := args_map['layer_id'] { v.str() } else { '' }).trim_space()
			mut tags := []string{}
			if rv := args_map['region'] {
				if rv is []json2.Any && rv.as_array().len == 4 {
					tags << 'zoom'
				}
			}
			if dv := args_map['diff_overlay'] {
				if dv is bool && dv {
					tags << 'diff_overlay'
				}
			}
			suffix := if tags.len > 0 { ' (${tags.join('+')})' } else { '' }
			return if lid.len > 0 {
				'Inspecting result ${lid}${suffix}'
			} else {
				'Inspecting latest staged result${suffix}'
			}
		}
		'ask_user' {
			return 'Asking user for clarification'
		}
		'list_skills' {
			return 'Listing agent skills'
		}
		'read_skill' {
			id := (if v := args_map['id'] { v.str() } else { '' }).trim_space().to_lower()
			return if id.len > 0 { 'Reading skill ${id}' } else { 'Reading agent skill' }
		}
		'save_skill' {
			id := (if v := args_map['id'] { v.str() } else { '' }).trim_space().to_lower()
			return if id.len > 0 { 'Saving skill ${id}' } else { 'Saving agent skill' }
		}
		'delete_skill' {
			id := (if v := args_map['id'] { v.str() } else { '' }).trim_space().to_lower()
			return if id.len > 0 { 'Deleting skill ${id}' } else { 'Deleting agent skill' }
		}
		'batch' {
			if sv := args_map['steps'] {
				if sv is []json2.Any {
					return 'Running batch (${sv.as_array().len} steps)'
				}
			}
			return 'Running batched tool steps'
		}
		'web_search' {
			return 'Searching the web'
		}
		'web_fetch' {
			return 'Fetching web page'
		}
		else {
			return 'Running ${tool_name}'
		}
	}
}
