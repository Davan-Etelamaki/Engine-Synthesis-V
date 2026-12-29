// Core state types, limits, and request-parsing helpers for the stateless
// Agentic Image Edit Session (/v1/image/agent/edit & /commit).
module image_agent
import server.image_agent.critic
import server.infra
import server.wire

import crypto.sha256
import diffusion.imaging
import json2
import time

pub const image_agent_max_staged_layers_per_session = 64
const image_agent_max_staged_bytes_per_session = i64(96) * 1024 * 1024
const image_agent_max_thumb_dim = critic.image_agent_max_thumb_dim
pub const image_agent_max_ref_attachments = critic.image_agent_max_ref_attachments
const image_agent_max_ref_b64_bytes = 20 * 1024 * 1024
const image_agent_per_turn_timeout_ms = i64(60_000)
pub const image_agent_total_deadline_ms = i64(24) * 60 * 60 * 1000
pub const image_agent_max_messages = 64
pub const image_agent_max_history_seed = 20
pub const image_agent_max_history_item_chars = 2000
pub const image_agent_allowed_ui_actions = ['set_params', 'set_prompt', 'set_controlnet',
	'apply_scan_to_art', 'toggle_compare', 'undo', 'redo', 'flatten', 'clear_mask', 'open_export',
	'run_layer_ops', 'save_skill', 'delete_skill', 'snapshot_save', 'snapshot_restore', 'snapshot_list']

fn is_allowed_agent_ui_action_payload(payload_json string) bool {
	m := wire.decode_json_object(payload_json) or {
		eprintln('[image-agent] warn=ui_action_json_decode_failed len=${payload_json.len}')
		return false
	}
	act := (if v := m['action'] { v.str() } else { '' }).trim_space().to_lower()
	return act.len > 0 && act in image_agent_allowed_ui_actions
}

pub type ImageAgentStagedLayer = critic.ImageAgentStagedLayer
pub type ImageAgentAttachment = critic.ImageAgentAttachment
pub type ImageAgentMessage = critic.ImageAgentMessage
pub type ImageAgentToolCall = critic.ImageAgentToolCall
pub type ImageAgentClientLayer = wire.ImageAgentClientLayer
pub type ImageAgentSession = critic.ImageAgentSession

pub fn sanitize_agent_session_id(raw string) string {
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

pub fn clamp_agent_max_turns(raw int) int {
	if raw <= 0 {
		return 0
	}
	return raw
}

fn is_dedup_guarded_agent_tool(tool_name string) bool {
	return tool_name in ['run_diffusion_edit', 'run_layer_ops', 'run_upscale_detail']
}


pub fn agent_tool_call_fingerprint(tool_name string, args_json string) string {
	trimmed := args_json.trim_space()
	canonical := if trimmed.len == 0 {
		'{}'
	} else if dec := json2.decode[json2.Any](trimmed) {
		infra.canonical_json_any(dec)
	} else {
		trimmed
	}
	return sha256.hexhash('${tool_name}:${canonical}')
}

pub fn agent_active_mask_hash_locked(s &ImageAgentSession) string {
	if s.selection_b64.len > 0 {
		return 'sel:' + sha256.hexhash(s.selection_b64)[..16]
	}
	if s.mask_b64.len > 0 {
		return 'mask:' + sha256.hexhash(s.mask_b64)[..16]
	}
	return 'nomask'
}

pub fn agent_tool_call_fingerprint_with_state(tool_name string, args_json string, canvas_epoch int, mask_hash string) string {
	base_fp := agent_tool_call_fingerprint(tool_name, args_json)
	return sha256.hexhash('${base_fp}|ep:${canvas_epoch}|${mask_hash}')
}

pub fn check_agent_tool_guards(mut s ImageAgentSession, tool_name string, args_json string, turn_diffusion_calls int) ?ImageAgentToolOutcome {
	if tool_name == 'run_diffusion_edit' && turn_diffusion_calls >= 1 {
		msg := 'Only one run_diffusion_edit call is allowed per turn. Inspect the result of the first edit before deciding whether another pass is needed.'
		return ImageAgentToolOutcome{
			ok:          false
			error_code:  'parallel_diffusion_rejected'
			result_json: '{"ok":false,"error_code":"parallel_diffusion_rejected","message":${wire.jstr(msg)}}'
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
				result_json: '{"ok":false,"error_code":"duplicate_tool_call","tool":${wire.jstr(tool_name)},"message":${wire.jstr(msg)}}'
				summary:     msg
			}
		}
	}
	return none
}

const image_agent_max_seen_mutating_calls = 512

pub fn record_agent_mutating_call_fingerprint(mut s ImageAgentSession, tool_name string, args_json string) {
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

pub fn normalize_reasoning_effort(raw string) string {
	return match raw.trim_space().to_lower() {
		'low' { 'low' }
		'high' { 'high' }
		else { 'medium' }
	}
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
		px := imaging.decode_bounded_image_b64(raw_b64, 'reference_image')!
		rgba := imaging.to_rgba_u8(px)!
		png_b64 := critic.make_agent_preview_b64(rgba, px.width, px.height)
		if png_b64.len == 0 {
			return error('reference_images[${i}] failed PNG normalization')
		}
		raw_label := if lv := im['label'] {
			if lv is json2.Null { '' } else { lv.str() }
		} else {
			''
		}
		clean_label := critic.sanitize_agent_attachment_label(raw_label)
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


pub fn parse_agent_chat_history(req_map map[string]json2.Any) []ImageAgentMessage {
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
		content := infra.sanitize_agent_history_text(raw_content, image_agent_max_history_item_chars)
		if content.len == 0 {
			continue
		}
		if valid.len > 0 && valid[valid.len - 1].role == role {
			merged := '${valid[valid.len - 1].content}\n\n${content}'
			valid[valid.len - 1] = ImageAgentMessage{
				role:    role
				content: infra.sanitize_agent_history_text(merged, image_agent_max_history_item_chars)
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

pub fn parse_agent_client_layers_json(req_map map[string]json2.Any) (string, string) {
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
		l := critic.parse_single_agent_client_layer(item.as_map())
		rows << '{"id":${wire.jstr(l.id)},"name":${wire.jstr(l.name)},"label":${wire.jstr(l.name)},"kind":${wire.jstr(l.kind)},"visible":${l.visible},"opacity":${l.opacity:.3f},"blend":${wire.jstr(l.blend)},"blend_mode":${wire.jstr(l.blend)},"width":${l.width},"height":${l.height},"active":${l.active},"is_base":${l.is_base},"is_base_mask":${l.is_base_mask},"clip":${l.clip},"has_mask":${l.has_mask},"agent_layer_id":${wire.jstr(l.agent_layer_id)}}'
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

pub fn parse_agent_snapshot_names(req_map map[string]json2.Any) []string {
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
			lid := critic.sanitize_agent_attachment_label(v.str())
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

pub const image_agent_known_tool_names = critic.image_agent_known_tool_names

fn is_known_agent_tool_name(name string) bool {
	return critic.is_known_agent_tool_name(name)
}

pub fn is_setup_only_agent_tool(name string) bool {
	return name in ['list_assets', 'inspect_layer_stack', 'list_skills', 'read_skill',
		'analyze_image_region', 'run_selection_mask', 'run_preprocessor_preview', 'control_studio']
}

pub fn trim_agent_messages_locked(mut s ImageAgentSession) {
	if s.messages.len <= image_agent_max_messages {
		return
	}
	orig_b64 := critic.original_anchor_thumb_b64(s)
	latest_b64 := critic.latest_working_image_thumb_b64(s)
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
			s.messages = critic.merge_adjacent_agent_user_messages(trimmed)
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
	s.messages = critic.merge_adjacent_agent_user_messages(kept_slice)
}

pub fn should_count_diffusion_attempt(tool_name string, outcome &ImageAgentToolOutcome) bool {
	if tool_name != 'run_diffusion_edit' {
		return false
	}
	if outcome.ok {
		return true
	}
	return outcome.error_code !in ['grounding_required', 'missing_prompt', 'model_not_loaded',
		'invalid_dimensions', 'invalid_loras', 'duplicate_tool_call', 'parallel_diffusion_rejected']
}

pub fn summarize_agent_tool_call(tool_name string, args_json string) string {
	args_map := if args_json.trim_space().len > 0 {
		wire.decode_json_object(args_json) or { return 'Running ${tool_name}' }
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
				if dv is bool {
					if dv {
						tags << 'diff_overlay'
					}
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
