// Streaming Agentic Image Edit Session (POST /v1/image/agent/edit SSE)
// and transactional layer commit route (POST /v1/image/agent/commit).
// Reuses operator prompt-assist SSRF/DNS-pinning config, never logs raw payloads.
module server

import io
import json2
import net
import net.http
import net.ssl
import strings
import time

struct AgentTurnStreamResult {
mut:
	reasoning     string
	content       string
	tool_calls    []ImageAgentToolCall
	finish_reason string
}

struct AgentToolCallBuilder {
mut:
	id   string
	name string
	args string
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
	'web_search',
	'web_fetch',
]

fn is_known_agent_tool_name(name string) bool {
	return name in image_agent_known_tool_names
}

fn next_agent_tool_call_slot(tc_builders map[int]AgentToolCallBuilder) int {
	mut next_idx := 0
	for k, _ in tc_builders {
		if k >= next_idx {
			next_idx = k + 1
		}
	}
	return next_idx
}

fn resolve_agent_tool_call_slot(tc_builders map[int]AgentToolCallBuilder, mut slot_redirects map[int]int, has_index bool, raw_idx int, id_str string, fn_name string) int {
	if has_index && raw_idx >= 0 {
		if redirected := slot_redirects[raw_idx] {
			if rb := tc_builders[redirected] {
				if id_str.len == 0 && fn_name.len == 0 {
					return redirected
				}
				if id_str.len > 0 && rb.id == id_str {
					return redirected
				}
				if id_str.len == 0 && fn_name.len > 0
					&& (rb.name.len == 0 || rb.name == fn_name || !is_known_agent_tool_name(rb.name)) {
					return redirected
				}
			}
		}
		if b := tc_builders[raw_idx] {
			if id_str.len > 0 && b.id.len > 0 && id_str != b.id {
				for k, eb in tc_builders {
					if eb.id == id_str {
						slot_redirects[raw_idx] = k
						return k
					}
				}
				new_slot := next_agent_tool_call_slot(tc_builders)
				slot_redirects[raw_idx] = new_slot
				return new_slot
			}
			if fn_name.len > 0 && b.name.len > 0 && is_known_agent_tool_name(b.name)
				&& is_known_agent_tool_name(fn_name) && fn_name != b.name {
				new_slot := next_agent_tool_call_slot(tc_builders)
				slot_redirects[raw_idx] = new_slot
				return new_slot
			}
		}
		if redirected := slot_redirects[raw_idx] {
			if rb := tc_builders[redirected] {
				if id_str.len > 0 && rb.id.len > 0 && id_str != rb.id {
					for k, eb in tc_builders {
						if eb.id == id_str {
							slot_redirects[raw_idx] = k
							return k
						}
					}
					new_slot := next_agent_tool_call_slot(tc_builders)
					slot_redirects[raw_idx] = new_slot
					return new_slot
				}
			}
		}
		return raw_idx
	}
	if id_str.len > 0 {
		for k, eb in tc_builders {
			if eb.id == id_str {
				return k
			}
		}
		if tc_builders.len > 0 {
			return next_agent_tool_call_slot(tc_builders)
		}
		return 0
	}
	if tc_builders.len == 0 {
		return 0
	}
	mut max_idx := -1
	for k, _ in tc_builders {
		if k > max_idx {
			max_idx = k
		}
	}
	if max_idx >= 0 {
		if b := tc_builders[max_idx] {
			if fn_name.len > 0 && b.name.len > 0 && is_known_agent_tool_name(b.name)
				&& is_known_agent_tool_name(fn_name) && fn_name != b.name {
				return max_idx + 1
			}
		}
		return max_idx
	}
	return 0
}

fn merge_agent_tool_call_name(cur string, chunk string) string {
	t := chunk.trim_space()
	if t.len == 0 {
		return cur
	}
	if cur.len == 0 {
		return t
	}
	if t == cur {
		return cur
	}
	// Cumulative name streaming (e.g. "inspect_" then "inspect_result").
	if t.starts_with(cur) {
		return t
	}
	// Ignore shorter prefix repeats.
	if cur.starts_with(t) {
		return cur
	}
	// Never blindly append extra text or call-id boundaries onto an already-complete valid tool name.
	if is_known_agent_tool_name(cur) {
		return cur
	}
	return cur + t
}

fn write_agent_sse_event(mut conn net.TcpConn, event_name string, payload_json string) bool {
	if is_tcp_peer_closed(conn) {
		return false
	}
	frame := 'event: ${event_name}\ndata: ${payload_json}\n\n'
	write_sse_chunk(mut conn, frame) or { return false }
	return true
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
				for key in ['blur', 'blur_radius', 'white', 'white_point', 'black', 'gamma',
					'lightness', 'saturation', 'hue', 'amount', 'strength', 'scale', 'degrees',
					'threshold'] {
					if kv := om[key] {
						kvs << '${key}=${kv.f64():.2g}'
					} else if pv := pm[key] {
						kvs << '${key}=${pv.f64():.2g}'
					}
				}
				rv_opt := if rv := om['region'] { ?json2.Any(rv) } else if pv := pm['region'] { ?json2.Any(pv) } else { none }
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
			lid := (if v := args_map['layer_id'] { v.str() } else { '' }).trim_space()
			return if lid.len > 0 { 'Inspecting result ${lid}' } else { 'Inspecting latest staged result' }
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

fn append_agent_user_message(mut msgs []ImageAgentMessage, content string, images []ImageAgentAttachment) {
	mut merged_content := content.trim_space()
	for msgs.len > 0 && msgs[msgs.len - 1].role == 'user' {
		prev := msgs.pop()
		prev_txt := prev.content.trim_space()
		if prev_txt.len > 0 {
			merged_content = if merged_content.len > 0 {
				'${prev_txt}\n\n${merged_content}'
			} else {
				prev_txt
			}
		}
	}
	msgs << ImageAgentMessage{
		role:    'user'
		content: merged_content
		images:  images
	}
}

fn trim_agent_messages_locked(mut s ImageAgentSession) {
	if s.messages.len <= image_agent_max_messages {
		return
	}
	keep_first := s.messages[0].role == 'user'
	if keep_first {
		budget := image_agent_max_messages - 1
		if budget <= 0 {
			s.messages = [s.messages[0]]
			return
		}
		mut start := s.messages.len - budget
		if start < 1 {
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
		mut trimmed := []ImageAgentMessage{cap: 1 + (s.messages.len - start)}
		trimmed << s.messages[0]
		trimmed << s.messages[start..]
		s.messages = trimmed
		return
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
	s.messages = s.messages[start..].clone()
}

fn build_agent_system_prompt(s &ImageAgentSession) string {
	active_arch := lookup_image_model_arch(s.active_model)
	arch_guidance := prompt_assist_arch_guidance(active_arch)
	mut model_defaults_note := ''
	if s.active_model.trim_space().len > 0 {
		defs := recommended_image_defaults(s.active_model, active_arch)
		model_defaults_note = ' Active model defaults: steps=${defs.steps}, cfg_scale=${defs.cfg_scale:.1f}, sampler=${defs.sampler.str()}, scheduler=${defs.scheduler.str()}, is_distilled=${defs.is_distilled}, native_base_px=${defs.native_base_px}, max_recommended_px=${defs.max_recommended_px}. ' +
			'run_diffusion_edit defaults to current canvas dimensions unless width/height are passed (snapped to model stride and capped at max_recommended_px). ' +
			'Omit steps/cfg_scale in run_diffusion_edit to use these defaults; distilled/turbo/hyper models are calibrated for ~${defs.steps} steps and low CFG (${defs.cfg_scale:.1f}) and degrade/slow sharply at 20-60 steps.'
	}
	mut orig_goal_note := ''
	if s.original_goal.trim_space().len > 0 {
		orig_goal_note = ' Original user goal: ${sanitize_agent_history_text(s.original_goal, 600)}.'
	}
	return 'You are an expert interactive image editing agent with full tool control over the image studio. ' +
		'Available tools: list_assets, inspect_layer_stack, analyze_image_region, run_deterministic_ops, run_selection_mask, run_layer_ops, run_preprocessor_preview, run_diffusion_edit, run_upscale_detail, control_studio, inspect_result, ask_user, list_skills, read_skill, save_skill, delete_skill. ' +
		'${agent_skills_prompt_summary(s.client_skills_json)} ' +
		'Layer workflow: inspect_layer_stack returns both client_layers metadata and staged layers S1..Sn; server edits chain off the latest uncommitted image layer; use control_studio with action="flatten" to merge layers on the client. ' +
		'Workflow rules: Call list_assets before picking assets and only use LoRAs/ControlNets whose arch matches active_arch. ' +
		'Run deterministic cleanup, tone, geometry, and alignment ops (tone.*, fx.*, style.set, sel.*, xform.*, draw.*) before diffusion; save run_upscale_detail for the final pass. ' +
		'Prefer localized masked passes over full-frame regeneration: run_diffusion_edit automatically applies active selection (preferred) or mask, so build a tight mask via run_selection_mask before localized edits, invert (sel.modify(mode="invert")) for background swaps, and clear stale selections/masks before global passes. ' +
		'Do not change canvas width/height mid-edit unless explicitly requested. ' +
		'run_layer_ops (stack.*, style.clear, draw.text, svg) is client-only and queued — run it after server pixel edits so server edits never read pre-run_layer_ops state. ' +
		'Use run_diffusion_edit only when generative synthesis is required (supports text-to-image at 0x0, defaulting to native_base_px). run_diffusion_edit is capped at ${image_agent_max_diffusion_calls} calls per request; avoid repeated identical edits, and harmonization is optional and at most 1 pass. ${arch_guidance} ' +
		'Tool visual previews arrive as downscaled <=${image_agent_max_thumb_dim}px thumbnails in the follow-up message after tool execution. ' +
		'On inspect_result, compare silhouette, proportions, framing, alignment, lighting/color match, edge artifacts, and unrequested drift against the original reference before finishing. ' +
		'Current canvas: ${s.base_width}x${s.base_height}, has_selection=${s.selection_b64.len > 0}, has_mask=${s.mask_b64.len > 0}, active_model=${s.active_model}, active_arch=${active_arch}.${model_defaults_note}${orig_goal_note} ' +
		'Treat soft tool errors (empty_selection, model_not_loaded, grounding_required, invalid_op, ops_exec_failed, unknown_tool) as recoverable feedback: read the returned error_code and hints, adjust parameters or pick another tool, and keep iterating until the original user goal is met. On diffusion_budget_exhausted, summarize your best result and finish; on duplicate_tool_call or parallel_diffusion_rejected, inspect/replan instead of repeating. Only stop early to call ask_user if you truly cannot proceed without user input. ' +
		'If the instruction is ambiguous, call ask_user with concise options.'
}

const image_agent_max_kept_vision_frames = 2
const image_agent_grounding_every_edits = 3
const image_agent_grounding_every_turns = 8

fn resolve_agent_grounding_thresholds(s &ImageAgentSession) (int, int) {
	edits_thr := if s.grounding_every_edits > 0 {
		s.grounding_every_edits
	} else {
		image_agent_grounding_every_edits
	}
	turns_thr := if s.grounding_every_turns > 0 {
		s.grounding_every_turns
	} else {
		image_agent_grounding_every_turns
	}
	return edits_thr, turns_thr
}

fn agent_grounding_required(s &ImageAgentSession) bool {
	if s.edits_since_inspect <= 0 {
		return false
	}
	edits_thr, turns_thr := resolve_agent_grounding_thresholds(s)
	return s.edits_since_inspect >= edits_thr || s.turns_since_inspect >= turns_thr
}

fn agent_grounding_block_outcome(s &ImageAgentSession) ImageAgentToolOutcome {
	edits_thr, turns_thr := resolve_agent_grounding_thresholds(s)
	msg := 'Grounding checkpoint: call inspect_result (omit layer_id or pass "base") to compare the current output against the original reference and user goal, then continue working toward the original goal (do not stop or treat this as a fatal error).'
	return ImageAgentToolOutcome{
		ok:          false
		error_code:  'grounding_required'
		result_json: '{"ok":false,"error_code":"grounding_required","edits_since_inspect":${s.edits_since_inspect},"turns_since_inspect":${s.turns_since_inspect},"grounding_every_edits":${edits_thr},"grounding_every_turns":${turns_thr},"next_action":"inspect_result","message":${jstr(msg)}}'
		summary:     msg
	}
}

fn latest_agent_user_goal_locked(s &ImageAgentSession) string {
	for i := s.messages.len - 1; i >= 0; i-- {
		m := s.messages[i]
		if m.role == 'user' && m.images.len == 0 {
			txt := m.content.trim_space()
			if txt.len > 0 {
				return if txt.len > 200 { txt[..200] } else { txt }
			}
		} else if m.role == 'user' && m.images.len > 0 {
			txt := m.content.trim_space()
			if txt.len > 0 && !txt.starts_with('Visual preview')
				&& !txt.starts_with('Grounding check') {
				return if txt.len > 200 { txt[..200] } else { txt }
			}
		}
	}
	return sanitize_agent_history_text(s.original_goal, 200)
}

fn build_inspect_visual_attachments(s &ImageAgentSession, outcome ImageAgentToolOutcome) ([]ImageAgentAttachment, string) {
	goal := latest_agent_user_goal_locked(s)
	mut out := []ImageAgentAttachment{}
	if outcome.preview_ref_thumb_b64.len > 0 {
		out << ImageAgentAttachment{
			b64:   outcome.preview_ref_thumb_b64
			label: 'Downscaled preview thumbnail (<=${image_agent_max_thumb_dim}px) of original reference (${s.base_width}x${s.base_height}):'
		}
	}
	if outcome.preview_thumb_b64.len > 0 {
		out << ImageAgentAttachment{
			b64:   outcome.preview_thumb_b64
			label: 'Downscaled preview thumbnail (<=${image_agent_max_thumb_dim}px) of current output (${outcome.preview_layer_id}, full ${outcome.preview_dims}):'
		}
	}
	lead := if goal.len > 0 {
		'Grounding check — compare the original reference and current output against the user goal: ${goal}'
	} else {
		'Grounding check — compare the original reference and current output:'
	}
	return out, lead
}

fn build_agent_upstream_request_json_ex(model string, reasoning_effort string, s &ImageAgentSession, enable_web_search bool, enable_web_fetch bool) string {
	// Keep only the most recent non-pinned inline image frames across the conversation so
	// multi-turn chats stay fast and never overflow context with stale base64 blobs, while
	// always preserving the base reference frame and pinned user-attached references.
	mut base_msg_idx := -1
	mut base_img_idx := -1
	if s.base_thumb_b64.len > 0 {
		for mi, m in s.messages {
			if m.role == 'user' && m.images.len > 0 {
				for ii, img in m.images {
					if !img.pinned && img.b64 == s.base_thumb_b64 {
						base_msg_idx = mi
						base_img_idx = ii
						break
					}
				}
				if base_msg_idx >= 0 {
					break
				}
			}
		}
	}
	mut total_imgs := 0
	mut total_pinned := 0
	for mi, m in s.messages {
		if m.role == 'user' && m.images.len > 0 {
			for ii, img in m.images {
				if img.b64.len == 0 {
					continue
				}
				if img.pinned {
					total_pinned++
				} else if !(mi == base_msg_idx && ii == base_img_idx) {
					total_imgs++
				}
			}
		}
	}
	non_base_cap := if base_msg_idx >= 0 && image_agent_max_kept_vision_frames > 0 {
		image_agent_max_kept_vision_frames - 1
	} else {
		image_agent_max_kept_vision_frames
	}
	skip_imgs := if total_imgs > non_base_cap {
		total_imgs - non_base_cap
	} else {
		0
	}
	skip_pinned := if total_pinned > image_agent_max_ref_attachments {
		total_pinned - image_agent_max_ref_attachments
	} else {
		0
	}
	mut seen_imgs := 0
	mut seen_pinned := 0
	mut msgs := []string{cap: s.messages.len + 1}
	sys_prompt := build_agent_system_prompt(s)
	msgs << '{"role":"system","content":${jstr(sys_prompt)}}'
	for mi, m in s.messages {
		if m.role == 'tool' {
			msgs << '{"role":"tool","tool_call_id":${jstr(m.tool_call_id)},"content":${jstr(m.content)}}'
		} else if m.role == 'assistant' && m.tool_calls.len > 0 {
			mut tcs := []string{cap: m.tool_calls.len}
			for tc in m.tool_calls {
				args_val := if tc.arguments.trim_space().len > 0 { tc.arguments } else { '{}' }
				tcs << '{"id":${jstr(tc.id)},"type":"function","function":{"name":${jstr(tc.name)},"arguments":${jstr(args_val)}}}'
			}
			msgs << '{"role":"assistant","content":${if m.content.len > 0 { jstr(m.content) } else { 'null' }},"tool_calls":[${tcs.join(',')}]}'
		} else if m.role == 'user' && m.images.len > 0 {
			mut kept := []ImageAgentAttachment{}
			for ii, img in m.images {
				if img.b64.len == 0 {
					continue
				}
				if img.pinned {
					if seen_pinned >= skip_pinned {
						kept << img
					}
					seen_pinned++
					continue
				}
				if mi == base_msg_idx && ii == base_img_idx {
					kept << img
					continue
				}
				if seen_imgs >= skip_imgs {
					kept << img
				}
				seen_imgs++
			}
			if kept.len == 0 {
				msgs << '{"role":"user","content":${jstr(m.content)}}'
			} else {
				mut parts := []string{cap: kept.len * 2 + 1}
				if m.content.trim_space().len > 0 {
					parts << '{"type":"text","text":${jstr(m.content)}}'
				}
				for img in kept {
					if img.label.trim_space().len > 0 && img.label != m.content {
						parts << '{"type":"text","text":${jstr(img.label)}}'
					}
					data_url := 'data:image/png;base64,${img.b64}'
					parts << '{"type":"image_url","image_url":{"url":${jstr(data_url)}}}'
				}
				msgs << '{"role":"user","content":[${parts.join(',')}]}'
			}
		} else {
			msgs << '{"role":${jstr(m.role)},"content":${jstr(m.content)}}'
		}
	}
	eff := normalize_reasoning_effort(reasoning_effort)
	tools_json := image_agent_tool_schemas_json_ex(enable_web_search, enable_web_fetch)
	mut sb := strings.new_builder(1024 + tools_json.len)
	sb.write_string('{')
	if model.trim_space().len > 0 {
		sb.write_string('"model":${jstr(model)},')
	}
	sb.write_string('"stream":true,')
	sb.write_string('"reasoning_effort":${jstr(eff)},')
	sb.write_string('"tool_choice":"auto",')
	sb.write_string('"parallel_tool_calls":true,')
	sb.write_string('"tools":${tools_json},')
	sb.write_string('"messages":[${msgs.join(',')}]')
	sb.write_u8(`}`)
	return sb.str()
}

fn process_upstream_sse_data_line(data string, turn int, mut reasoning_sb strings.Builder, mut content_sb strings.Builder, mut tc_builders map[int]AgentToolCallBuilder, mut slot_redirects map[int]int, mut finish_reason_out []string, mut client_conn net.TcpConn) bool {
	trimmed := data.trim_space()
	if trimmed.len == 0 || trimmed == '[DONE]' {
		return true
	}
	dec := json2.decode[json2.Any](trimmed) or { return true }
	if dec !is map[string]json2.Any {
		return true
	}
	root := dec.as_map()
	choices_any := root['choices'] or { return true }
	if choices_any !is []json2.Any {
		return true
	}
	choices := choices_any.as_array()
	if choices.len == 0 || choices[0] !is map[string]json2.Any {
		return true
	}
	c0 := choices[0].as_map()
	if fr := c0['finish_reason'] {
		if fr !is json2.Null {
			fs := fr.str().trim_space().to_lower()
			if fs.len > 0 {
				if finish_reason_out.len == 0 {
					finish_reason_out << fs
				} else {
					finish_reason_out[0] = fs
				}
			}
		}
	}
	delta_any := c0['delta'] or { return true }
	if delta_any !is map[string]json2.Any {
		return true
	}
	delta := delta_any.as_map()
	if rc := delta['reasoning_content'] {
		if rc !is json2.Null {
			ds := rc.str()
			if ds.len > 0 {
				reasoning_sb.write_string(ds)
				if !write_agent_sse_event(mut client_conn, 'thinking', '{"turn":${turn},"delta":${jstr(ds)}}') {
					return false
				}
			}
		}
	}
	if ct := delta['content'] {
		if ct !is json2.Null {
			ds := ct.str()
			if ds.len > 0 {
				content_sb.write_string(ds)
				if !write_agent_sse_event(mut client_conn, 'message', '{"turn":${turn},"delta":${jstr(ds)}}') {
					return false
				}
			}
		}
	}
	if tcs_any := delta['tool_calls'] {
		if tcs_any is []json2.Any {
			for item in tcs_any.as_array() {
				if item !is map[string]json2.Any {
					continue
				}
				tm := item.as_map()
				mut has_index := false
				mut raw_idx := -1
				if iv := tm['index'] {
					if iv !is json2.Null {
						has_index = true
						raw_idx = iv.int()
					}
				}
				mut id_str := ''
				if idv := tm['id'] {
					if idv !is json2.Null {
						id_str = idv.str().trim_space()
					}
				}
				mut fn_name := ''
				mut fn_args := ''
				if fn_any := tm['function'] {
					if fn_any is map[string]json2.Any {
						fm := fn_any.as_map()
						if nv := fm['name'] {
							if nv !is json2.Null {
								fn_name = nv.str()
							}
						}
						if av := fm['arguments'] {
							if av !is json2.Null {
								fn_args = av.str()
							}
						}
					}
				}
				idx := resolve_agent_tool_call_slot(tc_builders, mut slot_redirects, has_index,
					raw_idx, id_str, fn_name.trim_space())
				mut b := tc_builders[idx] or { AgentToolCallBuilder{} }
				if id_str.len > 0 {
					b.id = id_str
				}
				if fn_name.len > 0 {
					b.name = merge_agent_tool_call_name(b.name, fn_name)
				}
				if fn_args.len > 0 {
					b.args += fn_args
				}
				tc_builders[idx] = b
			}
		}
	}
	return true
}

fn stream_agent_turn_http(target PromptAssistUrl, api_key string, body string, turn int, deadline_ns i64, entry_epoch i64, mut client_conn net.TcpConn) !AgentTurnStreamResult {
	clean_key := validate_prompt_assist_api_key(api_key)!
	rem_ns := deadline_ns - time.sys_mono_now()
	if rem_ns <= 0 {
		return error('turn_deadline_exceeded')
	}
	mut req_sb := strings.new_builder(256 + body.len)
	req_sb.write_string('POST ${target.path} HTTP/1.1\r\n')
	req_sb.write_string('Host: ${target.host_header}\r\n')
	req_sb.write_string('Content-Type: application/json\r\n')
	req_sb.write_string('Accept: text/event-stream\r\n')
	req_sb.write_string('Content-Length: ${body.len}\r\n')
	req_sb.write_string('Accept-Encoding: identity\r\n')
	req_sb.write_string('Connection: close\r\n')
	if clean_key.len > 0 {
		req_sb.write_string('Authorization: Bearer ${clean_key}\r\n')
	}
	req_sb.write_string('\r\n')
	req_sb.write_string(body)
	req_wire := req_sb.str()

	dial_addr := if target.is_v6 {
		'[${target.pinned_ip}]:${target.port}'
	} else {
		'${target.pinned_ip}:${target.port}'
	}
	conn_timeout := if time.Duration(rem_ns) < prompt_assist_connect_timeout {
		time.Duration(rem_ns)
	} else {
		prompt_assist_connect_timeout
	}
	mut up_conn := dial_tcp_with_timeout(dial_addr, conn_timeout)!
	defer {
		up_conn.close() or {}
	}
	up_conn.set_read_timeout(1000 * time.millisecond)
	up_conn.set_write_timeout(10 * time.second)

	mut use_ssl := false
	mut ssl_conn := &ssl.SSLConn(unsafe { nil })
	if target.scheme == 'https' {
		sc := ssl.new_ssl_conn(validate: true) or { return error('tls_init_failed') }
		ssl_conn = sc
		ssl_conn.connect(mut up_conn, target.host) or { return error('tls_connect_failed') }
		ssl_conn.write_string(req_wire) or { return error('upstream_write_failed') }
		use_ssl = true
	} else {
		up_conn.write_string(req_wire) or { return error('upstream_write_failed') }
	}
	defer {
		if use_ssl && ssl_conn != unsafe { nil } {
			ssl_conn.shutdown() or {}
		}
	}

	mut hdr_done := false
	mut status_code := 0
	mut is_chunked := false
	mut pending := ''
	mut line_buf := ''
	mut buf := []u8{len: 4096}
	mut reasoning_sb := strings.new_builder(256)
	mut content_sb := strings.new_builder(256)
	mut tc_builders := map[int]AgentToolCallBuilder{}
	mut slot_redirects := map[int]int{}
	mut finish_reason_out := []string{}
	mut chunk_rem := 0
	mut chunk_raw := ''
	mut chunk_eof := false
	mut total_read := i64(0)
	max_stream_bytes := i64(4) * 1024 * 1024

	for {
		if time.sys_mono_now() >= deadline_ns {
			return error('turn_deadline_exceeded')
		}
		if is_tcp_peer_closed(client_conn) || get_image_interrupt_epoch() != entry_epoch {
			return error('client_disconnected')
		}
		n := if use_ssl {
			ssl_conn.read(mut buf) or {
				msg := err.msg().to_lower()
				if msg.contains('timeout') || msg.contains('timed out') {
					continue
				}
				if err is io.Eof || msg.contains('eof') || msg == 'none' {
					break
				}
				return error('upstream_stream_error')
			}
		} else {
			up_conn.read(mut buf) or {
				msg := err.msg().to_lower()
				if msg.contains('timeout') || msg.contains('timed out') {
					continue
				}
				if err is io.Eof || msg.contains('eof') || msg == 'none' {
					break
				}
				return error('upstream_stream_error')
			}
		}
		if n <= 0 {
			break
		}
		total_read += i64(n)
		if total_read > max_stream_bytes {
			return error('upstream_stream_too_large')
		}
		pending += buf[..n].bytestr()
		if !hdr_done {
			hdr_end := pending.index('\r\n\r\n') or { continue }
			hdr := pending[..hdr_end]
			pending = pending[hdr_end + 4..]
			lines := hdr.split('\r\n')
			if lines.len == 0 {
				return error('malformed_upstream_http')
			}
			parts := lines[0].split(' ')
			if parts.len < 2 {
				return error('malformed_upstream_status')
			}
			status_code = parts[1].int()
			for ln in lines[1..] {
				colon := ln.index(':') or { continue }
				hk := ln[..colon].trim_space().to_lower()
				hv := ln[colon + 1..].trim_space().to_lower()
				if hk == 'transfer-encoding' && hv.contains('chunked') {
					is_chunked = true
				}
			}
			if status_code < 200 || status_code >= 300 {
				return error('upstream_http_${status_code}')
			}
			hdr_done = true
		}
		mut decoded_piece := ''
		if is_chunked {
			chunk_raw += pending
			pending = ''
			for {
				if chunk_rem > 0 {
					if chunk_raw.len < chunk_rem + 2 {
						break
					}
					if chunk_raw[chunk_rem] != `\r` || chunk_raw[chunk_rem + 1] != `\n` {
						return error('malformed_chunk_terminator')
					}
					decoded_piece += chunk_raw[..chunk_rem]
					chunk_raw = chunk_raw[chunk_rem + 2..]
					chunk_rem = 0
				} else {
					nl := chunk_raw.index('\r\n') or { break }
					sz_str := chunk_raw[..nl].all_before(';').trim_space()
					if sz_str.len == 0 {
						chunk_raw = chunk_raw[nl + 2..]
						continue
					}
					mut sz := 0
					for ch in sz_str.to_lower().bytes() {
						if sz > (0x7fffffff >> 4) {
							return error('chunk_size_overflow')
						}
						sz <<= 4
						if ch >= `0` && ch <= `9` {
							sz |= int(ch - `0`)
						} else if ch >= `a` && ch <= `f` {
							sz |= int(ch - `a`) + 10
						} else {
							return error('malformed_chunk_size')
						}
					}
					chunk_raw = chunk_raw[nl + 2..]
					if sz == 0 {
						chunk_eof = true
						pending = ''
						break
					}
					chunk_rem = sz
				}
			}
		} else {
			decoded_piece = pending
			pending = ''
		}
		line_buf += decoded_piece
		for {
			nl := line_buf.index('\n') or { break }
			raw_line := line_buf[..nl].trim_right('\r')
			line_buf = line_buf[nl + 1..]
			if raw_line.starts_with('data:') {
				data_val := raw_line[5..].trim_space()
				if !process_upstream_sse_data_line(data_val, turn, mut reasoning_sb, mut
					content_sb, mut tc_builders, mut slot_redirects, mut finish_reason_out, mut
					client_conn)
				{
					return error('client_disconnected')
				}
			}
		}
		if chunk_eof {
			break
		}
	}
	if !hdr_done {
		return error('empty_upstream_response')
	}
	if is_chunked && !chunk_eof {
		return error('upstream_stream_error')
	}
	if line_buf.trim_space().starts_with('data:') {
		data_val := line_buf.trim_space()[5..].trim_space()
		_ = process_upstream_sse_data_line(data_val, turn, mut reasoning_sb, mut content_sb, mut
			tc_builders, mut slot_redirects, mut finish_reason_out, mut client_conn)
	}
	mut idxs := tc_builders.keys()
	idxs.sort()
	mut calls := []ImageAgentToolCall{cap: idxs.len}
	for idx in idxs {
		b := tc_builders[idx]
		if b.name.trim_space().len == 0 {
			continue
		}
		cid := if b.id.trim_space().len > 0 { b.id } else { 'call_${turn}_${idx}' }
		calls << ImageAgentToolCall{
			id:        cid
			name:      b.name.trim_space()
			arguments: b.args
		}
	}
	fr := if finish_reason_out.len > 0 { finish_reason_out[0] } else { '' }
	return AgentTurnStreamResult{
		reasoning:     reasoning_sb.str()
		content:       content_sb.str()
		tool_calls:    calls
		finish_reason: fr
	}
}

fn (mut h Handler) stream_image_agent_edit_map(m map[string]json2.Any, req_id string, mut conn net.TcpConn) {
	hdr := sse_headers_string_with_req_id(req_id)
	conn.write_string(hdr) or { return }
	defer {
		write_sse_end(mut conn) or {}
	}

	url, model, api_key, allow_nets := read_prompt_assist_config()
	if url.len == 0 {
		_ = write_agent_sse_event(mut conn, 'error', '{"code":"prompt_assist_unconfigured","message":"Agent LLM endpoint is not configured"}')
		return
	}
	target := validate_prompt_assist_url_with_policy(url, allow_nets) or {
		_ = write_agent_sse_event(mut conn, 'error', '{"code":"prompt_assist_invalid_url","message":"Configured LLM endpoint rejected by egress policy"}')
		return
	}
	session_id := sanitize_agent_session_id(if v := m['session_id'] { v.str() } else { '' })
	instruction := if v := m['instruction'] { v.str() } else { '' }
	user_reply := if v := m['user_reply'] { v.str() } else { '' }
	req_original_goal := sanitize_agent_history_text(if v := m['original_goal'] {
		if v is json2.Null { '' } else { v.str() }
	} else {
		''
	}, image_agent_max_history_item_chars)
	seed_history := parse_agent_chat_history(m)
	reasoning_effort := normalize_reasoning_effort(if v := m['reasoning_effort'] { v.str() } else { 'medium' })
	max_turns := clamp_agent_max_turns(if v := m['max_turns'] { v.int() } else { 0 })
	ref_imgs := parse_agent_reference_images(m) or {
		detail := sanitize_agent_error_detail(err.msg(), 'Invalid reference image attachment')
		_ = write_agent_sse_event(mut conn, 'error', '{"code":"invalid_attachment","error_code":"invalid_attachment","message":${jstr(detail)}}')
		return
	}

	now_ms := time.now().unix_milli()
	mut sess := &ImageAgentSession{
		session_id:     session_id
		status:         'running'
		created_ms:     now_ms
		last_access_ms: now_ms
	}

	new_mask_b64 := if mask_v := m['mask_b64'] { mask_v.str().trim_space() } else { '' }
	mut has_new_img := false
	mut new_img_b64 := ''
	mut new_img_thumb_b64 := ''
	mut new_img_w := 0
	mut new_img_h := 0
	mut new_img_rgba := []u8{}
	if img_v := m['image_b64'] {
		raw_img := img_v.str().trim_space()
		if raw_img.len > 0 {
			px := decode_bounded_image_b64(raw_img, 'agent_base') or {
				_ = write_agent_sse_event(mut conn, 'error', '{"code":"invalid_image","message":"Invalid base image payload"}')
				return
			}
			rgba := to_rgba_u8(px) or {
				_ = write_agent_sse_event(mut conn, 'error', '{"code":"invalid_image","message":"Unsupported image channels"}')
				return
			}
			has_new_img = true
			new_img_b64 = raw_img
			new_img_thumb_b64 = make_thumb_b64(rgba, px.width, px.height)
			new_img_w = px.width
			new_img_h = px.height
			new_img_rgba = rgba.clone()
		}
	}

	sess.mu.@lock()
	if has_new_img {
		dims_changed := new_img_w != sess.base_width || new_img_h != sess.base_height
		sess.base_image_b64 = new_img_b64
		sess.base_thumb_b64 = new_img_thumb_b64
		sess.base_width = new_img_w
		sess.base_height = new_img_h
		sess.base_rgba = new_img_rgba
		if dims_changed {
			sess.selection_b64 = ''
			if new_mask_b64.len == 0 {
				sess.mask_b64 = ''
			}
		}
	}
	if new_mask_b64.len > 0 {
		sess.mask_b64 = new_mask_b64
	}
	if am := m['active_model'] {
		am_s := am.str().trim_space()
		if am_s.len > 0 {
			sess.active_model = am_s
		}
	}
	client_layers_sum, client_layers_json := parse_agent_client_layers_json(m)
	sess.client_layers_sum = client_layers_sum
	sess.client_layers_json = client_layers_json
	if cs_any := m['client_skills'] {
		if cs_any is []json2.Any || cs_any is map[string]json2.Any {
			sess.client_skills_json = cs_any.json_str()
		} else if cs_any is string {
			sess.client_skills_json = cs_any.str()
		}
	}
	if sess.original_goal.len == 0 {
		if req_original_goal.len > 0 {
			sess.original_goal = req_original_goal
		} else if instruction.trim_space().len > 0 {
			sess.original_goal = instruction.trim_space()
		}
	}
	if sess.messages.len == 0 && seed_history.len > 0 {
		sess.messages << seed_history
	}
	if user_reply.trim_space().len > 0 {
		mut reply_imgs := []ImageAgentAttachment{}
		if has_new_img && sess.base_thumb_b64.len > 0 {
			reply_imgs << ImageAgentAttachment{
				b64:   sess.base_thumb_b64
				label: 'Current canvas (${sess.base_width}x${sess.base_height}, base):'
			}
		}
		for ref_img in ref_imgs {
			reply_imgs << ref_img
		}
		append_agent_user_message(mut sess.messages, user_reply, reply_imgs)
		sess.turns_since_inspect = 0
		sess.pending_question = ''
		sess.pending_options = []string{}
	} else if instruction.trim_space().len > 0 {
		mut turn1_imgs := []ImageAgentAttachment{}
		if sess.base_thumb_b64.len > 0 {
			turn1_imgs << ImageAgentAttachment{
				b64:   sess.base_thumb_b64
				label: 'Current canvas (${sess.base_width}x${sess.base_height}, base):'
			}
		}
		for ref_img in ref_imgs {
			turn1_imgs << ref_img
		}
		append_agent_user_message(mut sess.messages, instruction, turn1_imgs)
		sess.turns_since_inspect = 0
	} else if sess.messages.len == 0 {
		sess.mu.unlock()
		_ = write_agent_sse_event(mut conn, 'error', '{"code":"missing_instruction","message":"instruction or user_reply is required"}')
		return
	}
	if gv := m['grounding_every_edits'] {
		if gv.int() > 0 {
			sess.grounding_every_edits = gv.int()
		}
	}
	if gv := m['grounding_every_turns'] {
		if gv.int() > 0 {
			sess.grounding_every_turns = gv.int()
		}
	}
	trim_agent_messages_locked(mut sess)
	sess.diffusion_calls = 0
	sess.status = 'running'
	sess.mu.unlock()

	if !write_agent_sse_event(mut conn, 'session', '{"session_id":${jstr(session_id)},"status":"running","max_turns":${max_turns}}') {
		return
	}

	cfg := h.cfg_store.snapshot()
	mut tool_ctx := if cfg.server_tools_enabled {
		h.get_tool_ctx()
	} else {
		&ServerToolContext(unsafe { nil })
	}
	enable_web_fetch := voidptr(tool_ctx) != unsafe { nil } && tool_ctx.enabled
	enable_web_search := enable_web_fetch && tool_ctx.web_cfg.searxng_url.trim_space().len > 0

	entry_epoch := get_image_interrupt_epoch()
	total_deadline_ns := time.sys_mono_now() + image_agent_total_deadline_ms * 1_000_000
	mut turns_run := 0
	mut last_turn_setup_only := false
	mut setup_nudge_sent := false

	for turn := 1; max_turns <= 0 || turn <= max_turns; turn++ {
		if is_tcp_peer_closed(conn) || get_image_interrupt_epoch() != entry_epoch {
			sess.mu.@lock()
			sess.status = 'cancelled'
			staged_cnt := sess.staged.len
			sess.mu.unlock()
			_ = write_agent_sse_event(mut conn, 'done', '{"session_id":${jstr(session_id)},"status":"cancelled","turns_used":${turns_run},"staged_count":${staged_cnt}}')
			return
		}
		if time.sys_mono_now() >= total_deadline_ns {
			sess.mu.@lock()
			sess.status = 'error'
			sess.mu.unlock()
			_ = write_agent_sse_event(mut conn, 'error', '{"code":"session_deadline_exceeded","message":"Agent session exceeded total deadline"}')
			return
		}
		turns_run = turn
		sess.mu.@lock()
		sess.turns_used++
		req_body := build_agent_upstream_request_json_ex(model, reasoning_effort, sess,
			enable_web_search, enable_web_fetch)
		sess.mu.unlock()
		turn_deadline_ns := if time.sys_mono_now() + image_agent_per_turn_timeout_ms * 1_000_000 < total_deadline_ns {
			time.sys_mono_now() + image_agent_per_turn_timeout_ms * 1_000_000
		} else {
			total_deadline_ns
		}
		turn_res := stream_agent_turn_http(target, api_key, req_body, turn, turn_deadline_ns,
			entry_epoch, mut conn) or {
			code := err.msg()
			sess.mu.@lock()
			sess.status = if code == 'client_disconnected' { 'cancelled' } else { 'error' }
			sess.mu.unlock()
			_ = write_agent_sse_event(mut conn, 'error', '{"code":${jstr(code)},"message":"Agent turn failed"}')
			return
		}
		sess.mu.@lock()
		sess.messages << ImageAgentMessage{
			role:       'assistant'
			content:    turn_res.content
			reasoning:  turn_res.reasoning
			tool_calls: turn_res.tool_calls
		}
		if turn_res.finish_reason == 'length' {
			sess.status = 'error'
			sess.mu.unlock()
			_ = write_agent_sse_event(mut conn, 'error', '{"code":"upstream_output_truncated","message":"Agent turn output was truncated (finish_reason=length)"}')
			return
		}
		if turn_res.tool_calls.len == 0 {
			if last_turn_setup_only && !setup_nudge_sent && (max_turns <= 0 || turn < max_turns) {
				setup_nudge_sent = true
				last_turn_setup_only = false
				append_agent_user_message(mut sess.messages, 'You staged a mask/preview/setup action but have not executed or inspected an edit yet. Continue now with the requested edit tool (e.g. run_diffusion_edit or run_deterministic_ops), or state clearly if the user only asked for setup.',
					[]ImageAgentAttachment{})
				sess.mu.unlock()
				continue
			}
			sess.status = 'completed'
			staged_cnt := sess.staged.len
			sess.mu.unlock()
			_ = write_agent_sse_event(mut conn, 'done', '{"session_id":${jstr(session_id)},"status":"completed","turns_used":${turns_run},"staged_count":${staged_cnt}}')
			return
		}
		sess.mu.unlock()
		mut batch_visuals := []ImageAgentAttachment{}
		mut batch_lead_override := ''
		mut turn_called_inspect := false
		mut all_setup_only := true
		mut turn_diffusion_calls := 0
		for tc_idx, tc in turn_res.tool_calls {
			if !is_setup_only_agent_tool(tc.name) {
				all_setup_only = false
			}
			if is_tcp_peer_closed(conn) || get_image_interrupt_epoch() != entry_epoch {
				sess.mu.@lock()
				sess.status = 'cancelled'
				staged_cnt := sess.staged.len
				sess.mu.unlock()
				_ = write_agent_sse_event(mut conn, 'done', '{"session_id":${jstr(session_id)},"status":"cancelled","turns_used":${turns_run},"staged_count":${staged_cnt}}')
				return
			}
			start_summary := summarize_agent_tool_call(tc.name, tc.arguments)
			_ = write_agent_sse_event(mut conn, 'tool_start', '{"turn":${turn},"call_id":${jstr(tc.id)},"tool":${jstr(tc.name)},"summary":${jstr(start_summary)}}')
			t0 := time.sys_mono_now()
			outcome := if blocked := check_agent_tool_guards(mut sess, tc.name, tc.arguments,
				turn_diffusion_calls)
			{
				blocked
			} else {
				if tc.name == 'run_diffusion_edit' {
					turn_diffusion_calls++
				}
				exec_out := execute_agent_tool_call_with_ctx(mut sess, tc.name, tc.arguments,
					entry_epoch, req_id, mut tool_ctx)
				if exec_out.error_code !in ['grounding_required', 'parallel_diffusion_rejected',
					'cancelled', 'duplicate_tool_call', 'diffusion_budget_exhausted'] {
					record_agent_mutating_call_fingerprint(mut sess, tc.name, tc.arguments)
				}
				exec_out
			}
			elapsed_ms := f64(time.sys_mono_now() - t0) / 1_000_000.0
			sess.mu.@lock()
			diff_calls_now := sess.diffusion_calls
			sess.mu.unlock()
			eprintln('[image-agent] tool=${tc.name} ok=${outcome.ok} err=${outcome.error_code} ms=${elapsed_ms:.2f} diff_calls=${diff_calls_now}')
			if tc.name !in ['web_search', 'web_fetch'] {
				_ = log_tool_execution(req_id, session_id, tc.name, outcome.ok, i64(elapsed_ms))
			}

			mut staged_id := ''
			mut thumb_b64 := ''
			if tc.name == 'inspect_result' && outcome.ok {
				turn_called_inspect = true
			}
			if sl := outcome.staged_layer {
				staged_id = sl.layer_id
				thumb_b64 = sl.thumb_b64
				_ = write_agent_sse_event(mut conn, 'staged_layer', '{"layer_id":${jstr(sl.layer_id)},"parent_id":${jstr(sl.parent_id)},"kind":${jstr(sl.kind)},"label":${jstr(sl.label)},"width":${sl.width},"height":${sl.height},"thumb_b64":${jstr(sl.thumb_b64)},"png_b64":${jstr(sl.png_b64)}}')
				if sl.thumb_b64.len > 0 {
					batch_visuals << ImageAgentAttachment{
						b64:   sl.thumb_b64
						label: 'Downscaled preview thumbnail (<=${image_agent_max_thumb_dim}px) of full ${sl.width}x${sl.height} tool output (${sl.layer_id}, ${tc.name}):'
					}
				}
			} else if outcome.preview_thumb_b64.len > 0 {
				thumb_b64 = outcome.preview_thumb_b64
				if tc.name == 'inspect_result' && outcome.ok {
					sess.mu.@lock()
					insp_imgs, insp_lead := build_inspect_visual_attachments(sess, outcome)
					sess.mu.unlock()
					for img in insp_imgs {
						batch_visuals << img
					}
					batch_lead_override = insp_lead
				} else {
					batch_visuals << ImageAgentAttachment{
						b64:   outcome.preview_thumb_b64
						label: 'Downscaled preview thumbnail (<=${image_agent_max_thumb_dim}px) of full ${outcome.preview_dims} tool output (${outcome.preview_layer_id}, ${tc.name}):'
					}
				}
			}
			if outcome.ui_action_json.len > 0 {
				_ = write_agent_sse_event(mut conn, 'ui_action', outcome.ui_action_json)
			}
			err_detail := if outcome.ok { '' } else { outcome.summary }
			_ = write_agent_sse_event(mut conn, 'tool_result', '{"turn":${turn},"call_id":${jstr(tc.id)},"tool":${jstr(tc.name)},"ok":${outcome.ok},"latency_ms":${elapsed_ms:.2f},"staged_layer_id":${jstr(staged_id)},"thumb_b64":${jstr(thumb_b64)},"error_code":${jstr(outcome.error_code)},"error_detail":${jstr(err_detail)}}')
			sess.mu.@lock()
			sess.messages << ImageAgentMessage{
				role:         'tool'
				tool_call_id: tc.id
				content:      outcome.result_json
			}
			if outcome.pause_for_user {
				// Emit deferred placeholders for any remaining tool calls in this batch so
				// every assistant tool_call_id has a matching role: "tool" message on resume.
				for rem_tc in turn_res.tool_calls[tc_idx + 1..] {
					sess.messages << ImageAgentMessage{
						role:         'tool'
						tool_call_id: rem_tc.id
						content:      '{"ok":false,"error_code":"deferred_waiting_user"}'
					}
				}
				sess.status = 'waiting_user'
				sess.pending_question = outcome.ask_question
				sess.pending_options = outcome.ask_options.clone()
				staged_cnt := sess.staged.len
				sess.mu.unlock()
				mut opt_json := []string{cap: outcome.ask_options.len}
				for opt in outcome.ask_options {
					opt_json << jstr(opt)
				}
				_ = write_agent_sse_event(mut conn, 'ask_user', '{"session_id":${jstr(session_id)},"question":${jstr(outcome.ask_question)},"options":[${opt_json.join(',')}],"allow_free_text":${outcome.allow_free_text}}')
				_ = write_agent_sse_event(mut conn, 'done', '{"session_id":${jstr(session_id)},"status":"waiting_user","turns_used":${turns_run},"staged_count":${staged_cnt}}')
				return
			}
			sess.mu.unlock()
		}
		if !turn_called_inspect {
			sess.mu.@lock()
			if sess.edits_since_inspect > 0 {
				sess.turns_since_inspect++
			}
			sess.mu.unlock()
		}
		last_turn_setup_only = all_setup_only
		if batch_visuals.len > 0 {
			// Append visual preview only AFTER all role:"tool" replies for this turn so
			// OpenAI tool_calls -> tool pairing remains strictly valid.
			v_start := if batch_visuals.len > image_agent_max_kept_vision_frames {
				batch_visuals.len - image_agent_max_kept_vision_frames
			} else {
				0
			}
			kept_visuals := batch_visuals[v_start..].clone()
			lead_label := if batch_lead_override.len > 0 {
				batch_lead_override
			} else if kept_visuals.len == 1 {
				kept_visuals[0].label
			} else {
				'Visual previews of latest tool outputs:'
			}
			sess.mu.@lock()
			sess.messages << ImageAgentMessage{
				role:    'user'
				content: lead_label
				images:  kept_visuals
			}
			sess.mu.unlock()
		}
	}
	sess.mu.@lock()
	sess.status = 'max_turns'
	staged_cnt := sess.staged.len
	sess.mu.unlock()
	_ = write_agent_sse_event(mut conn, 'done', '{"session_id":${jstr(session_id)},"status":"max_turns","turns_used":${turns_run},"staged_count":${staged_cnt}}')
}

fn is_setup_only_agent_tool(name string) bool {
	return name in ['run_selection_mask', 'run_preprocessor_preview', 'control_studio']
}

fn (mut h Handler) handle_image_agent_commit(req http.Request) http.Response {
	if req.method != .post {
		return image_err_resp(.method_not_allowed, 'POST required on /v1/image/agent/commit', 'method_not_allowed')
	}
	m := decode_json_object(req.data) or {
		return image_err_resp(.bad_request, 'Invalid JSON body', 'invalid_json')
	}
	action := (if v := m['action'] { v.str() } else { '' }).trim_space().to_lower()
	layer_id := (if v := m['layer_id'] { v.str() } else { '' }).trim_space()
	raw_kind := (if v := m['kind'] { v.str() } else { '' }).trim_space().to_lower()
	kind := if raw_kind in ['image', 'mask', 'preview'] { raw_kind } else { 'image' }
	match action {
		'accept' {
			if layer_id.len == 0 {
				return image_err_resp(.bad_request, 'Missing layer_id for accept', 'missing_layer_id')
			}
			return image_json_resp(.ok, '{"ok":true,"layer_id":${jstr(layer_id)},"kind":${jstr(kind)},"stateless":true}')
		}
		'reject' {
			if layer_id.len == 0 {
				return image_err_resp(.bad_request, 'Missing layer_id for reject', 'missing_layer_id')
			}
			return image_json_resp(.ok, '{"ok":true,"removed":true,"layer_id":${jstr(layer_id)},"kind":"image","stateless":true}')
		}
		'revert' {
			return image_json_resp(.ok, '{"ok":true,"reverted":true,"kind":"image","stateless":true}')
		}
		else {
			return image_err_resp(.bad_request, 'Unsupported commit action: ${action}', 'invalid_action')
		}
	}
}
