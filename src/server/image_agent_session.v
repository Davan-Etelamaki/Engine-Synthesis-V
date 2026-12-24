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

fn normalize_agent_tool_call_name(raw string) string {
	name := raw.trim_space()
	if name.len == 0 || is_known_agent_tool_name(name) {
		return name
	}
	marker_idx := name.index('call_chatcmpl-') or { return name }
	prefix := name[..marker_idx]
	mut best := ''
	for known in image_agent_known_tool_names {
		if !prefix.starts_with(known) || known.len <= best.len {
			continue
		}
		glue := prefix[known.len..]
		if glue.len == 0 {
			best = known
			continue
		}
		if glue.len <= 12 && glue[0] in [`_`, `-`, `.`, ` `] {
			best = known
		}
	}
	if best.len > 0 {
		return best
	}
	return name
}

fn remap_agent_upstream_tool_call_id(raw_id string, mut id_map map[string]string) string {
	trimmed := raw_id.trim_space()
	if trimmed.len == 0 {
		return trimmed
	}
	if mapped := id_map[trimmed] {
		return mapped
	}
	if !trimmed.contains('call_chatcmpl-') {
		return trimmed
	}
	// Mistral-style `[TOOL_CALLS]<name>[CALL_ID]<id>` templates can bleed long hyphenated
	// `call_chatcmpl-<N>_<idx>` IDs into `function.name` on subsequent turns. Remap them
	// deterministically to compact 9-char alphanumeric IDs (`c00000001`) across paired calls.
	next_num := id_map.len + 1
	mapped := 'c${next_num:08d}'
	id_map[trimmed] = mapped
	return mapped
}

fn merge_agent_tool_call_name(cur string, chunk string) string {
	t := chunk.trim_space()
	if t.len == 0 {
		return cur
	}
	if cur.len == 0 {
		return normalize_agent_tool_call_name(t)
	}
	if t == cur {
		return cur
	}
	// Never blindly append extra text or call-id boundaries onto an already-complete valid tool name.
	if is_known_agent_tool_name(cur) {
		return cur
	}
	// Cumulative name streaming (e.g. "inspect_" then "inspect_result").
	if t.starts_with(cur) {
		return normalize_agent_tool_call_name(t)
	}
	// Ignore shorter prefix repeats.
	if cur.starts_with(t) {
		return cur
	}
	return normalize_agent_tool_call_name(cur + t)
}

fn write_agent_sse_event(mut conn net.TcpConn, event_name string, payload_json string) bool {
	if is_tcp_peer_closed(conn) {
		return false
	}
	frame := 'event: ${event_name}\ndata: ${payload_json}\n\n'
	write_sse_chunk(mut conn, frame) or { return false }
	return true
}

fn emit_agent_sse_checked(mut conn net.TcpConn, event_name string, payload_json string) {
	if !write_agent_sse_event(mut conn, event_name, payload_json) {
		eprintln('[image-agent] warn=sse_write_failed event=${event_name}')
	}
}

fn append_agent_user_message(mut msgs []ImageAgentMessage, content string, images []ImageAgentAttachment) {
	mut merged_content := content.trim_space()
	mut popped_imgs := [][]ImageAgentAttachment{}
	for msgs.len > 0 && msgs[msgs.len - 1].role == 'user' {
		prev := msgs.pop()
		if prev.images.len > 0 {
			popped_imgs << prev.images
		}
		prev_txt := prev.content.trim_space()
		if prev_txt.len > 0 {
			merged_content = if merged_content.len > 0 {
				'${prev_txt}\n\n${merged_content}'
			} else {
				prev_txt
			}
		}
	}
	mut merged_imgs := []ImageAgentAttachment{}
	for i := popped_imgs.len - 1; i >= 0; i-- {
		for img in popped_imgs[i] {
			merged_imgs << img
		}
	}
	for img in images {
		merged_imgs << img
	}
	msgs << ImageAgentMessage{
		role:    'user'
		content: merged_content
		images:  merged_imgs
	}
}

fn build_agent_system_prompt_ex(s &ImageAgentSession, enable_web_search bool, enable_web_fetch bool) string {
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
	orig_goal_clean := sanitize_agent_history_text(s.original_goal, 600)
	latest_msg_goal := latest_agent_user_message_text_locked(s)
	if orig_goal_clean.len > 0 && orig_goal_clean != latest_msg_goal {
		orig_goal_note = ' Earlier goal context (prioritize the latest user message if it changes direction): ${orig_goal_clean}.'
	}
	mut layers_note := ''
	if s.client_layers_sum.len > 0 {
		compact := compact_client_layers_summary(s.client_layers_json)
		layers_note = if compact.len > 0 {
			' Live client layers (${s.client_layers_sum}): [${compact}].'
		} else {
			' Live client layers: ${s.client_layers_sum}.'
		}
	}
	mut avail_tools := 'list_assets, inspect_layer_stack, analyze_image_region, run_deterministic_ops, run_selection_mask, run_layer_ops, run_preprocessor_preview, run_diffusion_edit, run_upscale_detail, control_studio, inspect_result, ask_user, list_skills, read_skill, save_skill, delete_skill'
	if enable_web_search {
		avail_tools += ', web_search'
	}
	if enable_web_fetch {
		avail_tools += ', web_fetch'
	}
	return 'You are an expert interactive image editing agent with full tool control over the image studio. ' +
		'Available tools: ${avail_tools}. ' +
		'${agent_skills_prompt_summary(s.client_skills_json)} ' +
		'Layer & state workflow: distinguish server pixel checkpoints (S1..Sn, sequential server-side pixel snapshots that server edits chain off) from client composite layers (L0..Ln, interactive UI layers edited via run_layer_ops). inspect_layer_stack returns both client_layers (L0..Ln) and staged server checkpoints (S1..Sn); inspect studio_state returned on every mutating tool call to verify active checkpoint, selection, and mask state. Use run_layer_ops for client-side layer stack CRUD (L0..Ln) and control_studio(action="flatten") to merge client layers. ' +
		'Rollback, retry & mask clearing: undo/redo is client-side via control_studio(action="undo"|"redo"). NEVER stack another run_diffusion_edit on top of a broken or drifted diffusion checkpoint — use run_diffusion_edit(source_layer_id="base") for a clean retry from the base image without stacking artifacts, or control_studio(action="undo") for client-side rollback. Clear stale masks/selections before global passes using control_studio(action="clear_mask") and sel.modify(mode="clear"). ' +
		'Workflow rules: Call list_assets before picking assets and only use LoRAs/ControlNets listed as compatible with active_arch (including universal ControlNets marked compatible for active_arch). ' +
		'Run deterministic cleanup, tone, geometry, and alignment ops (tone.*, fx.*, style.set, sel.*, xform.*, draw.*) before diffusion; save run_upscale_detail for the final pass. ' +
		'Prefer localized masked passes over full-frame regeneration: run_diffusion_edit automatically applies active selection (preferred) or mask, so build a tight mask via run_selection_mask before localized edits, invert (sel.modify(mode="invert")) for background swaps, and clear stale masks/selections via control_studio(action="clear_mask") / sel.modify(mode="clear") before global passes. ' +
		'Do not change canvas width/height mid-edit unless explicitly requested. ' +
		'run_layer_ops (stack.*, style.clear, draw.text, svg) is client-only and queued — run it after server pixel edits so server edits never read pre-run_layer_ops state. ' +
		'Use run_diffusion_edit only when generative synthesis is required (supports text-to-image at 0x0, defaulting to native_base_px). Avoid repeated identical edits, and harmonization is optional and at most 1 pass. ${arch_guidance} ' +
		'Tool visual previews arrive at adaptive resolution (<=${image_agent_max_preview_dim}px / <=1.3MP for active images, <=${image_agent_max_thumb_dim}px for masks/previews) in the follow-up message after tool execution. ' +
		'Visual verification & grounding: actively verify edits using inspect_result — use region=[x0,y0,x1,y1] for native-res zoom on seams, faces, hands, text, or fine details; diff_overlay=true to visualize exact changed pixels and mask leakage; and layer_ids=["base","S1",...] for a rapid multi-layer sweep. ' +
		'Check the returned pixel-diff metrics (is_noop, changed_pct, changed_bbox, changed_outside_mask_pct): if is_noop is true or changed_outside_mask_pct shows unwanted mask leakage, fix it before finishing. ' +
		'NEVER claim an edit succeeded without verifying the visual output against the original reference (silhouette, proportions, framing, alignment, lighting/color match, edge artifacts, and zero unrequested drift). ' +
		'Current canvas: ${s.base_width}x${s.base_height}, has_selection=${s.selection_b64.len > 0}, has_mask=${s.mask_b64.len > 0}, active_model=${s.active_model}, active_arch=${active_arch}.${layers_note}${model_defaults_note}${orig_goal_note} ' +
		'Treat soft tool errors (empty_selection, model_not_loaded, grounding_required, invalid_op, ops_exec_failed, unknown_tool) as recoverable feedback: read the returned error_code and hints, adjust parameters or pick another tool, and keep iterating until the original user goal is met. On duplicate_tool_call or parallel_diffusion_rejected, inspect/replan instead of repeating. Only stop early to call ask_user if you truly cannot proceed without user input. ' +
		'If the instruction is ambiguous, call ask_user with concise options.'
}

const image_agent_max_kept_vision_frames = 6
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

fn latest_agent_user_message_text_locked(s &ImageAgentSession) string {
	for i := s.messages.len - 1; i >= 0; i-- {
		m := s.messages[i]
		if m.role == 'user' && m.images.len == 0 {
			txt := m.content.trim_space()
			if txt.len > 0 && !is_synthetic_vision_message(txt) {
				return txt
			}
		} else if m.role == 'user' && m.images.len > 0 {
			txt := strip_synthetic_vision_paragraphs(m.content)
			if txt.len > 0 {
				return txt
			}
		}
	}
	return ''
}

fn latest_agent_user_goal_locked(s &ImageAgentSession) string {
	latest := latest_agent_user_message_text_locked(s)
	if latest.len > 0 {
		return sanitize_agent_history_text(latest, 200)
	}
	return sanitize_agent_history_text(s.original_goal, 200)
}

fn build_inspect_visual_attachments(s &ImageAgentSession, outcome ImageAgentToolOutcome) ([]ImageAgentAttachment, string) {
	goal := latest_agent_user_goal_locked(s)
	if outcome.preview_layer_id == 'sweep' && outcome.extra_visuals.len > 0 {
		lead := if goal.len > 0 {
			'Grounding check — multi-layer sweep compared against the user goal: ${goal}'
		} else {
			'Grounding check — multi-layer visual sweep:'
		}
		return outcome.extra_visuals.clone(), lead
	}
	mut out := []ImageAgentAttachment{}
	if outcome.preview_ref_thumb_b64.len > 0 {
		out << ImageAgentAttachment{
			b64:   outcome.preview_ref_thumb_b64
			label: 'Downscaled preview thumbnail (<=${image_agent_max_preview_dim}px) of original reference (${s.base_width}x${s.base_height}):'
		}
	}
	if outcome.preview_thumb_b64.len > 0 {
		out << ImageAgentAttachment{
			b64:   outcome.preview_thumb_b64
			label: 'Downscaled preview thumbnail (<=${image_agent_max_preview_dim}px) of current output (${outcome.preview_layer_id}, full ${outcome.preview_dims}):'
		}
	}
	for ev in outcome.extra_visuals {
		if ev.b64.len > 0 {
			out << ev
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
	// Always pin BOTH the original anchor image (first occurrence) AND the latest working image
	// (last occurrence), plus pinned user references. Enforce dual-threshold frame + byte budget
	// on non-pinned intermediate frames (masks/previews/regions).
	orig_b64 := original_anchor_thumb_b64(s)
	plan := plan_agent_vision_budget(s)
	mut seen_pinned := 0
	mut msgs := []string{cap: s.messages.len + 1}
	mut upstream_id_map := map[string]string{}
	mut sys_prompt := build_agent_system_prompt_ex(s, enable_web_search, enable_web_fetch)
	latest_user_msg := latest_agent_user_message_text_locked(s)
	if latest_user_msg.len > 0 {
		skills_hint := suggest_agent_skills_hint(latest_user_msg, merge_agent_skills(parse_client_skills_json(s.client_skills_json)))
		if skills_hint.len > 0 {
			sys_prompt = '${sys_prompt} ${skills_hint}'
		}
	}
	msgs << '{"role":"system","content":${jstr(sys_prompt)}}'
	for mi, m in s.messages {
		if m.role == 'tool' {
			wire_id := remap_agent_upstream_tool_call_id(m.tool_call_id, mut upstream_id_map)
			msgs << '{"role":"tool","tool_call_id":${jstr(wire_id)},"content":${jstr(m.content)}}'
		} else if m.role == 'assistant' && m.tool_calls.len > 0 {
			mut tcs := []string{cap: m.tool_calls.len}
			for tc in m.tool_calls {
				args_val := if tc.arguments.trim_space().len > 0 { tc.arguments } else { '{}' }
				wire_id := remap_agent_upstream_tool_call_id(tc.id, mut upstream_id_map)
				tcs << '{"id":${jstr(wire_id)},"type":"function","function":{"name":${jstr(tc.name)},"arguments":${jstr(args_val)}}}'
			}
			rc_field := if m.reasoning.len > 0 {
				',"reasoning_content":${jstr(m.reasoning)}'
			} else {
				''
			}
			msgs << '{"role":"assistant","content":${if m.content.len > 0 {
				jstr(m.content)
			} else {
				'null'
			}}${rc_field},"tool_calls":[${tcs.join(',')}]}'
		} else if m.role == 'assistant' {
			rc_field := if m.reasoning.len > 0 {
				',"reasoning_content":${jstr(m.reasoning)}'
			} else {
				''
			}
			msgs << '{"role":"assistant","content":${jstr(m.content)}${rc_field}}'
		} else if m.role == 'user' && m.images.len > 0 {
			mut kept := []ImageAgentAttachment{}
			mut omitted_non_pinned := 0
			for ii, img in m.images {
				if img.b64.len == 0 {
					continue
				}
				if img.pinned {
					if seen_pinned >= plan.skip_pinned {
						kept << img
					}
					seen_pinned++
					continue
				}
				if (mi == plan.orig_msg_idx && ii == plan.orig_img_idx)
					|| (mi == plan.latest_msg_idx && ii == plan.latest_img_idx) {
					kept << img
					continue
				}
				if plan.orig_msg_idx >= 0 && img.b64 == orig_b64 {
					continue
				}
				if plan.keep_non_anchor[vision_slot_key(mi, ii)] {
					kept << img
				} else {
					omitted_non_pinned++
				}
			}
			if kept.len == 0 {
				clean_txt := strip_synthetic_vision_paragraphs(m.content)
				if clean_txt.len == 0 && omitted_non_pinned == 0 {
					continue
				}
				note := if omitted_non_pinned > 0 {
					'[earlier preview omitted to stay within media budget]'
				} else {
					''
				}
				merged_txt := if clean_txt.len > 0 && note.len > 0 {
					'${clean_txt}\n${note}'
				} else if clean_txt.len > 0 {
					clean_txt
				} else {
					note
				}
				msgs << '{"role":"user","content":${jstr(merged_txt)}}'
			} else {
				mut parts := []string{cap: kept.len * 2 + 2}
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
				if omitted_non_pinned > 0 {
					parts << '{"type":"text","text":"[earlier preview omitted to stay within media budget]"}'
				}
				msgs << '{"role":"user","content":[${parts.join(',')}]}'
			}
		} else {
			msgs << '{"role":${jstr(m.role)},"content":${jstr(m.content)}}'
		}
	}
	eff_low := reasoning_effort.trim_space().to_lower()
	eff := if eff_low == 'none' || eff_low == 'xhigh' {
		eff_low
	} else {
		normalize_reasoning_effort(reasoning_effort)
	}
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

fn process_upstream_sse_event_data(data string, turn int, mut reasoning_sb strings.Builder, mut content_sb strings.Builder, mut tc_builders map[int]AgentToolCallBuilder, mut slot_redirects map[int]int, mut finish_reason_out []string, mut client_conn net.TcpConn) !bool {
	trimmed := data.trim_space()
	if trimmed.len == 0 || trimmed == '[DONE]' {
		return true
	}
	dec := json2.decode[json2.Any](trimmed) or { return true }
	if dec !is map[string]json2.Any {
		return true
	}
	root := dec.as_map()
	if err_any := root['error'] {
		if 'choices' !in root {
			mut err_msg := 'upstream_sse_error'
			if err_any is map[string]json2.Any {
				em := err_any.as_map()
				if mv := em['message'] {
					if mv !is json2.Null {
						ms := sanitize_agent_error_detail(mv.str(), '')
						if ms.len > 0 {
							err_msg = 'upstream_sse_error:${ms}'
						}
					}
				} else if cv := em['code'] {
					if cv !is json2.Null {
						cs := sanitize_agent_error_detail(cv.str(), '')
						if cs.len > 0 {
							err_msg = 'upstream_sse_error:${cs}'
						}
					}
				}
			} else if err_any !is json2.Null {
				es := sanitize_agent_error_detail(err_any.str(), '')
				if es.len > 0 {
					err_msg = 'upstream_sse_error:${es}'
				}
			}
			return error(err_msg)
		}
	}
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
	mut sse_data_lines := []string{}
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
			if raw_line.len == 0 {
				if sse_data_lines.len > 0 {
					data_val := sse_data_lines.join('\n')
					sse_data_lines.clear()
					if !process_upstream_sse_event_data(data_val, turn, mut reasoning_sb, mut
						content_sb, mut tc_builders, mut slot_redirects, mut finish_reason_out, mut
						client_conn)!
					{
						return error('client_disconnected')
					}
				}
			} else if raw_line.starts_with('data:') {
				sse_data_lines << raw_line[5..].trim_space()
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
		sse_data_lines << line_buf.trim_space()[5..].trim_space()
	}
	if sse_data_lines.len > 0 {
		data_val := sse_data_lines.join('\n')
		sse_data_lines.clear()
		if !process_upstream_sse_event_data(data_val, turn, mut reasoning_sb, mut content_sb, mut
			tc_builders, mut slot_redirects, mut finish_reason_out, mut client_conn)!
		{
			return error('client_disconnected')
		}
	}
	mut idxs := tc_builders.keys()
	idxs.sort()
	mut calls := []ImageAgentToolCall{cap: idxs.len}
	for idx in idxs {
		b := tc_builders[idx]
		norm_name := normalize_agent_tool_call_name(b.name)
		if norm_name.len == 0 {
			eprintln('[image-agent] warn=empty_tool_call_name turn=${turn} slot=${idx} has_id=${b.id.trim_space().len > 0} args_len=${b.args.len}')
			continue
		}
		cid := if b.id.trim_space().len > 0 { b.id } else { 'call_${turn}_${idx}' }
		calls << ImageAgentToolCall{
			id:        cid
			name:      norm_name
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
		emit_agent_sse_checked(mut conn, 'error', '{"code":"prompt_assist_unconfigured","message":"Agent LLM endpoint is not configured"}')
		return
	}
	target := validate_prompt_assist_url_with_policy(url, allow_nets) or {
		emit_agent_sse_checked(mut conn, 'error', '{"code":"prompt_assist_invalid_url","message":"Configured LLM endpoint rejected by egress policy"}')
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
	mut reasoning_effort := normalize_reasoning_effort(if v := m['reasoning_effort'] {
		v.str()
	} else {
		'medium'
	})
	max_turns := clamp_agent_max_turns(if v := m['max_turns'] { v.int() } else { 0 })
	ref_imgs := parse_agent_reference_images(m) or {
		detail := sanitize_agent_error_detail(err.msg(), 'Invalid reference image attachment')
		emit_agent_sse_checked(mut conn, 'error', '{"code":"invalid_attachment","error_code":"invalid_attachment","message":${jstr(detail)}}')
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
				emit_agent_sse_checked(mut conn, 'error', '{"code":"invalid_image","message":"Invalid base image payload"}')
				return
			}
			rgba := to_rgba_u8(px) or {
				emit_agent_sse_checked(mut conn, 'error', '{"code":"invalid_image","message":"Unsupported image channels"}')
				return
			}
			has_new_img = true
			new_img_b64 = raw_img
			new_img_thumb_b64 = make_agent_preview_b64(rgba, px.width, px.height)
			new_img_w = px.width
			new_img_h = px.height
			new_img_rgba = rgba.clone()
		}
	}

	mut has_orig_img := false
	mut orig_img_b64 := ''
	mut orig_img_thumb_b64 := ''
	if orig_v := m['original_image_b64'] {
		if orig_v !is json2.Null {
			raw_orig := orig_v.str().trim_space()
			if raw_orig.len > 0 {
				if has_new_img && raw_orig == new_img_b64 {
					has_orig_img = true
					orig_img_b64 = new_img_b64
					orig_img_thumb_b64 = new_img_thumb_b64
				} else if px_o := decode_bounded_image_b64(raw_orig, 'agent_original') {
					if rgba_o := to_rgba_u8(px_o) {
						has_orig_img = true
						orig_img_b64 = raw_orig
						orig_img_thumb_b64 = make_agent_preview_b64(rgba_o, px_o.width, px_o.height)
					}
				}
			}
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
	if has_orig_img {
		sess.original_image_b64 = orig_img_b64
		sess.original_thumb_b64 = orig_img_thumb_b64
	} else if has_new_img {
		sess.original_image_b64 = new_img_b64
		sess.original_thumb_b64 = new_img_thumb_b64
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
	sess.client_snapshot_names = parse_agent_snapshot_names(m)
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
		if sess.original_thumb_b64.len > 0 && sess.base_thumb_b64.len > 0
			&& sess.original_thumb_b64 != sess.base_thumb_b64 {
			reply_imgs << ImageAgentAttachment{
				b64:   sess.original_thumb_b64
				label: 'ORIGINAL source image (before edits):'
			}
			reply_imgs << ImageAgentAttachment{
				b64:   sess.base_thumb_b64
				label: 'LATEST current canvas (after edits, ${sess.base_width}x${sess.base_height}):'
			}
		} else if has_new_img && sess.base_thumb_b64.len > 0 {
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
		if sess.original_thumb_b64.len > 0 && sess.base_thumb_b64.len > 0
			&& sess.original_thumb_b64 != sess.base_thumb_b64 {
			turn1_imgs << ImageAgentAttachment{
				b64:   sess.original_thumb_b64
				label: 'ORIGINAL source image (before edits):'
			}
			turn1_imgs << ImageAgentAttachment{
				b64:   sess.base_thumb_b64
				label: 'LATEST current canvas (after edits, ${sess.base_width}x${sess.base_height}):'
			}
		} else if sess.base_thumb_b64.len > 0 {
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
		emit_agent_sse_checked(mut conn, 'error', '{"code":"missing_instruction","message":"instruction or user_reply is required"}')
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
	mut repeat_guard := AgentRepeatErrorGuard{}

	for turn := 1; max_turns <= 0 || turn <= max_turns; turn++ {
		if is_tcp_peer_closed(conn) || get_image_interrupt_epoch() != entry_epoch {
			sess.mu.@lock()
			sess.status = 'cancelled'
			staged_cnt := sess.staged.len
			sess.mu.unlock()
			emit_agent_sse_checked(mut conn, 'done', '{"session_id":${jstr(session_id)},"status":"cancelled","turns_used":${turns_run},"staged_count":${staged_cnt}}')
			return
		}
		if time.sys_mono_now() >= total_deadline_ns {
			sess.mu.@lock()
			sess.status = 'error'
			sess.mu.unlock()
			emit_agent_sse_checked(mut conn, 'error', '{"code":"session_deadline_exceeded","message":"Agent session exceeded total deadline"}')
			return
		}
		turns_run = turn
		sess.mu.@lock()
		trim_agent_messages_locked(mut sess)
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
			raw_err := err.msg()
			code, err_msg := if raw_err.starts_with('upstream_sse_error:') {
				'upstream_sse_error', sanitize_agent_error_detail(raw_err['upstream_sse_error:'.len..],
					'Upstream stream error')
			} else {
				raw_err, 'Agent turn failed'
			}
			sess.mu.@lock()
			sess.status = if code == 'client_disconnected' { 'cancelled' } else { 'error' }
			sess.mu.unlock()
			emit_agent_sse_checked(mut conn, 'error', '{"code":${jstr(code)},"message":${jstr(err_msg)}}')
			return
		}
		clean_content, tail_trimmed := detect_and_trim_tail_repetition(turn_res.content)
		if tail_trimmed {
			eprintln('[image-agent] warn=tail_repetition_trimmed turn=${turn}')
		}
		sess.mu.@lock()
		sess.messages << ImageAgentMessage{
			role:       'assistant'
			content:    clean_content
			reasoning:  turn_res.reasoning
			tool_calls: turn_res.tool_calls
		}
		if turn_res.finish_reason == 'length' {
			next_eff := step_down_reasoning_effort(reasoning_effort)
			if next_eff != reasoning_effort && (max_turns <= 0 || turn < max_turns) {
				eprintln('[image-agent] warn=length_truncation_step_down turn=${turn} from=${reasoning_effort} to=${next_eff}')
				reasoning_effort = next_eff
				append_agent_user_message(mut sess.messages, 'Your previous response hit the output length limit. Continue concisely with a direct tool call or brief final answer.',
					[]ImageAgentAttachment{})
				sess.mu.unlock()
				continue
			}
			sess.status = 'error'
			sess.mu.unlock()
			emit_agent_sse_checked(mut conn, 'error', '{"code":"upstream_output_truncated","message":"Agent turn output was truncated (finish_reason=length)"}')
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
			emit_agent_sse_checked(mut conn, 'done', '{"session_id":${jstr(session_id)},"status":"completed","turns_used":${turns_run},"staged_count":${staged_cnt}}')
			return
		}
		sess.mu.unlock()
		mut batch_visuals := []ImageAgentAttachment{}
		mut batch_lead_override := ''
		mut turn_called_inspect := false
		mut all_setup_only := true
		mut any_setup_ok := false
		mut turn_diffusion_calls := 0
		mut repeat_trip_warning := ''
		for tc_idx, tc in turn_res.tool_calls {
			if !is_setup_only_agent_tool(tc.name) {
				all_setup_only = false
			}
			if is_tcp_peer_closed(conn) || get_image_interrupt_epoch() != entry_epoch {
				sess.mu.@lock()
				sess.status = 'cancelled'
				staged_cnt := sess.staged.len
				sess.mu.unlock()
				emit_agent_sse_checked(mut conn, 'done', '{"session_id":${jstr(session_id)},"status":"cancelled","turns_used":${turns_run},"staged_count":${staged_cnt}}')
				return
			}
			coerced_args := coerce_agent_tool_args_json(tc.arguments)
			start_summary := summarize_agent_tool_call(tc.name, coerced_args)
			emit_agent_sse_checked(mut conn, 'tool_start', '{"turn":${turn},"call_id":${jstr(tc.id)},"tool":${jstr(tc.name)},"summary":${jstr(start_summary)}}')
			t0 := time.sys_mono_now()
			outcome := if blocked := check_agent_tool_guards(mut sess, tc.name, coerced_args,
				turn_diffusion_calls)
			{
				blocked
			} else {
				exec_out := execute_agent_tool_call_with_ctx(mut sess, tc.name, coerced_args,
					entry_epoch, req_id, mut tool_ctx)
				if exec_out.ok {
					record_agent_mutating_call_fingerprint(mut sess, tc.name, coerced_args)
				}
				if should_count_diffusion_attempt(tc.name, exec_out) {
					turn_diffusion_calls++
				}
				exec_out
			}
			repeat_tripped := repeat_guard.record_outcome(tc.name, outcome.ok, outcome.error_code,
				coerced_args)
			mut tool_result_json := outcome.result_json
			mut err_detail := if outcome.ok { '' } else { outcome.summary }
			if repeat_tripped {
				warn_msg := 'Repeated identical error (${tc.name}: ${outcome.error_code}) 3 times in a row. Stop retrying the same arguments and change strategy (adjust parameters, inspect the image, or use a different tool).'
				eprintln('[image-agent] warn=repeat_error_circuit_tripped turn=${turn} tool=${tc.name} err=${outcome.error_code}')
				if tool_result_json.ends_with('}') {
					tool_result_json = tool_result_json[..tool_result_json.len - 1] +
						',"repeat_error_circuit_tripped":true,"warning":${jstr(warn_msg)}}'
				}
				err_detail = if err_detail.len > 0 { '${err_detail}; ${warn_msg}' } else { warn_msg }
				repeat_trip_warning = warn_msg
			}
			if is_setup_only_agent_tool(tc.name) && outcome.ok {
				any_setup_ok = true
			}
			elapsed_ms := f64(time.sys_mono_now() - t0) / 1_000_000.0
			sess.mu.@lock()
			diff_calls_now := sess.diffusion_calls
			sess.mu.unlock()
			eprintln('[image-agent] tool=${tc.name} ok=${outcome.ok} err=${outcome.error_code} ms=${elapsed_ms:.2f} diff_calls=${diff_calls_now}')
			if tc.name !in ['web_search', 'web_fetch'] {
				tool_log_line := log_tool_execution(req_id, session_id, tc.name, outcome.ok, i64(elapsed_ms))
				if tool_log_line.len == 0 {
					eprintln('[image-agent] warn=empty_tool_log tool=${tc.name}')
				}
			}

			mut staged_id := ''
			mut thumb_b64 := ''
			if tc.name == 'inspect_result' && outcome.ok {
				turn_called_inspect = true
			}
			if sl := outcome.staged_layer {
				staged_id = sl.layer_id
				thumb_b64 = sl.thumb_b64
				emit_agent_sse_checked(mut conn, 'staged_layer', '{"layer_id":${jstr(sl.layer_id)},"parent_id":${jstr(sl.parent_id)},"kind":${jstr(sl.kind)},"label":${jstr(sl.label)},"width":${sl.width},"height":${sl.height},"thumb_b64":${jstr(sl.thumb_b64)},"png_b64":${jstr(sl.png_b64)}}')
				if sl.thumb_b64.len > 0 {
					lbl := if sl.kind == 'image' {
						'LATEST current image (${sl.layer_id}, ${sl.width}x${sl.height}, from ${tc.name}) — inspect critically against the original image for artifacts, seams, or distortion before claiming success:'
					} else {
						'Downscaled preview thumbnail (<=${image_agent_max_thumb_dim}px) of full ${sl.width}x${sl.height} tool output (${sl.layer_id}, ${tc.name}):'
					}
					batch_visuals << ImageAgentAttachment{
						b64:   sl.thumb_b64
						label: lbl
					}
				} else if sl.kind == 'image' {
					eprintln('[image-agent] warn=empty_staged_image_thumb layer_id=${sl.layer_id} tool=${tc.name}')
				}
			} else if outcome.preview_thumb_b64.len > 0 || outcome.extra_visuals.len > 0 {
				thumb_b64 = outcome.preview_thumb_b64
				if tc.name == 'inspect_result' && outcome.ok {
					sess.mu.@lock()
					insp_imgs, insp_lead := build_inspect_visual_attachments(sess, outcome)
					sess.mu.unlock()
					for img in insp_imgs {
						batch_visuals << img
					}
					batch_lead_override = insp_lead
				} else if outcome.preview_thumb_b64.len > 0 {
					batch_visuals << ImageAgentAttachment{
						b64:   outcome.preview_thumb_b64
						label: 'Downscaled preview thumbnail (<=${image_agent_max_thumb_dim}px) of full ${outcome.preview_dims} tool output (${outcome.preview_layer_id}, ${tc.name}):'
					}
				}
			}
			if outcome.ui_action_json.len > 0 {
				emit_agent_sse_checked(mut conn, 'ui_action', outcome.ui_action_json)
			}
			emit_agent_sse_checked(mut conn, 'tool_result', '{"turn":${turn},"call_id":${jstr(tc.id)},"tool":${jstr(tc.name)},"ok":${outcome.ok},"latency_ms":${elapsed_ms:.2f},"staged_layer_id":${jstr(staged_id)},"thumb_b64":${jstr(thumb_b64)},"error_code":${jstr(outcome.error_code)},"error_detail":${jstr(err_detail)}}')
			sess.mu.@lock()
			sess.messages << ImageAgentMessage{
				role:         'tool'
				tool_call_id: tc.id
				content:      tool_result_json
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
				emit_agent_sse_checked(mut conn, 'ask_user', '{"session_id":${jstr(session_id)},"question":${jstr(outcome.ask_question)},"options":[${opt_json.join(',')}],"allow_free_text":${outcome.allow_free_text}}')
				emit_agent_sse_checked(mut conn, 'done', '{"session_id":${jstr(session_id)},"status":"waiting_user","turns_used":${turns_run},"staged_count":${staged_cnt}}')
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
		last_turn_setup_only = all_setup_only && any_setup_ok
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
		if repeat_trip_warning.len > 0 {
			sess.mu.@lock()
			append_agent_user_message(mut sess.messages, repeat_trip_warning, []ImageAgentAttachment{})
			sess.mu.unlock()
		}
	}
	sess.mu.@lock()
	sess.status = 'max_turns'
	staged_cnt := sess.staged.len
	sess.mu.unlock()
	emit_agent_sse_checked(mut conn, 'done', '{"session_id":${jstr(session_id)},"status":"max_turns","turns_used":${turns_run},"staged_count":${staged_cnt}}')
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
