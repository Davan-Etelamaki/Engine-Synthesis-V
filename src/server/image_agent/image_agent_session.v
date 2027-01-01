// Streaming Agentic Image Edit Session (POST /v1/image/agent/edit SSE)
// and transactional layer commit route (POST /v1/image/agent/commit).
// Reuses operator prompt-assist SSRF/DNS-pinning config, never logs raw payloads.
module image_agent

import server.image_agent.critic
import server.infra
import server.prompt_assist
import server.wire
import diffusion.imaging
import json2
import net
import net.http
import server.web_tools
import strings
import time

pub type AgentTurnStreamResult = critic.AgentTurnStreamResult

const image_agent_max_consecutive_length_finishes = 2

enum AgentFinishDisposition {
	continue_step_down
	abort_truncated
	abort_incomplete_stream
	proceed
}

fn is_agent_tool_choice_none(m map[string]json2.Any) bool {
	tc_any := m['tool_choice'] or { return false }
	if tc_any is string {
		return tc_any.trim_space().to_lower() == 'none'
	}
	return false
}

fn dispatch_agent_tool_choice_guard(tool_choice_none bool, tool_name string) ?ImageAgentToolOutcome {
	if !tool_choice_none {
		return none
	}
	safe_tool := infra.sanitize_agent_error_detail(tool_name, 'tool')
	return ImageAgentToolOutcome{
		ok:          false
		error_code:  'tool_choice_none'
		result_json: '{"ok":false,"error_code":"tool_choice_none"}'
		summary:     'Blocked ${safe_tool} because tool_choice is none'
	}
}

fn classify_agent_turn_finish(prev_length_streak int, finish_reason string, reasoning_effort string, turn int, max_turns int) (AgentFinishDisposition, int, string) {
	norm_fr := finish_reason.trim_space().to_lower()
	if norm_fr == 'unknown' || norm_fr == '' {
		return .abort_incomplete_stream, 0, reasoning_effort
	}
	if norm_fr == 'length' {
		next_streak := prev_length_streak + 1
		if next_streak < image_agent_max_consecutive_length_finishes
			&& (max_turns <= 0 || turn < max_turns) {
			next_eff := critic.step_down_reasoning_effort(reasoning_effort)
			if next_eff != reasoning_effort {
				return .continue_step_down, next_streak, next_eff
			}
		}
		return .abort_truncated, next_streak, reasoning_effort
	}
	return .proceed, 0, reasoning_effort
}

pub struct AgentToolCallBuilder {
pub mut:
	id   string
	name string
	args string
}

// Tool-call slot resolution helpers live in image_agent_op_cache.v.
// Tool-call normalization/merge helpers live in image_agent_history.v.

fn write_agent_sse_event(mut conn net.TcpConn, event_name string, payload_json string) bool {
	if infra.is_tcp_peer_closed(conn) {
		return false
	}
	frame := 'event: ${event_name}\ndata: ${payload_json}\n\n'
	infra.write_sse_chunk(unsafe { nil }, mut conn, frame) or {
		eprintln('[image-agent] warn=sse_chunk_write_failed')
		return false
	}
	return true
}

fn emit_agent_sse_checked(mut irh ImageAgentRouteState, mut conn net.TcpConn, event_name string, payload_json string) {
	if ring := get_conn_sse_ring(mut irh, conn.handle) {
		emit_agent_sse_with_ring(mut conn, ring, event_name, payload_json)
		return
	}
	if !write_agent_sse_event(mut conn, event_name, payload_json) {
		eprintln('[image-agent] warn=sse_write_failed event=${event_name}')
	}
}

// build_agent_system_prompt_ex and grounding/attachment helpers live in image_agent_context_compact.v.

fn build_agent_turn_body(mut irh ImageAgentRouteState, model string, reasoning_effort string, s &ImageAgentSession, enable_web_search bool, enable_web_fetch bool, tool_choice_none bool) string {
	if tool_choice_none {
		return build_agent_upstream_request_json_for_choice(mut irh, model, reasoning_effort, s,
			enable_web_search, enable_web_fetch, true)
	}
	return build_agent_upstream_request_json_with_state(mut irh, model, reasoning_effort, s,
		enable_web_search, enable_web_fetch)
}

pub fn build_agent_upstream_request_json_with_state(mut irh ImageAgentRouteState, model string, reasoning_effort string, s &ImageAgentSession, enable_web_search bool, enable_web_fetch bool) string {
	return build_agent_upstream_request_json_for_choice(mut irh, model, reasoning_effort, s,
		enable_web_search, enable_web_fetch, false)
}

fn build_agent_upstream_request_json_for_choice(mut irh ImageAgentRouteState, model string, reasoning_effort string, s &ImageAgentSession, enable_web_search bool, enable_web_fetch bool, tool_choice_none bool) string {
	// Always pin BOTH the original anchor image (first occurrence) AND the latest working image
	// (last occurrence), plus pinned user references. Enforce dual-threshold frame + byte budget
	// on non-pinned intermediate frames (masks/previews/regions).
	orig_b64 := critic.original_anchor_thumb_b64(s)
	plan := critic.plan_agent_vision_budget(s)
	mut seen_pinned := 0
	mut msgs := []string{cap: s.messages.len + 1}
	mut upstream_id_map := map[string]string{}
	mut sys_prompt := if s.frozen_system_prompt.len > 0 {
		s.frozen_system_prompt
	} else {
		mut sp := critic.build_agent_system_prompt_ex(s, enable_web_search, enable_web_fetch)
		latest_user_msg := critic.latest_agent_user_message_text_locked(s)
		if latest_user_msg.len > 0 {
			skills_hint := critic.suggest_agent_skills_hint(latest_user_msg, merge_agent_skills(mut irh, parse_client_skills_json(s.client_skills_json)))
			if skills_hint.len > 0 {
				sp = '${sp} ${skills_hint}'
			}
		}
		sp
	}
	msgs << '{"role":"system","content":${wire.jstr(sys_prompt)}}'
	for mi, m in s.messages {
		if m.role == 'tool' {
			wire_id := remap_agent_upstream_tool_call_id(m.tool_call_id, mut upstream_id_map)
			msgs << '{"role":"tool","tool_call_id":${wire.jstr(wire_id)},"content":${wire.jstr(m.content)}}'
		} else if m.role == 'assistant' && m.tool_calls.len > 0 {
			mut tcs := []string{cap: m.tool_calls.len}
			for tc in m.tool_calls {
				args_val := if tc.arguments.trim_space().len > 0 { tc.arguments } else { '{}' }
				wire_id := remap_agent_upstream_tool_call_id(tc.id, mut upstream_id_map)
				tcs << '{"id":${wire.jstr(wire_id)},"type":"function","function":{"name":${wire.jstr(tc.name)},"arguments":${wire.jstr(args_val)}}}'
			}
			rc_field := if m.reasoning.len > 0 {
				',"reasoning_content":${wire.jstr(m.reasoning)}'
			} else {
				''
			}
			msgs << '{"role":"assistant","content":${if m.content.len > 0 {
				wire.jstr(m.content)
			} else {
				'null'
			}}${rc_field},"tool_calls":[${tcs.join(',')}]}'
		} else if m.role == 'assistant' {
			rc_field := if m.reasoning.len > 0 {
				',"reasoning_content":${wire.jstr(m.reasoning)}'
			} else {
				''
			}
			msgs << '{"role":"assistant","content":${wire.jstr(m.content)}${rc_field}}'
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
				if plan.keep_non_anchor[critic.vision_slot_key(mi, ii)] {
					kept << img
				} else {
					omitted_non_pinned++
				}
			}
			if kept.len == 0 {
				clean_txt := critic.strip_synthetic_vision_paragraphs(m.content)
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
				msgs << '{"role":"user","content":${wire.jstr(merged_txt)}}'
			} else {
				mut parts := []string{cap: kept.len * 2 + 2}
				if m.content.trim_space().len > 0 {
					parts << '{"type":"text","text":${wire.jstr(m.content)}}'
				}
				for img in kept {
					if img.label.trim_space().len > 0 && img.label != m.content {
						parts << '{"type":"text","text":${wire.jstr(img.label)}}'
					}
					data_url := 'data:image/png;base64,${img.b64}'
					parts << '{"type":"image_url","image_url":{"url":${wire.jstr(data_url)}}}'
				}
				if omitted_non_pinned > 0 {
					parts << '{"type":"text","text":"[earlier preview omitted to stay within media budget]"}'
				}
				msgs << '{"role":"user","content":[${parts.join(',')}]}'
			}
		} else {
			msgs << '{"role":${wire.jstr(m.role)},"content":${wire.jstr(m.content)}}'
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
		sb.write_string('"model":${wire.jstr(model)},')
	}
	sb.write_string('"stream":true,')
	sb.write_string('"stream_options":{"include_usage":true},')
	sb.write_string('"reasoning_effort":${wire.jstr(eff)},')
	tc_mode := if tool_choice_none { 'none' } else { 'auto' }
	sb.write_string('"tool_choice":"${tc_mode}",')
	sb.write_string('"parallel_tool_calls":true,')
	sb.write_string('"tools":${tools_json},')
	sb.write_string('"messages":[${msgs.join(',')}]')
	sb.write_u8(`}`)
	return sb.str()
}

fn format_pending_question_reply(pending_question string, pending_options []string, user_reply string) string {
	trimmed_reply := user_reply.trim_space()
	trimmed_q := pending_question.trim_space()
	if trimmed_q.len == 0 {
		return trimmed_reply
	}
	mut sb := strings.new_builder(trimmed_q.len + trimmed_reply.len + 64)
	sb.write_string('[Answer to pending question: ${trimmed_q}')
	if pending_options.len > 0 {
		sb.write_string(' | Options: ${pending_options.join(', ')}')
	}
	sb.write_string(']\n')
	sb.write_string(trimmed_reply)
	return sb.str()
}

pub fn (mut irh ImageAgentRouteState) stream_image_agent_edit_map(m map[string]json2.Any, req_id string, mut conn net.TcpConn) {
	req_id_box := if irh.infra_st != unsafe { nil } {
		irh.infra_st.req_id_state
	} else {
		&infra.RequestIdStateBox(unsafe { nil })
	}
	infra.write_sse_headers(req_id_box, mut conn) or {
		eprintln('[server] warning: image_agent write_sse_headers failed: ${err}')
		return
	}
	defer {
		infra.write_sse_end(req_id_box, mut conn) or {
			eprintln('[server] warning: image_agent write_sse_end failed: ${err}')
		}
	}

	url, model, api_key, allow_nets := if irh.read_prompt_assist_cfg_fn != unsafe { nil } {
		irh.read_prompt_assist_cfg_fn()
	} else {
		'', '', '', ''
	}
	if url.len == 0 {
		emit_agent_sse_checked(mut irh, mut conn, 'error', '{"code":"prompt_assist_unconfigured","message":"Agent LLM endpoint is not configured"}')
		return
	}
	target := prompt_assist.validate_prompt_assist_url_with_policy(url, allow_nets) or {
		emit_agent_sse_checked(mut irh, mut conn, 'error', '{"code":"prompt_assist_invalid_url","message":"Configured LLM endpoint rejected by egress policy"}')
		return
	}
	session_id := sanitize_agent_session_id(if v := m['session_id'] { v.str() } else { '' })
	instruction := if v := m['instruction'] { v.str() } else { '' }
	user_reply := if v := m['user_reply'] { v.str() } else { '' }
	req_original_goal := infra.sanitize_agent_history_text(if v := m['original_goal'] {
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
	tool_choice_none := is_agent_tool_choice_none(m)
	ref_imgs := parse_agent_reference_images(m) or {
		detail := infra.sanitize_agent_error_detail(err.msg(), 'Invalid reference image attachment')
		emit_agent_sse_checked(mut irh, mut conn, 'error', '{"code":"invalid_attachment","error_code":"invalid_attachment","message":${wire.jstr(detail)}}')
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
			px := imaging.decode_bounded_image_b64(raw_img, 'agent_base') or {
				emit_agent_sse_checked(mut irh, mut conn, 'error', '{"code":"invalid_image","message":"Invalid base image payload"}')
				return
			}
			rgba := imaging.to_rgba_u8(px) or {
				emit_agent_sse_checked(mut irh, mut conn, 'error', '{"code":"invalid_image","message":"Unsupported image channels"}')
				return
			}
			has_new_img = true
			new_img_b64 = raw_img
			new_img_thumb_b64 = critic.make_agent_preview_b64(rgba, px.width, px.height)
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
				} else if px_o := imaging.decode_bounded_image_b64(raw_orig, 'agent_original') {
					if rgba_o := imaging.to_rgba_u8(px_o) {
						has_orig_img = true
						orig_img_b64 = raw_orig
						orig_img_thumb_b64 = critic.make_agent_preview_b64(rgba_o, px_o.width, px_o.height)
					}
				}
			}
		}
	}

	sess.mu.@lock()
	if has_new_img {
		sess.base_image_b64 = new_img_b64
		sess.base_thumb_b64 = new_img_thumb_b64
		sess.base_width = new_img_w
		sess.base_height = new_img_h
		sess.base_rgba = new_img_rgba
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
	parse_agent_request_client_state(m, mut sess)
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
		keep := if seed_history.len > image_agent_max_messages {
			seed_history[seed_history.len - image_agent_max_messages..]
		} else {
			seed_history
		}
		if sess.messages.len < image_agent_max_messages {
			sess.messages << keep
		}
		trim_agent_messages_locked(mut sess)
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
		reply_text := format_pending_question_reply(sess.pending_question, sess.pending_options,
			user_reply)
		append_agent_user_message(mut sess.messages, reply_text, reply_imgs)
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
	}
	sess.compactor.lookup_model_arch_fn = irh.lookup_model_arch_fn
	sess.sse_ring = agent_sse_ring_for_session(mut irh, session_id)
	register_conn_sse_ring(mut irh, conn.handle, sess.sse_ring)
	defer {
		clear_conn_sse_ring(mut irh, conn.handle)
	}
	since_seq := if sv := m['since_seq'] {
		u64(if sv.i64() > 0 { sv.i64() } else { 0 })
	} else if sv := m['sinceSeq'] {
		u64(if sv.i64() > 0 { sv.i64() } else { 0 })
	} else {
		u64(0)
	}
	if stv := m['steering_message'] {
		agent_steering_enqueue_to(mut irh.agent_steering, session_id, stv.str())
	}
	if since_seq > 0 {
		replay_agent_sse_since_seq(mut irh, mut conn, sess.sse_ring, since_seq)
		if instruction.trim_space().len == 0 && user_reply.trim_space().len == 0 {
			sess.mu.unlock()
			return
		}
	} else if sess.messages.len == 0 {
		sess.mu.unlock()
		emit_agent_sse_checked(mut irh, mut conn, 'error', '{"code":"missing_instruction","message":"instruction or user_reply is required"}')
		return
	}
	if gv := m['grounding_every_edits'] {
		if gv.int() > 0 { sess.grounding_every_edits = gv.int() }
	}
	if gv := m['grounding_every_turns'] {
		if gv.int() > 0 { sess.grounding_every_turns = gv.int() }
	}
	trim_agent_messages_locked(mut sess)
	sess.diffusion_calls = 0
	sess.status = 'running'
	sess.mu.unlock()

	emit_agent_sse_checked(mut irh, mut conn, 'session', '{"session_id":${wire.jstr(session_id)},"status":"running","max_turns":${max_turns}}')

	enable_web_fetch, enable_web_search := if irh.web_tools_flags_fn != unsafe { nil } {
		irh.web_tools_flags_fn()
	} else {
		false, false
	}
	mut tool_ctx := if irh.web_tools_ctx_fn != unsafe { nil } {
		irh.web_tools_ctx_fn()
	} else {
		unsafe { &web_tools.ServerToolContext(nil) }
	}

	sess.mu.@lock()
	if sess.frozen_system_prompt.len == 0 {
		arch := agent_lookup_model_arch(irh, sess.active_model)
		sess.frozen_system_prompt = critic.build_agent_immutable_system_prompt(sess.active_model, arch,
			enable_web_search, enable_web_fetch, agent_skills_prompt_summary_for(mut irh, sess.client_skills_json))
	}
	sess.mu.unlock()

	entry_epoch := agent_interrupt_epoch(irh)
	total_deadline_ns := time.sys_mono_now() + image_agent_total_deadline_ms * 1_000_000
	mut turns_run := 0
	mut length_streak := 0
	mut last_turn_setup_only := false
	mut setup_nudge_sent := false
	mut repeat_guard := critic.AgentRepeatErrorGuard{}
	irh.mu.@lock()
	if irh.upstream_breaker == unsafe { nil } {
		irh.upstream_breaker = &UpstreamAvailabilityTracker{}
	}
	mut upstream_breaker := irh.upstream_breaker
	irh.mu.unlock()

	for turn := 1; max_turns <= 0 || turn <= max_turns; turn++ {
		if infra.is_tcp_peer_closed(conn) || agent_interrupt_epoch(irh) != entry_epoch {
			sess.mu.@lock()
			sess.status = 'cancelled'
			staged_cnt := sess.staged.len
			sess.mu.unlock()
			emit_agent_sse_checked(mut irh, mut conn, 'done', '{"session_id":${wire.jstr(session_id)},"status":"cancelled","turns_used":${turns_run},"staged_count":${staged_cnt}}')
			return
		}
		if time.sys_mono_now() >= total_deadline_ns {
			sess.mu.@lock()
			sess.status = 'error'
			sess.mu.unlock()
			emit_agent_sse_checked(mut irh, mut conn, 'error', '{"code":"session_deadline_exceeded","message":"Agent session exceeded total deadline"}')
			return
		}
		turns_run = turn
		sess.mu.@lock()
		if turn > 1 {
			hdr_txt := critic.build_agent_canvas_state_header(sess, turn, sess.prev_layers_json)
			sess.prev_layers_json = sess.client_layers_json
			append_agent_user_message(mut sess.messages, hdr_txt, []ImageAgentAttachment{})
		} else {
			sess.prev_layers_json = sess.client_layers_json
		}
		sys_toks := critic.estimate_agent_text_tokens(sess.frozen_system_prompt)
		offload_dir := if irh.blob_offload_dir.len > 0 {
			irh.blob_offload_dir
		} else if irh.infra_st != unsafe { nil } && irh.infra_st.cfg_store != unsafe { nil } {
			irh.infra_st.cfg_store.snapshot().image_agent_blob_offload_dir
		} else {
			''
		}
		expected_gen := sess.splice_gen
		mut compacted_msgs := sess.messages.clone()
		sess.compactor.split_tool_media_fn = irh.split_tool_media_fn
		compact_out := sess.compactor.compact_messages_with_offload(mut compacted_msgs, sys_toks,
			turn, offload_dir, sess.frozen_system_prompt)
		if !critic.apply_generation_checked_splice(mut sess.messages, expected_gen, mut &sess.splice_gen,
			compacted_msgs)
		{
			eprintln('[image-agent] warn=stale_compaction_splice_rejected turn=${turn}')
		} else if compact_out.stage_applied > 0 {
			ph := if compact_out.prefix_hash.len >= 12 {
				compact_out.prefix_hash[..12]
			} else {
				compact_out.prefix_hash
			}
			eprintln('[image-agent] compact turn=${turn} stage=${compact_out.stage_applied} before=${compact_out.tokens_before} after=${compact_out.tokens_after} prefix_hash=${ph}')
		}
		trim_agent_messages_locked(mut sess)
		sess.token_ledger.account_turn(sess.frozen_system_prompt, sess.messages, sess.base_width,
			sess.base_height)
		sess.turns_used++
		mut req_body := build_agent_turn_body(mut irh, model, reasoning_effort, sess,
			enable_web_search, enable_web_fetch, tool_choice_none)
		sess.mu.unlock()
		turn_deadline_ns := if time.sys_mono_now() + image_agent_per_turn_timeout_ms * 1_000_000 < total_deadline_ns {
			time.sys_mono_now() + image_agent_per_turn_timeout_ms * 1_000_000
		} else {
			total_deadline_ns
		}
		mut turn_res := AgentTurnStreamResult{}
		mut turn_err := ''
		for attempt := 0; attempt < 2; attempt++ {
			turn_res = stream_agent_turn_http_with_retry_cb(target, api_key, req_body, turn,
				turn_deadline_ns, entry_epoch, irh.get_interrupt_epoch_fn, mut upstream_breaker, mut
				conn) or {
				raw_err := err.msg()
				if attempt == 0 && (raw_err == 'upstream_http_400' || raw_err == 'upstream_http_413') {
					sess.mu.@lock()
					sys_toks_ov := critic.estimate_agent_text_tokens(sess.frozen_system_prompt)
					ov := sess.compactor.recover_from_overflow_class(mut sess.messages, sys_toks_ov,
						turn, 0, raw_err == 'upstream_http_413')
					if !ov.should_stop {
						req_body = build_agent_turn_body(mut irh, model, reasoning_effort, sess,
							enable_web_search, enable_web_fetch, tool_choice_none)
						sess.mu.unlock()
						continue
					}
					sess.mu.unlock()
				}
				turn_err = raw_err
				break
			}
			turn_err = ''
			break
		}
		if turn_err.len > 0 {
			code, err_msg := if turn_err.starts_with('upstream_sse_error:') {
				'upstream_sse_error', infra.sanitize_agent_error_detail(turn_err['upstream_sse_error:'.len..],
					'Upstream stream error')
			} else {
				turn_err, 'Agent turn failed'
			}
			sess.mu.@lock()
			sess.status = if code == 'client_disconnected' { 'cancelled' } else { 'error' }
			sess.mu.unlock()
			emit_agent_sse_checked(mut irh, mut conn, 'error', '{"code":${wire.jstr(code)},"message":${wire.jstr(err_msg)}}')
			return
		}
		clean_content, tail_trimmed := critic.detect_and_trim_tail_repetition(turn_res.content)
		if tail_trimmed {
			eprintln('[image-agent] warn=tail_repetition_trimmed turn=${turn}')
		}
		sess.mu.@lock()
		if sess.token_ledger.record_reported_usage(turn_res.prompt_tokens, sess.compactor.context_window) {
			sys_toks_ov := critic.estimate_agent_text_tokens(sess.frozen_system_prompt)
			ov := sess.compactor.recover_from_overflow(mut sess.messages, sys_toks_ov, turn, 0)
			if ov.should_stop {
				sess.status = 'partial'
				staged_cnt := sess.staged.len
				done_tail := format_agent_done_telemetry_tail(mut irh, session_id, &sess.token_ledger,
					sess.verify_debt.unverified_lines())
				sess.mu.unlock()
				emit_agent_sse_checked(mut irh, mut conn, 'done', '{"session_id":${wire.jstr(session_id)},"status":"partial","reason":"context_overflow","turns_used":${turns_run},"staged_count":${staged_cnt}${done_tail}}')
				return
			}
		}
		norm_fr := turn_res.finish_reason.trim_space().to_lower()
		sess.messages << ImageAgentMessage{
			role:       'assistant'
			content:    clean_content
			reasoning:  turn_res.reasoning
			tool_calls: if tool_choice_none || norm_fr == 'length' || norm_fr == 'unknown'
				|| norm_fr == '' {
				[]ImageAgentToolCall{}
			} else {
				turn_res.tool_calls
			}
		}
		trim_agent_messages_locked(mut sess)
		fin_disp, next_streak, next_eff := classify_agent_turn_finish(length_streak, norm_fr,
			reasoning_effort, turn, max_turns)
		length_streak = next_streak
		match fin_disp {
			.abort_incomplete_stream {
				sess.status = 'error'
				sess.mu.unlock()
				emit_agent_sse_checked(mut irh, mut conn, 'error', '{"code":"incomplete-stream","message":"Agent turn ended with missing or unknown finish_reason"}')
				return
			}
			.continue_step_down {
				eprintln('[image-agent] warn=length_truncation_step_down turn=${turn} streak=${length_streak} from=${reasoning_effort} to=${next_eff}')
				reasoning_effort = next_eff
				append_agent_user_message(mut sess.messages, 'Your previous response hit the output length limit. Continue concisely with a direct tool call or brief final answer.',
					[]ImageAgentAttachment{})
				sess.mu.unlock()
				continue
			}
			.abort_truncated {
				sess.status = 'error'
				sess.mu.unlock()
				emit_agent_sse_checked(mut irh, mut conn, 'error', '{"code":"upstream_output_truncated","message":"Agent turn output was truncated (finish_reason=length)"}')
				return
			}
			.proceed {}
		}
		if tool_choice_none || turn_res.tool_calls.len == 0 {
			if !tool_choice_none && last_turn_setup_only && !setup_nudge_sent
				&& (max_turns <= 0 || turn < max_turns) {
				setup_nudge_sent = true
				last_turn_setup_only = false
				append_agent_user_message(mut sess.messages, 'You staged a mask/preview/setup action but have not executed or inspected an edit yet. Continue now with the requested edit tool (e.g. run_diffusion_edit or run_deterministic_ops), or state clearly if the user only asked for setup.',
					[]ImageAgentAttachment{})
				sess.mu.unlock()
				continue
			}
			verdict := sess.verify_debt.check_completion(true)
			if verdict.decision == .refuse_verify && (max_turns <= 0 || turn < max_turns) {
				append_agent_user_message(mut sess.messages, verdict.message, []ImageAgentAttachment{})
				sess.mu.unlock()
				continue
			}
			sess.status = if verdict.decision == .downgrade_partial {
				'partial'
			} else {
				'completed'
			}
			staged_cnt := sess.staged.len
			done_tail := format_agent_done_telemetry_tail(mut irh, session_id, &sess.token_ledger,
				verdict.unverified_lines)
			is_partial := verdict.decision == .downgrade_partial
			sess.mu.unlock()
			if is_partial {
				emit_agent_sse_checked(mut irh, mut conn, 'done', '{"session_id":${wire.jstr(session_id)},"status":"partial","turns_used":${turns_run},"staged_count":${staged_cnt}${done_tail}}')
			} else {
				emit_agent_sse_checked(mut irh, mut conn, 'done', '{"session_id":${wire.jstr(session_id)},"status":"completed","turns_used":${turns_run},"staged_count":${staged_cnt}${done_tail}}')
			}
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
		mut guard_stop_reason := ''
		mut removed_refs := map[string]bool{}
		sched := critic.plan_agent_tool_batch(if tool_choice_none {
			[]ImageAgentToolCall{}
		} else {
			turn_res.tool_calls
		}, norm_fr)
		mut answered_ids := map[string]bool{}
		mut tc_idx := 0
		for wave_idx, wave in sched.waves {
			if agent_steering_has_pending(mut irh, session_id) {
				steered := agent_steering_drain(mut irh, session_id)
				mut rem_ids := []string{}
				for rw in sched.waves[wave_idx..] {
					for rtc in rw.calls {
						rem_ids << rtc.id
					}
				}
				rem_ids << sched.skipped_ids
				sess.mu.@lock()
				critic.append_unanswered_tool_replies_locked(mut sess.messages, rem_ids, mut answered_ids,
					'preempted_by_steering')
				for sm in steered {
					append_agent_user_message(mut sess.messages, '[user steering] ${sm}',
						[]ImageAgentAttachment{})
				}
				// Steering preempts the current turn and starts fresh user input before next turn.
				if steered.len > 0 {
					length_streak = 0
				}
				sess.mu.unlock()
				break
			}
			mut wave_outcomes := []ImageAgentToolOutcome{}
			if !tool_choice_none && wave.parallel && wave.calls.len > 1 {
				wave_outcomes = execute_agent_read_wave_parallel_with_state(mut irh, mut sess, wave.calls,
					entry_epoch, req_id, mut tool_ctx)
			}
			for w_i, tc in wave.calls {
				if !is_setup_only_agent_tool(tc.name) {
					all_setup_only = false
				}
				if infra.is_tcp_peer_closed(conn) || agent_interrupt_epoch(irh) != entry_epoch {
					sess.mu.@lock()
					sess.status = 'cancelled'
					staged_cnt := sess.staged.len
					done_tail := format_agent_done_telemetry_tail(mut irh, session_id, &sess.token_ledger,
						sess.verify_debt.unverified_lines())
					sess.mu.unlock()
					emit_agent_sse_checked(mut irh, mut conn, 'done', '{"session_id":${wire.jstr(session_id)},"status":"cancelled","turns_used":${turns_run},"staged_count":${staged_cnt}${done_tail}}')
					return
				}
				coerced_args := critic.coerce_agent_tool_args_json(tc.arguments)
				start_summary := summarize_agent_tool_call(tc.name, coerced_args)
				emit_agent_sse_checked(mut irh, mut conn, 'tool_start', '{"turn":${turn},"call_id":${wire.jstr(tc.id)},"tool":${wire.jstr(tc.name)},"summary":${wire.jstr(start_summary)}}')
				t0 := time.sys_mono_now()
				outcome := if critic.tool_targets_removed_ref(coerced_args, removed_refs) {
					ImageAgentToolOutcome{
						ok:          false
						error_code:  'removed_ref_skipped'
						result_json: '{"ok":false,"error_code":"removed_ref_skipped"}'
						summary:     'Skipped ${tc.name} targeting removed layer ref'
					}
				} else if wave.parallel && w_i < wave_outcomes.len {
					wave_outcomes[w_i]
				} else if tc_blocked := dispatch_agent_tool_choice_guard(tool_choice_none, tc.name) {
					tc_blocked
				} else if blocked := check_agent_tool_guards(mut sess, tc.name, coerced_args,
					turn_diffusion_calls)
				{
					blocked
				} else {
					exec_out := execute_agent_tool_call_with_state(mut irh, mut sess, tc.name, coerced_args,
						entry_epoch, req_id, mut tool_ctx)
					if exec_out.ok {
						record_agent_mutating_call_fingerprint(mut sess, tc.name, coerced_args)
					}
					if should_count_diffusion_attempt(tc.name, &exec_out) {
						turn_diffusion_calls++
					}
					exec_out
				}
				for rref in critic.extract_removed_layer_refs(outcome.result_json) {
					removed_refs[rref] = true
					sess.mu.@lock()
					sess.verify_debt.mark_target_destroyed(rref)
					sess.mu.unlock()
				}
				is_noop_res := outcome.result_json.contains('"is_noop":true')
				sess.mu.@lock()
				cur_rev := sess.canvas_epoch
				target_id := if sl := outcome.staged_layer {
					sl.layer_id
				} else {
					outcome.preview_layer_id
				}
				if tc.name == 'inspect_result' && outcome.ok {
					working_id, _, _ := critic.agent_working_layer_meta_locked(sess)
					clear_tid := if outcome.preview_layer_id.len == 0
						|| outcome.preview_layer_id == 'sweep'
						|| outcome.preview_layer_id == working_id {
						'all'
					} else {
						outcome.preview_layer_id
					}
					sess.verify_debt.record_tool_effect(tc.id, tc.name, clear_tid, true, false, false,
						cur_rev)
				} else if critic.is_visual_verify_debt_tool(tc.name) {
					if sl := outcome.staged_layer {
						if sl.kind == 'image' {
							sess.verify_debt.record_tool_effect(tc.id, tc.name, sl.layer_id, outcome.ok,
								is_noop_res, false, cur_rev)
						}
					}
				}
				guard_target := critic.stable_agent_guard_target_key(tc.name, coerced_args)
				guard_sig := sess.loop_guards.record_call(tc.name, coerced_args, guard_target,
					outcome.ok, outcome.error_code, is_noop_res, cur_rev)
				sess.compactor.record_ledger_action(turn, tc.name, target_id, outcome.ok, outcome.summary)
				sess.mu.unlock()
				if guard_sig.should_stop {
					guard_stop_reason = guard_sig.stop_reason
				}
				repeat_tripped := repeat_guard.record_outcome(tc.name, outcome.ok, outcome.error_code,
					coerced_args)
				mut tool_result_json := outcome.result_json
				mut err_detail := if outcome.ok { '' } else { outcome.summary }
				if guard_sig.note.len > 0 && tool_result_json.ends_with('}') {
					tool_result_json = tool_result_json[..tool_result_json.len - 1] +
						',"guard_note":${wire.jstr(guard_sig.note)}}'
				}
				if repeat_tripped {
					warn_msg := 'Repeated identical error (${tc.name}: ${outcome.error_code}) 3 times in a row. Stop retrying the same arguments and change strategy (adjust parameters, inspect the image, or use a different tool).'
					eprintln('[image-agent] warn=repeat_error_circuit_tripped turn=${turn} tool=${tc.name} err=${outcome.error_code}')
					if tool_result_json.ends_with('}') {
						tool_result_json = tool_result_json[..tool_result_json.len - 1] +
							',"repeat_error_circuit_tripped":true,"warning":${wire.jstr(warn_msg)}}'
					}
					err_detail = if err_detail.len > 0 {
						'${err_detail}; ${warn_msg}'
					} else {
						warn_msg
					}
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
					tool_log_line := infra.log_tool_execution(req_id, session_id, tc.name, outcome.ok, i64(elapsed_ms))
					if tool_log_line.len == 0 {
						eprintln('[image-agent] warn=empty_tool_log tool=${tc.name}')
					}
				}

				mut staged_id := ''
				mut thumb_b64 := ''
				if tc.name == 'inspect_result' && outcome.ok {
					turn_called_inspect = true
				}
				mut staged_to_emit := []ImageAgentStagedLayer{}
				if tc.name == 'batch' {
					sess.mu.@lock()
					if sess.batch_staged_layers.len > 0 {
						staged_to_emit = sess.batch_staged_layers.clone()
						sess.batch_staged_layers = []ImageAgentStagedLayer{}
					}
					sess.mu.unlock()
				}
				if staged_to_emit.len == 0 {
					if sl := outcome.staged_layer {
						staged_to_emit << sl
					}
				}
				for sl in staged_to_emit {
					staged_id = sl.layer_id
					thumb_b64 = sl.thumb_b64
					emit_agent_sse_checked(mut irh, mut conn, 'staged_layer', '{"layer_id":${wire.jstr(sl.layer_id)},"parent_id":${wire.jstr(sl.parent_id)},"kind":${wire.jstr(sl.kind)},"label":${wire.jstr(sl.label)},"width":${sl.width},"height":${sl.height},"thumb_b64":${wire.jstr(sl.thumb_b64)},"png_b64":${wire.jstr(sl.png_b64)}}')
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
				}
				if outcome.preview_thumb_b64.len > 0 || outcome.preview_ref_thumb_b64.len > 0
					|| outcome.extra_visuals.len > 0 {
					if thumb_b64.len == 0 {
						thumb_b64 = outcome.preview_thumb_b64
					}
					if tc.name == 'inspect_result' && outcome.ok {
						sess.mu.@lock()
						insp_imgs, insp_lead := critic.build_inspect_visual_attachments(sess, &outcome)
						sess.mu.unlock()
						for img in insp_imgs {
							batch_visuals << img
						}
						batch_lead_override = insp_lead
					} else {
						if outcome.preview_ref_thumb_b64.len > 0 {
							batch_visuals << ImageAgentAttachment{
								b64:   outcome.preview_ref_thumb_b64
								label: 'Downscaled preview thumbnail (<=${critic.image_agent_max_preview_dim}px) of original reference:'
							}
						}
						if outcome.preview_thumb_b64.len > 0 && outcome.preview_thumb_b64 != thumb_b64 {
							batch_visuals << ImageAgentAttachment{
								b64:   outcome.preview_thumb_b64
								label: 'Downscaled preview thumbnail (<=${image_agent_max_thumb_dim}px) of full ${outcome.preview_dims} tool output (${outcome.preview_layer_id}, ${tc.name}):'
							}
						} else if outcome.preview_thumb_b64.len > 0 && staged_to_emit.len == 0 {
							batch_visuals << ImageAgentAttachment{
								b64:   outcome.preview_thumb_b64
								label: 'Downscaled preview thumbnail (<=${image_agent_max_thumb_dim}px) of full ${outcome.preview_dims} tool output (${outcome.preview_layer_id}, ${tc.name}):'
							}
						}
						for ev in outcome.extra_visuals {
							if ev.b64.len > 0 {
								batch_visuals << ev
							}
						}
					}
				}
				if outcome.ui_action_json.len > 0 && is_allowed_agent_ui_action_payload(outcome.ui_action_json) {
					emit_agent_sse_checked(mut irh, mut conn, 'ui_action', outcome.ui_action_json)
				}
				for extra_ua in outcome.extra_ui_actions {
					if extra_ua.len > 0 && is_allowed_agent_ui_action_payload(extra_ua) {
						emit_agent_sse_checked(mut irh, mut conn, 'ui_action', extra_ua)
					}
				}
				emit_agent_sse_checked(mut irh, mut conn, 'tool_result', '{"turn":${turn},"call_id":${wire.jstr(tc.id)},"tool":${wire.jstr(tc.name)},"ok":${outcome.ok},"latency_ms":${elapsed_ms:.2f},"staged_layer_id":${wire.jstr(staged_id)},"thumb_b64":${wire.jstr(thumb_b64)},"error_code":${wire.jstr(outcome.error_code)},"error_detail":${wire.jstr(err_detail)}}')
				sess.mu.@lock()
				answered_ids[tc.id] = true
				sess.messages << ImageAgentMessage{
					role:         'tool'
					tool_call_id: tc.id
					content:      tool_result_json
				}
				trim_agent_messages_locked(mut sess)
				if outcome.pause_for_user {
					mut def_ids := []string{}
					for rem_tc in turn_res.tool_calls[tc_idx + 1..] {
						def_ids << rem_tc.id
					}
					critic.append_unanswered_tool_replies_locked(mut sess.messages, def_ids, mut answered_ids,
						'deferred_waiting_user')
					sess.status = 'waiting_user'
					sess.pending_question = outcome.ask_question
					sess.pending_options = outcome.ask_options.clone()
					staged_cnt := sess.staged.len
					sess.mu.unlock()
					mut opt_json := []string{cap: outcome.ask_options.len}
					for opt in outcome.ask_options {
						opt_json << wire.jstr(opt)
					}
					emit_agent_sse_checked(mut irh, mut conn, 'ask_user', '{"session_id":${wire.jstr(session_id)},"question":${wire.jstr(outcome.ask_question)},"options":[${opt_json.join(',')}],"allow_free_text":${outcome.allow_free_text}}')
					emit_agent_sse_checked(mut irh, mut conn, 'done', '{"session_id":${wire.jstr(session_id)},"status":"waiting_user","turns_used":${turns_run},"staged_count":${staged_cnt}}')
					return
				}
				sess.mu.unlock()
				tc_idx++
			}
		}
		if sched.skipped_ids.len > 0 {
			sess.mu.@lock()
			critic.append_unanswered_tool_replies_locked(mut sess.messages, sched.skipped_ids, mut
				answered_ids, 'skipped_after_control')
			sess.mu.unlock()
		}
		if guard_stop_reason.len > 0 {
			sess.mu.@lock()
			salvage_body := critic.build_agent_salvage_done_request_json(model, sess, guard_stop_reason,
				sess.verify_debt.unverified_lines())
			sess.status = 'partial'
			staged_cnt := sess.staged.len
			done_tail := format_agent_done_telemetry_tail(mut irh, session_id, &sess.token_ledger,
				sess.verify_debt.unverified_lines())
			sess.mu.unlock()
			salvage_res := stream_agent_turn_http_with_retry_cb(target, api_key, salvage_body,
				turn + 1, total_deadline_ns, entry_epoch, irh.get_interrupt_epoch_fn, mut
				upstream_breaker, mut conn) or {
				AgentTurnStreamResult{}
			}
			salvage_sum := critic.extract_salvage_done_summary(salvage_res)
			if salvage_sum.len > 0 {
				emit_agent_sse_checked(mut irh, mut conn, 'message', '{"turn":${turn + 1},"delta":${wire.jstr(salvage_sum)}}')
			}
			emit_agent_sse_checked(mut irh, mut conn, 'done', '{"session_id":${wire.jstr(session_id)},"status":"partial","reason":${wire.jstr(guard_stop_reason)},"turns_used":${turns_run},"staged_count":${staged_cnt}${done_tail}}')
			return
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
			v_start := if batch_visuals.len > critic.image_agent_max_kept_vision_frames {
				batch_visuals.len - critic.image_agent_max_kept_vision_frames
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
			append_agent_user_message(mut sess.messages, lead_label, kept_visuals)
			sess.mu.unlock()
		}
		if repeat_trip_warning.len > 0 {
			sess.mu.@lock()
			append_agent_user_message(mut sess.messages, repeat_trip_warning, []ImageAgentAttachment{})
			sess.mu.unlock()
		}
	}
	sess.mu.@lock()
	salvage_body := critic.build_agent_salvage_done_request_json(model, sess, 'max_turns',
		sess.verify_debt.unverified_lines())
	sess.status = 'max_turns'
	staged_cnt := sess.staged.len
	done_tail := format_agent_done_telemetry_tail(mut irh, session_id, &sess.token_ledger,
		sess.verify_debt.unverified_lines())
	sess.mu.unlock()
	if time.sys_mono_now() < total_deadline_ns {
		salvage_res := stream_agent_turn_http_with_retry_cb(target, api_key, salvage_body,
			turns_run + 1, total_deadline_ns, entry_epoch, irh.get_interrupt_epoch_fn, mut
			upstream_breaker, mut conn) or {
			AgentTurnStreamResult{}
		}
		salvage_sum := critic.extract_salvage_done_summary(salvage_res)
		if salvage_sum.len > 0 {
			emit_agent_sse_checked(mut irh, mut conn, 'message', '{"turn":${turns_run + 1},"delta":${wire.jstr(salvage_sum)}}')
		}
	}
	emit_agent_sse_checked(mut irh, mut conn, 'done', '{"session_id":${wire.jstr(session_id)},"status":"max_turns","turns_used":${turns_run},"staged_count":${staged_cnt}${done_tail}}')
}

pub fn (mut irh ImageAgentRouteState) handle_image_agent_commit(req http.Request) http.Response {
	if req.method != .post {
		return infra.image_err_resp(.method_not_allowed, 'POST required on /v1/image/agent/commit', 'method_not_allowed')
	}
	m := wire.decode_json_object(req.data) or {
		return infra.image_err_resp(.bad_request, 'Invalid JSON body', 'invalid_json')
	}
	action := (if v := m['action'] { v.str() } else { '' }).trim_space().to_lower()
	layer_id := (if v := m['layer_id'] { v.str() } else { '' }).trim_space()
	raw_kind := (if v := m['kind'] { v.str() } else { '' }).trim_space().to_lower()
	kind := if raw_kind in ['image', 'mask', 'preview'] { raw_kind } else { 'image' }
	raw_sid := (if v := m['session_id'] { v.str() } else { '' }).trim_space()
	session_id := if raw_sid.len > 0 { sanitize_agent_session_id(raw_sid) } else { '' }
	match action {
		'accept' {
			if layer_id.len == 0 {
				return infra.image_err_resp(.bad_request, 'Missing layer_id for accept', 'missing_layer_id')
			}
			if session_id.len > 0 {
				agent_steering_close_session(mut irh.agent_steering, session_id)
			}
			return infra.image_json_resp(.ok, '{"ok":true,"layer_id":${wire.jstr(layer_id)},"kind":${wire.jstr(kind)},"stateless":true}')
		}
		'reject' {
			if layer_id.len == 0 {
				return infra.image_err_resp(.bad_request, 'Missing layer_id for reject', 'missing_layer_id')
			}
			if session_id.len > 0 {
				agent_steering_close_session(mut irh.agent_steering, session_id)
			}
			return infra.image_json_resp(.ok, '{"ok":true,"removed":true,"layer_id":${wire.jstr(layer_id)},"kind":"image","stateless":true}')
		}
		'revert' {
			if session_id.len > 0 {
				agent_steering_close_session(mut irh.agent_steering, session_id)
			}
			return infra.image_json_resp(.ok, '{"ok":true,"reverted":true,"kind":"image","stateless":true}')
		}
		else {
			return infra.image_err_resp(.bad_request, 'Unsupported commit action: ${action}', 'invalid_action')
		}
	}
}
