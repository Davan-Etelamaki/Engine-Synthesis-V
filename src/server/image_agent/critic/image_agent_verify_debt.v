// Verification debt state machine, intent-stripped sliding-window loop guards,
// read-parallel / mutate-serial batch scheduler, two-phase validate-before-mutate
// batch planner, and constrained DONE-only salvage turn for the image edit agent.
module critic
import server.infra
import server.wire

import crypto.sha256
import json2

const agent_guard_repeat_window = 6
const agent_guard_repeat_nudge_count = 3
const agent_guard_error_stop = 5
const agent_guard_no_effect_nudge = 2
const agent_guard_no_effect_stop = 3
const agent_batch_max_steps = 12

enum AgentToolExecKind {
	read
	mutate
	control
}

pub enum AgentCompletionDecision {
	allow
	refuse_verify
	downgrade_partial
}

pub struct AgentVerifyDebtEntry {
pub mut:
	tool_call_id string
	target_id    string
	state        string // 'open' | 'verified' | 'unverifiable'
	label        string
	rev          int
	reason       string
}

pub struct AgentVerifyDebtState {
pub mut:
	entries       []AgentVerifyDebtEntry
	refusal_count int
}

pub struct AgentCompletionVerdict {
pub:
	decision         AgentCompletionDecision
	status           string // 'completed' | 'partial' | 'refused'
	message          string
	unverified_lines []string
}

pub struct AgentGuardSignal {
pub:
	repeat_nudge    bool
	no_effect_nudge bool
	should_stop     bool
	stop_reason     string
	note            string
}

pub struct AgentLoopGuards {
pub mut:
	window             []string
	consecutive_errors int
	no_effect          map[string]int
}

pub struct AgentBatchWave {
pub:
	parallel bool
	calls    []ImageAgentToolCall
}

pub struct AgentBatchSchedule {
pub:
	waves        []AgentBatchWave
	skipped_ids  []string
	skip_reason  string
	has_cut_tail bool
}

struct AgentValidatedBatchStep {
pub:
	tool_name string
	args_json string
	args_map  map[string]json2.Any
}

fn classify_agent_tool_kind(tool_name string) AgentToolExecKind {
	return match tool_name {
		'list_assets', 'inspect_layer_stack', 'analyze_image_region', 'inspect_result',
		'list_skills', 'read_skill', 'web_search', 'web_fetch' {
			.read
		}
		'ask_user' {
			.control
		}
		else {
			.mutate
		}
	}
}

pub fn is_visual_verify_debt_tool(tool_name string) bool {
	return tool_name in ['run_deterministic_ops', 'run_diffusion_edit', 'run_upscale_detail']
}

pub fn (mut d AgentVerifyDebtState) record_tool_effect(tool_call_id string, tool_name string, target_id string, ok bool, is_noop bool, delivered_unknown bool, rev int) {
	kind := classify_agent_tool_kind(tool_name)
	if kind == .read {
		// Only inspect_result clears visual verification debt (never analyze_image_region).
		if ok && tool_name == 'inspect_result' {
			d.clear_for_target(target_id, rev)
		}
		return
	}
	if kind == .control || !is_visual_verify_debt_tool(tool_name) {
		return
	}
	// Server-side image-mutating tool: create debt on unverified mutation, no-op, or unknown delivery.
	if ok || delivered_unknown {
		reason := if delivered_unknown {
			'unknown_delivery'
		} else if is_noop {
			'no_effect'
		} else {
			'unverified_mutation'
		}
		tid := if target_id.trim_space().len > 0 { target_id.trim_space() } else { 'canvas' }
		if d.entries.len >= 128 {
			d.entries.delete(0)
		}
		d.entries << AgentVerifyDebtEntry{
			tool_call_id: tool_call_id
			target_id:    tid
			state:        'open'
			label:        '${tool_name}(${tid})'
			rev:          rev
			reason:       reason
		}
	}
}

fn (mut d AgentVerifyDebtState) clear_for_target(target_id string, rev int) {
	tid := target_id.trim_space()
	mut max_open_rev := -1
	for e in d.entries {
		if e.state == 'open' && e.rev > max_open_rev {
			max_open_rev = e.rev
		}
	}
	mut matches_latest_open := false
	if tid.len > 0 && max_open_rev >= 0 {
		for e in d.entries {
			if e.state == 'open' && e.target_id == tid && e.rev == max_open_rev {
				matches_latest_open = true
				break
			}
		}
	}
	clear_all_up_to_rev := tid.len == 0 || tid == 'all' || tid == 'sweep' || matches_latest_open
	for i := 0; i < d.entries.len; i++ {
		if d.entries[i].state != 'open' {
			continue
		}
		matches := clear_all_up_to_rev || d.entries[i].target_id == tid
			|| d.entries[i].target_id == 'canvas'
		if matches && rev >= d.entries[i].rev {
			d.entries[i].state = 'verified'
		}
	}
	if d.open_count() == 0 {
		d.refusal_count = 0
	}
}

pub fn (mut d AgentVerifyDebtState) mark_target_destroyed(target_id string) {
	tid := target_id.trim_space()
	if tid.len == 0 {
		return
	}
	for i := 0; i < d.entries.len; i++ {
		if d.entries[i].state == 'open' && d.entries[i].target_id == tid {
			d.entries[i].state = 'unverifiable'
		}
	}
}

pub fn (d &AgentVerifyDebtState) open_count() int {
	mut n := 0
	for e in d.entries {
		if e.state == 'open' {
			n++
		}
	}
	return n
}

pub fn (d &AgentVerifyDebtState) unverified_lines() []string {
	mut out := []string{}
	for e in d.entries {
		if e.state == 'open' || e.state == 'unverifiable' {
			out << '- ${e.label}: not verified (${e.reason})'
		}
	}
	return out
}

pub fn (mut d AgentVerifyDebtState) check_completion(satisfied bool) AgentCompletionVerdict {
	if !satisfied || d.open_count() == 0 {
		lines := d.unverified_lines()
		return AgentCompletionVerdict{
			decision:         .allow
			status:           if lines.len > 0 && !satisfied { 'partial' } else { 'completed' }
			unverified_lines: lines
		}
	}
	lines := d.unverified_lines()
	if d.refusal_count == 0 {
		d.refusal_count = 1
		return AgentCompletionVerdict{
			decision:         .refuse_verify
			status:           'refused'
			message:          'Verification debt open: you mutated the canvas without visually verifying the latest output. Call inspect_result (with diff_overlay=true if helpful) to verify before finishing.\nUnverified:\n${lines.join('\n')}'
			unverified_lines: lines
		}
	}
	d.refusal_count++
	return AgentCompletionVerdict{
		decision:         .downgrade_partial
		status:           'partial'
		message:          'Completion downgraded to partial after repeated unverified completion attempt.\nUnverified:\n${lines.join('\n')}'
		unverified_lines: lines
	}
}

fn strip_intent_from_args_json(args_json string) string {
	trimmed := args_json.trim_space()
	if trimmed.len == 0 {
		return '{}'
	}
	dec := json2.decode[json2.Any](trimmed) or { return trimmed }
	if dec !is map[string]json2.Any {
		return infra.canonical_json_any(dec)
	}
	m := dec.as_map()
	mut filtered := map[string]json2.Any{}
	for k, v in m {
		kl := k.trim_space().to_lower()
		if kl in ['intent', 'reason', 'label', 'note', 'thought'] {
			continue
		}
		filtered[k] = v
	}
	return infra.canonical_json_any(json2.Any(filtered))
}

pub fn stable_agent_guard_target_key(tool_name string, args_json string) string {
	mut target := ''
	if m := wire.decode_json_object(args_json) {
		for k in ['source_layer_id', 'layer_id', 'target'] {
			if v := m[k] {
				if v !is json2.Null {
					sv := v.str().trim_space()
					if sv.len > 0 {
						target = sv
						break
					}
				}
			}
		}
		if target.len == 0 {
			if ops_v := m['ops'] {
				if ops_v is []json2.Any && ops_v.as_array().len > 0 {
					first := ops_v.as_array()[0]
					if first is map[string]json2.Any {
						fm := first.as_map()
						if ov := fm['op'] {
							if ov !is json2.Null {
								target = ov.str().trim_space()
							}
						}
					}
				}
			}
		}
	}
	if target.len == 0 {
		target = 'canvas'
	}
	return '${tool_name}:${target}'
}

pub fn (mut g AgentLoopGuards) record_call(tool_name string, args_json string, target_key string, ok bool, error_code string, is_noop bool, canvas_epoch int) AgentGuardSignal {
	stripped := strip_intent_from_args_json(args_json)
	outcome_tag := if !ok {
		'err:${error_code}'
	} else if is_noop {
		'noop'
	} else {
		'ok'
	}
	sig := sha256.hexhash('${tool_name}|ep:${canvas_epoch}|${stripped}|${outcome_tag}')[..24]
	g.window << sig
	if g.window.len > agent_guard_repeat_window {
		g.window.delete(0)
	}
	mut repeat_hits := 0
	for s in g.window {
		if s == sig {
			repeat_hits++
		}
	}
	repeat_nudge := repeat_hits >= agent_guard_repeat_nudge_count

	if !ok {
		g.consecutive_errors++
	} else {
		g.consecutive_errors = 0
	}

	mut no_effect_nudge := false
	mut no_effect_stop := false
	tk := if target_key.trim_space().len > 0 { target_key.trim_space() } else { tool_name }
	if classify_agent_tool_kind(tool_name) == .mutate {
		if ok && is_noop {
			if tk !in g.no_effect && g.no_effect.len >= 256 {
				g.no_effect.delete(g.no_effect.keys()[0])
			}
			cnt := (g.no_effect[tk] or { 0 }) + 1
			g.no_effect[tk] = cnt
			if cnt >= agent_guard_no_effect_stop {
				no_effect_stop = true
			} else if cnt >= agent_guard_no_effect_nudge {
				no_effect_nudge = true
			}
		} else if ok && !is_noop {
			g.no_effect.delete(tk)
		}
	}

	mut should_stop := false
	mut stop_reason := ''
	mut notes := []string{}
	if repeat_nudge {
		notes << '[note: repeated identical (${tool_name}) call ${repeat_hits} times in last ${g.window.len} calls; change parameters or strategy]'
	}
	if no_effect_nudge {
		notes << '[note: target ${tk} had no visible pixel effect ${g.no_effect[tk]} times; adjust mask, region, or strength]'
	}
	if g.consecutive_errors >= agent_guard_error_stop {
		should_stop = true
		stop_reason = 'consecutive_error_limit'
		notes << '[note: reached ${g.consecutive_errors} consecutive tool errors; stopping for salvage summary]'
	} else if no_effect_stop {
		should_stop = true
		stop_reason = 'no_effect_limit'
		notes << '[note: target ${tk} had no effect ${g.no_effect[tk]} times; stopping for salvage summary]'
	}
	return AgentGuardSignal{
		repeat_nudge:    repeat_nudge
		no_effect_nudge: no_effect_nudge
		should_stop:     should_stop
		stop_reason:     stop_reason
		note:            notes.join(' ')
	}
}

pub fn plan_agent_tool_batch(calls []ImageAgentToolCall, finish_reason string) AgentBatchSchedule {
	if calls.len == 0 {
		return AgentBatchSchedule{}
	}
	if finish_reason == 'length' {
		mut skipped := []string{cap: calls.len}
		for c in calls {
			skipped << c.id
		}
		return AgentBatchSchedule{
			skipped_ids:  skipped
			skip_reason:  'cut_reply'
			has_cut_tail: true
		}
	}
	mut effective := []ImageAgentToolCall{cap: calls.len}
	mut skipped := []string{}
	mut skip_reason := ''
	for i, c in calls {
		effective << c
		if classify_agent_tool_kind(c.name) == .control && i + 1 < calls.len {
			skip_reason = 'skip_control'
			for rem in calls[i + 1..] {
				skipped << rem.id
			}
			break
		}
	}
	mut waves := []AgentBatchWave{}
	mut read_buf := []ImageAgentToolCall{}
	for c in effective {
		if classify_agent_tool_kind(c.name) == .read {
			read_buf << c
		} else {
			if read_buf.len > 0 {
				waves << AgentBatchWave{
					parallel: read_buf.len > 1
					calls:    read_buf.clone()
				}
				read_buf.clear()
			}
			waves << AgentBatchWave{
				parallel: false
				calls:    [c]
			}
		}
	}
	if read_buf.len > 0 {
		waves << AgentBatchWave{
			parallel: read_buf.len > 1
			calls:    read_buf.clone()
		}
	}
	return AgentBatchSchedule{
		waves:        waves
		skipped_ids:  skipped
		skip_reason:  skip_reason
		has_cut_tail: skipped.len > 0
	}
}

pub fn extract_removed_layer_refs(result_json string) []string {
	m := wire.decode_json_object(result_json) or { return []string{} }
	mut out := []string{}
	if rv := m['removed_layer_ids'] {
		if rv is []json2.Any {
			for item in rv.as_array() {
				s := item.str().trim_space()
				if s.len > 0 {
					out << s
				}
			}
		}
	}
	if rv := m['removed_layer_id'] {
		s := rv.str().trim_space()
		if s.len > 0 {
			out << s
		}
	}
	return out
}

pub fn tool_targets_removed_ref(args_json string, removed map[string]bool) bool {
	if removed.len == 0 {
		return false
	}
	m := wire.decode_json_object(args_json) or {
		eprintln('[image-agent] warn=removed_ref_json_decode_failed len=${args_json.len}')
		return false
	}
	for key in ['layer_id', 'source_layer_id', 'target', 'layer'] {
		if v := m[key] {
			if v !is json2.Null {
				id := v.str().trim_space()
				if id.len > 0 && removed[id] {
					return true
				}
			}
		}
	}
	if lv := m['layer_ids'] {
		if lv is []json2.Any {
			for item in lv.as_array() {
				id := item.str().trim_space()
				if id.len > 0 && removed[id] {
					return true
				}
			}
		}
	}
	return false
}

pub const agent_read_wave_max_workers = 4

// Two-phase validate-before-mutate batch planner: validates every step's tool name,
// argument object, non-recursiveness, and required keys BEFORE any step mutates state.
pub fn validate_agent_batch_steps(raw_steps []json2.Any) ![]AgentValidatedBatchStep {
	if raw_steps.len == 0 || raw_steps.len > agent_batch_max_steps {
		return error('batch steps count must be in 1..${agent_batch_max_steps}')
	}
	mut validated := []AgentValidatedBatchStep{cap: raw_steps.len}
	for i, item in raw_steps {
		if item !is map[string]json2.Any {
			return error('step[${i}] must be a JSON object')
		}
		sm := item.as_map()
		tname := (if v := sm['tool'] {
			v.str()
		} else if v := sm['name'] {
			v.str()
		} else {
			''
		}).trim_space()
		if tname.len == 0 || !is_known_agent_tool_name(tname) {
			return error('step[${i}] unknown tool: ${infra.sanitize_agent_error_detail(tname, 'empty')}')
		}
		if tname == 'batch' || tname == 'ask_user' {
			return error('step[${i}] tool ${tname} is not allowed inside batch')
		}
		mut args_map := map[string]json2.Any{}
		if av := sm['arguments'] {
			if av is map[string]json2.Any {
				args_map = av.as_map()
			} else if av is string {
				args_map = wire.decode_json_object(av.str()) or {
					return error('step[${i}] arguments string is not valid JSON object')
				}
			} else if av !is json2.Null {
				return error('step[${i}] arguments must be an object')
			}
		} else if av := sm['args'] {
			if av is map[string]json2.Any {
				args_map = av.as_map()
			} else if av is string {
				args_map = wire.decode_json_object(av.str()) or {
					return error('step[${i}] args string is not valid JSON object')
				}
			} else if av !is json2.Null {
				return error('step[${i}] args must be an object')
			}
		}
		coerced_args_json := coerce_agent_tool_args_json(json2.Any(args_map).str())
		args_map = wire.decode_json_object(coerced_args_json) or { args_map }
		// Validate required arguments per tool before executing any mutation.
		match tname {
			'run_deterministic_ops', 'run_selection_mask', 'run_layer_ops' {
				ops_v := args_map['ops'] or {
					return error('step[${i}] (${tname}) missing required ops array')
				}
				if ops_v !is []json2.Any || ops_v.as_array().len == 0 {
					return error('step[${i}] (${tname}) ops must be a non-empty array')
				}
			}
			'run_diffusion_edit' {
				pv := args_map['prompt'] or {
					return error('step[${i}] (run_diffusion_edit) missing required prompt')
				}
				if pv.str().trim_space().len == 0 {
					return error('step[${i}] (run_diffusion_edit) prompt must not be empty')
				}
			}
			'run_preprocessor_preview' {
				pv := args_map['preprocessor'] or {
					return error('step[${i}] (run_preprocessor_preview) missing required preprocessor')
				}
				if pv.str().trim_space().len == 0 {
					return error('step[${i}] (run_preprocessor_preview) preprocessor must not be empty')
				}
			}
			'control_studio' {
				av := args_map['action'] or {
					return error('step[${i}] (control_studio) missing required action')
				}
				act := av.str().trim_space().to_lower()
				if act !in image_agent_control_studio_actions {
					return error('step[${i}] (control_studio) invalid action: ${act}')
				}
			}
			'read_skill', 'delete_skill' {
				iv := args_map['id'] or {
					return error('step[${i}] (${tname}) missing required id')
				}
				if iv is json2.Null || iv.str().trim_space().len == 0 {
					return error('step[${i}] (${tname}) id must not be empty')
				}
			}
			'save_skill' {
				for req_k in ['id', 'title', 'body'] {
					rv := args_map[req_k] or {
						return error('step[${i}] (save_skill) missing required ${req_k}')
					}
					if rv is json2.Null || rv.str().trim_space().len == 0 {
						return error('step[${i}] (save_skill) ${req_k} must not be empty')
					}
				}
			}
			else {}
		}
		validated << AgentValidatedBatchStep{
			tool_name: tname
			args_json: coerced_args_json
			args_map:  args_map
		}
	}
	return validated
}

pub fn compact_intermediate_batch_result(result_json string) string {
	// Replace any inline base64 image payloads in intermediate batch steps with "[image omitted]".
	m := wire.decode_json_object(result_json) or { return result_json }
	mut out := map[string]json2.Any{}
	for k, v in m {
		if k in ['png_b64', 'thumb_b64', 'preview_thumb_b64', 'image_b64'] {
			out[k] = json2.Any('[image omitted]')
		} else {
			out[k] = v
		}
	}
	return json2.Any(out).str()
}

pub fn build_agent_salvage_done_request_json(model string, s &ImageAgentSession, reason string, unverified_lines []string) string {
	sys_prompt := if s.frozen_system_prompt.len > 0 {
		s.frozen_system_prompt
	} else {
		'You are an image editing assistant producing a concise final status report.'
	}
	mut user_msgs := []ImageAgentMessage{}
	if s.original_goal.trim_space().len > 0 {
		append_agent_user_message(mut user_msgs, 'Original goal: ' +
			infra.sanitize_agent_history_text(s.original_goal, 400), []ImageAgentAttachment{})
	}
	ledger_text := s.compactor.render_and_merge_action_ledger(4096)
	if ledger_text.len > 0 {
		append_agent_user_message(mut user_msgs, ledger_text, []ImageAgentAttachment{})
	}
	if s.staged.len > 0 {
		mut staged_lines := []string{cap: s.staged.len}
		for st in s.staged {
			staged_lines << '- ${st.layer_id} (${st.kind}, ${st.width}x${st.height}, committed=${st.committed}): ${st.label}'
		}
		append_agent_user_message(mut user_msgs, 'Staged layers:\n${staged_lines.join('\n')}',
			[]ImageAgentAttachment{})
	}
	unv_block := if unverified_lines.len > 0 {
		'\nUnverified actions:\n${unverified_lines.join('\n')}'
	} else {
		''
	}
	salvage_note := 'Execution limit reached (${reason}). No more edit tools are available. Call the done tool now with an honest partial/failed summary of what succeeded and what remains unverified.${unv_block}'
	append_agent_user_message(mut user_msgs, salvage_note, []ImageAgentAttachment{})
	done_schema := '[{"type":"function","function":{"name":"done","description":"Finish the session and report the final status to the user.","parameters":{"type":"object","required":["outcome","summary"],"properties":{"outcome":{"type":"string","enum":["partial","failed"]},"summary":{"type":"string"}}}}}]'
	mut msgs := []string{cap: 1 + user_msgs.len}
	msgs << '{"role":"system","content":${wire.jstr(sys_prompt)}}'
	for um in user_msgs {
		msgs << '{"role":"user","content":${wire.jstr(um.content)}}'
	}
	model_kv := if model.trim_space().len > 0 { '"model":${wire.jstr(model)},' } else { '' }
	return '{${model_kv}"stream":true,"reasoning_effort":"low","tool_choice":{"type":"function","function":{"name":"done"}},"tools":${done_schema},"messages":[${msgs.join(',')}]}'
}

pub fn extract_salvage_done_summary(res AgentTurnStreamResult) string {
	streamed := res.content.trim_space()
	for tc in res.tool_calls {
		if tc.name == 'done' {
			if parsed := wire.decode_json_object(tc.arguments) {
				if sv := parsed['summary'] {
					if sv !is json2.Null {
						s := sv.str().trim_space()
						if s.len > 0 {
							if s == streamed {
								return ''
							}
							return s
						}
					}
				}
			}
		}
	}
	return ''
}

pub fn append_unanswered_tool_replies_locked(mut msgs []ImageAgentMessage, ids []string, mut answered map[string]bool, error_code string) {
	for id in ids {
		if id.len == 0 || answered[id] {
			continue
		}
		answered[id] = true
		msgs << ImageAgentMessage{
			role:         'tool'
			tool_call_id: id
			content:      '{"ok":false,"error_code":${wire.jstr(error_code)}}'
		}
	}
}
