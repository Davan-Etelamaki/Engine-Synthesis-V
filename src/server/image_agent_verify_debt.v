// Verification debt state machine, intent-stripped sliding-window loop guards,
// read-parallel / mutate-serial batch scheduler, two-phase validate-before-mutate
// batch planner, and constrained DONE-only salvage turn for the image edit agent.
module server

import crypto.sha256
import json2
import sync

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

enum AgentCompletionDecision {
	allow
	refuse_verify
	downgrade_partial
}

struct AgentVerifyDebtEntry {
pub mut:
	tool_call_id string
	target_id    string
	state        string // 'open' | 'verified' | 'unverifiable'
	label        string
	rev          int
	reason       string
}

struct AgentVerifyDebtState {
pub mut:
	entries       []AgentVerifyDebtEntry
	refusal_count int
}

struct AgentCompletionVerdict {
pub:
	decision         AgentCompletionDecision
	status           string // 'completed' | 'partial' | 'refused'
	message          string
	unverified_lines []string
}

struct AgentGuardSignal {
pub:
	repeat_nudge    bool
	no_effect_nudge bool
	should_stop     bool
	stop_reason     string
	note            string
}

struct AgentLoopGuards {
pub mut:
	window             []string
	consecutive_errors int
	no_effect          map[string]int
}

struct AgentBatchWave {
pub:
	parallel bool
	calls    []ImageAgentToolCall
}

struct AgentBatchSchedule {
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

fn is_visual_verify_debt_tool(tool_name string) bool {
	return tool_name in ['run_deterministic_ops', 'run_diffusion_edit', 'run_upscale_detail']
}

fn (mut d AgentVerifyDebtState) record_tool_effect(tool_call_id string, tool_name string, target_id string, ok bool, is_noop bool, delivered_unknown bool, rev int) {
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

fn (mut d AgentVerifyDebtState) mark_target_destroyed(target_id string) {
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

fn (d &AgentVerifyDebtState) open_count() int {
	mut n := 0
	for e in d.entries {
		if e.state == 'open' {
			n++
		}
	}
	return n
}

fn (d &AgentVerifyDebtState) unverified_lines() []string {
	mut out := []string{}
	for e in d.entries {
		if e.state == 'open' || e.state == 'unverifiable' {
			out << '- ${e.label}: not verified (${e.reason})'
		}
	}
	return out
}

fn (mut d AgentVerifyDebtState) check_completion(satisfied bool) AgentCompletionVerdict {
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
		return canonical_json_any(dec)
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
	return canonical_json_any(json2.Any(filtered))
}

fn stable_agent_guard_target_key(tool_name string, args_json string) string {
	mut target := ''
	if m := decode_json_object(args_json) {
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

fn (mut g AgentLoopGuards) record_call(tool_name string, args_json string, target_key string, ok bool, error_code string, is_noop bool, canvas_epoch int) AgentGuardSignal {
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

fn plan_agent_tool_batch(calls []ImageAgentToolCall, finish_reason string) AgentBatchSchedule {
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

fn extract_removed_layer_refs(result_json string) []string {
	m := decode_json_object(result_json) or { return []string{} }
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

fn tool_targets_removed_ref(args_json string, removed map[string]bool) bool {
	if removed.len == 0 {
		return false
	}
	m := decode_json_object(args_json) or {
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

const agent_read_wave_max_workers = 4

// Creates an isolated per-worker read-only snapshot of ImageAgentSession with
// zero shared mutable maps or buffers so concurrent read workers never race on `s`.
fn snapshot_agent_session_for_read_worker(s &ImageAgentSession) ImageAgentSession {
	return ImageAgentSession{
		session_id:             s.session_id
		status:                 s.status
		active_model:           s.active_model
		original_image_b64:     s.original_image_b64
		original_thumb_b64:     s.original_thumb_b64
		base_image_b64:         s.base_image_b64
		base_thumb_b64:         s.base_thumb_b64
		base_width:             s.base_width
		base_height:            s.base_height
		base_rgba:              s.base_rgba.clone()
		mask_b64:               s.mask_b64
		selection_b64:          s.selection_b64
		selection_coverage:     s.selection_coverage
		client_layers_sum:      s.client_layers_sum
		client_layers_json:     s.client_layers_json
		client_skills_json:     s.client_skills_json
		client_undo_depth:       s.client_undo_depth
		client_redo_depth:       s.client_redo_depth
		client_active_layer_id:  s.client_active_layer_id
		client_loras_json:       s.client_loras_json
		client_controlnets_json: s.client_controlnets_json
		client_snapshot_names:   s.client_snapshot_names.clone()
		original_goal:          s.original_goal
		staged:                 s.staged.clone()
		staged_seq:             s.staged_seq
		staged_bytes:           s.staged_bytes
		canvas_epoch:           s.canvas_epoch
		stale_tracker:          s.stale_tracker
	}
}

fn execute_agent_read_wave_parallel(mut s ImageAgentSession, calls []ImageAgentToolCall, entry_epoch i64, req_id string, mut tool_ctx &ServerToolContext) []ImageAgentToolOutcome {
	if calls.len <= 1 {
		if calls.len == 0 {
			return []ImageAgentToolOutcome{}
		}
		coerced := coerce_agent_tool_args_json(calls[0].arguments)
		return [
			execute_agent_tool_call_with_ctx(mut s, calls[0].name, coerced, entry_epoch, req_id, mut
				tool_ctx),
		]
	}
	s.mu.@lock()
	base_snap := snapshot_agent_session_for_read_worker(s)
	s.mu.unlock()
	mut results := []ImageAgentToolOutcome{len: calls.len}
	mut worker_thumbs := []string{len: calls.len}
	mut worker_sessions := []ImageAgentSession{len: calls.len}
	for i := 0; i < calls.len; i++ {
		worker_sessions[i] = snapshot_agent_session_for_read_worker(&base_snap)
	}
	max_workers := agent_read_wave_max_workers
	mut async_indices := []int{cap: calls.len}
	mut async_args := []string{len: calls.len}
	for i := 0; i < calls.len; i++ {
		tc := calls[i]
		coerced := coerce_agent_tool_args_json(tc.arguments)
		// Serialize web tools that touch shared ServerToolContext on the caller thread.
		if tc.name in ['web_search', 'web_fetch'] {
			results[i] = execute_agent_tool_call_with_ctx(mut worker_sessions[i], tc.name, coerced,
				entry_epoch, req_id, mut tool_ctx)
			continue
		}
		async_args[i] = coerced
		async_indices << i
	}
	if async_indices.len > 0 {
		n_workers := if async_indices.len < max_workers { async_indices.len } else { max_workers }
		jobs := chan int{cap: async_indices.len}
		for idx in async_indices {
			jobs <- idx
		}
		jobs.close()
		mut wg := sync.new_waitgroup()
		wg.add(n_workers)
		for _ in 0 .. n_workers {
			spawn fn (job_ch chan int, call_list []ImageAgentToolCall, args_list []string, ep i64, rid string, mut sessions []ImageAgentSession, mut out_arr []ImageAgentToolOutcome, mut thumb_arr []string, mut w &sync.WaitGroup) {
				defer {
					w.done()
				}
				for {
					idx := <-job_ch or { break }
					mut nil_ctx := &ServerToolContext(unsafe { nil })
					out_arr[idx] = execute_agent_tool_call_with_ctx(mut sessions[idx], call_list[idx].name, args_list[idx], ep, rid, mut
						nil_ctx)
					if sessions[idx].base_thumb_b64.len > 0 {
						thumb_arr[idx] = sessions[idx].base_thumb_b64
					}
				}
			}(jobs, calls, async_args, entry_epoch, req_id, mut worker_sessions, mut results, mut worker_thumbs, mut
				wg)
		}
		wg.wait()
	}
	// Merge read-side metadata deterministically back onto `s` on the main thread.
	s.mu.@lock()
	for i, tc in calls {
		if tc.name == 'inspect_result' && results[i].ok {
			s.edits_since_inspect = 0
			s.turns_since_inspect = 0
			s.stale_tracker.mark_rendered(s.canvas_epoch)
		}
		if s.base_thumb_b64.len == 0 && worker_thumbs[i].len > 0 {
			s.base_thumb_b64 = worker_thumbs[i]
		}
	}
	s.mu.unlock()
	return results
}

// Two-phase validate-before-mutate batch planner: validates every step's tool name,
// argument object, non-recursiveness, and required keys BEFORE any step mutates state.
fn validate_agent_batch_steps(raw_steps []json2.Any) ![]AgentValidatedBatchStep {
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
			return error('step[${i}] unknown tool: ${sanitize_agent_error_detail(tname, 'empty')}')
		}
		if tname == 'batch' || tname == 'ask_user' {
			return error('step[${i}] tool ${tname} is not allowed inside batch')
		}
		mut args_map := map[string]json2.Any{}
		if av := sm['arguments'] {
			if av is map[string]json2.Any {
				args_map = av.as_map()
			} else if av is string {
				args_map = decode_json_object(av.str()) or {
					return error('step[${i}] arguments string is not valid JSON object')
				}
			} else if av !is json2.Null {
				return error('step[${i}] arguments must be an object')
			}
		} else if av := sm['args'] {
			if av is map[string]json2.Any {
				args_map = av.as_map()
			} else if av is string {
				args_map = decode_json_object(av.str()) or {
					return error('step[${i}] args string is not valid JSON object')
				}
			} else if av !is json2.Null {
				return error('step[${i}] args must be an object')
			}
		}
		coerced_args_json := coerce_agent_tool_args_json(json2.Any(args_map).str())
		args_map = decode_json_object(coerced_args_json) or { args_map }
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

fn compact_intermediate_batch_result(result_json string) string {
	// Replace any inline base64 image payloads in intermediate batch steps with "[image omitted]".
	m := decode_json_object(result_json) or { return result_json }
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

fn exec_agent_batch_tool(mut s ImageAgentSession, args_map map[string]json2.Any, entry_epoch i64, req_id string, mut tool_ctx &ServerToolContext) ImageAgentToolOutcome {
	steps_raw := args_map['steps'] or {
		return ImageAgentToolOutcome{
			ok:          false
			error_code:  'missing_steps'
			result_json: '{"ok":false,"error_code":"missing_steps"}'
			summary:     'batch missing steps array'
		}
	}
	if steps_raw !is []json2.Any {
		return ImageAgentToolOutcome{
			ok:          false
			error_code:  'invalid_steps'
			result_json: '{"ok":false,"error_code":"invalid_steps"}'
			summary:     'batch steps must be an array'
		}
	}
	// Phase 1: Validate all steps atomically before mutating anything.
	validated := validate_agent_batch_steps(steps_raw.as_array()) or {
		detail := sanitize_agent_error_detail(err.msg(), 'batch_validation_failed')
		return ImageAgentToolOutcome{
			ok:          false
			error_code:  'batch_validation_failed'
			result_json: '{"ok":false,"error_code":"batch_validation_failed","detail":${jstr(detail)},"committed_steps":0}'
			summary:     'Batch rejected before mutation: ${detail}'
		}
	}
	// Capture isolated savepoint before execution.
	s.mu.@lock()
	sp := capture_agent_savepoint(s)
	s.batch_staged_layers = []ImageAgentStagedLayer{}
	s.mu.unlock()
	rollback_on_error := if rv := args_map['atomic'] {
		if rv is bool { rv } else { false }
	} else {
		false
	}
	mut step_results := []string{cap: validated.len}
	mut collected_ui_actions := []string{}
	mut collected_staged := []ImageAgentStagedLayer{}
	mut collected_extra_visuals := []ImageAgentAttachment{}
	mut last_staged := ?ImageAgentStagedLayer(none)
	mut last_preview := ''
	mut last_preview_ref := ''
	mut last_preview_id := ''
	mut last_preview_dims := ''
	mut batch_diffusion_calls := 0
	mut committed := 0
	for i, step in validated {
		out := if blocked := check_agent_tool_guards(mut s, step.tool_name, step.args_json,
			batch_diffusion_calls)
		{
			blocked
		} else {
			exec_out := execute_agent_tool_call_with_ctx(mut s, step.tool_name, step.args_json,
				entry_epoch, req_id, mut tool_ctx)
			if exec_out.ok {
				record_agent_mutating_call_fingerprint(mut s, step.tool_name, step.args_json)
			}
			if should_count_diffusion_attempt(step.tool_name, &exec_out) {
				batch_diffusion_calls++
			}
			exec_out
		}
		is_last := i == validated.len - 1
		step_res_str := if is_last {
			out.result_json
		} else {
			compact_intermediate_batch_result(out.result_json)
		}
		step_results << '{"index":${i},"tool":${jstr(step.tool_name)},"ok":${out.ok},"error_code":${jstr(out.error_code)},"result":${step_res_str}}'
		if !out.ok {
			if rollback_on_error {
				s.mu.@lock()
				restore_agent_savepoint(mut s, &sp)
				s.batch_staged_layers = []ImageAgentStagedLayer{}
				s.mu.unlock()
				committed = 0
			} else if collected_staged.len > 0 {
				s.mu.@lock()
				s.batch_staged_layers = collected_staged.clone()
				s.mu.unlock()
			}
			return ImageAgentToolOutcome{
				ok:                    false
				error_code:            'batch_step_failed'
				staged_layer:          if rollback_on_error { ?ImageAgentStagedLayer(none) } else { last_staged }
				preview_thumb_b64:     if rollback_on_error { '' } else { last_preview }
				preview_ref_thumb_b64: if rollback_on_error { '' } else { last_preview_ref }
				preview_layer_id:      if rollback_on_error { '' } else { last_preview_id }
				preview_dims:          if rollback_on_error { '' } else { last_preview_dims }
				extra_visuals:         if rollback_on_error { []ImageAgentAttachment{} } else { collected_extra_visuals }
				extra_ui_actions:      if rollback_on_error { []string{} } else { collected_ui_actions }
				result_json:           '{"ok":false,"error_code":"batch_step_failed","failed_index":${i},"failed_tool":${jstr(step.tool_name)},"committed_steps":${committed},"rolled_back":${rollback_on_error},"steps":[${step_results.join(',')}]}'
				summary:               'Batch failed at step[${i}] (${step.tool_name}): ${out.error_code}'
			}
		}
		// Per-step verification debt tracking.
		s.mu.@lock()
		cur_rev := s.canvas_epoch
		if step.tool_name == 'inspect_result' {
			working_id, _, _ := agent_working_layer_meta_locked(s)
			clear_tid := if out.preview_layer_id.len == 0 || out.preview_layer_id == 'sweep'
				|| out.preview_layer_id == working_id {
				'all'
			} else {
				out.preview_layer_id
			}
			s.verify_debt.record_tool_effect('${req_id}_b${i}', step.tool_name, clear_tid, true,
				false, false, cur_rev)
		} else if is_visual_verify_debt_tool(step.tool_name) {
			if sl := out.staged_layer {
				if sl.kind == 'image' {
					is_noop_step := out.result_json.contains('"is_noop":true')
					s.verify_debt.record_tool_effect('${req_id}_b${i}', step.tool_name, sl.layer_id,
						true, is_noop_step, false, cur_rev)
				}
			}
		}
		s.mu.unlock()
		if out.ui_action_json.len > 0 {
			collected_ui_actions << out.ui_action_json
		}
		for ua in out.extra_ui_actions {
			if ua.len > 0 {
				collected_ui_actions << ua
			}
		}
		committed++
		if sl := out.staged_layer {
			collected_staged << sl
			last_staged = sl
		}
		if out.preview_ref_thumb_b64.len > 0 {
			last_preview_ref = out.preview_ref_thumb_b64
		}
		if out.preview_thumb_b64.len > 0 {
			if last_preview.len > 0 && last_preview != out.preview_thumb_b64 {
				collected_extra_visuals << ImageAgentAttachment{
					b64:   last_preview
					label: 'Batch intermediate preview (${last_preview_id}, ${last_preview_dims}):'
				}
			}
			last_preview = out.preview_thumb_b64
			last_preview_id = out.preview_layer_id
			last_preview_dims = out.preview_dims
		}
		for ev in out.extra_visuals {
			if ev.b64.len > 0 {
				collected_extra_visuals << ev
			}
		}
	}
	if collected_staged.len > 0 {
		s.mu.@lock()
		s.batch_staged_layers = collected_staged.clone()
		s.mu.unlock()
	}
	return ImageAgentToolOutcome{
		ok:                    true
		staged_layer:          last_staged
		preview_thumb_b64:     last_preview
		preview_ref_thumb_b64: last_preview_ref
		preview_layer_id:      last_preview_id
		preview_dims:          last_preview_dims
		extra_visuals:         collected_extra_visuals
		extra_ui_actions:      collected_ui_actions
		result_json:           '{"ok":true,"committed_steps":${committed},"steps":[${step_results.join(',')}]}'
		summary:               'Executed ${committed} batched step(s)'
	}
}

fn build_agent_salvage_done_request_json(model string, s &ImageAgentSession, reason string, unverified_lines []string) string {
	sys_prompt := if s.frozen_system_prompt.len > 0 {
		s.frozen_system_prompt
	} else {
		'You are an image editing assistant producing a concise final status report.'
	}
	mut user_msgs := []ImageAgentMessage{}
	if s.original_goal.trim_space().len > 0 {
		append_agent_user_message(mut user_msgs, 'Original goal: ' +
			sanitize_agent_history_text(s.original_goal, 400), []ImageAgentAttachment{})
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
	msgs << '{"role":"system","content":${jstr(sys_prompt)}}'
	for um in user_msgs {
		msgs << '{"role":"user","content":${jstr(um.content)}}'
	}
	model_kv := if model.trim_space().len > 0 { '"model":${jstr(model)},' } else { '' }
	return '{${model_kv}"stream":true,"reasoning_effort":"low","tool_choice":{"type":"function","function":{"name":"done"}},"tools":${done_schema},"messages":[${msgs.join(',')}]}'
}

fn extract_salvage_done_summary(res AgentTurnStreamResult) string {
	streamed := res.content.trim_space()
	for tc in res.tool_calls {
		if tc.name == 'done' {
			if parsed := decode_json_object(tc.arguments) {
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

fn append_unanswered_tool_replies_locked(mut msgs []ImageAgentMessage, ids []string, mut answered map[string]bool, error_code string) {
	for id in ids {
		if id.len == 0 || answered[id] {
			continue
		}
		answered[id] = true
		msgs << ImageAgentMessage{
			role:         'tool'
			tool_call_id: id
			content:      '{"ok":false,"error_code":${jstr(error_code)}}'
		}
	}
}
