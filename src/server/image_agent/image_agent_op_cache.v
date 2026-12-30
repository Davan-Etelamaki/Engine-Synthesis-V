// Alpha-equivalent ID-renaming operation cache with bytes > budget/2 admission
// cap, isolated transaction savepoints, stale-render/export tracking,
// scratch-verified multi-line error-path op repair, sequence-numbered SSE
// reconnect replay ring buffer (sinceSeq), and mid-run steering queue with
// draft-return.
module image_agent
import server.image_agent.critic
import server.infra
import server.wire

import crypto.sha256
import json2
import net
import net.http
import sync

pub const agent_op_cache_default_budget_bytes = critic.agent_op_cache_default_budget_bytes
const agent_sse_ring_capacity = critic.agent_sse_ring_capacity
const agent_repair_max_verify_evals = 12
const agent_repair_max_fixed_lines = 5

pub struct AgentOpKeyBuilder {
mut:
	seen_ids []string
	tokens   []string
}

pub fn (mut b AgentOpKeyBuilder) op_id(raw_id string) u32 {
	id := raw_id.trim_space()
	if id.len == 0 {
		b.tokens << 'id:0'
		return 0
	}
	// Reverse-linear scan exploiting locality of recent layer/op references.
	for i := b.seen_ids.len - 1; i >= 0; i-- {
		if b.seen_ids[i] == id {
			canon := u32(i + 1)
			b.tokens << 'id:${canon}'
			return canon
		}
	}
	b.seen_ids << id
	canon := u32(b.seen_ids.len)
	b.tokens << 'id:${canon}'
	return canon
}

pub fn (mut b AgentOpKeyBuilder) field(key string, val string) {
	b.tokens << '${key}=${val}'
}

pub fn (b &AgentOpKeyBuilder) finish() [2]u64 {
	joined := b.tokens.join('|')
	digest := sha256.sum(joined.bytes())
	mut hi := u64(0)
	mut lo := u64(0)
	for i := 0; i < 8; i++ {
		hi = (hi << 8) | u64(digest[i])
		lo = (lo << 8) | u64(digest[i + 8])
	}
	return [hi, lo]!
}

pub type AgentOpCacheEntry = critic.AgentOpCacheEntry
pub type AgentOpCache = critic.AgentOpCache
pub type AgentStaleRenderTracker = critic.AgentStaleRenderTracker
pub type AgentSseFrame = critic.AgentSseFrame
pub type AgentSseEventRing = critic.AgentSseEventRing

pub fn build_alpha_equiv_ops_key(src_rgba []u8, w int, h int, mask_b64 string, parent_id string, args_map map[string]json2.Any) ([2]u64, []string) {
	mut kb := AgentOpKeyBuilder{}
	kb.op_id(parent_id)
	kb.field('dims', '${w}x${h}')
	img_hash := if src_rgba.len > 0 { sha256.sum(src_rgba).hex()[..24] } else { 'empty' }
	mask_hash := if mask_b64.len > 0 { sha256.hexhash(mask_b64)[..16] } else { 'nomask' }
	kb.field('img', img_hash)
	kb.field('mask', mask_hash)
	if ops_any := args_map['ops'] {
		if ops_any is []json2.Any {
			for item in ops_any.as_array() {
				if item is map[string]json2.Any {
					om := item.as_map()
					if lid := om['layer_id'] {
						kb.op_id(lid.str())
					}
					if tid := om['target'] {
						kb.op_id(tid.str())
					}
					mut stripped := map[string]json2.Any{}
					for k, v in om {
						if k !in ['layer_id', 'target', 'label'] {
							stripped[k] = v
						}
					}
					kb.field('op', infra.canonical_json_any(json2.Any(stripped)))
				}
			}
		}
	}
	return kb.finish(), kb.seen_ids.clone()
}

// Isolated transaction savepoint decoupled from user-visible undo/redo stacks.
pub struct AgentSavepoint {
pub:
	canvas_epoch          int
	staged                []ImageAgentStagedLayer
	staged_bytes          i64
	staged_seq            int
	selection_b64         string
	selection_coverage    f64
	mask_b64              string
	edits_since_inspect   int
	turns_since_inspect   int
	diffusion_calls       int
	verify_debt           critic.AgentVerifyDebtState
	stale_tracker         AgentStaleRenderTracker
	seen_mutating_calls   map[string]bool
	client_snapshot_names []string
	active_model          string
	client_skills_json    string
	has_studio_overrides  bool
	studio_overrides      AgentStudioSessionOverrides
}

pub fn capture_agent_savepoint(mut irh ImageAgentRouteState, s &ImageAgentSession) AgentSavepoint {
	mut has_ov := false
	mut ov := AgentStudioSessionOverrides{}
	if s.session_id.len > 0 {
		mut store := irh.agent_overrides
		store.mu.@lock()
		if existing := store.by_s[s.session_id] {
			has_ov = true
			ov = AgentStudioSessionOverrides{
				loras:           existing.loras.clone()
				controlnets:     existing.controlnets.clone()
				has_controlnets: existing.has_controlnets
			}
		}
		store.mu.unlock()
	}
	return AgentSavepoint{
		canvas_epoch:          s.canvas_epoch
		staged:                s.staged.clone()
		staged_bytes:          s.staged_bytes
		staged_seq:            s.staged_seq
		selection_b64:         s.selection_b64
		selection_coverage:    s.selection_coverage
		mask_b64:              s.mask_b64
		edits_since_inspect:   s.edits_since_inspect
		turns_since_inspect:   s.turns_since_inspect
		diffusion_calls:       s.diffusion_calls
		verify_debt:           critic.AgentVerifyDebtState{
			entries:       s.verify_debt.entries.clone()
			refusal_count: s.verify_debt.refusal_count
		}
		stale_tracker:         s.stale_tracker
		seen_mutating_calls:   s.seen_mutating_calls.clone()
		client_snapshot_names: s.client_snapshot_names.clone()
		active_model:          s.active_model
		client_skills_json:    s.client_skills_json
		has_studio_overrides:  has_ov
		studio_overrides:      ov
	}
}

pub fn restore_agent_savepoint(mut irh ImageAgentRouteState, mut s ImageAgentSession, sp &AgentSavepoint) {
	s.canvas_epoch = sp.canvas_epoch
	s.staged = sp.staged.clone()
	s.staged_bytes = sp.staged_bytes
	s.staged_seq = sp.staged_seq
	s.selection_b64 = sp.selection_b64
	s.selection_coverage = sp.selection_coverage
	s.mask_b64 = sp.mask_b64
	s.edits_since_inspect = sp.edits_since_inspect
	s.turns_since_inspect = sp.turns_since_inspect
	s.diffusion_calls = sp.diffusion_calls
	s.verify_debt = critic.AgentVerifyDebtState{
		entries:       sp.verify_debt.entries.clone()
		refusal_count: sp.verify_debt.refusal_count
	}
	s.stale_tracker = sp.stale_tracker
	s.seen_mutating_calls = sp.seen_mutating_calls.clone()
	s.client_snapshot_names = sp.client_snapshot_names.clone()
	s.active_model = sp.active_model
	s.client_skills_json = sp.client_skills_json
	if s.session_id.len > 0 {
		mut store := irh.agent_overrides
		store.mu.@lock()
		if sp.has_studio_overrides {
			store.by_s[s.session_id] = AgentStudioSessionOverrides{
				loras:           sp.studio_overrides.loras.clone()
				controlnets:     sp.studio_overrides.controlnets.clone()
				has_controlnets: sp.studio_overrides.has_controlnets
			}
		} else {
			store.by_s.delete(s.session_id)
		}
		store.mu.unlock()
	}
}

// Scratch-verified multi-line error-path op repair.
pub struct AgentOpRepairResult {
pub:
	repaired      bool
	fixed_count   int
	repaired_json string
	diagnostic    string
}

fn agent_op_synonym_rewrite(raw_op string) string {
	low := raw_op.trim_space().to_lower()
	return match low {
		'brightness', 'contrast', 'exposure', 'adjust', 'color.adjust' { 'tone.levels' }
		'saturation', 'hue', 'hsl', 'vibrance' { 'tone.hsl' }
		'levels', 'auto_levels' { 'tone.levels' }
		'curves' { 'tone.curves' }
		'grayscale', 'desaturate', 'bw' { 'tone.desaturate' }
		'blur', 'gaussian_blur' { 'fx.blur' }
		'sharpen', 'unsharp' { 'fx.sharpen' }
		'vignette' { 'fx.vignette' }
		'grain', 'film_grain' { 'fx.grain' }
		'crop' { 'xform.crop' }
		'rotate', 'flip', 'resize', 'scale' { 'xform.basic' }
		'subject', 'select_subject' { 'sel.subject' }
		'clear_selection', 'deselect' { 'sel.modify' }
		else { raw_op }
	}
}

pub fn is_strict_json_number_str(raw string) bool {
	s := raw.trim_space()
	if s.len == 0 {
		return false
	}
	mut i := 0
	if s[i] == `-` || s[i] == `+` {
		i++
		if i >= s.len {
			return false
		}
	}
	mut saw_digit := false
	for i < s.len && s[i] >= `0` && s[i] <= `9` {
		saw_digit = true
		i++
	}
	if i < s.len && s[i] == `.` {
		i++
		mut saw_frac := false
		for i < s.len && s[i] >= `0` && s[i] <= `9` {
			saw_frac = true
			i++
		}
		if !saw_digit && !saw_frac {
			return false
		}
		saw_digit = true
	}
	if !saw_digit {
		return false
	}
	if i < s.len && (s[i] == `e` || s[i] == `E`) {
		i++
		if i < s.len && (s[i] == `-` || s[i] == `+`) {
			i++
		}
		mut saw_exp := false
		for i < s.len && s[i] >= `0` && s[i] <= `9` {
			saw_exp = true
			i++
		}
		if !saw_exp {
			return false
		}
	}
	return i == s.len
}

fn repaired_op_has_valid_target_params(cand map[string]json2.Any, rewritten string, num_params []string) bool {
	if rewritten in ['tone.desaturate', 'sel.subject', 'sel.modify'] || num_params.len == 0 {
		return true
	}
	for k, _ in cand {
		if k in num_params || k in ['mode', 'color', 'color2', 'mask_b_b64', 'region', 'shape',
			'points'] {
			return true
		}
	}
	if pv := cand['params'] {
		if pv is map[string]json2.Any {
			for pk, _ in pv.as_map() {
				if pk in num_params {
					return true
				}
			}
		}
	}
	return false
}

pub fn repair_agent_ops_on_scratch(raw_ops []json2.Any, w int, h int) AgentOpRepairResult {
	if raw_ops.len == 0 || w <= 0 || h <= 0 {
		return AgentOpRepairResult{}
	}
	mut evals := 0
	mut fixed_n := 0
	mut out_items := []json2.Any{cap: raw_ops.len}
	mut fix_notes := []string{}
	for i, item in raw_ops {
		if _ := parse_image_op_item(item, w, h) {
			out_items << item
			continue
		}
		if evals >= agent_repair_max_verify_evals || fixed_n >= agent_repair_max_fixed_lines {
			out_items << item
			continue
		}
		if item !is map[string]json2.Any {
			out_items << item
			continue
		}
		mut cand := item.as_map().clone()
		orig_op := (if v := cand['op'] { v.str() } else { '' }).trim_space()
		rewritten := agent_op_synonym_rewrite(orig_op)
		mut mutated := false
		if rewritten != orig_op && rewritten.len > 0 {
			cand['op'] = json2.Any(rewritten)
			mutated = true
			if orig_op.to_lower() in ['clear_selection', 'deselect'] && 'mode' !in cand {
				cand['mode'] = json2.Any('clear')
			}
		}
		// Only coerce keys declared in the canonical op's numeric_params with strict numeric validation.
		num_params := find_canonical_server_op_numeric_params(rewritten)
		for k, v in cand {
			if k in num_params && v is string {
				sval := v.str().trim_space()
				if is_strict_json_number_str(sval) {
					cand[k] = json2.Any(sval.f64())
					mutated = true
				}
			}
		}
		if !mutated {
			out_items << item
			continue
		}
		// Reject synonym rewrites whose parameters do not match any parameter of the target op
		// (prevents no-op hints like brightness(amount=0.2) -> tone.levels).
		if rewritten != orig_op && !repaired_op_has_valid_target_params(cand, rewritten, num_params) {
			out_items << item
			continue
		}
		evals++
		cand_any := json2.Any(cand)
		if _ := parse_image_op_item(cand_any, w, h) {
			out_items << cand_any
			fixed_n++
			fix_notes << '; fix[${i}]: ${orig_op}->${rewritten}'
		} else {
			out_items << item
		}
	}
	if fixed_n == 0 {
		return AgentOpRepairResult{}
	}
	return AgentOpRepairResult{
		repaired:      true
		fixed_count:   fixed_n
		repaired_json: json2.Any(out_items).str()
		diagnostic:    fix_notes.join(' ')
	}
}

// Mid-run user steering queue with draft-return on stop/cancel.
@[heap]
pub struct AgentSteeringHub {
mut:
	mu             sync.Mutex
	queues         map[string][]string
	rings          map[string]&AgentSseEventRing
	ring_last_used map[string]u64
	ring_seq       u64
	conn_rings     map[int]&AgentSseEventRing
}

fn register_conn_sse_ring(mut irh ImageAgentRouteState, fd int, ring &AgentSseEventRing) {
	if fd < 0 || voidptr(ring) == unsafe { nil } {
		return
	}
	mut hub := irh.agent_steering
	hub.mu.@lock()
	hub.conn_rings[fd] = ring
	hub.mu.unlock()
}

fn clear_conn_sse_ring(mut irh ImageAgentRouteState, fd int) {
	if fd < 0 {
		return
	}
	mut hub := irh.agent_steering
	hub.mu.@lock()
	hub.conn_rings.delete(fd)
	hub.mu.unlock()
}

fn get_conn_sse_ring(mut irh ImageAgentRouteState, fd int) ?&AgentSseEventRing {
	if fd < 0 {
		return none
	}
	mut hub := irh.agent_steering
	hub.mu.@lock()
	ring := hub.conn_rings[fd] or {
		hub.mu.unlock()
		return none
	}
	hub.mu.unlock()
	if voidptr(ring) == unsafe { nil } {
		return none
	}
	return ring
}

const agent_steering_max_sessions = 256
const agent_steering_max_per_session = 16

pub fn agent_steering_enqueue_to(mut hub AgentSteeringHub, session_id string, msg string) bool {
	sid := session_id.trim_space()
	clean := msg.trim_space()
	if sid.len == 0 || clean.len == 0 {
		return false
	}
	hub.mu.@lock()
	if sid !in hub.queues && hub.queues.len >= agent_steering_max_sessions {
		hub.mu.unlock()
		return false
	}
	mut q := hub.queues[sid] or { []string{} }
	if q.len >= agent_steering_max_per_session {
		hub.mu.unlock()
		return false
	}
	q << clean
	hub.queues[sid] = q
	hub.mu.unlock()
	return true
}

pub fn agent_steering_drain_from(mut hub AgentSteeringHub, session_id string) []string {
	sid := session_id.trim_space()
	if sid.len == 0 {
		return []string{}
	}
	hub.mu.@lock()
	out := (hub.queues[sid] or { []string{} }).clone()
	hub.queues.delete(sid)
	hub.mu.unlock()
	return out
}

pub fn agent_steering_close_session(mut hub AgentSteeringHub, session_id string) {
	sid := session_id.trim_space()
	if sid.len == 0 {
		return
	}
	hub.mu.@lock()
	hub.queues.delete(sid)
	hub.rings.delete(sid)
	hub.ring_last_used.delete(sid)
	hub.mu.unlock()
}

pub fn (mut irh ImageAgentRouteState) handle_image_agent_steer(req http.Request) http.Response {
	if req.method != .post {
		return infra.image_err_resp(.method_not_allowed, 'POST required on /v1/image/agent/steer', 'method_not_allowed')
	}
	m := wire.decode_json_object(req.data) or {
		return infra.image_err_resp(.bad_request, 'Invalid JSON body', 'invalid_json')
	}
	sid := sanitize_agent_session_id(if v := m['session_id'] { v.str() } else { '' })
	raw_sid := (if v := m['session_id'] { v.str() } else { '' }).trim_space()
	msg := (if v := m['message'] { v.str() } else { '' }).trim_space()
	if raw_sid.len == 0 || msg.len == 0 {
		return infra.image_err_resp(.bad_request, 'session_id and message are required', 'missing_steering_fields')
	}
	if !agent_steering_enqueue_to(mut irh.agent_steering, sid, msg) {
		return infra.image_err_resp(.too_many_requests, 'Steering queue full for session', 'steering_queue_full')
	}
	return infra.image_json_resp(.ok, '{"ok":true,"queued":true,"session_id":${wire.jstr(sid)}}')
}

pub fn agent_steering_has_pending(mut irh ImageAgentRouteState, session_id string) bool {
	sid := session_id.trim_space()
	if sid.len == 0 {
		return false
	}
	mut hub := irh.agent_steering
	hub.mu.@lock()
	has := (hub.queues[sid] or { []string{} }).len > 0
	hub.mu.unlock()
	return has
}

pub fn agent_steering_drain(mut irh ImageAgentRouteState, session_id string) []string {
	return agent_steering_drain_from(mut irh.agent_steering, session_id)
}

pub fn agent_sse_ring_for_session(mut irh ImageAgentRouteState, session_id string) &AgentSseEventRing {
	sid := session_id.trim_space()
	mut hub := irh.agent_steering
	hub.mu.@lock()
	hub.ring_seq++
	seq := hub.ring_seq
	if ring := hub.rings[sid] {
		hub.ring_last_used[sid] = seq
		hub.mu.unlock()
		return ring
	}
	ring := &AgentSseEventRing{
		cap: agent_sse_ring_capacity
	}
	hub.rings[sid] = ring
	hub.ring_last_used[sid] = seq
	// Cap total tracked session rings to 64 via inactive-LRU eviction (skip active conn_rings).
	if hub.rings.len > 64 {
		mut oldest_k := ''
		mut oldest_seq := max_u64
		for k, cand_ring in hub.rings {
			if k == sid {
				continue
			}
			mut active := false
			for _, ar in hub.conn_rings {
				if voidptr(cand_ring) == voidptr(ar) {
					active = true
					break
				}
			}
			if active {
				continue
			}
			lu := hub.ring_last_used[k] or { u64(0) }
			if oldest_k.len == 0 || lu < oldest_seq {
				oldest_k = k
				oldest_seq = lu
			}
		}
		if oldest_k.len > 0 {
			hub.rings.delete(oldest_k)
			hub.ring_last_used.delete(oldest_k)
			hub.queues.delete(oldest_k)
		}
	}
	hub.mu.unlock()
	return ring
}

fn write_agent_sse_event_with_id(mut conn net.TcpConn, seq u64, event_name string, payload_json string) bool {
	if infra.is_tcp_peer_closed(conn) {
		return false
	}
	frame := if seq > 0 {
		'id: ${seq}\nevent: ${event_name}\ndata: ${payload_json}\n\n'
	} else {
		'event: ${event_name}\ndata: ${payload_json}\n\n'
	}
	infra.write_sse_chunk(unsafe { nil }, mut conn, frame) or {
		eprintln('[image-agent] warn=sse_chunk_write_failed seq=${seq}')
		return false
	}
	return true
}

pub fn emit_agent_sse_with_ring(mut conn net.TcpConn, ring &AgentSseEventRing, event_name string, payload_json string) {
	mut seq := u64(0)
	if voidptr(ring) != unsafe { nil } {
		mut r := unsafe { ring }
		seq = r.push(event_name, payload_json)
	}
	if !write_agent_sse_event_with_id(mut conn, seq, event_name, payload_json) {
		eprintln('[image-agent] warn=sse_write_failed event=${event_name}')
	}
}

fn replay_agent_sse_since_seq(mut irh ImageAgentRouteState, mut conn net.TcpConn, ring &AgentSseEventRing, since_seq u64) {
	if since_seq == 0 || voidptr(ring) == unsafe { nil } {
		return
	}
	mut r := unsafe { ring }
	frames, need_snap := r.replay_since(since_seq)
	if need_snap {
		emit_agent_sse_checked(mut irh, mut conn, 'replay_reset', '{"need_snapshot":true,"since_seq":${since_seq}}')
		return
	}
	for f in frames {
		if !write_agent_sse_event_with_id(mut conn, f.seq, f.event, f.data) {
			break
		}
	}
}

fn format_agent_done_telemetry_tail(mut irh ImageAgentRouteState, session_id string, ledger &critic.AgentTokenLedger, unverified []string) string {
	drafts := agent_steering_drain(mut irh, session_id)
	draft_json := drafts.map(wire.jstr(it)).join(',')
	unv_json := unverified.map(wire.jstr(it)).join(',')
	return ',"returned_steering":[${draft_json}],"unverified":[${unv_json}],"token_ledger":${ledger.to_json()}'
}

pub fn append_agent_user_message(mut msgs []ImageAgentMessage, content string, images []ImageAgentAttachment) {
	critic.append_agent_user_message(mut msgs, content, images)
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

pub fn resolve_agent_tool_call_slot(tc_builders map[int]AgentToolCallBuilder, mut slot_redirects map[int]int, has_index bool, raw_idx int, id_str string, fn_name string) int {
	if has_index && raw_idx >= 0 {
		active_slot := slot_redirects[raw_idx] or { raw_idx }
		if b := tc_builders[active_slot] {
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
		return active_slot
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
