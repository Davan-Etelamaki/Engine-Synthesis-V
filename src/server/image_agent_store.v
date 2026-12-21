// Bounded session store and core state types for the Agentic Image Edit Session
// (/v1/image/agent/edit & /commit).
module server

import json2
import sync
import time

const image_agent_max_sessions = 16
const image_agent_session_ttl_ms = i64(15) * 60 * 1000
const image_agent_max_staged_layers_per_session = 64
const image_agent_max_staged_bytes_per_session = i64(96) * 1024 * 1024
const image_agent_max_thumb_dim = 256
const image_agent_max_ref_attachments = 8
const image_agent_max_ref_b64_bytes = 20 * 1024 * 1024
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
	in_flight             int  // guarded strictly by ImageAgentSessionStore.mu
	edit_active           bool // guarded strictly by ImageAgentSessionStore.mu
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

fn (mut store ImageAgentSessionStore) acquire_for_edit(id string, now_ms i64) !&ImageAgentSession {
	store.mu.@lock()
	defer {
		store.mu.unlock()
	}
	store.reap_expired_locked(now_ms)
	if mut existing := store.sessions[id] {
		if existing.edit_active {
			return error('session_busy')
		}
		existing.edit_active = true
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
		edit_active:    true
		created_ms:     now_ms
		last_access_ms: now_ms
	}
	store.sessions[id] = s
	store.order << id
	return s
}

fn (mut store ImageAgentSessionStore) release_edit(id string, now_ms i64) {
	store.mu.@lock()
	defer {
		store.mu.unlock()
	}
	if mut existing := store.sessions[id] {
		existing.edit_active = false
		if existing.in_flight > 0 {
			existing.in_flight--
		}
		existing.last_access_ms = now_ms
	}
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
