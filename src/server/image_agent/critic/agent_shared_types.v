// Shared zero-upward-dependency data-model structs and pure layer/thumb/diff
// helpers for server.image_agent.critic so server.image_agent imports critic
// strictly one-way with zero cycles.
module critic

import diffusion.core
import diffusion.imaging
import encoding.base64
import json2
import math
import server.wire
import sync

pub const image_agent_max_thumb_dim = 512
pub const image_agent_max_ref_attachments = 8
pub const agent_sse_ring_capacity = 300
pub const agent_op_cache_default_budget_bytes = i64(32) * 1024 * 1024
pub const image_agent_control_studio_actions = ['set_params', 'set_prompt', 'set_controlnet',
	'apply_scan_to_art', 'toggle_compare', 'undo', 'redo', 'flatten', 'clear_mask', 'open_export',
	'snapshot_save', 'snapshot_restore', 'snapshot_list']
pub const image_agent_known_tool_names = [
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

pub fn is_known_agent_tool_name(name string) bool {
	return name in image_agent_known_tool_names
}

pub fn append_agent_user_message(mut msgs []ImageAgentMessage, content string, images []ImageAgentAttachment) {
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

pub fn compact_client_layers_summary(client_layers_json string) string {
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

pub struct ImageAgentStagedLayer {
pub:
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

pub struct ImageAgentAttachment {
pub:
	b64    string
	label  string
	pinned bool
}

pub struct ImageAgentToolCall {
pub:
	id        string
	name      string
	arguments string
}

pub struct ImageAgentMessage {
pub:
	role         string
	content      string
	reasoning    string
	tool_call_id string
	tool_calls   []ImageAgentToolCall
	images       []ImageAgentAttachment
}

pub struct ImageAgentToolOutcome {
pub:
	ok                    bool
	result_json           string
	staged_layer          ?ImageAgentStagedLayer
	preview_thumb_b64     string
	preview_layer_id      string
	preview_dims          string
	preview_ref_thumb_b64 string
	extra_visuals         []ImageAgentAttachment
	ui_action_json        string
	extra_ui_actions      []string
	error_code            string
	summary               string
	pause_for_user        bool
	ask_question          string
	ask_options           []string
	allow_free_text       bool = true
}

pub struct ImageAgentSkill {
pub:
	id      string
	title   string
	summary string
	body    string
	tags    []string
	source  string // 'base' | 'server' | 'session'
}

pub struct AgentTurnStreamResult {
pub mut:
	reasoning     string
	content       string
	tool_calls    []ImageAgentToolCall
	finish_reason string
	prompt_tokens int
}

fn op_key_hex(k [2]u64) string {
	return '${k[0]:016x}${k[1]:016x}'
}

pub struct AgentOpCacheEntry {
pub:
	key_hex       string
	result_rgba   []u8
	width         int
	height        int
	result_id_idx u32
	size_bytes    i64
}

pub struct AgentOpCache {
pub mut:
	budget_bytes      i64 = agent_op_cache_default_budget_bytes
	used_bytes        i64
	order             []string
	entries           map[string]AgentOpCacheEntry
	hits              int
	misses            int
	evictions         int
	rejected_oversize int
}

pub fn (mut c AgentOpCache) get(key [2]u64, current_ids []string) ?(AgentOpCacheEntry, string) {
	kh := op_key_hex(key)
	if ent := c.entries[kh] {
		c.hits++
		for i, k in c.order {
			if k == kh {
				c.order.delete(i)
				c.order << kh
				break
			}
		}
		renamed_id := if ent.result_id_idx > 0 && int(ent.result_id_idx) <= current_ids.len {
			current_ids[int(ent.result_id_idx) - 1]
		} else {
			''
		}
		return ent, renamed_id
	}
	c.misses++
	return none
}

pub fn (mut c AgentOpCache) put(key [2]u64, rgba []u8, w int, h int, result_id_idx u32) bool {
	if c.budget_bytes <= 0 {
		return false
	}
	budget := c.budget_bytes
	sz := i64(rgba.len)
	if sz <= 0 || sz > budget / 2 {
		c.rejected_oversize++
		return false
	}
	kh := op_key_hex(key)
	if existing := c.entries[kh] {
		c.used_bytes -= existing.size_bytes
		c.entries.delete(kh)
		for i, k in c.order {
			if k == kh {
				c.order.delete(i)
				break
			}
		}
	}
	for c.used_bytes + sz > budget && c.order.len > 0 {
		oldest := c.order[0]
		c.order.delete(0)
		if old_ent := c.entries[oldest] {
			c.used_bytes -= old_ent.size_bytes
			c.entries.delete(oldest)
			c.evictions++
		}
	}
	c.entries[kh] = AgentOpCacheEntry{
		key_hex:       kh
		result_rgba:   rgba.clone()
		width:         w
		height:        h
		result_id_idx: result_id_idx
		size_bytes:    sz
	}
	c.order << kh
	c.used_bytes += sz
	return true
}

// Stale-render and stale-export revision tracker.
pub struct AgentStaleRenderTracker {
pub mut:
	last_mutate_epoch int
	last_render_epoch int
	last_export_epoch int
}

pub fn (mut t AgentStaleRenderTracker) mark_mutated(epoch int) {
	if epoch > t.last_mutate_epoch {
		t.last_mutate_epoch = epoch
	}
}

pub fn (mut t AgentStaleRenderTracker) mark_rendered(epoch int) {
	if epoch > t.last_render_epoch {
		t.last_render_epoch = epoch
	}
}

pub fn (mut t AgentStaleRenderTracker) mark_exported(epoch int) {
	if epoch > t.last_export_epoch {
		t.last_export_epoch = epoch
	}
}

pub fn (t &AgentStaleRenderTracker) is_render_stale() bool {
	return t.last_mutate_epoch > t.last_render_epoch
}

pub fn (t &AgentStaleRenderTracker) is_export_stale() bool {
	return t.last_mutate_epoch > t.last_export_epoch
}

// Sequence-numbered SSE event ring buffer for lossless sinceSeq reconnect replay.
pub struct AgentSseFrame {
pub:
	seq   u64
	event string
	data  string
}

pub struct AgentSseEventRing {
pub mut:
	mu       sync.Mutex
	next_seq u64
	cap      int = agent_sse_ring_capacity
	frames   []AgentSseFrame
}

pub fn (mut r AgentSseEventRing) push(event string, data string) u64 {
	r.mu.@lock()
	defer {
		r.mu.unlock()
	}
	r.next_seq++
	seq := r.next_seq
	limit := if r.cap > 0 { r.cap } else { agent_sse_ring_capacity }
	r.frames << AgentSseFrame{
		seq:   seq
		event: event
		data:  data
	}
	if r.frames.len > limit {
		r.frames.delete(0)
	}
	return seq
}

// Returns (delta_frames, need_full_snapshot).
pub fn (mut r AgentSseEventRing) replay_since(since_seq u64) ([]AgentSseFrame, bool) {
	r.mu.@lock()
	defer {
		r.mu.unlock()
	}
	if r.frames.len == 0 {
		return []AgentSseFrame{}, since_seq > 0 && since_seq < r.next_seq
	}
	oldest_seq := r.frames[0].seq
	if since_seq > 0 && since_seq + 1 < oldest_seq {
		return []AgentSseFrame{}, true
	}
	mut out := []AgentSseFrame{}
	for f in r.frames {
		if f.seq > since_seq {
			out << f
		}
	}
	return out, false
}

pub struct ImageAgentSession {
pub mut:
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

pub fn (s &ImageAgentSession) canvas_state_id() string {
	return 'canvas_v${s.canvas_epoch}'
}

pub fn json_opt_str(m map[string]json2.Any, key string, fallback string) string {
	v := m[key] or { return fallback }
	if v is json2.Null {
		return fallback
	}
	return v.str()
}

pub fn sanitize_agent_attachment_label(raw string) string {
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

pub fn clamp_unit_f64(v f64, fallback f64) f64 {
	if math.is_nan(v) || math.is_inf(v, 0) {
		return fallback
	}
	if v < 0.0 {
		return 0.0
	}
	if v > 1.0 {
		return 1.0
	}
	return v
}

pub fn parse_single_agent_client_layer(im map[string]json2.Any) wire.ImageAgentClientLayer {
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
	return wire.ImageAgentClientLayer{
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

pub fn format_diff_value_and_status(diff f64, status string) (string, string) {
	if status == 'ok' && diff >= 0.0 {
		return '${diff:.3f}', '${diff / 255.0:.4f}'
	}
	return 'null', 'null'
}

pub fn format_staged_diff_fields_json(st &ImageAgentStagedLayer, base_w int, base_h int) string {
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
	return '"mean_abs_diff_vs_base":${base_val},"mean_abs_diff_vs_base_norm":${base_norm},"mean_abs_diff_vs_prev":${prev_val},"mean_abs_diff_vs_prev_norm":${prev_norm},"diff_status":${wire.jstr(overall)},"prev_diff_status":${wire.jstr(prev_status)}${extra}'
}

pub fn original_anchor_thumb_b64(s &ImageAgentSession) string {
	if s.original_thumb_b64.len > 0 {
		return s.original_thumb_b64
	}
	return s.base_thumb_b64
}

pub fn latest_working_image_thumb_b64(s &ImageAgentSession) string {
	for i := s.staged.len - 1; i >= 0; i-- {
		st := s.staged[i]
		if !st.committed && st.kind == 'image' && st.thumb_b64.len > 0 {
			return st.thumb_b64
		}
	}
	return s.base_thumb_b64
}

pub fn latest_inspectable_staged_layer(s &ImageAgentSession) ?ImageAgentStagedLayer {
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

pub fn is_synthetic_vision_message(content string) bool {
	t := content.trim_space()
	return t.starts_with('Downscaled preview thumbnail') || t.starts_with('Visual preview')
		|| t.starts_with('Grounding check') || t.starts_with('LATEST current image')
}

pub fn strip_synthetic_vision_paragraphs(content string) string {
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

pub fn agent_valid_layer_ids_locked(s &ImageAgentSession) []string {
	mut ids := []string{cap: s.staged.len + 1}
	if s.base_width > 0 && s.base_height > 0 {
		ids << 'base'
	}
	for st in s.staged {
		if st.layer_id.len > 0 {
			ids << st.layer_id
		}
	}
	return ids
}

pub fn agent_valid_layer_ids_json_locked(s &ImageAgentSession) string {
	ids := agent_valid_layer_ids_locked(s)
	return '[${ids.map(wire.jstr(it)).join(',')}]'
}

pub fn agent_working_layer_meta_locked(s &ImageAgentSession) (string, int, int) {
	for i := s.staged.len - 1; i >= 0; i-- {
		st := s.staged[i]
		if !st.committed && st.kind == 'image' && st.png_b64.len > 0 {
			return st.layer_id, st.width, st.height
		}
	}
	return 'base', s.base_width, s.base_height
}

pub fn make_thumb_b64(rgba []u8, w int, h int) string {
	if w <= 0 || h <= 0 || rgba.len < w * h * 4 {
		return ''
	}
	mut tw := w
	mut th := h
	if tw > image_agent_max_thumb_dim || th > image_agent_max_thumb_dim {
		if tw >= th {
			th = int(math.max(1.0, math.round(f64(h) * f64(image_agent_max_thumb_dim) / f64(w))))
			tw = image_agent_max_thumb_dim
		} else {
			tw = int(math.max(1.0, math.round(f64(w) * f64(image_agent_max_thumb_dim) / f64(h))))
			th = image_agent_max_thumb_dim
		}
	}
	mut src := core.DecodedPixels{
		pixels:   rgba
		width:    w
		height:   h
		channels: 4
	}
	resized := if tw != w || th != h {
		imaging.resize_pixels_with_mode(&src, tw, th, .just_resize)
	} else {
		src
	}
	png := imaging.encode_png(resized.pixels, resized.width, resized.height, resized.channels) or {
		eprintln('[image-agent] warn=thumb_png_encode_failed w=${resized.width} h=${resized.height}')
		return ''
	}
	return base64.encode(png)
}
