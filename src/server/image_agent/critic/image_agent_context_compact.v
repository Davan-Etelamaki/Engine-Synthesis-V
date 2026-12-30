// KV prefix-cache-preserving immutable system prompt, dynamic <canvas-state>
// turn headers, 4-stage progressive context compaction with deterministic
// code-written Action Ledger and 2-turn cooldown, silent-truncation detection,
// and 5-bucket session token ledger.
module critic

import server.infra
import server.prompt_assist
import server.wire
import contracts
import diffusion.core
import json2
import math
import strings

const agent_default_context_window = 32768
const agent_default_max_output_tokens = 4096
const agent_compaction_cooldown_turns = 2
pub const agent_shorten_max_recent_msgs = 6
const agent_shorten_tool_result_chars = 2000

pub struct AgentTokenLedger {
pub mut:
	system_tokens               int
	user_tokens                 int
	assistant_tokens            int
	tool_result_tokens          int
	image_tokens                int
	cached_prefix_replay_tokens int
	reported_input_tokens       int
	silent_truncation_events    int
}

pub struct AgentActionLedgerEntry {
pub:
	turn    int
	tool    string
	kind    string // 'read' | 'mutate' | 'diffusion' | 'save' | 'unverified'
	target  string
	ok      bool
	summary string
}

pub struct AgentContextCompactor {
pub mut:
	context_window       int = agent_default_context_window
	max_output_tokens    int = agent_default_max_output_tokens
	cooldown_until_turn  int
	overflow_stage       int
	compactions_run      int
	elisions_run         int
	ledger               []AgentActionLedgerEntry
	split_tool_media_fn  fn (string, string, []string, int) !contracts.SyntheticMediaSplit = unsafe { nil }
	lookup_model_arch_fn fn (string) string = unsafe { nil }
}

pub struct AgentCompactionOutcome {
pub:
	stage_applied   int
	tokens_before   int
	tokens_after    int
	ledger_rendered string
	prefix_hash     string
	cooldown_active bool
	should_stop     bool
}

pub fn estimate_agent_text_tokens(text string) int {
	return (text.len + 3) / 4
}

// Vision token estimate: max(85, ceil((w * h) / 750)).
pub fn estimate_agent_image_tokens(w int, h int) int {
	if w <= 0 || h <= 0 {
		return 85
	}
	px := i64(w) * i64(h)
	est := int((px + 749) / 750)
	return if est < 85 { 85 } else { est }
}

pub fn (mut l AgentTokenLedger) account_turn(sys_prompt string, msgs []ImageAgentMessage, base_w int, base_h int) int {
	sys_toks := estimate_agent_text_tokens(sys_prompt)
	mut usr_toks := 0
	mut asst_toks := 0
	mut tool_toks := 0
	mut img_toks := 0
	for m in msgs {
		match m.role {
			'user' {
				usr_toks += estimate_agent_text_tokens(m.content)
				for img in m.images {
					if img.b64.len > 0 {
						img_toks += estimate_agent_image_tokens(base_w, base_h)
					}
				}
			}
			'assistant' {
				asst_toks += estimate_agent_text_tokens(m.content) +
					estimate_agent_text_tokens(m.reasoning)
				for tc in m.tool_calls {
					asst_toks += estimate_agent_text_tokens(tc.name) +
						estimate_agent_text_tokens(tc.arguments)
				}
			}
			'tool' {
				tool_toks += estimate_agent_text_tokens(m.content)
			}
			else {}
		}
	}
	if l.system_tokens > 0 && sys_toks == l.system_tokens {
		l.cached_prefix_replay_tokens += sys_toks
	}
	l.system_tokens = sys_toks
	l.user_tokens += usr_toks
	l.assistant_tokens += asst_toks
	l.tool_result_tokens += tool_toks
	l.image_tokens += img_toks
	return sys_toks + usr_toks + asst_toks + tool_toks + img_toks
}

// Detects silent upstream truncation when provider-reported input tokens exceed context_window.
pub fn (mut l AgentTokenLedger) record_reported_usage(reported_input int, context_window int) bool {
	if reported_input <= 0 {
		return false
	}
	l.reported_input_tokens = reported_input
	if context_window > 0 && reported_input > context_window {
		l.silent_truncation_events++
		return true
	}
	return false
}

fn (l &AgentTokenLedger) total_tokens() int {
	return l.system_tokens + l.user_tokens + l.assistant_tokens + l.tool_result_tokens +
		l.image_tokens
}

pub fn (l &AgentTokenLedger) to_json() string {
	return '{"system":${l.system_tokens},"user":${l.user_tokens},"assistant":${l.assistant_tokens},"tool_results":${l.tool_result_tokens},"images":${l.image_tokens},"total":${l.total_tokens()},"cached_prefix_replay":${l.cached_prefix_replay_tokens},"reported_input":${l.reported_input_tokens},"silent_truncations":${l.silent_truncation_events}}'
}

fn compaction_ratio_for_window(window int) f64 {
	if window <= 32768 {
		return 0.65
	}
	if window <= 65536 {
		return 0.70
	}
	if window <= 131072 {
		return 0.75
	}
	return 0.80
}

pub fn (c &AgentContextCompactor) effective_threshold_tokens() int {
	w := if c.context_window > 0 { c.context_window } else { agent_default_context_window }
	max_out := if c.max_output_tokens > 0 {
		c.max_output_tokens
	} else {
		agent_default_max_output_tokens
	}
	quarter := w / 4
	reserve := if max_out < quarter { max_out } else { quarter }
	hard_limit := w - reserve
	ratio_limit := int(math.floor(f64(w) * compaction_ratio_for_window(w)))
	return if ratio_limit < hard_limit { ratio_limit } else { hard_limit }
}

// Builds a strictly immutable system prompt for KV prefix-cache stability across turns.
// Dynamic canvas dimensions, masks, selection, and layer stack live in <canvas-state>
// turn headers appended to the message stream rather than mutating the system prompt.
pub fn build_agent_immutable_system_prompt(active_model string, active_arch string, enable_web_search bool, enable_web_fetch bool, skills_summary string) string {
	arch_guidance := prompt_assist.prompt_assist_arch_guidance(active_arch)
	mut model_defaults_note := ''
	if active_model.trim_space().len > 0 {
		defs := core.recommended_image_defaults(active_model, active_arch)
		model_defaults_note = ' Active model defaults (${active_model}, arch=${active_arch}): steps=${defs.steps}, cfg_scale=${defs.cfg_scale:.1f}, sampler=${defs.sampler.str()}, scheduler=${defs.scheduler.str()}, is_distilled=${defs.is_distilled}, native_base_px=${defs.native_base_px}, max_recommended_px=${defs.max_recommended_px}.'
	}
	mut avail_tools := 'list_assets, inspect_layer_stack, analyze_image_region, run_deterministic_ops, run_selection_mask, run_layer_ops, run_preprocessor_preview, run_diffusion_edit, run_upscale_detail, control_studio, inspect_result, ask_user, list_skills, read_skill, save_skill, delete_skill, batch'
	if enable_web_search {
		avail_tools += ', web_search'
	}
	if enable_web_fetch {
		avail_tools += ', web_fetch'
	}
	return 'You are an expert interactive image editing agent with full tool control over the image studio. ' +
		'Available tools: ${avail_tools}. ' +
		'${skills_summary} ' +
		'Per-turn dynamic canvas dimensions, active masks, staged checkpoints, semantic layer roles, and open verification debt are delivered in <canvas-state> headers appended to the conversation. ' +
		'Use batch to execute multiple validated steps in one round-trip when appropriate. ' +
		'Run deterministic pixel ops before diffusion; prefer localized masked passes; never stack diffusion retries on drifted checkpoints (branch from source_layer_id="base"). ' +
		'Always verify mutations with inspect_result before finishing. ${arch_guidance}${model_defaults_note}'
}

pub fn diff_layer_lists_semantic(prev_json string, cur_json string) string {
	prev_dec := json2.decode[json2.Any](prev_json.trim_space()) or { return '' }
	cur_dec := json2.decode[json2.Any](cur_json.trim_space()) or { return '' }
	if prev_dec !is []json2.Any || cur_dec !is []json2.Any {
		return ''
	}
	mut prev_map := map[string]string{}
	for item in prev_dec.as_array() {
		if item !is map[string]json2.Any {
			continue
		}
		l := parse_single_agent_client_layer(item.as_map())
		if l.id.len > 0 {
			prev_map[l.id] = '${l.name}(${l.kind},vis=${l.visible},opac=${l.opacity:.2f})'
		}
	}
	mut cur_map := map[string]string{}
	mut lines := []string{}
	for item in cur_dec.as_array() {
		if item !is map[string]json2.Any {
			continue
		}
		l := parse_single_agent_client_layer(item.as_map())
		if l.id.len == 0 {
			continue
		}
		sig := '${l.name}(${l.kind},vis=${l.visible},opac=${l.opacity:.2f})'
		cur_map[l.id] = sig
		if old_sig := prev_map[l.id] {
			if old_sig != sig {
				lines << '~ ${l.id} ${sig} (was: ${old_sig})'
			}
		} else {
			lines << '+ ${l.id} ${sig}'
		}
	}
	for id, old_sig in prev_map {
		if id !in cur_map {
			lines << '- ${id} ${old_sig}'
		}
	}
	return lines.join('; ')
}

pub fn build_agent_canvas_state_header(s &ImageAgentSession, turn int, prev_layers_json string) string {
	working_id, w, h := agent_working_layer_meta_locked(s)
	active_arch := if s.compactor.lookup_model_arch_fn != unsafe { nil } {
		s.compactor.lookup_model_arch_fn(s.active_model)
	} else {
		''
	}
	mut sb := strings.new_builder(256)
	sb.write_string('<canvas-state turn="${turn}" state_id="${s.canvas_state_id()}" dims="${w}x${h}" working="${working_id}" active_model="${s.active_model}" active_arch="${active_arch}" has_selection="${s.selection_b64.len > 0}" has_mask="${s.mask_b64.len > 0}" staged="${s.staged.len}" open_debt="${s.verify_debt.open_count()}" stale_render="${s.stale_tracker.is_render_stale()}">')
	if prev_layers_json.len > 0 && s.client_layers_json.len > 0 && prev_layers_json != s.client_layers_json {
		ldiff := diff_layer_lists_semantic(prev_layers_json, s.client_layers_json)
		if ldiff.len > 0 {
			sb.write_string(' layers_diff: ${ldiff};')
		}
	} else if s.client_layers_json.len > 2 {
		layers := parse_client_layers_structs(s.client_layers_json)
		if layers.len > 0 {
			sb.write_string(' layers: ${format_semantic_layer_stack_summary(layers, w, h)};')
		}
	}
	sb.write_string('</canvas-state>')
	return sb.str()
}

const agent_context_ledger_max_entries = 256

pub fn (mut c AgentContextCompactor) record_ledger_action(turn int, tool_name string, target string, ok bool, summary string) {
	kind := match tool_name {
		'run_diffusion_edit' {
			'diffusion'
		}
		'save_skill', 'control_studio' {
			'save'
		}
		'list_assets', 'inspect_layer_stack', 'analyze_image_region', 'inspect_result',
		'list_skills', 'read_skill', 'web_search', 'web_fetch' {
			'read'
		}
		else {
			'mutate'
		}
	}
	if c.ledger.len >= agent_context_ledger_max_entries {
		mut evict_idx := 0
		for i, ent in c.ledger {
			if ent.kind == 'read' {
				evict_idx = i
				break
			}
		}
		c.ledger.delete(evict_idx)
	}
	c.ledger << AgentActionLedgerEntry{
		turn:    turn
		tool:    tool_name
		kind:    kind
		target:  if target.trim_space().len > 0 { target.trim_space() } else { 'canvas' }
		ok:      ok
		summary: infra.sanitize_agent_error_detail(summary, tool_name)
	}
}

// Deterministic code-written Action Ledger with budget-aware read-line merging.
// NEVER merges mutate, diffusion, save, or unverified lines!
pub fn (c &AgentContextCompactor) render_and_merge_action_ledger(max_chars int) string {
	if c.ledger.len == 0 {
		return ''
	}
	mut lines := []string{cap: c.ledger.len}
	for e in c.ledger {
		st := if e.ok { 'ok' } else { 'err' }
		lines << 'T${e.turn} [${e.kind}] ${e.tool}(${e.target})=${st}: ${e.summary}'
	}
	full := lines.join('\n')
	if max_chars <= 0 || full.len <= max_chars {
		return '<action-ledger>\n${full}\n</action-ledger>'
	}
	// Budget exceeded: collapse only read lines into per-target counts; preserve all
	// mutate, diffusion, save, and unverified lines verbatim.
	mut read_counts := map[string]int{}
	mut kept := []string{}
	for e in c.ledger {
		if e.kind == 'read' {
			key := '${e.tool}:${e.target}'
			read_counts[key] = (read_counts[key] or { 0 }) + 1
		} else {
			st := if e.ok { 'ok' } else { 'err' }
			kept << 'T${e.turn} [${e.kind}] ${e.tool}(${e.target})=${st}: ${e.summary}'
		}
	}
	mut read_keys := read_counts.keys()
	read_keys.sort()
	mut merged_reads := []string{cap: read_keys.len}
	for k in read_keys {
		merged_reads << '[reads-merged] ${k} x${read_counts[k]}'
	}
	mut all_out := []string{cap: merged_reads.len + kept.len}
	all_out << merged_reads
	all_out << kept
	return '<action-ledger>\n${all_out.join('\n')}\n</action-ledger>'
}

fn cut_agent_text_preserving_boundary(text string, max_chars int, hint string) string {
	if max_chars <= 0 || text.len <= max_chars {
		return text
	}
	mut cut := max_chars
	for cut > 0 && (text[cut] & 0xc0) == 0x80 {
		cut--
	}
	head := text[..cut].trim_right(' \t\r\n')
	return '${head}\n${hint}'
}

pub fn estimate_messages_tokens(msgs []ImageAgentMessage) int {
	mut total := 0
	for m in msgs {
		total += estimate_agent_text_tokens(m.content) + estimate_agent_text_tokens(m.reasoning)
		for tc in m.tool_calls {
			total += estimate_agent_text_tokens(tc.name) + estimate_agent_text_tokens(tc.arguments)
		}
		for img in m.images {
			if img.b64.len > 0 {
				total += estimate_agent_image_tokens(image_agent_max_thumb_dim, image_agent_max_thumb_dim)
			}
			total += estimate_agent_text_tokens(img.label)
		}
	}
	return total
}

pub fn merge_adjacent_agent_user_messages(msgs []ImageAgentMessage) []ImageAgentMessage {
	mut out := []ImageAgentMessage{cap: msgs.len}
	for m in msgs {
		if m.role == 'user' {
			append_agent_user_message(mut out, m.content, m.images)
		} else {
			out << m
		}
	}
	return out
}

// Scans evicted messages [0..kept_start) to rescue (a) original anchor image,
// (b) latest working image, and (c) all pinned:true reference images, attaching
// any missing ones to the anchor/compacted user message.
fn rescue_evicted_agent_images(orig_msgs []ImageAgentMessage, kept_start int, mut compacted []ImageAgentMessage) {
	rescue_evicted_agent_images_ex(orig_msgs, kept_start, true, mut compacted)
}

fn rescue_evicted_agent_images_ex(orig_msgs []ImageAgentMessage, kept_start int, include_latest bool, mut compacted []ImageAgentMessage) {
	if orig_msgs.len == 0 || kept_start <= 0 || compacted.len == 0 {
		return
	}
	mut orig_att := ImageAgentAttachment{}
	mut orig_preferred := false
	mut latest_att := ImageAgentAttachment{}
	mut latest_preferred := false
	for m in orig_msgs {
		if m.role != 'user' {
			continue
		}
		for img in m.images {
			if img.b64.len == 0 || img.pinned {
				continue
			}
			lbl := img.label.trim_space()
			is_orig_lbl := lbl.starts_with('ORIGINAL') || lbl.starts_with('Current canvas')
			if orig_att.b64.len == 0 || (is_orig_lbl && !orig_preferred) {
				orig_att = img
				orig_preferred = is_orig_lbl
			}
			is_latest_lbl := lbl.starts_with('LATEST current image')
				|| lbl.starts_with('LATEST current canvas')
			if is_latest_lbl || !latest_preferred {
				latest_att = img
				if is_latest_lbl {
					latest_preferred = true
				}
			}
		}
	}
	mut present := map[string]bool{}
	for m in compacted {
		for img in m.images {
			if img.b64.len > 0 {
				present[img.b64] = true
			}
		}
	}
	mut rescued := []ImageAgentAttachment{}
	if orig_att.b64.len > 0 && (include_latest || orig_preferred) && !present[orig_att.b64] {
		present[orig_att.b64] = true
		rescued << orig_att
	}
	evict_end := if kept_start < orig_msgs.len { kept_start } else { orig_msgs.len }
	for i := 0; i < evict_end; i++ {
		if orig_msgs[i].role != 'user' {
			continue
		}
		for img in orig_msgs[i].images {
			if img.pinned && img.b64.len > 0 && !present[img.b64] {
				present[img.b64] = true
				rescued << img
			}
		}
	}
	if include_latest && latest_att.b64.len > 0 && !present[latest_att.b64] {
		present[latest_att.b64] = true
		rescued << latest_att
	}
	if rescued.len == 0 {
		return
	}
	for i := 0; i < compacted.len; i++ {
		if compacted[i].role == 'user' {
			mut imgs := compacted[i].images.clone()
			imgs << rescued
			compacted[i] = ImageAgentMessage{
				role:    compacted[i].role
				content: compacted[i].content
				images:  imgs
			}
			return
		}
	}
	compacted.prepend(ImageAgentMessage{
		role:    'user'
		content: 'Preserved reference and working images:'
		images:  rescued
	})
}

// 4-stage progressive context compaction:
// Stage 1: Elide older large tool payloads (> threshold/2).
// Stage 2: Atomic-unit compaction with deterministic Action Ledger + 2-turn cooldown (> threshold).
// Stage 3: Shorten recent window to <= 6 messages & truncate tool results to 2000 chars.
pub fn (mut c AgentContextCompactor) compact_messages(mut msgs []ImageAgentMessage, sys_prompt_tokens int, current_turn int) AgentCompactionOutcome {
	return c.compact_messages_with_offload(mut msgs, sys_prompt_tokens, current_turn, '', '')
}

pub fn (mut c AgentContextCompactor) compact_messages_with_offload(mut msgs []ImageAgentMessage, sys_prompt_tokens int, current_turn int, offload_dir string, sys_prompt string) AgentCompactionOutcome {
	// Normalize role:"tool" embedded images into atomic label+media pairs,
	// and offload oversized tool payloads when offload_dir is configured.
	mut has_tool_media := false
	mut has_huge_tool := false
	for m in msgs {
		if m.role == 'tool' {
			if m.images.len > 0 {
				has_tool_media = true
			}
			if offload_dir.len > 0 && m.content.len > agent_blob_offload_threshold_bytes {
				has_huge_tool = true
			}
		}
	}
	if has_tool_media || has_huge_tool {
		mut normalized := []ImageAgentMessage{cap: msgs.len}
		for m in msgs {
			if m.role == 'tool' {
				mut eff := m
				if offload_dir.len > 0 && eff.content.len > agent_blob_offload_threshold_bytes {
					stub := offload_oversized_tool_blob(offload_dir, eff.tool_call_id,
						eff.content) or {
						eprintln('[image-agent] warn=blob_offload_failed tool_call_id=${infra.sanitize_agent_error_detail(eff.tool_call_id, 'tool')} err=${err}')
						eff.content
					}
					eff = ImageAgentMessage{
						role:         eff.role
						tool_call_id: eff.tool_call_id
						content:      stub
						images:       eff.images
					}
				}
				if eff.images.len > 0 {
					text_only, media_msgs := split_tool_images_atomic_with_hook(eff, c.split_tool_media_fn)
					normalized << text_only
					for mm in media_msgs {
						normalized << mm
					}
				} else {
					normalized << eff
				}
			} else {
				normalized << m
			}
		}
		msgs = normalized.clone()
	}
	superseded := supersede_stale_canvas_snapshots(mut msgs)
	if superseded > 0 {
		c.elisions_run += superseded
	}
	mut tool_names := map[string]string{}
	for m in msgs {
		if m.role == 'assistant' {
			for tc in m.tool_calls {
				if tc.id.len > 0 && tc.name.len > 0 {
					tool_names[tc.id] = tc.name
				}
			}
		}
	}
	batched_elided := elide_tool_results_batched(mut msgs, tool_names)
	if batched_elided > 0 {
		c.elisions_run += batched_elided
	}
	capped := cap_transcript_anti_bloat(mut msgs, agent_max_transcript_messages)
	if capped > 0 {
		c.elisions_run += capped
	}
	prefix_hash := compute_volatile_free_prefix_hash(sys_prompt, msgs)
	threshold := c.effective_threshold_tokens()
	tokens_before := sys_prompt_tokens + estimate_messages_tokens(msgs)
	if tokens_before <= threshold / 2 {
		return AgentCompactionOutcome{
			stage_applied: 0
			tokens_before: tokens_before
			tokens_after:  tokens_before
			prefix_hash:   prefix_hash
		}
	}
	// Stage 1: Elision of older large tool results (> 1500 chars), keeping the newest 2 tool results intact.
	mut tool_indices := []int{}
	for i, m in msgs {
		if m.role == 'tool' && m.content.len > 1500 {
			tool_indices << i
		}
	}
	mut stage_applied := 0
	if tool_indices.len > 2 {
		elide_end := tool_indices.len - 2
		mut elided_stage1 := 0
		for idx_pos := 0; idx_pos < elide_end; idx_pos++ {
			mi := tool_indices[idx_pos]
			tname := tool_names[msgs[mi].tool_call_id] or { '' }
			if is_unmaskable_agent_tool(tname) {
				continue
			}
			msgs[mi] = ImageAgentMessage{
				role:         msgs[mi].role
				tool_call_id: msgs[mi].tool_call_id
				content:      cut_agent_text_preserving_boundary(msgs[mi].content, 512,
					'[elided older tool payload]')
			}
			elided_stage1++
		}
		if elided_stage1 > 0 {
			c.elisions_run++
			stage_applied = 1
		}
	}
	mut tokens_now := sys_prompt_tokens + estimate_messages_tokens(msgs)
	if tokens_now <= threshold {
		return AgentCompactionOutcome{
			stage_applied: stage_applied
			tokens_before: tokens_before
			tokens_after:  tokens_now
			prefix_hash:   prefix_hash
		}
	}
	// Stage 2: Compaction with deterministic Action Ledger, respecting 2-turn cooldown.
	if current_turn < c.cooldown_until_turn {
		return AgentCompactionOutcome{
			stage_applied:   stage_applied
			tokens_before:   tokens_before
			tokens_after:    tokens_now
			prefix_hash:     prefix_hash
			cooldown_active: true
		}
	}
	ledger_budget_chars := if c.context_window > 0 { (c.context_window * 4) / 10 } else { 4096 }
	ledger_text := c.render_and_merge_action_ledger(ledger_budget_chars)
	// Keep first user anchor + recent ~30% of window (atomic tool-call boundaries) + all real user messages.
	recent_budget := int(math.max(2048.0, f64(c.context_window) * 0.30))
	mut cut_idx := msgs.len
	mut acc := 0
	for i := msgs.len - 1; i >= 1; i-- {
		acc += estimate_agent_text_tokens(msgs[i].content) + 16
		if acc >= recent_budget && msgs[i].role != 'tool' {
			cut_idx = i
			break
		}
	}
	if cut_idx > 1 && cut_idx < msgs.len {
		// Never split an assistant(tool_calls) from its following tool messages.
		for cut_idx < msgs.len && msgs[cut_idx].role == 'tool' {
			cut_idx++
		}
		mut compacted := []ImageAgentMessage{}
		compacted << msgs[0]
		if ledger_text.len > 0 {
			compacted << ImageAgentMessage{
				role:    'user'
				content: 'Compacted earlier turns (code-generated ledger; verify current pixels before trusting prior text):\n${ledger_text}'
			}
		}
		// Preserve all real user text messages from the evicted middle.
		for i := 1; i < cut_idx; i++ {
			if msgs[i].role == 'user' && !is_synthetic_vision_message(msgs[i].content)
				&& !msgs[i].content.starts_with('<canvas-state') {
				compacted << ImageAgentMessage{
					role:    'user'
					content: msgs[i].content
				}
			}
		}
		compacted << msgs[cut_idx..]
		rescue_evicted_agent_images(msgs, cut_idx, mut compacted)
		msgs = merge_adjacent_agent_user_messages(compacted)
		c.compactions_run++
		c.cooldown_until_turn = current_turn + agent_compaction_cooldown_turns
		stage_applied = 2
	}
	tokens_now = sys_prompt_tokens + estimate_messages_tokens(msgs)
	if tokens_now <= threshold {
		return AgentCompactionOutcome{
			stage_applied:   stage_applied
			tokens_before:   tokens_before
			tokens_after:    tokens_now
			ledger_rendered: ledger_text
			prefix_hash:     prefix_hash
		}
	}
	// Stage 3: Shorten recent window to <= 6 messages & truncate remaining tool results to 2000 chars.
	if msgs.len > agent_shorten_max_recent_msgs + 1 {
		mut tail_start := msgs.len - agent_shorten_max_recent_msgs
		for tail_start < msgs.len && msgs[tail_start].role == 'tool' {
			tail_start++
		}
		mut shortened := []ImageAgentMessage{}
		shortened << msgs[0]
		if ledger_text.len > 0 {
			shortened << ImageAgentMessage{
				role:    'user'
				content: ledger_text
			}
		}
		if tail_start < msgs.len {
			shortened << msgs[tail_start..]
		}
		rescue_evicted_agent_images(msgs, tail_start, mut shortened)
		msgs = merge_adjacent_agent_user_messages(shortened)
	}
	for i := 0; i < msgs.len; i++ {
		if msgs[i].role == 'tool' && msgs[i].content.len > agent_shorten_tool_result_chars {
			msgs[i] = ImageAgentMessage{
				role:         msgs[i].role
				tool_call_id: msgs[i].tool_call_id
				content:      cut_agent_text_preserving_boundary(msgs[i].content,
					agent_shorten_tool_result_chars, '[truncated tool result]')
			}
		}
	}
	tokens_now = sys_prompt_tokens + estimate_messages_tokens(msgs)
	c.cooldown_until_turn = current_turn + agent_compaction_cooldown_turns
	return AgentCompactionOutcome{
		stage_applied:   3
		tokens_before:   tokens_before
		tokens_after:    tokens_now
		ledger_rendered: ledger_text
		prefix_hash:     prefix_hash
	}
}

struct AgentExchangeRange {
	start int
	end   int // exclusive
}

fn format_agent_omission_note(omitted_exchanges int, omitted_msgs int) string {
	return '[omitted ${omitted_exchanges} earlier exchange(s) (${omitted_msgs} message(s)) to fit budget]'
}

fn group_atomic_exchanges(msgs []ImageAgentMessage, start_idx int) []AgentExchangeRange {
	mut ranges := []AgentExchangeRange{}
	mut i := start_idx
	for i < msgs.len {
		mut j := i + 1
		for j < msgs.len {
			prev := msgs[j - 1]
			cur := msgs[j]
			if !is_atomic_continuation_pair(&prev, &cur) {
				break
			}
			j++
		}
		ranges << AgentExchangeRange{
			start: i
			end:   j
		}
		i = j
	}
	return ranges
}

// drop_exchanges_atomic_with_omission_reserve reserves worst-case omission-note tokens
// before greedily keeping the newest atomic exchanges, rescues ORIGINAL and pinned:true
// images onto the anchor, and re-verifies the actual merged transcript against target_tokens.
fn drop_exchanges_atomic_with_omission_reserve(mut msgs []ImageAgentMessage, sys_prompt_tokens int, target_tokens int) int {
	if msgs.len <= 1 || target_tokens <= 0 {
		return 0
	}
	if sys_prompt_tokens + estimate_messages_tokens(msgs) <= target_tokens {
		return 0
	}
	// Never split msgs[0] (e.g., assistant(tool_calls) or Image N label) from its continuation.
	mut start_idx := 1
	for start_idx < msgs.len {
		prev := msgs[start_idx - 1]
		cur := msgs[start_idx]
		if !is_atomic_continuation_pair(&prev, &cur) {
			break
		}
		start_idx++
	}
	if start_idx >= msgs.len {
		return 0
	}
	exchanges := group_atomic_exchanges(msgs, start_idx)
	if exchanges.len == 0 {
		return 0
	}
	anchor_tokens := estimate_messages_tokens(msgs[..start_idx])
	worst_note := format_agent_omission_note(exchanges.len, msgs.len - start_idx)
	// +4 tokens cover merge separator newlines across up to two user-message merges.
	worst_note_tokens := estimate_agent_text_tokens(worst_note) + 4
	available_for_tail := target_tokens - sys_prompt_tokens - anchor_tokens - worst_note_tokens
	mut keep_from_ex := exchanges.len
	mut tail_tokens := 0
	if available_for_tail >= 0 {
		for ei := exchanges.len - 1; ei >= 0; ei-- {
			ex := exchanges[ei]
			ex_toks := estimate_messages_tokens(msgs[ex.start..ex.end])
			if tail_tokens + ex_toks <= available_for_tail {
				tail_tokens += ex_toks
				keep_from_ex = ei
			} else {
				break
			}
		}
	}
	if keep_from_ex == 0 {
		return 0
	}
	for {
		dropped_ex := keep_from_ex
		dropped_msgs := exchanges[keep_from_ex - 1].end - start_idx
		tail_start := if keep_from_ex < exchanges.len {
			exchanges[keep_from_ex].start
		} else {
			msgs.len
		}
		note := format_agent_omission_note(dropped_ex, dropped_msgs)
		mut with_note := []ImageAgentMessage{}
		with_note << msgs[..start_idx]
		with_note << ImageAgentMessage{
			role:    'user'
			content: note
		}
		if tail_start < msgs.len {
			with_note << msgs[tail_start..]
		}
		rescue_evicted_agent_images(msgs, tail_start, mut with_note)
		merged_with_note := merge_adjacent_agent_user_messages(with_note)
		if sys_prompt_tokens + estimate_messages_tokens(merged_with_note) <= target_tokens {
			msgs = merged_with_note.clone()
			return dropped_ex
		}
		if keep_from_ex < exchanges.len {
			keep_from_ex++
			continue
		}
		// All droppable exchanges are gone; omit the note and do not rescue unpinned LATEST media.
		mut no_note := []ImageAgentMessage{}
		no_note << msgs[..start_idx]
		rescue_evicted_agent_images_ex(msgs, tail_start, false, mut no_note)
		msgs = merge_adjacent_agent_user_messages(no_note)
		return dropped_ex
	}
	return 0
}

// strip_media_for_payload_overflow removes embedded image payloads without shrinking
// context_window or burning overflow_stage. When preserve_anchor_and_pinned is true,
// the single preferred ORIGINAL/Current canvas anchor (or first unpinned image in msgs[0])
// and all pinned:true references are retained.
fn strip_media_for_payload_overflow(mut msgs []ImageAgentMessage, preserve_anchor_and_pinned bool) int {
	mut pref_msg := -1
	mut pref_img := -1
	if preserve_anchor_and_pinned {
		for mi, m in msgs {
			for ii, img in m.images {
				if img.b64.len == 0 || img.pinned {
					continue
				}
				lbl := img.label.trim_space()
				if lbl.starts_with('ORIGINAL') || lbl.starts_with('Current canvas') {
					pref_msg = mi
					pref_img = ii
					break
				}
			}
			if pref_msg >= 0 {
				break
			}
		}
		if pref_msg < 0 && msgs.len > 0 {
			for ii, img in msgs[0].images {
				if img.b64.len > 0 && !img.pinned {
					pref_msg = 0
					pref_img = ii
					break
				}
			}
		}
	}
	mut stripped := 0
	for i := 0; i < msgs.len; i++ {
		if msgs[i].images.len == 0 {
			continue
		}
		mut kept_imgs := []ImageAgentAttachment{}
		mut removed_here := 0
		for ii, img in msgs[i].images {
			if img.b64.len == 0 {
				continue
			}
			keep_img := preserve_anchor_and_pinned
				&& (img.pinned || (i == pref_msg && ii == pref_img))
			if keep_img {
				kept_imgs << img
			} else {
				removed_here++
			}
		}
		if removed_here > 0 {
			stripped += removed_here
			note := '[omitted ${removed_here} media attachment(s) for payload size]'
			new_content := if msgs[i].content.trim_space().len > 0 {
				'${msgs[i].content}\n${note}'
			} else {
				note
			}
			msgs[i] = ImageAgentMessage{
				role:         msgs[i].role
				tool_call_id: msgs[i].tool_call_id
				content:      new_content
				reasoning:    msgs[i].reasoning
				tool_calls:   msgs[i].tool_calls
				images:       kept_imgs
			}
		}
	}
	return stripped
}

// Stage 4: Dynamic overflow / silent-truncation recovery.
pub fn (mut c AgentContextCompactor) recover_from_overflow(mut msgs []ImageAgentMessage, sys_prompt_tokens int, current_turn int, stated_limit int) AgentCompactionOutcome {
	return c.recover_from_overflow_class(mut msgs, sys_prompt_tokens, current_turn, stated_limit,
		false)
}

// Two-class overflow ladder:
// Class 1 (is_payload_too_large=true, e.g. HTTP 413): strip media first without burning
// overflow_stage or shrinking context_window.
// Class 2 (context-window overflow): shrink context_window, increment overflow_stage,
// compact, and enforce atomic exchange drop with worst-case omission-note reservation.
pub fn (mut c AgentContextCompactor) recover_from_overflow_class(mut msgs []ImageAgentMessage, sys_prompt_tokens int, current_turn int, stated_limit int, is_payload_too_large bool) AgentCompactionOutcome {
	est := sys_prompt_tokens + estimate_messages_tokens(msgs)
	if is_payload_too_large {
		mut stripped := strip_media_for_payload_overflow(mut msgs, true)
		if stripped == 0 {
			stripped = strip_media_for_payload_overflow(mut msgs, false)
		}
		if stripped > 0 {
			return AgentCompactionOutcome{
				stage_applied: 4
				tokens_before: est
				tokens_after:  sys_prompt_tokens + estimate_messages_tokens(msgs)
				should_stop:   false
			}
		}
	}
	if stated_limit > 0 && stated_limit < c.context_window {
		c.context_window = stated_limit
	} else {
		shrunk := int(math.floor(f64(est) * 0.90))
		if shrunk > 2048 {
			c.context_window = int(math.min(f64(c.context_window), f64(shrunk)))
		}
	}
	c.overflow_stage++
	if c.overflow_stage >= 3 {
		return AgentCompactionOutcome{
			stage_applied: 4
			tokens_before: est
			tokens_after:  est
			should_stop:   true
		}
	}
	// Bypass cooldown during emergency overflow recovery.
	c.cooldown_until_turn = 0
	res := c.compact_messages(mut msgs, sys_prompt_tokens, current_turn)
	eff_target := c.effective_threshold_tokens()
	target := if stated_limit > 0 && stated_limit < eff_target { stated_limit } else { eff_target }
	if sys_prompt_tokens + estimate_messages_tokens(msgs) > target {
		_ = drop_exchanges_atomic_with_omission_reserve(mut msgs, sys_prompt_tokens, target)
	}
	return AgentCompactionOutcome{
		stage_applied:   if res.stage_applied > 0 { res.stage_applied } else { 4 }
		tokens_before:   est
		tokens_after:    sys_prompt_tokens + estimate_messages_tokens(msgs)
		ledger_rendered: res.ledger_rendered
		should_stop:     false
	}
}

pub const image_agent_max_kept_vision_frames = 6
pub const image_agent_grounding_every_edits = 6
pub const image_agent_grounding_every_turns = 12

pub fn build_agent_system_prompt_ex(s &ImageAgentSession, enable_web_search bool, enable_web_fetch bool) string {
	active_arch := if s.compactor.lookup_model_arch_fn != unsafe { nil } {
		s.compactor.lookup_model_arch_fn(s.active_model)
	} else {
		''
	}
	arch_guidance := prompt_assist.prompt_assist_arch_guidance(active_arch)
	mut model_defaults_note := ''
	if s.active_model.trim_space().len > 0 {
		defs := core.recommended_image_defaults(s.active_model, active_arch)
		model_defaults_note = ' Active model defaults: steps=${defs.steps}, cfg_scale=${defs.cfg_scale:.1f}, sampler=${defs.sampler.str()}, scheduler=${defs.scheduler.str()}, is_distilled=${defs.is_distilled}, native_base_px=${defs.native_base_px}, max_recommended_px=${defs.max_recommended_px}. ' +
			'run_diffusion_edit defaults to current canvas dimensions unless width/height are passed (snapped to model stride and capped at max_recommended_px). ' +
			'Omit steps/cfg_scale in run_diffusion_edit to use these defaults; distilled/turbo/hyper models are calibrated for ~${defs.steps} steps and low CFG (${defs.cfg_scale:.1f}) and degrade/slow sharply at 20-60 steps.'
	}
	mut orig_goal_note := ''
	orig_goal_clean := infra.sanitize_agent_history_text(s.original_goal, 600)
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
	mut avail_tools := 'list_assets, inspect_layer_stack, analyze_image_region, run_deterministic_ops, run_selection_mask, run_layer_ops, run_preprocessor_preview, run_diffusion_edit, run_upscale_detail, control_studio, inspect_result, ask_user, list_skills, read_skill, save_skill, delete_skill, batch'
	if enable_web_search {
		avail_tools += ', web_search'
	}
	if enable_web_fetch {
		avail_tools += ', web_fetch'
	}
	return 'You are an expert interactive image editing agent with full tool control over the image studio. ' +
		'Available tools: ${avail_tools}. ' +
		'${agent_skills_prompt_summary_base(s.client_skills_json)} ' +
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

pub fn agent_grounding_required(s &ImageAgentSession) bool {
	if s.edits_since_inspect <= 0 {
		return false
	}
	edits_thr, turns_thr := resolve_agent_grounding_thresholds(s)
	return s.edits_since_inspect >= edits_thr || s.turns_since_inspect >= turns_thr
}

pub fn agent_grounding_block_outcome(s &ImageAgentSession) ImageAgentToolOutcome {
	edits_thr, turns_thr := resolve_agent_grounding_thresholds(s)
	msg := 'Grounding checkpoint: call inspect_result (omit layer_id to inspect the latest staged output) to compare the current output against the original reference and user goal, then continue working toward the original goal (do not stop or treat this as a fatal error).'
	return ImageAgentToolOutcome{
		ok:          false
		error_code:  'grounding_required'
		result_json: '{"ok":false,"error_code":"grounding_required","edits_since_inspect":${s.edits_since_inspect},"turns_since_inspect":${s.turns_since_inspect},"grounding_every_edits":${edits_thr},"grounding_every_turns":${turns_thr},"next_action":"inspect_result","message":${wire.jstr(msg)}}'
		summary:     msg
	}
}

pub fn latest_agent_user_message_text_locked(s &ImageAgentSession) string {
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

pub fn latest_agent_user_goal_locked(s &ImageAgentSession) string {
	latest := latest_agent_user_message_text_locked(s)
	if latest.len > 0 {
		return infra.sanitize_agent_history_text(latest, 200)
	}
	return infra.sanitize_agent_history_text(s.original_goal, 200)
}

pub fn build_inspect_visual_attachments(s &ImageAgentSession, outcome &ImageAgentToolOutcome) ([]ImageAgentAttachment, string) {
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
