// Context hygiene helpers for image-agent sessions:
//   - Atomic media+label range preservation & role:"tool" image splitting
//   - Superseded full-canvas snapshot pruning
//   - Safe session blob offload (O_NOFOLLOW | O_CLOEXEC, 0o600, unique tmp)
//   - Batched tool-result elision (50k/30k thresholds + unmaskable allowlist)
//   - Volatile-free prefix hash, generation-checked splice & transcript cap
module critic

import server.infra
import server.wire
import contracts
import crypto.sha256
import os
import sys
import time

const agent_elision_trigger_bytes = 50_000
const agent_elision_target_bytes = 30_000
pub const agent_blob_offload_threshold_bytes = 65_536
const agent_max_transcript_messages = 128

fn is_unmaskable_agent_tool(tool_name string) bool {
	return match tool_name.trim_space().to_lower() {
		'commit_layers', 'save_image', 'inspect_canvas', 'get_layer_stack', 'verify_edit' { true }
		else { false }
	}
}

fn is_canvas_snapshot_message(m &ImageAgentMessage) bool {
	if m.role != 'user' {
		return false
	}
	return m.content.starts_with('[canvas-state]') || m.content.starts_with('LIVE LAYER STACK:')
}

// supersede_stale_canvas_snapshots drops older full-canvas snapshot headers
// whenever a newer full-canvas snapshot exists later in the message list.
pub fn supersede_stale_canvas_snapshots(mut msgs []ImageAgentMessage) int {
	mut newest_snap := -1
	for i := msgs.len - 1; i >= 0; i-- {
		mi := msgs[i]
		if is_canvas_snapshot_message(&mi) && mi.images.len == 0 {
			newest_snap = i
			break
		}
	}
	if newest_snap <= 0 {
		return 0
	}
	mut kept := []ImageAgentMessage{cap: msgs.len}
	mut dropped := 0
	for i, m in msgs {
		if i < newest_snap && is_canvas_snapshot_message(&m) && m.images.len == 0 {
			dropped++
			continue
		}
		kept << m
	}
	if dropped > 0 {
		msgs = kept.clone()
	}
	return dropped
}

// split_tool_images_atomic extracts media attachments from a role:"tool"
// message into paired user messages so inline "Image N" labels stay atomic
// with their image blocks across compaction boundaries. Remote URL attachments
// are routed through the injected split_fn (fail-closed when nil).
pub fn split_tool_images_atomic_with_hook(msg ImageAgentMessage, split_fn fn (string, string, []string, int) !contracts.SyntheticMediaSplit) (ImageAgentMessage, []ImageAgentMessage) {
	norm_role := msg.role.trim_space().to_lower()
	if norm_role != 'tool' || msg.images.len == 0 {
		return msg, []ImageAgentMessage{}
	}
	mut remote_urls := []string{}
	mut is_remote := []bool{cap: msg.images.len}
	for img in msg.images {
		t := img.b64.trim_space()
		rem := t.contains('://')
		is_remote << rem
		if rem {
			remote_urls << t
		}
	}
	mut allow_remote := remote_urls.len > 0
	split := if !allow_remote {
		contracts.SyntheticMediaSplit{
			tool_text: msg.content
		}
	} else if split_fn == unsafe { nil } {
		eprintln('[image-agent] warn=tool_remote_media_rejected code=split_hook_unwired')
		allow_remote = false
		contracts.SyntheticMediaSplit{
			tool_text: msg.content
		}
	} else {
		split_fn(norm_role, msg.content, remote_urls, contracts.max_http_image_bytes) or {
			eprintln('[image-agent] warn=tool_remote_media_rejected code=invalid_remote_media')
			allow_remote = false
			contracts.SyntheticMediaSplit{
				tool_text: msg.content
			}
		}
	}
	user_role := if split.user_attachment_role.len > 0 {
		split.user_attachment_role
	} else {
		'user'
	}
	text_only := ImageAgentMessage{
		role:         norm_role
		tool_call_id: msg.tool_call_id
		content:      split.tool_text
	}
	mut media_msgs := []ImageAgentMessage{cap: msg.images.len}
	mut remote_idx := 0
	mut label_idx := 1
	for i, img in msg.images {
		if is_remote[i] {
			if !allow_remote || remote_idx >= split.attachment_urls.len {
				continue
			}
			clean_url := split.attachment_urls[remote_idx]
			remote_idx++
			media_msgs << ImageAgentMessage{
				role:    user_role
				content: 'Image ${label_idx} (from tool ${msg.tool_call_id})'
				images:  [
					ImageAgentAttachment{
						b64:    clean_url
						label:  img.label
						pinned: img.pinned
					},
				]
			}
			label_idx++
			continue
		}
		media_msgs << ImageAgentMessage{
			role:    user_role
			content: 'Image ${label_idx} (from tool ${msg.tool_call_id})'
			images:  [img]
		}
		label_idx++
	}
	if allow_remote && split.synthetic_user_split && split.attachment_bytes_charged > 0 {
		eprintln('[image-agent] tool_media_split count=${split.attachment_urls.len} charged_bytes=${split.attachment_bytes_charged}')
	}
	return text_only, media_msgs
}

fn is_atomic_continuation_pair(prev &ImageAgentMessage, cur &ImageAgentMessage) bool {
	return cur.role == 'tool'
		|| (cur.images.len > 0 && prev.role == 'user' && prev.content.starts_with('Image '))
}

// clamp_cut_to_atomic_media_boundary walks cut_idx backward so a compaction cut
// never splits an inline "Image N" label from its image-bearing message or
// cuts inside a contiguous role:"tool" reply block.
pub fn clamp_cut_to_atomic_media_boundary(msgs []ImageAgentMessage, cut_idx int) int {
	if cut_idx <= 1 || cut_idx >= msgs.len {
		return if cut_idx < 1 && msgs.len > 1 { 1 } else { cut_idx }
	}
	mut idx := cut_idx
	for idx > 1 {
		prev := msgs[idx - 1]
		cur := msgs[idx]
		if is_atomic_continuation_pair(&prev, &cur) {
			idx--
			continue
		}
		break
	}
	return idx
}

// offload_oversized_tool_blob writes an oversized tool payload safely to
// session_dir using O_WRONLY|O_CREAT|O_EXCL|O_NOFOLLOW|O_CLOEXEC (mode 0o600)
// and atomic rename after fsync, returning a compact SHA-256 reference stub.
pub fn offload_oversized_tool_blob(session_dir string, tool_call_id string, payload string) !string {
	if session_dir.trim_space().len == 0 {
		return error('blob_offload_missing_dir')
	}
	if payload.len <= agent_blob_offload_threshold_bytes {
		return payload
	}
	if os.is_link(session_dir) {
		return error('blob_offload_symlink_refused')
	}
	os.mkdir_all(session_dir) or { return error('blob_offload_mkdir_failed') }
	digest := sha256.hexhash(payload)
	final_path := os.join_path(session_dir, '${digest}.blob')
	if os.is_link(final_path) {
		return error('blob_offload_symlink_refused')
	}
	if !os.exists(final_path) {
		tmp_path := os.join_path(session_dir, '.tmp.${os.getpid()}.${time.sys_mono_now()}.${digest[..8]}')
		flags := sys.o_wronly | sys.o_creat | sys.o_excl | sys.o_nofollow | sys.o_cloexec
		fd := sys.open_mode(tmp_path, flags, u32(0o600))
		if fd < 0 {
			return error('blob_offload_open_failed')
		}
		mut written := 0
		raw := payload.bytes()
		for written < raw.len {
			n := sys.write(fd, unsafe { voidptr(&raw[written]) }, u64(raw.len - written))
			if n < 0 {
				if sys.last_errno() == sys.eintr {
					continue
				}
				_ = sys.close(fd)
				os.rm(tmp_path) or {
					eprintln('[image-agent] warn=blob_offload_tmp_cleanup_failed')
				}
				return error('blob_offload_write_failed')
			}
			if n == 0 {
				_ = sys.close(fd)
				os.rm(tmp_path) or {
					eprintln('[image-agent] warn=blob_offload_tmp_cleanup_failed')
				}
				return error('blob_offload_write_failed')
			}
			written += int(n)
		}
		if sys.fsync(fd) != 0 {
			_ = sys.close(fd)
			os.rm(tmp_path) or {
				eprintln('[image-agent] warn=blob_offload_tmp_cleanup_failed')
			}
			return error('blob_offload_fsync_failed')
		}
		if sys.close(fd) != 0 {
			os.rm(tmp_path) or {
				eprintln('[image-agent] warn=blob_offload_tmp_cleanup_failed')
			}
			return error('blob_offload_close_failed')
		}
		os.mv(tmp_path, final_path) or {
			os.rm(tmp_path) or {
				eprintln('[image-agent] warn=blob_offload_tmp_cleanup_failed')
			}
			return error('blob_offload_rename_failed')
		}
		dir_flags := sys.o_rdonly | sys.o_directory | sys.o_nofollow | sys.o_cloexec
		dir_fd := sys.open(session_dir, dir_flags)
		if dir_fd < 0 {
			return error('blob_offload_dir_open_failed')
		}
		dir_sync_rc := sys.fsync(dir_fd)
		dir_close_rc := sys.close(dir_fd)
		if dir_sync_rc != 0 {
			return error('blob_offload_dir_fsync_failed')
		}
		if dir_close_rc != 0 {
			return error('blob_offload_dir_close_failed')
		}
	}
	safe_id := infra.sanitize_agent_error_detail(tool_call_id, 'tool')
	return '{"offloaded_blob_sha256":${wire.jstr(digest)},"tool_call_id":${wire.jstr(safe_id)},"bytes":${payload.len}}'
}

// elide_tool_results_batched elides oldest maskable role:"tool" payloads in
// batch once total tool bytes exceed 50k until total drops <= 30k, never
// touching unmaskable tools or the newest 2 tool replies.
pub fn elide_tool_results_batched(mut msgs []ImageAgentMessage, tool_names map[string]string) int {
	mut total_tool_bytes := 0
	mut tool_indices := []int{}
	for i, m in msgs {
		if m.role == 'tool' {
			total_tool_bytes += m.content.len
			tool_indices << i
		}
	}
	if total_tool_bytes <= agent_elision_trigger_bytes || tool_indices.len <= 2 {
		return 0
	}
	mut elided := 0
	elide_end := tool_indices.len - 2
	for pos := 0; pos < elide_end && total_tool_bytes > agent_elision_target_bytes; pos++ {
		mi := tool_indices[pos]
		tname := tool_names[msgs[mi].tool_call_id] or { '' }
		if is_unmaskable_agent_tool(tname) || msgs[mi].content.len <= 512 {
			continue
		}
		before_len := msgs[mi].content.len
		new_content := cut_agent_text_preserving_boundary(msgs[mi].content, 512,
			'[batched elision]')
		msgs[mi] = ImageAgentMessage{
			role:         msgs[mi].role
			tool_call_id: msgs[mi].tool_call_id
			content:      new_content
		}
		total_tool_bytes -= (before_len - new_content.len)
		elided++
	}
	return elided
}

fn hash_frame(tag string, val string) string {
	return '${tag}:${val.len}:${val}\x1f'
}

// compute_volatile_free_prefix_hash computes a SHA-256 digest over the
// immutable system prompt and stable prefix content (including image digests,
// labels, pinned flags, tool_call_id, and tool_calls with length-prefixed
// framing), excluding volatile headers (timestamps, nonces, turn counters) so
// prompt-prefix caches hit without colliding across distinct messages or media.
pub fn compute_volatile_free_prefix_hash(system_prompt string, msgs []ImageAgentMessage) string {
	mut buf := []string{cap: msgs.len + 1}
	buf << hash_frame('sys', system_prompt)
	for m in msgs {
		if is_canvas_snapshot_message(&m) && m.images.len == 0 {
			continue
		}
		mut clean_lines := []string{}
		for ln in m.content.split_into_lines() {
			t := ln.trim_space().to_lower()
			if t.starts_with('ts=') || t.starts_with('nonce=') || t.starts_with('timestamp:')
				|| t.starts_with('turn=') {
				continue
			}
			clean_lines << ln
		}
		mut mrec := []string{cap: 5 + m.tool_calls.len * 3 + m.images.len * 3}
		mrec << hash_frame('role', m.role)
		mrec << hash_frame('tcid', m.tool_call_id)
		mrec << hash_frame('text', clean_lines.join('\n'))
		mrec << hash_frame('ntc', '${m.tool_calls.len}')
		for tc in m.tool_calls {
			mrec << hash_frame('tid', tc.id)
			mrec << hash_frame('tnm', tc.name)
			mrec << hash_frame('targ', tc.arguments)
		}
		mrec << hash_frame('nimg', '${m.images.len}')
		for img in m.images {
			mrec << hash_frame('imgd', sha256.hexhash(img.b64))
			mrec << hash_frame('imgl', img.label)
			mrec << hash_frame('imgp', if img.pinned { '1' } else { '0' })
		}
		buf << hash_frame('msg', mrec.join(''))
	}
	return sha256.hexhash(buf.join(''))
}

// apply_generation_checked_splice commits a compaction splice only when
// current_gen still matches expected_gen, preventing stale concurrent splices.
pub fn apply_generation_checked_splice(mut msgs []ImageAgentMessage, expected_gen u64, mut current_gen &u64, new_msgs []ImageAgentMessage) bool {
	if unsafe { *current_gen } != expected_gen {
		return false
	}
	msgs = new_msgs.clone()
	unsafe {
		*current_gen = *current_gen + 1
	}
	return true
}

// cap_transcript_anti_bloat trims oldest middle messages past max_msgs while
// keeping the first anchor message and clamping cuts to atomic media/tool spans.
pub fn cap_transcript_anti_bloat(mut msgs []ImageAgentMessage, max_msgs int) int {
	limit := if max_msgs >= 4 { max_msgs } else { agent_max_transcript_messages }
	if msgs.len <= limit {
		return 0
	}
	raw_cut := msgs.len - (limit - 1)
	cut := clamp_cut_to_atomic_media_boundary(msgs, raw_cut)
	if cut <= 1 || cut >= msgs.len {
		return 0
	}
	mut capped := []ImageAgentMessage{cap: 1 + (msgs.len - cut)}
	capped << msgs[0]
	for i := cut; i < msgs.len; i++ {
		capped << msgs[i]
	}
	removed := msgs.len - capped.len
	msgs = capped.clone()
	return removed
}
