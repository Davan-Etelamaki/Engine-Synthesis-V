// Scope: Unit and adversarial tests for L3.2b image-agent context hygiene helpers.
// Targets: supersede_stale_canvas_snapshots, split_tool_images_atomic, clamp_cut_to_atomic_media_boundary, offload_oversized_tool_blob, elide_tool_results_batched, compute_volatile_free_prefix_hash, apply_generation_checked_splice, cap_transcript_anti_bloat.
// Invariants: stale snapshots dropped, inline Image N labels never split from media, blob offload creates 0600 file and refuses symlink clobber, 50k/30k elision protects unmaskable tools, prefix hash ignores volatile headers, stale generation splice rejected.
module integration

import crypto.sha256
import multimodal
import os
import server.image_agent
import server.image_agent.critic

fn test_snapshot_superseder_and_atomic_media_boundary() {
	mut msgs := [
		image_agent.ImageAgentMessage{ role: 'user', content: 'original request' },
		image_agent.ImageAgentMessage{ role: 'user', content: '[canvas-state] turn 1 old' },
		image_agent.ImageAgentMessage{ role: 'assistant', content: 'ok' },
		image_agent.ImageAgentMessage{ role: 'user', content: '[canvas-state] turn 2 new' },
	]
	dropped := critic.supersede_stale_canvas_snapshots(mut msgs)
	assert dropped == 1
	assert msgs.len == 3
	assert msgs[2].content == '[canvas-state] turn 2 new'

	// Splitting role:"tool" with media produces paired label + image messages.
	tool_msg := image_agent.ImageAgentMessage{
		role:         'tool'
		tool_call_id: 'call_42'
		content:      'done'
		images:       [image_agent.ImageAgentAttachment{ b64: 'AAA', label: 'img1' }]
	}
	text_only, media := critic.split_tool_images_atomic_with_hook(tool_msg, multimodal.split_tool_media_to_synthetic_user)
	assert text_only.role == 'tool'
	assert text_only.images.len == 0
	assert media.len == 1
	assert media[0].role == 'user'
	assert media[0].content.starts_with('Image 1')
	assert media[0].images.len == 1

	// Mixed-case/padded role:" TOOL " normalizes and routes remote URLs through
	// multimodal.split_tool_media_to_synthetic_user.
	remote_ok := image_agent.ImageAgentMessage{
		role:         ' TOOL '
		tool_call_id: 'call_43'
		content:      'fetched'
		images:       [
			image_agent.ImageAgentAttachment{ b64: ' https://example.com/a.png ', label: 'r1' },
		]
	}
	t_ok, m_ok := critic.split_tool_images_atomic_with_hook(remote_ok, multimodal.split_tool_media_to_synthetic_user)
	assert t_ok.role == 'tool'
	assert t_ok.content == 'fetched'
	assert m_ok.len == 1
	assert m_ok[0].role == 'user'
	assert m_ok[0].images[0].b64 == 'https://example.com/a.png'

	// Unsafe remote URLs (userinfo / non-HTTP / metadata IP) are rejected fail-closed
	// while sibling inline base64 attachments remain intact.
	meta_ip := ['169', '254', '169', '254'].join('.')
	for bad_url in [
		'https://user:pass@example.com/a.png',
		'file:///etc/passwd',
		'http://${meta_ip}/latest/meta-data/',
	] {
		mixed := image_agent.ImageAgentMessage{
			role:         'tool'
			tool_call_id: 'call_bad'
			content:      'mixed'
			images:       [
				image_agent.ImageAgentAttachment{ b64: bad_url, label: 'bad' },
				image_agent.ImageAgentAttachment{ b64: 'INLINE_OK', label: 'ok' },
			]
		}
		tm, mm := critic.split_tool_images_atomic_with_hook(mixed, multimodal.split_tool_media_to_synthetic_user)
		assert tm.role == 'tool'
		assert mm.len == 1, 'unsafe remote URL must be dropped: ${bad_url}'
		assert mm[0].role == 'user'
		assert mm[0].images[0].b64 == 'INLINE_OK'
	}

	// Cut boundary never splits inline "Image N" label from its image message.
	media_seq := [
		image_agent.ImageAgentMessage{ role: 'user', content: 'anchor' },
		image_agent.ImageAgentMessage{ role: 'user', content: 'Image 1' },
		image_agent.ImageAgentMessage{
			role:    'user'
			content: ''
			images:  [image_agent.ImageAgentAttachment{ b64: 'BBB', label: 'img2' }]
		},
		image_agent.ImageAgentMessage{ role: 'assistant', content: 'saw it' },
	]
	assert critic.clamp_cut_to_atomic_media_boundary(media_seq, 2) == 1
}

fn test_batched_elision_protects_unmaskable_tools() {
	big_a := 'x'.repeat(25_000)
	big_b := 'y'.repeat(25_000)
	big_c := 'z'.repeat(20_000)
	mut msgs := [
		image_agent.ImageAgentMessage{
			role:       'assistant'
			tool_calls: [
				image_agent.ImageAgentToolCall{ id: 'c1', name: 'inspect_canvas', arguments: '{}' },
				image_agent.ImageAgentToolCall{ id: 'c2', name: 'web_fetch', arguments: '{}' },
				image_agent.ImageAgentToolCall{ id: 'c3', name: 'web_search', arguments: '{}' },
				image_agent.ImageAgentToolCall{ id: 'c4', name: 'apply_edit', arguments: '{}' },
				image_agent.ImageAgentToolCall{ id: 'c5', name: 'save_image', arguments: '{}' },
			]
		},
		image_agent.ImageAgentMessage{ role: 'tool', tool_call_id: 'c1', content: big_a },
		image_agent.ImageAgentMessage{ role: 'tool', tool_call_id: 'c2', content: big_b },
		image_agent.ImageAgentMessage{ role: 'tool', tool_call_id: 'c3', content: big_c },
		image_agent.ImageAgentMessage{ role: 'tool', tool_call_id: 'c4', content: 'recent1' },
		image_agent.ImageAgentMessage{ role: 'tool', tool_call_id: 'c5', content: 'recent2' },
	]
	tool_names := {
		'c1': 'inspect_canvas'
		'c2': 'web_fetch'
		'c3': 'web_search'
		'c4': 'apply_edit'
		'c5': 'save_image'
	}
	elided := critic.elide_tool_results_batched(mut msgs, tool_names)
	assert elided == 2
	// Unmaskable tool (c1 = inspect_canvas) is never elided.
	assert msgs[1].content.len == 25_000
	assert msgs[2].content.len < 600
	assert msgs[3].content.len < 600
}

fn test_blob_offload_prefix_hash_gen_splice_and_transcript_cap() {
	tmp_dir := os.join_path(os.temp_dir(), 'esv_blob_test_${os.getpid()}')
	os.rmdir_all(tmp_dir) or {}
	defer {
		os.rmdir_all(tmp_dir) or {}
	}
	big_payload := 'A'.repeat(critic.agent_blob_offload_threshold_bytes + 128)
	stub := critic.offload_oversized_tool_blob(tmp_dir, 'call_9', big_payload) or { panic(err) }
	assert stub.contains('offloaded_blob_sha256')
	assert stub.len < 256
	big_digest := sha256.hexhash(big_payload)
	blob_path := os.join_path(tmp_dir, '${big_digest}.blob')
	st := os.stat(blob_path) or { panic(err) }
	assert (st.mode & 0o777) == 0o600, 'expected mode 0600, got 0o${st.mode & 0o777:o}'
	assert (os.read_file(blob_path) or { panic(err) }) == big_payload
	for entry in (os.ls(tmp_dir) or { panic(err) }) {
		assert !entry.starts_with('.tmp.'), 'leftover tmp file after offload: ${entry}'
	}

	// Symlinked session_dir is refused fail-closed before writing.
	sym_target := os.join_path(tmp_dir, 'real_sub')
	os.mkdir_all(sym_target) or { panic(err) }
	sym_dir := os.join_path(tmp_dir, 'sym_sub')
	os.symlink(sym_target, sym_dir) or { panic(err) }
	mut sym_dir_err := ''
	_ = critic.offload_oversized_tool_blob(sym_dir, 'call_sym', big_payload) or {
		sym_dir_err = err.msg()
		''
	}
	assert sym_dir_err == 'blob_offload_symlink_refused'
	assert (os.ls(sym_target) or { panic(err) }).len == 0

	// Symlink-clobber refusal: pre-existing symlink at final blob path is refused without touching target.
	victim_path := os.join_path(tmp_dir, 'victim.txt')
	os.write_file(victim_path, 'KEEP_ME') or { panic(err) }
	evil_payload := 'Z'.repeat(critic.agent_blob_offload_threshold_bytes + 256)
	evil_digest := sha256.hexhash(evil_payload)
	link_path := os.join_path(tmp_dir, '${evil_digest}.blob')
	os.symlink(victim_path, link_path) or { panic(err) }
	mut link_err := ''
	_ = critic.offload_oversized_tool_blob(tmp_dir, 'call_evil', evil_payload) or {
		link_err = err.msg()
		''
	}
	assert link_err == 'blob_offload_symlink_refused'
	assert (os.read_file(victim_path) or { panic(err) }) == 'KEEP_ME'

	// Prefix hash ignores volatile timestamp/nonce/canvas-state lines.
	m1 := [
		image_agent.ImageAgentMessage{ role: 'user', content: 'hello\nts=100\nnonce=aaa' },
		image_agent.ImageAgentMessage{ role: 'user', content: '[canvas-state] turn 1' },
	]
	m2 := [
		image_agent.ImageAgentMessage{ role: 'user', content: 'hello\nts=999\nnonce=bbb' },
		image_agent.ImageAgentMessage{ role: 'user', content: '[canvas-state] turn 9' },
	]
	assert critic.compute_volatile_free_prefix_hash('sys', m1) == critic.compute_volatile_free_prefix_hash('sys',
		m2)

	// Distinct images, labels, pinned flags, tool_call_id, and tool_calls produce distinct hashes.
	img_a := critic.compute_volatile_free_prefix_hash('sys', [
		image_agent.ImageAgentMessage{
			role:    'user'
			content: 'same text'
			images:  [image_agent.ImageAgentAttachment{ b64: 'IMG_BYTES_A', label: 'ref', pinned: false }]
		},
	])
	img_b := critic.compute_volatile_free_prefix_hash('sys', [
		image_agent.ImageAgentMessage{
			role:    'user'
			content: 'same text'
			images:  [image_agent.ImageAgentAttachment{ b64: 'IMG_BYTES_B', label: 'ref', pinned: false }]
		},
	])
	img_lbl := critic.compute_volatile_free_prefix_hash('sys', [
		image_agent.ImageAgentMessage{
			role:    'user'
			content: 'same text'
			images:  [image_agent.ImageAgentAttachment{ b64: 'IMG_BYTES_A', label: 'other', pinned: false }]
		},
	])
	img_pin := critic.compute_volatile_free_prefix_hash('sys', [
		image_agent.ImageAgentMessage{
			role:    'user'
			content: 'same text'
			images:  [image_agent.ImageAgentAttachment{ b64: 'IMG_BYTES_A', label: 'ref', pinned: true }]
		},
	])
	assert img_a != img_b
	assert img_a != img_lbl
	assert img_a != img_pin

	tcid_1 := critic.compute_volatile_free_prefix_hash('sys', [
		image_agent.ImageAgentMessage{ role: 'tool', tool_call_id: 'call_1', content: 'ok' },
	])
	tcid_2 := critic.compute_volatile_free_prefix_hash('sys', [
		image_agent.ImageAgentMessage{ role: 'tool', tool_call_id: 'call_2', content: 'ok' },
	])
	assert tcid_1 != tcid_2

	tc_base := critic.compute_volatile_free_prefix_hash('sys', [
		image_agent.ImageAgentMessage{
			role:       'assistant'
			content:    'calling'
			tool_calls: [image_agent.ImageAgentToolCall{ id: 'c1', name: 'inspect_canvas', arguments: '{"a":1}' }]
		},
	])
	tc_id := critic.compute_volatile_free_prefix_hash('sys', [
		image_agent.ImageAgentMessage{
			role:       'assistant'
			content:    'calling'
			tool_calls: [image_agent.ImageAgentToolCall{ id: 'c2', name: 'inspect_canvas', arguments: '{"a":1}' }]
		},
	])
	tc_name := critic.compute_volatile_free_prefix_hash('sys', [
		image_agent.ImageAgentMessage{
			role:       'assistant'
			content:    'calling'
			tool_calls: [image_agent.ImageAgentToolCall{ id: 'c1', name: 'save_image', arguments: '{"a":1}' }]
		},
	])
	tc_args := critic.compute_volatile_free_prefix_hash('sys', [
		image_agent.ImageAgentMessage{
			role:       'assistant'
			content:    'calling'
			tool_calls: [image_agent.ImageAgentToolCall{ id: 'c1', name: 'inspect_canvas', arguments: '{"a":2}' }]
		},
	])
	assert tc_base != tc_id
	assert tc_base != tc_name
	assert tc_base != tc_args

	// Length-prefixed framing prevents delimiter collisions across message boundaries.
	two_msgs := critic.compute_volatile_free_prefix_hash('sys', [
		image_agent.ImageAgentMessage{ role: 'user', content: 'a' },
		image_agent.ImageAgentMessage{ role: 'user', content: 'b' },
	])
	one_delim := critic.compute_volatile_free_prefix_hash('sys', [
		image_agent.ImageAgentMessage{ role: 'user', content: 'a\x1euser:b' },
	])
	assert two_msgs != one_delim

	// Canvas snapshot carrying an image attachment must still participate in the hash.
	snap_img_a := critic.compute_volatile_free_prefix_hash('sys', [
		image_agent.ImageAgentMessage{
			role:    'user'
			content: '[canvas-state] turn 1'
			images:  [image_agent.ImageAgentAttachment{ b64: 'SNAP_A', label: 'snap' }]
		},
	])
	snap_img_b := critic.compute_volatile_free_prefix_hash('sys', [
		image_agent.ImageAgentMessage{
			role:    'user'
			content: '[canvas-state] turn 1'
			images:  [image_agent.ImageAgentAttachment{ b64: 'SNAP_B', label: 'snap' }]
		},
	])
	assert snap_img_a != snap_img_b

	// Generation-checked splice rejects stale generation and commits matching generation.
	mut target := [image_agent.ImageAgentMessage{ role: 'user', content: 'old' }]
	mut gen := u64(3)
	assert !critic.apply_generation_checked_splice(mut target, 2, mut &gen, [
		image_agent.ImageAgentMessage{ role: 'user', content: 'stale' },
	])
	assert target[0].content == 'old'
	assert critic.apply_generation_checked_splice(mut target, 3, mut &gen, [
		image_agent.ImageAgentMessage{ role: 'user', content: 'fresh' },
	])
	assert gen == 4
	assert target[0].content == 'fresh'

	// Anti-bloat transcript cap keeps anchor message and trims excess.
	mut long_msgs := []image_agent.ImageAgentMessage{}
	for i in 0 .. 15 {
		long_msgs << image_agent.ImageAgentMessage{ role: 'user', content: 'm${i}' }
	}
	removed := critic.cap_transcript_anti_bloat(mut long_msgs, 6)
	assert removed > 0
	assert long_msgs.len <= 6
	assert long_msgs[0].content == 'm0'
}
