// Scope: Unit and boundary tests for KV prefix-cache-preserving immutable system prompt,
//        <canvas-state> turn headers, 4-stage progressive compaction, code-written Action Ledger,
//        2-turn cooldown, silent-truncation detection, and 5-bucket session token ledger.
// Targets: build_agent_immutable_system_prompt, build_agent_canvas_state_header,
//          AgentTokenLedger, AgentContextCompactor.
module server

fn test_immutable_system_prompt_and_dynamic_canvas_state_header() {
	p1 := build_agent_immutable_system_prompt('Mock-SDXL', 'sdxl', false, false, 'skills: none')
	p2 := build_agent_immutable_system_prompt('Mock-SDXL', 'sdxl', false, false, 'skills: none')
	assert p1 == p2
	assert p1.contains('<canvas-state>')
	assert p1.contains('batch')

	mut sess := ImageAgentSession{
		session_id:         'ctx-hdr-1'
		active_model:       'Mock-SDXL'
		base_width:         512
		base_height:        512
		canvas_epoch:       2
		client_layers_json: '[{"id":"L0","name":"Background","kind":"image","vis":true,"opac":1.0},{"id":"L1","name":"Title","kind":"text","vis":true,"opac":0.8}]'
	}
	sess.verify_debt.record_tool_effect('c1', 'run_deterministic_ops', 'S1', true, false, false, 2)
	sess.stale_tracker.mark_mutated(2)
	prev_layers := '[{"id":"L0","name":"Background","kind":"image","vis":true,"opac":1.0}]'
	hdr := build_agent_canvas_state_header(&sess, 3, prev_layers)
	assert hdr.contains('<canvas-state turn="3"')
	assert hdr.contains('state_id="canvas_v2"')
	assert hdr.contains('active_model="Mock-SDXL"')
	assert hdr.contains('active_arch=')
	assert hdr.contains('open_debt="1"')
	assert hdr.contains('stale_render="true"')
	assert hdr.contains('+ L1 Title')

	// Empty-id layers in prev_json must be ignored (never emitted as removed `- `).
	empty_prev := '[{"id":"","name":"Ghost","kind":"image","vis":true,"opac":1.0},{"id":"L0","name":"Background","kind":"image","vis":true,"opac":1.0}]'
	assert diff_layer_lists_semantic(empty_prev, prev_layers) == ''
}

fn test_five_bucket_token_ledger_and_silent_truncation() {
	// Vision token formula: max(85, ceil((w*h)/750)).
	assert estimate_agent_image_tokens(10, 10) == 85
	assert estimate_agent_image_tokens(1000, 750) == 1000
	assert estimate_agent_image_tokens(1000, 751) == 1002

	mut ledger := AgentTokenLedger{}
	msgs := [
		ImageAgentMessage{
			role:    'user'
			content: 'Edit the sky'
			images:  [ImageAgentAttachment{ b64: 'AAA' }]
		},
		ImageAgentMessage{
			role:      'assistant'
			content:   'Calling tool'
			reasoning: 'thinking'
		},
		ImageAgentMessage{
			role:         'tool'
			tool_call_id: 'c1'
			content:      '{"ok":true}'
		},
	]
	t1 := ledger.account_turn('immutable system prompt', msgs, 512, 512)
	assert t1 > 0
	assert ledger.system_tokens > 0
	assert ledger.user_tokens > 0
	assert ledger.assistant_tokens > 0
	assert ledger.tool_result_tokens > 0
	assert ledger.image_tokens >= 85
	assert ledger.cached_prefix_replay_tokens == 0

	// Empty image b64 must contribute 0 image tokens.
	mut empty_img_ledger := AgentTokenLedger{}
	_ = empty_img_ledger.account_turn('sys', [
		ImageAgentMessage{
			role:    'user'
			content: 'hi'
			images:  [ImageAgentAttachment{ b64: '' }]
		},
	], 512, 512)
	assert empty_img_ledger.image_tokens == 0

	// Second turn with identical system prompt accrues prefix-cache replay tokens.
	_ = ledger.account_turn('immutable system prompt', msgs, 512, 512)
	assert ledger.cached_prefix_replay_tokens == ledger.system_tokens

	// Silent truncation detection when reported_input > context_window.
	assert !ledger.record_reported_usage(16000, 32768)
	assert ledger.record_reported_usage(40000, 32768)
	assert ledger.silent_truncation_events == 1
	js := ledger.to_json()
	assert js.contains('"silent_truncations":1')
	assert js.contains('"tool_results":')
}

fn test_action_ledger_merges_only_reads_never_mutations() {
	mut comp := AgentContextCompactor{}
	comp.record_ledger_action(1, 'inspect_result', 'S1', true, 'checked S1')
	comp.record_ledger_action(2, 'inspect_result', 'S1', true, 'checked S1 again')
	comp.record_ledger_action(3, 'run_diffusion_edit', 'S2', true, 'inpainted sky')
	comp.record_ledger_action(4, 'run_deterministic_ops', 'S3', true, 'adjusted tone')
	comp.record_ledger_action(5, 'save_skill', 'preset_1', true, 'saved skill')

	// Tight budget forces merge of read lines while preserving diffusion/mutate/save verbatim.
	merged := comp.render_and_merge_action_ledger(80)
	assert merged.contains('[reads-merged] inspect_result:S1 x2')
	assert merged.contains('[diffusion] run_diffusion_edit(S2)=ok')
	assert merged.contains('[mutate] run_deterministic_ops(S3)=ok')
	assert merged.contains('[save] save_skill(preset_1)=ok')
}

fn test_four_stage_compaction_cooldown_and_overflow_recovery() {
	mut comp := AgentContextCompactor{
		context_window:    4096
		max_output_tokens: 512
	}
	comp.record_ledger_action(1, 'run_deterministic_ops', 'S1', true, 'inverted')

	mut msgs := []ImageAgentMessage{}
	msgs << ImageAgentMessage{ role: 'user', content: 'Initial anchor goal' }
	big_payload := 'x'.repeat(2400)
	for i := 0; i < 12; i++ {
		msgs << ImageAgentMessage{
			role:       'assistant'
			tool_calls: [ImageAgentToolCall{ id: 'c${i}', name: 'analyze_image_region', arguments: '{}' }]
		}
		msgs << ImageAgentMessage{
			role:         'tool'
			tool_call_id: 'c${i}'
			content:      big_payload
		}
	}
	msgs << ImageAgentMessage{ role: 'user', content: 'Keep refining contrast' }

	// First compaction runs Stage 2/3 and sets 2-turn cooldown (turn 3 -> cooldown until 5).
	res1 := comp.compact_messages(mut msgs, 200, 3)
	assert res1.stage_applied >= 2
	assert res1.tokens_after < res1.tokens_before
	assert comp.cooldown_until_turn == 5

	// During cooldown (turn 4), Stage 2 compaction is suppressed.
	mut big_msgs := []ImageAgentMessage{}
	big_msgs << ImageAgentMessage{ role: 'user', content: 'Anchor' }
	for i := 0; i < 8; i++ {
		big_msgs << ImageAgentMessage{ role: 'user', content: 'y'.repeat(1800) }
	}
	res_cd := comp.compact_messages(mut big_msgs, 200, 4)
	assert res_cd.cooldown_active

	// Stage 4 overflow recovery shrinks context_window and stops at overflow_stage >= 3.
	o1 := comp.recover_from_overflow(mut big_msgs, 200, 4, 3000)
	assert !o1.should_stop
	assert comp.context_window <= 3000
	_ = comp.recover_from_overflow(mut big_msgs, 200, 5, 0)
	o3 := comp.recover_from_overflow(mut big_msgs, 200, 6, 0)
	assert o3.should_stop
}

fn test_estimate_messages_tokens_includes_images_and_compaction_rescues_images() {
	no_img := [ImageAgentMessage{ role: 'user', content: 'hi' }]
	with_img := [
		ImageAgentMessage{
			role:    'user'
			content: 'hi'
			images:  [ImageAgentAttachment{ b64: 'PNG_DATA', label: 'Current canvas' }]
		},
	]
	assert estimate_messages_tokens(with_img) > estimate_messages_tokens(no_img) + 85

	// Stage 2 & Stage 3 compaction must rescue original anchor, latest working image, and pinned refs,
	// and never leave adjacent role:"user" messages.
	mut comp := AgentContextCompactor{
		context_window:    4096
		max_output_tokens: 512
	}
	comp.record_ledger_action(1, 'run_deterministic_ops', 'S1', true, 'tone pass')
	mut msgs := []ImageAgentMessage{}
	msgs << ImageAgentMessage{ role: 'user', content: 'Seeded history turn' }
	msgs << ImageAgentMessage{
		role:    'user'
		content: 'Edit this photo'
		images:  [
			ImageAgentAttachment{ b64: 'ORIG_ANCHOR_IMG', label: 'ORIGINAL source image:' },
			ImageAgentAttachment{ b64: 'PINNED_REF_IMG', label: 'User reference 1', pinned: true },
			ImageAgentAttachment{ b64: '', label: 'Empty pinned ref', pinned: true },
		]
	}
	msgs << ImageAgentMessage{
		role:    'user'
		content: 'LATEST current image (S1)'
		images:  [ImageAgentAttachment{ b64: 'LATEST_WORK_IMG', label: 'LATEST current image (S1)' }]
	}
	big_payload := 'z'.repeat(2400)
	for i := 0; i < 12; i++ {
		msgs << ImageAgentMessage{
			role:       'assistant'
			tool_calls: [ImageAgentToolCall{ id: 'c${i}', name: 'analyze_image_region', arguments: '{}' }]
		}
		msgs << ImageAgentMessage{
			role:         'tool'
			tool_call_id: 'c${i}'
			content:      big_payload
		}
	}
	res := comp.compact_messages(mut msgs, 200, 3)
	assert res.stage_applied >= 2
	mut all_b64 := map[string]bool{}
	for i, m in msgs {
		if i > 0 {
			assert !(msgs[i - 1].role == 'user' && m.role == 'user'), 'adjacent user messages must be merged'
		}
		for img in m.images {
			all_b64[img.b64] = true
		}
	}
	assert all_b64['ORIG_ANCHOR_IMG'], 'original anchor image must be rescued'
	assert all_b64['PINNED_REF_IMG'], 'pinned reference image must be rescued'
	assert all_b64['LATEST_WORK_IMG'], 'latest working image must be rescued'
	assert '' !in all_b64, 'empty pinned attachment must never be rescued'
}

fn test_recover_from_overflow_equal_stated_limit_falls_back_to_shrink() {
	// Boundary test for `stated_limit < c.context_window`:
	// when stated_limit == context_window, recovery must fall through to the 0.90x shrink branch.
	mut comp := AgentContextCompactor{
		context_window:    4096
		max_output_tokens: 512
	}
	mut msgs := [
		ImageAgentMessage{ role: 'user', content: 'Anchor' },
		ImageAgentMessage{ role: 'user', content: 'x'.repeat(1000) },
	]
	_ = comp.recover_from_overflow(mut msgs, 2700, 2, 4096)
	assert comp.context_window < 4096 && comp.context_window > 2048
}

fn test_stage2_exact_threshold_boundary_skips_stage3() {
	// Boundary test for `tokens_now <= threshold` after Stage 2:
	// when Stage 2 lands at `tokens_now == threshold` with `msgs.len > 7`,
	// Stage 3 must NOT execute (`stage_applied == 2`, not 3).
	mut probe := AgentContextCompactor{
		context_window:    8192
		max_output_tokens: 512
	}
	threshold := probe.effective_threshold_tokens()
	chunk := 'a'.repeat(1200)
	mut base_msgs := []ImageAgentMessage{}
	base_msgs << ImageAgentMessage{ role: 'user', content: 'Anchor goal' }
	for i := 0; i < 8; i++ {
		base_msgs << ImageAgentMessage{
			role:       'assistant'
			content:    chunk
			tool_calls: [ImageAgentToolCall{ id: 'c${i}', name: 'analyze_image_region', arguments: '{}' }]
		}
		base_msgs << ImageAgentMessage{
			role:         'tool'
			tool_call_id: 'c${i}'
			content:      chunk
		}
	}
	// First run with sys_prompt_tokens that guarantees Stage 2 stops well below threshold
	// to measure the exact post-Stage-2 message token count.
	mut measure_msgs := base_msgs.clone()
	measure_sys := threshold - estimate_messages_tokens(measure_msgs) + 200
	m_res := probe.compact_messages(mut measure_msgs, measure_sys, 3)
	assert m_res.stage_applied == 2
	assert measure_msgs.len > agent_shorten_max_recent_msgs + 1
	post_s2_tokens := estimate_messages_tokens(measure_msgs)
	exact_sys := threshold - post_s2_tokens
	assert exact_sys > 0

	// Now run with exact_sys so post-Stage-2 tokens_now == threshold exactly.
	mut comp := AgentContextCompactor{
		context_window:    8192
		max_output_tokens: 512
	}
	mut msgs := base_msgs.clone()
	res := comp.compact_messages(mut msgs, exact_sys, 3)
	assert res.tokens_after == threshold
	assert res.stage_applied == 2
	assert msgs.len == measure_msgs.len
}
