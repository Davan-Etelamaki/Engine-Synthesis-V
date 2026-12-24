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
}
