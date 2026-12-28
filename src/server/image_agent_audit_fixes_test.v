// Unit tests for Image Agent Batch 3 session audit fixes: reasoning_content
// preservation, image-loss prevention across user merges and vision pruning,
// SSE error payload surfacing, diffusion retry counting, and setup-tool checks.
// Targets: build_agent_upstream_request_json_ex, append_agent_user_message,
// trim_agent_messages_locked, process_upstream_sse_event_data, should_count_diffusion_attempt.
module server

import json2
import net
import strings

fn test_reasoning_content_preserved_on_prior_assistant_turns() {
	sess := ImageAgentSession{
		session_id: 'rc-preserve'
		messages:   [
			ImageAgentMessage{
				role:    'user'
				content: 'Brighten the portrait'
			},
			ImageAgentMessage{
				role:       'assistant'
				content:    ''
				reasoning:  'Need to inspect first.'
				tool_calls: [
					ImageAgentToolCall{
						id:        'call_1'
						name:      'inspect_layer_stack'
						arguments: '{}'
					},
				]
			},
			ImageAgentMessage{
				role:         'tool'
				tool_call_id: 'call_1'
				content:      '{"ok":true}'
			},
			ImageAgentMessage{
				role:      'assistant'
				content:   'Done inspecting.'
				reasoning: 'Layer stack looks clean.'
			},
		]
	}
	body := build_agent_upstream_request_json_ex('test-model', 'medium', &sess, false, false)
	assert body.contains('"reasoning_content":"Need to inspect first."')
	assert body.contains('"reasoning_content":"Layer stack looks clean."')
}

fn test_append_agent_user_message_preserves_previous_images() {
	mut msgs := [
		ImageAgentMessage{
			role:    'user'
			content: 'First msg'
			images:  [
				ImageAgentAttachment{
					b64:    'IMG_BASE'
					label:  'Base'
					pinned: false
				},
			]
		},
		ImageAgentMessage{
			role:    'user'
			content: 'Second msg'
			images:  [
				ImageAgentAttachment{
					b64:    'IMG_REF1'
					label:  'Ref 1'
					pinned: true
				},
			]
		},
	]
	append_agent_user_message(mut msgs, 'Third msg', [
		ImageAgentAttachment{
			b64:    'IMG_REF2'
			label:  'Ref 2'
			pinned: true
		},
	])
	assert msgs.len == 1
	assert msgs[0].content == 'First msg\n\nSecond msg\n\nThird msg'
	assert msgs[0].images.len == 3
	assert msgs[0].images[0].b64 == 'IMG_BASE'
	assert msgs[0].images[1].b64 == 'IMG_REF1'
	assert msgs[0].images[2].b64 == 'IMG_REF2'
}

fn test_vision_pruning_keeps_base_refs_latest_and_drops_orphaned_labels() {
	sess := ImageAgentSession{
		session_id:     'vision-prune'
		base_thumb_b64: 'BASE_B64'
		messages:       [
			ImageAgentMessage{
				role:    'user'
				content: 'Edit this'
				images:  [
					ImageAgentAttachment{
						b64:   'BASE_B64'
						label: 'Current canvas (base):'
					},
					ImageAgentAttachment{
						b64:    'REF_B64'
						label:  'User reference 1'
						pinned: true
					},
				]
			},
			ImageAgentMessage{
				role:    'user'
				content: 'Downscaled preview thumbnail (<=512px) of tool output (S1):'
				images:  [
					ImageAgentAttachment{
						b64:   'PREV_1'
						label: 'Downscaled preview thumbnail (<=512px) of tool output (S1):'
					},
				]
			},
			ImageAgentMessage{
				role:    'user'
				content: 'Grounding check — compare S2:'
				images:  [
					ImageAgentAttachment{
						b64:   'PREV_2'
						label: 'Downscaled preview thumbnail (<=512px) of tool output (S2):'
					},
				]
			},
			ImageAgentMessage{
				role:    'user'
				content: 'Visual preview of S3:'
				images:  [
					ImageAgentAttachment{
						b64:   'PREV_3'
						label: 'Downscaled preview thumbnail (<=512px) of tool output (S3):'
					},
				]
			},
			ImageAgentMessage{
				role:    'user'
				content: 'Visual preview of S4:'
				images:  [
					ImageAgentAttachment{
						b64:   'PREV_4'
						label: 'Downscaled preview thumbnail (<=512px) of tool output (S4):'
					},
				]
			},
			ImageAgentMessage{
				role:    'user'
				content: 'Visual preview of S5:'
				images:  [
					ImageAgentAttachment{
						b64:   'PREV_5'
						label: 'Downscaled preview thumbnail (<=512px) of tool output (S5):'
					},
				]
			},
			ImageAgentMessage{
				role:    'user'
				content: 'Visual preview of S6:'
				images:  [
					ImageAgentAttachment{
						b64:   'PREV_6'
						label: 'Downscaled preview thumbnail (<=512px) of tool output (S6):'
					},
				]
			},
			ImageAgentMessage{
				role:    'user'
				content: 'Visual preview of S7:'
				images:  [
					ImageAgentAttachment{
						b64:   'PREV_7'
						label: 'Downscaled preview thumbnail (<=512px) of tool output (S7):'
					},
				]
			},
		]
	}
	body := build_agent_upstream_request_json_ex('test-model', 'medium', &sess, false, false)
	assert body.contains('BASE_B64')
	assert body.contains('REF_B64')
	// image_agent_max_kept_vision_frames == 6: base + 5 most recent non-base frames.
	assert body.contains('PREV_7')
	assert body.contains('PREV_6')
	assert body.contains('PREV_5')
	assert body.contains('PREV_4')
	assert body.contains('PREV_3')
	assert !body.contains('PREV_1')
	assert !body.contains('PREV_2')
	// Orphaned synthetic preview labels must be omitted completely when pruned.
	assert !body.contains('tool output (S1)')
	assert !body.contains('Grounding check — compare S2:')
}

fn test_trim_agent_messages_anchors_base_and_pinned_refs() {
	mut sess := ImageAgentSession{
		session_id:     'trim-anchor'
		base_thumb_b64: 'BASE_THUMB'
	}
	sess.messages << ImageAgentMessage{
		role:    'user'
		content: 'Old text-only turn'
	}
	sess.messages << ImageAgentMessage{
		role:    'assistant'
		content: 'Old reply'
	}
	sess.messages << ImageAgentMessage{
		role:    'user'
		content: 'Current edit'
		images:  [
			ImageAgentAttachment{
				b64:   'BASE_THUMB'
				label: 'Base'
			},
			ImageAgentAttachment{
				b64:    'PINNED_REF'
				label:  'Ref'
				pinned: true
			},
		]
	}
	for i := 0; i < image_agent_max_messages + 10; i++ {
		sess.messages << ImageAgentMessage{
			role:    if i % 2 == 0 { 'assistant' } else { 'user' }
			content: 'msg_${i}'
		}
	}
	trim_agent_messages_locked(mut sess)
	assert sess.messages.len <= image_agent_max_messages
	assert sess.messages[0].content.starts_with('Current edit')
	assert sess.messages[0].images.len == 2
	assert sess.messages[0].images[0].b64 == 'BASE_THUMB'
	assert sess.messages[0].images[1].b64 == 'PINNED_REF'
}

fn test_upstream_sse_error_payload_surfaced() {
	mut reasoning_sb := strings.new_builder(32)
	mut content_sb := strings.new_builder(32)
	mut tc_builders := map[int]AgentToolCallBuilder{}
	mut slot_redirects := map[int]int{}
	mut finish_reason_out := []string{}
	mut dummy_conn := net.TcpConn{}
	mut saw_err := ''
	mut em_err := [false]
	// Rule 43: free-form error.message snippets are redacted; only allowlisted error.code surfaces.
	process_upstream_sse_event_data_ex('{"error":{"message":"boom"}}', 1, mut reasoning_sb, mut
		content_sb, mut tc_builders, mut slot_redirects, mut finish_reason_out, mut em_err, mut
		dummy_conn) or { saw_err = err.msg() }
	assert saw_err == 'upstream_sse_error'

	saw_err = ''
	process_upstream_sse_event_data_ex('{"error":{"code":"rate_limit_exceeded","message":"boom"}}',
		1, mut reasoning_sb, mut content_sb, mut tc_builders, mut slot_redirects, mut
		finish_reason_out, mut em_err, mut dummy_conn) or { saw_err = err.msg() }
	assert saw_err == 'upstream_sse_error:rate_limit_exceeded'
}

fn test_failed_diffusion_does_not_block_second_attempt_same_turn() {
	assert !should_count_diffusion_attempt('run_diffusion_edit', &ImageAgentToolOutcome{
		ok:         false
		error_code: 'grounding_required'
	})
	assert !should_count_diffusion_attempt('run_diffusion_edit', &ImageAgentToolOutcome{
		ok:         false
		error_code: 'missing_prompt'
	})
	assert !should_count_diffusion_attempt('run_diffusion_edit', &ImageAgentToolOutcome{
		ok:         false
		error_code: 'model_not_loaded'
	})
	assert !should_count_diffusion_attempt('run_diffusion_edit', &ImageAgentToolOutcome{
		ok:         false
		error_code: 'invalid_dimensions'
	})
	assert !should_count_diffusion_attempt('run_diffusion_edit', &ImageAgentToolOutcome{
		ok:         false
		error_code: 'invalid_loras'
	})
	assert !should_count_diffusion_attempt('run_diffusion_edit', &ImageAgentToolOutcome{
		ok:         false
		error_code: 'duplicate_tool_call'
	})
	assert !should_count_diffusion_attempt('run_diffusion_edit', &ImageAgentToolOutcome{
		ok:         false
		error_code: 'parallel_diffusion_rejected'
	})
	assert should_count_diffusion_attempt('run_diffusion_edit', &ImageAgentToolOutcome{
		ok: true
	})
	assert should_count_diffusion_attempt('run_diffusion_edit', &ImageAgentToolOutcome{
		ok:         false
		error_code: 'ops_exec_failed'
	})
	assert !should_count_diffusion_attempt('inspect_result', &ImageAgentToolOutcome{
		ok: true
	})
}

fn test_system_prompt_layers_summary_web_tools_and_setup_tools() {
	sess := ImageAgentSession{
		session_id:         'sys-prompt-audit'
		active_model:       'sd15-test'
		base_width:         512
		base_height:        512
		original_goal:      'Brighten sky'
		client_layers_sum:  '2 client layer(s)'
		client_layers_json: '[{"id":"L0","label":"Background","kind":"image","visible":true},{"id":"L1","label":"Mask","kind":"mask","visible":false}]'
		messages:           [
			ImageAgentMessage{
				role:    'user'
				content: 'Brighten sky'
			},
		]
	}
	prompt_same := build_agent_system_prompt_ex(&sess, true, true)
	assert prompt_same.contains('L0:Background(image,visible), L1:Mask(mask,hidden)')
	assert prompt_same.contains('web_search')
	assert prompt_same.contains('web_fetch')
	assert !prompt_same.contains('Earlier goal context')

	sess_diff := ImageAgentSession{
		...sess
		messages: [
			ImageAgentMessage{
				role:    'user'
				content: 'Switch to warm sunset'
			},
		]
	}
	prompt_diff := build_agent_system_prompt_ex(&sess_diff, false, false)
	assert prompt_diff.contains('Earlier goal context (prioritize the latest user message if it changes direction): Brighten sky.')
	assert !prompt_diff.contains(', web_search')
	assert !prompt_diff.contains(', web_fetch')

	assert is_setup_only_agent_tool('list_assets')
	assert is_setup_only_agent_tool('inspect_layer_stack')
	assert is_setup_only_agent_tool('list_skills')
	assert is_setup_only_agent_tool('read_skill')
	assert is_setup_only_agent_tool('analyze_image_region')
}

fn test_vision_pruning_drops_oldest_pinned_refs_over_cap_and_anchors_base() {
	total_refs := image_agent_max_ref_attachments + 3
	mut sess := ImageAgentSession{
		session_id:     'pinned-cap-resume'
		base_thumb_b64: 'BASE_ANCHOR_B64'
		messages:       [
			ImageAgentMessage{
				role:    'user'
				content: 'Initial edit request'
				images:  [
					ImageAgentAttachment{
						b64:   'BASE_ANCHOR_B64'
						label: 'Current canvas (base):'
					},
					ImageAgentAttachment{
						b64:    'PIN_0'
						label:  'Pinned ref 0'
						pinned: true
					},
					ImageAgentAttachment{
						b64:    'PIN_1'
						label:  'Pinned ref 1'
						pinned: true
					},
				]
			},
			ImageAgentMessage{
				role:    'assistant'
				content: 'Acknowledged refs 0-1.'
			},
		]
	}
	for i := 2; i < total_refs; i++ {
		sess.messages << ImageAgentMessage{
			role:    'user'
			content: 'Resume turn with ref ${i}'
			images:  [
				ImageAgentAttachment{
					b64:    'PIN_${i}'
					label:  'Pinned ref ${i}'
					pinned: true
				},
			]
		}
		sess.messages << ImageAgentMessage{
			role:    'assistant'
			content: 'Acknowledged ref ${i}.'
		}
	}
	body := build_agent_upstream_request_json_ex('test-model', 'medium', &sess, false, false)
	assert body.contains('data:image/png;base64,BASE_ANCHOR_B64')
	drop_count := total_refs - image_agent_max_ref_attachments
	for i := 0; i < drop_count; i++ {
		assert !body.contains('data:image/png;base64,PIN_${i}"'), 'oldest pinned ref PIN_${i} should be dropped'
	}
	mut kept_count := 0
	for i := drop_count; i < total_refs; i++ {
		assert body.contains('data:image/png;base64,PIN_${i}"'), 'newest pinned ref PIN_${i} should be kept'
		kept_count++
	}
	assert kept_count == image_agent_max_ref_attachments
	assert body.count('data:image/png;base64,PIN_') == image_agent_max_ref_attachments

	// Force message trimming over image_agent_max_messages and confirm base stays anchored + cap still holds.
	for i := 0; i < image_agent_max_messages + 8; i++ {
		sess.messages << ImageAgentMessage{
			role:    if i % 2 == 0 { 'user' } else { 'assistant' }
			content: 'followup_${i}'
		}
	}
	trim_agent_messages_locked(mut sess)
	assert sess.messages.len <= image_agent_max_messages
	assert sess.messages[0].role == 'user'
	assert sess.messages[0].images.any(it.b64 == 'BASE_ANCHOR_B64')
	trimmed_body := build_agent_upstream_request_json_ex('test-model', 'medium', &sess, false,
		false)
	assert trimmed_body.contains('data:image/png;base64,BASE_ANCHOR_B64')
	assert trimmed_body.count('data:image/png;base64,PIN_') == image_agent_max_ref_attachments
}

fn test_reasoning_content_only_assistant_turn_emits_valid_json() {
	sess := ImageAgentSession{
		session_id: 'rc-only-empty'
		messages:   [
			ImageAgentMessage{
				role:    'user'
				content: 'Inspect the composition'
			},
			ImageAgentMessage{
				role:      'assistant'
				content:   ''
				reasoning: 'Analyzing lighting before replying.'
			},
		]
	}
	body := build_agent_upstream_request_json_ex('test-model', 'medium', &sess, false, false)
	dec := json2.decode[json2.Any](body) or {
		assert false, 'request JSON malformed with reasoning-only assistant turn: ${err}'
		return
	}
	root := dec.as_map()
	msgs := (root['messages'] or {
		assert false, 'missing messages array'
		return
	}).as_array()
	mut found_rc_only := false
	for item in msgs {
		m := item.as_map()
		role := (m['role'] or { json2.Null{} }).str()
		if role == 'assistant' {
			assert (m['content'] or { json2.Null{} }).str() == ''
			assert (m['reasoning_content'] or { json2.Null{} }).str() == 'Analyzing lighting before replying.'
			assert 'tool_calls' !in m
			found_rc_only = true
		}
	}
	assert found_rc_only
}

fn test_agent_tool_call_name_normalization_and_upstream_id_remapping() {
	// 1. Live-prod mangled tool names with `call_chatcmpl-*` and compact `c00000019` suffixes recover cleanly.
	assert normalize_agent_tool_call_name('inspect_result_edcall_chatcmpl-26_0') == 'inspect_result'
	assert normalize_agent_tool_call_name('run_diffusion_edit-yetcall_chatcmpl-21_0') == 'run_diffusion_edit'
	assert normalize_agent_tool_call_name('inspect_result_nocall_chatcmpl-25_0') == 'inspect_result'
	assert normalize_agent_tool_call_name('inspect_resultcall_chatcmpl-25_0') == 'inspect_result'
	assert normalize_agent_tool_call_name('inspect_resultorec00000019') == 'inspect_result'
	assert normalize_agent_tool_call_name('analyze_image_regionorec00000020') == 'analyze_image_region'
	assert normalize_agent_tool_call_name('run_diffusion_editorec00000023') == 'run_diffusion_edit'
	assert normalize_agent_tool_call_name('inspect_resultc00000019') == 'inspect_result'
	assert normalize_agent_tool_call_name('run_diffusion_edit_yu00000011') == 'run_diffusion_edit'
	assert normalize_agent_tool_call_name('inspect_result_yu00000013') == 'inspect_result'
	yu_n, yu_id := normalize_agent_tool_call_name_and_id('run_diffusion_edit_yu00000011')
	assert yu_n == 'run_diffusion_edit' && yu_id == 'yu00000011'
	ir_n, ir_id := normalize_agent_tool_call_name_and_id('inspect_result_yu00000013')
	assert ir_n == 'inspect_result' && ir_id == 'yu00000013'

	// 2. Cumulative / single-chunk SSE merge keeps known names intact and normalizes mangled chunks.
	assert merge_agent_tool_call_name('', 'inspect_result_edcall_chatcmpl-26_0') == 'inspect_result'
	assert merge_agent_tool_call_name('', 'run_diffusion_edit-yetcall_chatcmpl-21_0') == 'run_diffusion_edit'
	assert merge_agent_tool_call_name('', 'inspect_resultorec00000019') == 'inspect_result'
	assert merge_agent_tool_call_name('inspect_result', 'inspect_result_edcall_chatcmpl-26_0') == 'inspect_result'
	assert merge_agent_tool_call_name('inspect_', 'result_edcall_chatcmpl-26_0') == 'inspect_result'
	assert merge_agent_tool_call_name('inspect_', 'resultorec00000019') == 'inspect_result'
	assert merge_agent_tool_call_name('run_diffusion_', 'edit-yetcall_chatcmpl-21_0') == 'run_diffusion_edit'

	// 3. Negative controls: unknown tools, overlong glue, or non-call-ID suffixes MUST remain rejected.
	assert normalize_agent_tool_call_name('shell_exec_call_chatcmpl-1_0') == 'shell_exec_call_chatcmpl-1_0'
	assert normalize_agent_tool_call_name('delete_everything_call_chatcmpl-1_0') == 'delete_everything_call_chatcmpl-1_0'
	assert normalize_agent_tool_call_name('delete_database') == 'delete_database'
	assert normalize_agent_tool_call_name('delete_databaseorec00000019') == 'delete_databaseorec00000019'
	assert normalize_agent_tool_call_name('inspect_result_too_long_glue_suffix_call_chatcmpl-1_0') == 'inspect_result_too_long_glue_suffix_call_chatcmpl-1_0'
	assert normalize_agent_tool_call_name('inspect_resultlonggluec00000019') == 'inspect_resultlonggluec00000019'
	assert normalize_agent_tool_call_name('inspect_resultore') == 'inspect_resultore'
	assert normalize_agent_tool_call_name('unknown_foo_yu00000011') == 'unknown_foo_yu00000011'
	assert normalize_agent_tool_call_name('run_diffusion_edit_extra') == 'run_diffusion_edit_extra'
	assert normalize_agent_tool_call_name('run_diffusion_edit_magic') == 'run_diffusion_edit_magic'
	assert merge_agent_tool_call_name('', 'shell_exec_call_chatcmpl-1_0') == 'shell_exec_call_chatcmpl-1_0'

	// Verify genuine unknown tool with `call_chatcmpl-*` suffix still fails closed in dispatcher.
	mut reject_sess := ImageAgentSession{
		session_id: 'sess-reject-unknown'
	}
	mut nil_ctx := &ServerToolContext(unsafe { nil })
	rej := execute_agent_tool_call_with_ctx(mut reject_sess, normalize_agent_tool_call_name('shell_exec_call_chatcmpl-1_0'),
		'{}', get_image_interrupt_epoch(), 'req-reject-unknown', mut nil_ctx)
	assert !rej.ok && rej.error_code == 'unknown_tool'

	// 4. SSE stream path: single-chunk mangled names normalize to canonical tool names.
	mut srv := net.TcpConn{}
	mut reasoning_sb := strings.new_builder(16)
	mut content_sb := strings.new_builder(16)
	mut tc_builders := map[int]AgentToolCallBuilder{}
	mut slot_redirects := map[int]int{}
	mut fr := []string{}
	mut em := [false]
	assert process_upstream_sse_event_data_ex('{"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_chatcmpl-26_0","function":{"name":"inspect_result_edcall_chatcmpl-26_0","arguments":"{}"}}]},"finish_reason":null}]}',
		1, mut reasoning_sb, mut content_sb, mut tc_builders, mut slot_redirects, mut fr, mut em, mut srv) or { false }
	assert process_upstream_sse_event_data_ex('{"choices":[{"delta":{"tool_calls":[{"index":1,"id":"call_chatcmpl-21_0","function":{"name":"run_diffusion_edit-yetcall_chatcmpl-21_0","arguments":"{\\"prompt\\":\\"fix\\"}"}}]},"finish_reason":"tool_calls"}]}',
		1, mut reasoning_sb, mut content_sb, mut tc_builders, mut slot_redirects, mut fr, mut em, mut srv) or { false }
	assert tc_builders[0].name == 'inspect_result'
	assert tc_builders[1].name == 'run_diffusion_edit'

	// 4b. SSE stream path: `_yu00000011` / `_yu00000013` bleed normalizes name and populates id.
	mut tc_yu := map[int]AgentToolCallBuilder{}
	mut sr_yu := map[int]int{}
	mut fr_yu := []string{}
	mut em_yu := [false]
	assert process_upstream_sse_event_data_ex('{"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"name":"run_diffusion_edit_yu00000011","arguments":"{\\"prompt\\":\\"fix\\"}"}}]},"finish_reason":null}]}',
		1, mut reasoning_sb, mut content_sb, mut tc_yu, mut sr_yu, mut fr_yu, mut em_yu, mut srv) or { false }
	assert process_upstream_sse_event_data_ex('{"choices":[{"delta":{"tool_calls":[{"index":1,"id":"call_chatcmpl-99_1","function":{"name":"inspect_result_yu00000013","arguments":"{}"}}]},"finish_reason":"tool_calls"}]}',
		1, mut reasoning_sb, mut content_sb, mut tc_yu, mut sr_yu, mut fr_yu, mut em_yu, mut srv) or { false }
	assert tc_yu[0].name == 'run_diffusion_edit' && tc_yu[0].id == 'yu00000011'
	assert tc_yu[1].name == 'inspect_result' && tc_yu[1].id == 'yu00000013'

	// 5. Upstream request serialization remaps `call_chatcmpl-*` IDs deterministically to 9-char
	// alphanumeric IDs consistently across paired assistant.tool_calls[].id and tool.tool_call_id,
	// while leaving short non-chatcmpl IDs unchanged.
	sess := ImageAgentSession{
		session_id:  'sess-id-remap'
		base_width:  64
		base_height: 64
		messages:    [
			ImageAgentMessage{
				role:    'user'
				content: 'Inspect and edit'
			},
			ImageAgentMessage{
				role:       'assistant'
				tool_calls: [
					ImageAgentToolCall{
						id:        'call_chatcmpl-21_0'
						name:      'run_diffusion_edit'
						arguments: '{"prompt":"clean sky"}'
					},
					ImageAgentToolCall{
						id:        'call_chatcmpl-26_0'
						name:      'inspect_result'
						arguments: '{}'
					},
				]
			},
			ImageAgentMessage{
				role:         'tool'
				tool_call_id: 'call_chatcmpl-21_0'
				content:      '{"ok":true}'
			},
			ImageAgentMessage{
				role:         'tool'
				tool_call_id: 'call_chatcmpl-26_0'
				content:      '{"ok":true}'
			},
			ImageAgentMessage{
				role:       'assistant'
				tool_calls: [
					ImageAgentToolCall{
						id:        'c2'
						name:      'inspect_layer_stack'
						arguments: '{}'
					},
				]
			},
			ImageAgentMessage{
				role:         'tool'
				tool_call_id: 'c2'
				content:      '{"ok":true}'
			},
		]
	}
	body := build_agent_upstream_request_json_ex('test-model', 'medium', &sess, false, false)
	assert !body.contains('call_chatcmpl-21_0'), 'long hyphenated call_chatcmpl ID must not leak upstream'
	assert !body.contains('call_chatcmpl-26_0'), 'long hyphenated call_chatcmpl ID must not leak upstream'
	dec := json2.decode[json2.Any](body) or {
		assert false, 'upstream JSON malformed: ${err}'
		return
	}
	msgs := (dec.as_map()['messages'] or { panic('missing messages') }).as_array()
	// messages[0]=system, [1]=user, [2]=assistant(2 tcs), [3]=tool0, [4]=tool1, [5]=assistant(c2), [6]=tool(c2)
	asst_tcs := (msgs[2].as_map()['tool_calls'] or { panic('missing tool_calls') }).as_array()
	id0 := (asst_tcs[0].as_map()['id'] or { json2.Null{} }).str()
	id1 := (asst_tcs[1].as_map()['id'] or { json2.Null{} }).str()
	assert id0 == 'c00000001' && id0.len == 9
	assert id1 == 'c00000002' && id1.len == 9
	assert (msgs[3].as_map()['tool_call_id'] or { json2.Null{} }).str() == 'c00000001'
	assert (msgs[4].as_map()['tool_call_id'] or { json2.Null{} }).str() == 'c00000002'
	c2_tcs := (msgs[5].as_map()['tool_calls'] or { panic('missing tool_calls') }).as_array()
	assert (c2_tcs[0].as_map()['id'] or { json2.Null{} }).str() == 'c2'
	assert (msgs[6].as_map()['tool_call_id'] or { json2.Null{} }).str() == 'c2'

	// 6. System prompt documents client-side undo/redo, clear_mask, source_layer_id="base",
	// and never references removed server-side manage_history.
	sys_prompt := build_agent_system_prompt_ex(&sess, false, false)
	assert !sys_prompt.contains('manage_history')
	assert sys_prompt.contains('control_studio(action="undo"|"redo")')
	assert sys_prompt.contains('control_studio(action="clear_mask")')
	assert sys_prompt.contains('sel.modify(mode="clear")')
	assert sys_prompt.contains('source_layer_id="base"')
	assert sys_prompt.contains('studio_state')
}
