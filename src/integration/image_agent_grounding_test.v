// Unit tests for image-agent grounding, media-budget compaction, and loop-safety helpers.
// Targets: find_largest_empty_region_rgba, detect_and_trim_tail_repetition,
// step_down_reasoning_effort, check_and_record_failed_op, plan_agent_vision_budget,
// suggest_agent_skills_hint, AgentRepeatErrorGuard, coerce_agent_tool_args_json.
module integration

import json2
import server.image_agent
import server.image_agent.critic
import server.web_tools

fn ia_gr_exec(mut s image_agent.ImageAgentSession, tool_name string, args_json string, entry_epoch i64, req_id string, mut tool_ctx &web_tools.ServerToolContext) image_agent.ImageAgentToolOutcome {
	mut irh := image_agent.ImageAgentRouteState{}
	return image_agent.execute_agent_tool_call_with_state(mut irh, mut s, tool_name, args_json, entry_epoch, req_id, mut tool_ctx)
}

fn ia_gr_build(model string, reasoning_effort string, s &image_agent.ImageAgentSession, enable_web_search bool, enable_web_fetch bool) string {
	mut irh := image_agent.ImageAgentRouteState{}
	return image_agent.build_agent_upstream_request_json_with_state(mut irh, model, reasoning_effort, s, enable_web_search, enable_web_fetch)
}

fn make_busy_left_empty_right_rgba(w int, h int) []u8 {
	mut rgba := []u8{len: w * h * 4}
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			idx := (y * w + x) * 4
			if x < w / 2 {
				// Busy high-contrast checkerboard / stripes on left half.
				v := if ((x / 3) + (y / 3)) % 2 == 0 { u8(20) } else { u8(230) }
				rgba[idx] = v
				rgba[idx + 1] = u8((x * 7 + y * 5) % 255)
				rgba[idx + 2] = u8(255 - v)
				rgba[idx + 3] = 255
			} else {
				// Uniform calm background on right half.
				rgba[idx] = 240
				rgba[idx + 1] = 242
				rgba[idx + 2] = 245
				rgba[idx + 3] = 255
			}
		}
	}
	return rgba
}

fn test_find_largest_empty_region_rgba_busy_left_empty_right() {
	w := 200
	h := 100
	rgba := make_busy_left_empty_right_rgba(w, h)
	res := critic.find_largest_empty_region_rgba(rgba, w, h)
	assert res.found == true
	assert res.x0 >= 0.45 && res.x0 <= 0.55
	assert res.x1 >= 0.95 && res.x1 <= 1.0
	assert res.y0 <= 0.05
	assert res.y1 >= 0.95
	assert res.area_pct >= 40.0

	// Degenerate empty input returns found=false.
	empty_res := critic.find_largest_empty_region_rgba([]u8{}, 0, 0)
	assert !empty_res.found
	assert empty_res.area_pct == 0.0

	// Verify analyze_image_region wires empty_region + empty_region_area_pct into JSON.
	mut sess := image_agent.ImageAgentSession{
		session_id:  'grounding-empty-region'
		base_width:  w
		base_height: h
		base_rgba:   rgba
	}
	mut nil_ctx := &web_tools.ServerToolContext(unsafe { nil })
	out := ia_gr_exec(mut sess, 'analyze_image_region', '{}', 0, 'req-empty', mut
		nil_ctx)
	assert out.ok
	dec := json2.decode[json2.Any](out.result_json) or { panic('invalid analyze json: ${err}') }
	m := dec.as_map()
	er := (m['empty_region'] or { panic('missing empty_region') }).as_array()
	assert er.len == 4
	assert er[0].f64() >= 0.45
	assert er[2].f64() >= 0.95
	area_pct := (m['empty_region_area_pct'] or { panic('missing empty_region_area_pct') }).f64()
	assert area_pct >= 40.0
}

fn test_detect_and_trim_tail_repetition() {
	clean := 'Completed the background adjustment and checked edge transitions cleanly.'
	out_clean, trimmed_clean := critic.detect_and_trim_tail_repetition(clean)
	assert !trimmed_clean
	assert out_clean == clean

	// Pattern of length 7 repeated 10 times at the tail -> must trim.
	prefix := 'Final summary before loop.'
	runaway := prefix + '\n' + 'repeat!'.repeat(10)
	out_trim, was_trimmed := critic.detect_and_trim_tail_repetition(runaway)
	assert was_trimmed
	assert out_trim == prefix

	// Fewer than 8 repeats should NOT trigger trimming.
	short_rep := prefix + 'abc'.repeat(7)
	out_short, was_short := critic.detect_and_trim_tail_repetition(short_rep)
	assert !was_short
	assert out_short == short_rep
}

fn test_step_down_reasoning_effort_chain() {
	assert critic.step_down_reasoning_effort('xhigh') == 'high'
	assert critic.step_down_reasoning_effort('high') == 'medium'
	assert critic.step_down_reasoning_effort('medium') == 'low'
	assert critic.step_down_reasoning_effort('low') == 'none'
	assert critic.step_down_reasoning_effort('none') == 'none'
	assert critic.step_down_reasoning_effort('HIGH') == 'medium'
}

fn test_check_and_record_failed_op_and_epoch_clear() {
	mut sess := image_agent.ImageAgentSession{
		session_id:   'grounding-retry'
		canvas_epoch: 2
	}
	// First failed/noop call records signature and returns no warning.
	w1 := critic.check_and_record_failed_op(mut sess, 'run_diffusion_edit', 'sig_abc', true)
	assert w1.len == 0
	assert sess.last_failed_op_sig == 'run_diffusion_edit@2:sig_abc'

	// Identical retry at same canvas_epoch triggers explicit warning.
	w2 := critic.check_and_record_failed_op(mut sess, 'run_diffusion_edit', 'sig_abc', true)
	assert w2.len > 0
	assert w2.contains('run_diffusion_edit')
	assert w2.contains('canvas_v2')

	// Different args at same epoch updates signature without warning.
	w3 := critic.check_and_record_failed_op(mut sess, 'run_diffusion_edit', 'sig_xyz', true)
	assert w3.len == 0
	assert sess.last_failed_op_sig == 'run_diffusion_edit@2:sig_xyz'

	// Incrementing canvas_epoch allows retrying sig_xyz cleanly without warning.
	sess.canvas_epoch++
	w4 := critic.check_and_record_failed_op(mut sess, 'run_diffusion_edit', 'sig_xyz', true)
	assert w4.len == 0
	assert sess.last_failed_op_sig == 'run_diffusion_edit@3:sig_xyz'

	// Non-noop success clears last_failed_op_sig.
	w5 := critic.check_and_record_failed_op(mut sess, 'run_diffusion_edit', 'sig_xyz', false)
	assert w5.len == 0
	assert sess.last_failed_op_sig.len == 0
}

fn test_dual_threshold_vision_byte_budget_compaction() {
	orig_b64 := 'ORIG_ANCHOR_' + 'A'.repeat(1024)
	latest_b64 := 'LATEST_WORK_' + 'B'.repeat(1024)
	ref_b64 := 'PINNED_REF_' + 'R'.repeat(1024)
	// Two huge intermediate previews (9 MiB each = 18 MiB > 16 MiB budget),
	// plus one smaller recent preview (1 MiB) that still fits.
	huge_mid_1 := 'MID_HUGE_1_' + 'X'.repeat(9 * 1024 * 1024)
	huge_mid_2 := 'MID_HUGE_2_' + 'Y'.repeat(9 * 1024 * 1024)
	small_mid_3 := 'MID_SMALL_3_' + 'Z'.repeat(2048)

	mut sess := image_agent.ImageAgentSession{
		session_id:         'grounding-media-budget'
		original_thumb_b64: orig_b64
		base_thumb_b64:     orig_b64
		staged:             [
			image_agent.ImageAgentStagedLayer{
				layer_id:  'S3'
				kind:      'image'
				thumb_b64: latest_b64
				committed: false
			},
		]
		messages:           [
			image_agent.ImageAgentMessage{
				role:    'user'
				content: 'Initial edit request'
				images:  [
					image_agent.ImageAgentAttachment{ b64: orig_b64, label: 'Original:' },
					image_agent.ImageAgentAttachment{ b64: ref_b64, label: 'User reference 1', pinned: true },
				]
			},
			image_agent.ImageAgentMessage{
				role:    'assistant'
				content: 'Step 1'
			},
			image_agent.ImageAgentMessage{
				role:    'user'
				content: 'Visual preview S1'
				images:  [
					image_agent.ImageAgentAttachment{ b64: huge_mid_1, label: 'Preview S1' },
				]
			},
			image_agent.ImageAgentMessage{
				role:    'assistant'
				content: 'Step 2'
			},
			image_agent.ImageAgentMessage{
				role:    'user'
				content: 'Visual preview S2'
				images:  [
					image_agent.ImageAgentAttachment{ b64: huge_mid_2, label: 'Preview S2' },
				]
			},
			image_agent.ImageAgentMessage{
				role:    'assistant'
				content: 'Step 3'
			},
			image_agent.ImageAgentMessage{
				role:    'user'
				content: 'Visual preview S3'
				images:  [
					image_agent.ImageAgentAttachment{ b64: small_mid_3, label: 'Preview S3' },
					image_agent.ImageAgentAttachment{ b64: latest_b64, label: 'LATEST current image (S3)' },
				]
			},
		]
	}

	req_json := ia_gr_build('test-vlm', 'none', &sess, false, false)
	// Pinned: Original + Latest Working Image + User ref MUST be preserved.
	assert req_json.contains('ORIG_ANCHOR_')
	assert req_json.contains('LATEST_WORK_')
	assert req_json.contains('PINNED_REF_')
	// Newest small preview + one 9 MiB preview fit under 16 MiB; the older 9 MiB preview is omitted!
	assert req_json.contains('MID_SMALL_3_')
	assert req_json.contains('MID_HUGE_2_')
	assert !req_json.contains('MID_HUGE_1_')
	assert req_json.contains('[earlier preview omitted to stay within media budget]')
	// Stepped-down reasoning_effort 'none' is preserved in upstream JSON.
	assert req_json.contains('"reasoning_effort":"none"')
}

fn test_empty_region_exact_channel_diff_boundary() {
	// Exact boundary check for image_agent_empty_channel_diff (14):
	// Background (100,100,100) quantizes to bin center (100,100,100) exactly.
	// Right half has G = 114 (adg == 14, NOT > 14), so entire canvas must remain empty.
	// Mutating `adg > 14` to `adg >= 14` marks right half busy and halves area_pct.
	w := 100
	h := 100
	mut rgba := []u8{len: w * h * 4}
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			idx := (y * w + x) * 4
			rgba[idx] = 100
			rgba[idx + 1] = if x < 60 { u8(100) } else { u8(114) }
			rgba[idx + 2] = 100
			rgba[idx + 3] = 255
		}
	}
	res := critic.find_largest_empty_region_rgba(rgba, w, h)
	assert res.found
	assert res.area_pct >= 99.0
	assert res.x0 <= 0.01 && res.x1 >= 0.99
}

fn test_plan_agent_vision_budget_orig_anchor_first_match_only() {
	// Exact boundary check for orig_msg_idx < 0 && orig_b64.len > 0 && img.b64 == orig_b64:
	// - msg 0 has a non-matching image (kills second && -> ||)
	// - msg 1 has the first orig_b64 match
	// - msg 2 has a duplicate orig_b64 (kills first && -> || which would overwrite orig_msg_idx=2)
	orig_b64 := 'ORIG_ANCHOR_EXACT'
	sess := image_agent.ImageAgentSession{
		session_id:         'grounding-anchor-boundary'
		original_thumb_b64: orig_b64
		base_thumb_b64:     orig_b64
		messages:           [
			image_agent.ImageAgentMessage{
				role:   'user'
				images: [image_agent.ImageAgentAttachment{ b64: 'NON_MATCHING_FRAME' }]
			},
			image_agent.ImageAgentMessage{
				role:   'user'
				images: [image_agent.ImageAgentAttachment{ b64: orig_b64 }]
			},
			image_agent.ImageAgentMessage{
				role:   'user'
				images: [image_agent.ImageAgentAttachment{ b64: orig_b64 }]
			},
		]
	}
	plan := critic.plan_agent_vision_budget(&sess)
	assert plan.orig_msg_idx == 1
	assert plan.orig_img_idx == 0
}

fn test_suggest_agent_skills_hint_scoring_and_thresholds() {
	skills := [
		image_agent.ImageAgentSkill{
			id:      'localized_masked_inpaint'
			title:   'Localized Masked Inpaint'
			summary: 'Use tight feathering and mask regions for clean object replacement.'
			tags:    ['inpaint', 'mask', 'object']
		},
		image_agent.ImageAgentSkill{
			id:      'portrait_skin_retouch'
			title:   'Portrait Skin Retouch'
			summary: 'Preserve natural skin texture while balancing studio lighting.'
			tags:    ['portrait', 'skin', 'retouch', 'lighting']
		},
		image_agent.ImageAgentSkill{
			id:      'cinematic_color_grade'
			title:   'Cinematic Color Grade'
			summary: 'Warm highlights and cool shadows for dramatic color grading.'
			tags:    ['color', 'grade', 'shadows', 'highlights']
		},
		image_agent.ImageAgentSkill{
			id:      'background_cutout_replace'
			title:   'Background Cutout Replace'
			summary: 'Isolate foreground subjects and swap studio backdrops cleanly.'
			tags:    ['background', 'cutout', 'subject', 'backdrop']
		},
	]

	// Positive: multiple matching words -> ranks id/tag matches highest, returns compact 1-line hint.
	hint := critic.suggest_agent_skills_hint('Please retouch portrait skin and balance studio lighting for this image',
		skills)
	assert hint.starts_with('Suggested skills (call read_skill if helpful): ')
	assert !hint.contains('\n')
	assert hint.contains('portrait_skin_retouch (Preserve natural skin texture while balancing studio lighting.)')
	assert !hint.contains('localized_masked_inpaint')

	// Positive: exact skill id mention succeeds even with only 1 token or exact-length message.
	exact_hint := critic.suggest_agent_skills_hint('Run localized_masked_inpaint please', skills)
	assert exact_hint.contains('localized_masked_inpaint')
	exact_len_hint := critic.suggest_agent_skills_hint('localized_masked_inpaint', skills)
	assert exact_len_hint.contains('localized_masked_inpaint')

	// Positive: deterministic tie-breaking when two skills have identical score and match_cnt.
	tied_skills := [
		image_agent.ImageAgentSkill{
			id:      'zeta_retouch'
			title:   'Zeta Retouch'
			summary: 'Smooth portrait skin tone.'
			tags:    ['portrait', 'skin']
		},
		image_agent.ImageAgentSkill{
			id:      'alpha_retouch'
			title:   'Alpha Retouch'
			summary: 'Smooth portrait skin tone.'
			tags:    ['portrait', 'skin']
		},
	]
	tied_hint := critic.suggest_agent_skills_hint('portrait skin', tied_skills)
	assert tied_hint.index('alpha_retouch') or { 999 } < tied_hint.index('zeta_retouch') or { 0 }

	// Positive: top-3 cap when all 4 skills match >= 2 distinct words.
	all_hint := critic.suggest_agent_skills_hint('inpaint mask portrait skin color grade background cutout',
		skills)
	assert all_hint.starts_with('Suggested skills (call read_skill if helpful): ')
	items := all_hint.all_after('Suggested skills (call read_skill if helpful): ').split('; ')
	assert items.len == 3

	// Negative: stopwords only or < 2 distinct matching words (and score < 5) returns ''.
	assert critic.suggest_agent_skills_hint('please make this image from that with the and for into',
		skills) == ''
	assert critic.suggest_agent_skills_hint('adjust exposure on shadows', skills) == ''
	assert critic.suggest_agent_skills_hint('', skills) == ''
	assert critic.suggest_agent_skills_hint('portrait skin retouch', []image_agent.ImageAgentSkill{}) == ''

	// Positive: hyphenated skill id boundary (is_skill_id_char includes '-'), 2-char domain tag ('qa'), and score >= 5.
	assert critic.is_skill_id_char(`-`)
	qa_skills := [
		image_agent.ImageAgentSkill{
			id:      'visual-qa-check'
			title:   'Visual QA Check'
			summary: 'Run visual QA inspection.'
			tags:    ['qa', 'verify']
		},
	]
	assert critic.text_mentions_exact_skill_id('run visual-qa-check now', 'visual-qa-check')
	assert !critic.text_mentions_exact_skill_id('run super-visual-qa-check now', 'visual-qa-check')
	qa_hint := critic.suggest_agent_skills_hint('please run qa', qa_skills)
	assert qa_hint.contains('visual-qa-check')
}

fn test_agent_repeat_error_guard_circuit_breaker() {
	mut guard := critic.AgentRepeatErrorGuard{}
	assert guard.threshold == 3

	// 1st and 2nd identical failures do not trip circuit yet.
	assert !guard.record_outcome('run_diffusion_edit', false, 'invalid_mask', '{"strength":0.5}')
	assert guard.consecutive == 1
	assert !guard.record_outcome('run_diffusion_edit', false, 'invalid_mask', '  {"strength":0.5}  ')
	assert guard.consecutive == 2

	// 3rd identical failure trips circuit.
	assert guard.record_outcome('run_diffusion_edit', false, 'invalid_mask', '{"strength":0.5}')
	assert guard.consecutive == 3

	// Different error_code or args resets consecutive count to 1 (does not stay tripped).
	assert !guard.record_outcome('run_diffusion_edit', false, 'oom', '{"strength":0.5}')
	assert guard.consecutive == 1
	assert !guard.record_outcome('run_diffusion_edit', false, 'oom', '{"strength":0.7}')
	assert guard.consecutive == 1

	// Success resets guard completely.
	assert !guard.record_outcome('run_diffusion_edit', true, '', '{"strength":0.7}')
	assert guard.consecutive == 0
	assert guard.last_sig == ''

	// Custom threshold = 2 trips on second consecutive identical error.
	mut short_guard := critic.AgentRepeatErrorGuard{
		threshold: 2
	}
	assert !short_guard.record_outcome('apply_deterministic_ops', false, 'bad_op', '{}')
	assert short_guard.record_outcome('apply_deterministic_ops', false, 'bad_op', '{}')
}

fn test_coerce_agent_tool_args_json_unwraps_structured_keys_only() {
	// Positive: stringified array & object for known structured keys are unwrapped,
	// while non-structured string fields (prompt, label, text) stay untouched even if JSON-like.
	raw := '{"ops":"[{\\"op\\":\\"tone.exposure\\",\\"value\\":0.2}]","params":"{\\"radius\\":4}","region":"[0.1,0.2,0.8,0.9]","layer_ids":"[\\"L0\\",\\"L1\\"]","loras":"[{\\"name\\":\\"detail\\",\\"weight\\":0.6}]","mask_shapes":"[{\\"type\\":\\"rect\\"}]","prompt":"{\\"keep\\":\\"as_string\\"}","label":"[1,2,3]","text":"{\\"raw\\":true}"}'
	coerced := critic.coerce_agent_tool_args_json(raw)
	dec := json2.decode[json2.Any](coerced) or { panic('coerced json invalid: ${err}') }
	m := dec.as_map()

	ops := m['ops'] or { panic('missing ops') }
	assert ops is []json2.Any
	assert ops.as_array().len == 1

	params := m['params'] or { panic('missing params') }
	assert params is map[string]json2.Any
	assert (params.as_map()['radius'] or { json2.Any(0) }).int() == 4

	region := m['region'] or { panic('missing region') }
	assert region is []json2.Any
	assert region.as_array().len == 4

	layer_ids := m['layer_ids'] or { panic('missing layer_ids') }
	assert layer_ids is []json2.Any
	assert layer_ids.as_array().len == 2

	loras := m['loras'] or { panic('missing loras') }
	assert loras is []json2.Any
	assert loras.as_array().len == 1

	mask_shapes := m['mask_shapes'] or { panic('missing mask_shapes') }
	assert mask_shapes is []json2.Any
	assert mask_shapes.as_array().len == 1

	// Non-structured keys MUST remain untouched strings.
	prompt_v := m['prompt'] or { panic('missing prompt') }
	assert prompt_v is string
	assert prompt_v.str() == '{"keep":"as_string"}'
	label_v := m['label'] or { panic('missing label') }
	assert label_v is string
	assert label_v.str() == '[1,2,3]'
	text_v := m['text'] or { panic('missing text') }
	assert text_v is string
	assert text_v.str() == '{"raw":true}'

	// Negative: malformed inner JSON, non-object/array JSON string, already-structured JSON,
	// or invalid outer JSON must return original raw string unchanged.
	malformed_inner := '{"ops":"[{\\"op\\":broken"}'
	assert critic.coerce_agent_tool_args_json(malformed_inner) == malformed_inner

	half_bracket := '{"ops":"{foo","params":"[1,2}","region":"bar}"}'
	assert critic.coerce_agent_tool_args_json(half_bracket) == half_bracket

	primitive_inner := '{"ops":"123","params":"true"}'
	assert critic.coerce_agent_tool_args_json(primitive_inner) == primitive_inner

	already_structured := '{"ops":[{"op":"tone.exposure"}],"prompt":"brighten sky"}'
	assert critic.coerce_agent_tool_args_json(already_structured) == already_structured

	invalid_outer := 'not json at all'
	assert critic.is_structured_agent_arg_key('steps')
	assert critic.is_structured_agent_arg_key('options')
	assert critic.is_structured_agent_arg_key('tags')
	raw_extra := '{"steps":"[{\\"tool\\":\\"list_assets\\"}]","options":"[\\"A\\",\\"B\\"]","tags":"[\\"qa\\"]"}'
	dec_extra := (json2.decode[json2.Any](critic.coerce_agent_tool_args_json(raw_extra)) or { panic(err) }).as_map()
	assert (dec_extra['steps'] or { panic('missing steps') }) is []json2.Any
	assert (dec_extra['options'] or { panic('missing options') }) is []json2.Any
	assert (dec_extra['tags'] or { panic('missing tags') }) is []json2.Any
}

fn test_build_agent_upstream_request_appends_suggested_skills_hint() {
	mut sess := image_agent.ImageAgentSession{
		session_id:         'grounding-skill-hint-wire'
		client_skills_json: '[{"id":"custom_neon_sign_glow","title":"Neon Sign Glow","summary":"Add crisp neon bloom and night reflections.","body":"Apply controlled bloom and wet night reflections.","tags":["neon","sign","glow","night"]}]'
		messages:           [
			image_agent.ImageAgentMessage{
				role:    'user'
				content: 'Please add neon sign glow with night reflections'
			},
		]
	}
	req_json := ia_gr_build('test-vlm', 'medium', &sess, false, false)
	assert req_json.contains('Suggested skills (call read_skill if helpful): ')
	assert req_json.contains('custom_neon_sign_glow')
}
