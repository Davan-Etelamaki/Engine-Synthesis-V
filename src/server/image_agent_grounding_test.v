// Unit tests for image-agent grounding, media-budget compaction, and loop-safety helpers.
// Targets: find_largest_empty_region_rgba, detect_and_trim_tail_repetition,
// step_down_reasoning_effort, check_and_record_failed_op, plan_agent_vision_budget,
// build_agent_upstream_request_json_ex, analyze_image_region empty_region output.
module server

import json2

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
	res := find_largest_empty_region_rgba(rgba, w, h)
	assert res.found == true
	assert res.x0 >= 0.45 && res.x0 <= 0.55
	assert res.x1 >= 0.95 && res.x1 <= 1.0
	assert res.y0 <= 0.05
	assert res.y1 >= 0.95
	assert res.area_pct >= 40.0

	// Degenerate empty input returns found=false.
	empty_res := find_largest_empty_region_rgba([]u8{}, 0, 0)
	assert !empty_res.found
	assert empty_res.area_pct == 0.0

	// Verify analyze_image_region wires empty_region + empty_region_area_pct into JSON.
	mut sess := ImageAgentSession{
		session_id:  'grounding-empty-region'
		base_width:  w
		base_height: h
		base_rgba:   rgba
	}
	mut nil_ctx := &ServerToolContext(unsafe { nil })
	out := execute_agent_tool_call_with_ctx(mut sess, 'analyze_image_region', '{}', 0, 'req-empty', mut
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
	out_clean, trimmed_clean := detect_and_trim_tail_repetition(clean)
	assert !trimmed_clean
	assert out_clean == clean

	// Pattern of length 7 repeated 10 times at the tail -> must trim.
	prefix := 'Final summary before loop.'
	runaway := prefix + '\n' + 'repeat!'.repeat(10)
	out_trim, was_trimmed := detect_and_trim_tail_repetition(runaway)
	assert was_trimmed
	assert out_trim == prefix

	// Fewer than 8 repeats should NOT trigger trimming.
	short_rep := prefix + 'abc'.repeat(7)
	out_short, was_short := detect_and_trim_tail_repetition(short_rep)
	assert !was_short
	assert out_short == short_rep
}

fn test_step_down_reasoning_effort_chain() {
	assert step_down_reasoning_effort('xhigh') == 'high'
	assert step_down_reasoning_effort('high') == 'medium'
	assert step_down_reasoning_effort('medium') == 'low'
	assert step_down_reasoning_effort('low') == 'none'
	assert step_down_reasoning_effort('none') == 'none'
	assert step_down_reasoning_effort('HIGH') == 'medium'
}

fn test_check_and_record_failed_op_and_epoch_clear() {
	mut sess := ImageAgentSession{
		session_id:   'grounding-retry'
		canvas_epoch: 2
	}
	// First failed/noop call records signature and returns no warning.
	w1 := check_and_record_failed_op(mut sess, 'run_diffusion_edit', 'sig_abc', true)
	assert w1.len == 0
	assert sess.last_failed_op_sig == 'run_diffusion_edit@2:sig_abc'

	// Identical retry at same canvas_epoch triggers explicit warning.
	w2 := check_and_record_failed_op(mut sess, 'run_diffusion_edit', 'sig_abc', true)
	assert w2.len > 0
	assert w2.contains('run_diffusion_edit')
	assert w2.contains('canvas_v2')

	// Different args at same epoch updates signature without warning.
	w3 := check_and_record_failed_op(mut sess, 'run_diffusion_edit', 'sig_xyz', true)
	assert w3.len == 0
	assert sess.last_failed_op_sig == 'run_diffusion_edit@2:sig_xyz'

	// Incrementing canvas_epoch allows retrying sig_xyz cleanly without warning.
	sess.canvas_epoch++
	w4 := check_and_record_failed_op(mut sess, 'run_diffusion_edit', 'sig_xyz', true)
	assert w4.len == 0
	assert sess.last_failed_op_sig == 'run_diffusion_edit@3:sig_xyz'

	// Non-noop success clears last_failed_op_sig.
	w5 := check_and_record_failed_op(mut sess, 'run_diffusion_edit', 'sig_xyz', false)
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

	mut sess := ImageAgentSession{
		session_id:         'grounding-media-budget'
		original_thumb_b64: orig_b64
		base_thumb_b64:     orig_b64
		staged:             [
			ImageAgentStagedLayer{
				layer_id:  'S3'
				kind:      'image'
				thumb_b64: latest_b64
				committed: false
			},
		]
		messages:           [
			ImageAgentMessage{
				role:    'user'
				content: 'Initial edit request'
				images:  [
					ImageAgentAttachment{ b64: orig_b64, label: 'Original:' },
					ImageAgentAttachment{ b64: ref_b64, label: 'User reference 1', pinned: true },
				]
			},
			ImageAgentMessage{
				role:    'assistant'
				content: 'Step 1'
			},
			ImageAgentMessage{
				role:    'user'
				content: 'Visual preview S1'
				images:  [
					ImageAgentAttachment{ b64: huge_mid_1, label: 'Preview S1' },
				]
			},
			ImageAgentMessage{
				role:    'assistant'
				content: 'Step 2'
			},
			ImageAgentMessage{
				role:    'user'
				content: 'Visual preview S2'
				images:  [
					ImageAgentAttachment{ b64: huge_mid_2, label: 'Preview S2' },
				]
			},
			ImageAgentMessage{
				role:    'assistant'
				content: 'Step 3'
			},
			ImageAgentMessage{
				role:    'user'
				content: 'Visual preview S3'
				images:  [
					ImageAgentAttachment{ b64: small_mid_3, label: 'Preview S3' },
					ImageAgentAttachment{ b64: latest_b64, label: 'LATEST current image (S3)' },
				]
			},
		]
	}

	req_json := build_agent_upstream_request_json_ex('test-vlm', 'none', &sess, false, false)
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
