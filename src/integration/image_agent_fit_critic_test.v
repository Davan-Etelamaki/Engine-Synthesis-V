// Scope: Unit and boundary tests for the deterministic 0-100 Visual Fit Critic,
//        semantic layer roles, strict 1-to-1 feature metrology gate, and 5-slot
//        channel-dominant diagnostic severity heatmap.
// Targets: evaluate_agent_visual_fit, infer_agent_layer_role, evaluate_feature_metrology_1to1,
//          render_agent_severity_heatmap_rgba, parse_prompt_assist_layer_stack.
module integration

import json2
import server.image_agent
import server.image_agent.critic
import server.prompt_assist

fn make_fit_test_rgba(w int, h int, r u8, g u8, b u8) []u8 {
	mut buf := []u8{len: w * h * 4}
	for i := 0; i < w * h; i++ {
		buf[i * 4] = r
		buf[i * 4 + 1] = g
		buf[i * 4 + 2] = b
		buf[i * 4 + 3] = 255
	}
	return buf
}

fn test_visual_fit_critic_good_vs_bad_canvas_and_fixes() {
	// Well-balanced high-contrast checkerboard scores 100 with 0 fixes.
	w, h := 16, 16
	mut good := []u8{len: w * h * 4}
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			idx := (y * w + x) * 4
			v := if ((x + y) & 1) == 0 { u8(70) } else { u8(190) }
			good[idx] = v
			good[idx + 1] = v
			good[idx + 2] = v
			good[idx + 3] = 255
		}
	}
	good_rep := critic.evaluate_agent_visual_fit(good, w, h, []image_agent.ImageAgentClientLayer{}, [
		prompt_assist.PromptAssistRegion{ label: 'subject', x1: 0.2, y1: 0.2, x2: 0.8, y2: 0.8 },
	])
	assert good_rep.score == 100
	assert good_rep.fixes.len == 0
	assert good_rep.to_json().contains('"score":100')

	// Flat pure-red blown canvas + OOB + overlapping regions scores low and emits fixes[].
	bad := make_fit_test_rgba(w, h, 255, 10, 10)
	bad_rep := critic.evaluate_agent_visual_fit(bad, w, h, []image_agent.ImageAgentClientLayer{}, [
		prompt_assist.PromptAssistRegion{ label: 'oob', x1: -0.1, y1: 0.1, x2: 0.5, y2: 0.5 },
		prompt_assist.PromptAssistRegion{ label: 'ov1', x1: 0.1, y1: 0.1, x2: 0.6, y2: 0.6 },
		prompt_assist.PromptAssistRegion{ label: 'ov2', x1: 0.12, y1: 0.12, x2: 0.58, y2: 0.58 },
	])
	assert bad_rep.score < 50
	assert bad_rep.fixes.len >= 3
	js := bad_rep.to_json()
	assert js.contains('"check":"contrast"')
	assert !js.contains('tone.adjust')
	assert js.contains('tone.levels or tone.curves')
	assert js.contains('"check":"color_balance"')
	assert js.contains('"check":"bounds"')
	assert js.contains('"check":"alignment"')
	// Stylistic exposure/cast advisories must be downgraded to info.
	for f in bad_rep.fixes {
		if f.check == 'color_balance' || f.check == 'clipping' {
			assert f.severity == 'info', 'expected info severity for ${f.check}, got ${f.severity}'
		}
	}
	// Empty regions omits bounds & alignment and rescales score (no 35 free points).
	no_reg_bad := critic.evaluate_agent_visual_fit(bad, w, h, []image_agent.ImageAgentClientLayer{}, []prompt_assist.PromptAssistRegion{})
	assert no_reg_bad.checks.len == 3
	assert no_reg_bad.score < 50
	no_reg_good := critic.evaluate_agent_visual_fit(good, w, h, []image_agent.ImageAgentClientLayer{}, []prompt_assist.PromptAssistRegion{})
	assert no_reg_good.checks.len == 3
	assert no_reg_good.score == 100
	// Alpha-only diff must be detected by severity heatmap.
	mut after_alpha := good.clone()
	for i := 0; i < w * h; i++ {
		after_alpha[i * 4 + 3] = 0
	}
	_, sev_counts := critic.render_agent_severity_heatmap_rgba(good, after_alpha, []u8{}, w, h)
	assert sev_counts[int(critic.AgentSeveritySlot.critical)] == w * h
}

fn test_semantic_layer_roles_and_live_layer_stack_tagging() {
	assert critic.infer_agent_layer_role(&image_agent.ImageAgentClientLayer{ is_base: true }, 512, 512) == .background
	assert critic.infer_agent_layer_role(&image_agent.ImageAgentClientLayer{ kind: 'mask' }, 512, 512) == .mask
	assert critic.infer_agent_layer_role(&image_agent.ImageAgentClientLayer{ name: 'Hero Headline' }, 512, 512) == .text
	assert critic.infer_agent_layer_role(&image_agent.ImageAgentClientLayer{ name: 'Warm LUT Grade' }, 512, 512) == .adjustment
	assert critic.infer_agent_layer_role(&image_agent.ImageAgentClientLayer{ name: 'Brand Logo Badge' }, 512, 512) == .overlay
	assert critic.infer_agent_layer_role(&image_agent.ImageAgentClientLayer{ name: 'Portrait', width: 200, height: 200 },
		512, 512) == .subject

	// Verify LIVE LAYER STACK in prompt assist includes semantic role tags.
	raw := json2.decode[json2.Any]('{"canvas":{"w":512,"h":512,"turn":1},"layers":[{"id":"L0","kind":"image","name":"BG"},{"id":"L1","kind":"text","name":"Title"}]}') or {
		panic(err)
	}
	txt := prompt_assist.parse_prompt_assist_layer_stack(raw)
	assert txt.contains('role=background')
	assert txt.contains('role=text')
}

fn test_feature_metrology_strict_1to1_matching() {
	reqs := [
		critic.AgentMetrologyRequirement{ id: 'r1', label: 'left_eye', x0: 0.1, y0: 0.1, x1: 0.4, y1: 0.4, min_iou: 0.5 },
		critic.AgentMetrologyRequirement{ id: 'r2', label: 'left_eye_dup', x0: 0.1, y0: 0.1, x1: 0.4, y1: 0.4, min_iou: 0.5 },
	]
	// Empty detected -> both unchecked.
	empty_rep := critic.evaluate_feature_metrology_1to1(reqs, []critic.AgentDetectedRegion{})
	assert !empty_rep.all_passed
	assert empty_rep.unchecked == 2

	// Single detected region can satisfy ONLY ONE requirement (strict 1-to-1).
	one_det := [critic.AgentDetectedRegion{ id: 'd1', x0: 0.1, y0: 0.1, x1: 0.4, y1: 0.4 }]
	one_rep := critic.evaluate_feature_metrology_1to1(reqs, one_det)
	assert !one_rep.all_passed
	assert one_rep.passed == 1
	assert one_rep.failed == 1

	// Two matching detected regions satisfy both 1-to-1.
	two_det := [
		critic.AgentDetectedRegion{ id: 'd1', x0: 0.1, y0: 0.1, x1: 0.4, y1: 0.4 },
		critic.AgentDetectedRegion{ id: 'd2', x0: 0.1, y0: 0.1, x1: 0.4, y1: 0.4 },
	]
	two_rep := critic.evaluate_feature_metrology_1to1(reqs, two_det)
	assert two_rep.all_passed
	assert two_rep.passed == 2
	assert two_rep.failed == 0
}

fn test_five_slot_severity_heatmap_channel_dominance() {
	before := make_fit_test_rgba(4, 1, 100, 100, 100)
	mut after := before.clone()
	// Pixel 0: unchanged (ok -> green dominant)
	// Pixel 1: small delta 16 (info -> blue dominant)
	after[4] = 116
	// Pixel 2: medium delta 50 (bridge -> violet)
	after[8] = 150
	// Pixel 3: huge delta 150 (critical -> red dominant)
	after[12] = 250

	hm, counts := critic.render_agent_severity_heatmap_rgba(before, after, []u8{}, 4, 1)
	assert hm.len == 16
	assert counts[int(critic.AgentSeveritySlot.ok)] == 1
	assert counts[int(critic.AgentSeveritySlot.info)] == 1
	assert counts[int(critic.AgentSeveritySlot.bridge)] == 1
	assert counts[int(critic.AgentSeveritySlot.critical)] == 1
	// Green dominant for ok pixel 0
	assert hm[1] > hm[0] && hm[1] > hm[2]
	// Blue dominant for info pixel 1
	assert hm[6] > hm[4] && hm[6] > hm[5]
	// Red dominant for critical pixel 3
	assert hm[12] > hm[13] && hm[12] > hm[14]
}
