// Scope: Workflow planner normalization, presets, validation bounds, and edit plan routing.
// Targets: flat 1-stage, prompt LoRA merging, multi-stage pipelines, preset resolution, guard rails.
// Invariants: stage count <= 8, stride alignment enforced, transparent gated to RGBA archs, stateless == true.
module engine

import math
import diffusion.core

fn test_flat_normalization_and_prompt_lora_merge() {
	req := core.ImageGenRequest{
		model:  'qwen-image-2.1'
		prompt: 'glass vase <lora:lighting:0.7> <lora:detail:0.4:0.2>'
		width:  1024
		height: 1024
		steps:  8
		loras:  [core.LoraUnit{ name: 'lighting', weight: 1.1 }]
	}
	plan := build_workflow_plan(req, .qwen_image_21) or { panic(err) }
	assert plan.stateless
	assert plan.prompt == 'glass vase'
	assert plan.stages.len == 1
	assert plan.stages[0].kind == .txt2img
	assert plan.loras.len == 2
	assert plan.loras[0].name == 'lighting'
	assert math.abs(plan.loras[0].weight - 1.1) < 1e-6
	assert plan.loras[1].name == 'detail'
}

fn test_multistage_pipeline_and_presets() {
	stages := [
		core.WorkflowStage{ kind: .txt2img, width: 1024, height: 1024, steps: 8, cfg_scale: 1.0, denoise: 1.0 },
		core.WorkflowStage{ kind: .hires_refine, width: 1536, height: 1536, steps: 6, cfg_scale: 1.0, denoise: 0.45, upscale_factor: 1.5 },
		core.WorkflowStage{ kind: .inpaint, width: 1536, height: 1536, steps: 6, cfg_scale: 1.0, denoise: 0.6 },
	]
	plan := build_workflow_plan(core.ImageGenRequest{
		model:  'qwen-image-2.1'
		prompt: 'architectural courtyard'
		stages: stages
	}, .qwen_image_21) or { panic(err) }
	assert plan.stages.len == 3
	assert plan.stages[1].kind == .hires_refine
	assert plan.stages[2].kind == .inpaint
	assert plan.stateless

	presets := core.builtin_presets()
	assert presets.len == 3
	preset_plan := build_workflow_plan(core.ImageGenRequest{
		model:  'qwen-image-2.1'
		prompt: 'minimalist icon'
		preset: 'transparent_asset'
	}, .qwen_image_21) or { panic(err) }
	assert preset_plan.preset_name == 'transparent_asset'
	assert preset_plan.background == .transparent
	assert preset_plan.stateless

	sketch_plan := build_workflow_plan(core.ImageGenRequest{
		model:  'flux1'
		prompt: 'robot sketch'
		preset: 'sketch_to_render'
	}, .flux1) or { panic(err) }
	assert sketch_plan.stages.len == 2
	assert sketch_plan.stateless
}

fn test_workflow_guardrails_reject_invalid_inputs() {
	// 1. > 8 stages rejected
	mut too_many := []core.WorkflowStage{}
	for _ in 0 .. 9 {
		too_many << core.WorkflowStage{ kind: .txt2img, width: 512, height: 512, steps: 4, cfg_scale: 1.0, denoise: 1.0 }
	}
	mut failed_stages := false
	build_workflow_plan(core.ImageGenRequest{ model: 'm', prompt: 'p', stages: too_many }, .flux1) or {
		failed_stages = true
	}
	assert failed_stages

	// 2. Stride mismatch rejected (1000 not divisible by 16 for flux1)
	mut failed_stride := false
	build_workflow_plan(core.ImageGenRequest{ model: 'm', prompt: 'p', width: 1000, height: 1024 }, .flux1) or {
		failed_stride = true
	}
	assert failed_stride

	// 3. Transparent background rejected on non-RGBA arch
	mut failed_rgba := false
	build_workflow_plan(core.ImageGenRequest{ model: 'm', prompt: 'p', background: .transparent }, .sdxl) or {
		failed_rgba = true
	}
	assert failed_rgba

	// 4. Edit workflow routes cleanly for img2img and inpaint
	edit_plan := build_edit_workflow_plan(&core.ImageEditRequest{
		base:      core.ImageGenRequest{ model: 'm', prompt: 'add snow', width: 1024, height: 1024, steps: 8 }
		image_b64: 'AAAA'
		mask_b64:  'BBBB'
		strength:  0.65
	}, .qwen_image_21) or { panic(err) }
	assert edit_plan.stages.len == 1
	assert edit_plan.stages[0].kind == .inpaint
	assert math.abs(edit_plan.stages[0].denoise - 0.65) < 1e-6
	assert edit_plan.stateless

	// 5. Missing edit image rejected
	mut failed_edit := false
	build_edit_workflow_plan(&core.ImageEditRequest{
		base: core.ImageGenRequest{ model: 'm', prompt: 'edit', width: 1024, height: 1024, steps: 8 }
	}, .qwen_image_21) or { failed_edit = true }
	assert failed_edit

	// 6. rescale_phi validation and propagation via WorkflowPlan.with_rescale_phi
	p_phi := edit_plan.with_rescale_phi(0.7) or { panic(err) }
	assert math.abs(p_phi.rescale_phi - 0.7) < 1e-6
	assert p_phi.stages.len == edit_plan.stages.len
	for bad_phi in [f32(-0.1), f32(1.1), f32(math.nan()), f32(math.inf(1))] {
		mut rejected := false
		_ = edit_plan.with_rescale_phi(bad_phi) or {
			rejected = true
			core.WorkflowPlan{}
		}
		assert rejected, 'expected reject for rescale_phi=${bad_phi}'
	}
}

fn test_validate_rescale_phi_bounds() {
	for good_phi in [f32(0.0), f32(0.25), f32(0.5), f32(1.0)] {
		core.validate_rescale_phi(good_phi) or { panic('expected valid phi=${good_phi}: ${err}') }
	}
	for bad_phi in [f32(-0.001), f32(-1.0), f32(1.001), f32(2.0), f32(math.nan()), f32(math.inf(1)),
		f32(math.inf(-1))] {
		mut rejected := false
		core.validate_rescale_phi(bad_phi) or { rejected = true }
		assert rejected, 'expected reject for invalid rescale_phi=${bad_phi}'
	}
}

fn test_edit_workflow_preserves_distilled_cfg_and_subtle_strength() {
	// Distilled SD1.5/SDXL cfg_scale (1.8..2.5) and subtle strength (0.20..0.30) must NOT be clamped.
	plan_distilled := build_edit_workflow_plan(&core.ImageEditRequest{
		base:      core.ImageGenRequest{
			model:     'sdxl-lightning'
			prompt:    'subtle lighting polish'
			width:     1024
			height:    1024
			steps:     6
			cfg_scale: f32(2.0)
		}
		image_b64: 'AAAA'
		strength:  f32(0.22)
	}, .sdxl) or { panic(err) }
	assert math.abs(f64(plan_distilled.stages[0].cfg_scale) - 2.0) < 1e-6
	assert math.abs(f64(plan_distilled.stages[0].denoise) - 0.22) < 1e-6
	// Advisory edit_quantiles are still populated.
	assert plan_distilled.edit_quantiles.strength_min > 0.0
	assert plan_distilled.edit_quantiles.cfg_min > 0.0

	// High CFG (8.5) and full strength (1.0) must also be preserved verbatim.
	plan_hi := build_edit_workflow_plan(&core.ImageEditRequest{
		base:      core.ImageGenRequest{
			model:     'sdxl-base'
			prompt:    'strong recolor'
			width:     1024
			height:    1024
			steps:     25
			cfg_scale: f32(8.5)
		}
		image_b64: 'AAAA'
		strength:  f32(1.0)
	}, .sdxl) or { panic(err) }
	assert math.abs(f64(plan_hi.stages[0].cfg_scale) - 8.5) < 1e-6
	assert math.abs(f64(plan_hi.stages[0].denoise) - 1.0) < 1e-6
}
