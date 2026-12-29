// Image edit orchestration and PNG metadata helpers split out from engine.v
// to keep both files well under the LOC budget.
module engine

import math
import time
import diffusion.core
import diffusion.imaging
import diffusion.ops

fn format_png_stage_kvs(st &core.WorkflowStage, seed i64, model_name string, arch core.DiffusionArch, out_w int, out_h int) []string {
	sz_w := if out_w > 0 { out_w } else { st.width }
	sz_h := if out_h > 0 { out_h } else { st.height }
	mut kvs := [
		'Steps: ${st.steps}',
		'Sampler: ${st.sampler.str()}',
		'Scheduler: ${st.scheduler.str()}',
		'CFG scale: ${st.cfg_scale:.2f}',
		'Seed: ${seed}',
		'Size: ${sz_w}x${sz_h}',
		'Model: ${model_name}',
		'Arch: ${arch.str()}',
	]
	if st.denoise < 1.0 {
		kvs << 'Denoising strength: ${st.denoise:.2f}'
	}
	if st.controlnets.len > 0 {
		mut cns := []string{cap: st.controlnets.len}
		for cn in st.controlnets {
			if cn.enabled {
				cns << '${cn.model}(${cn.preprocessor.str()}:${cn.weight:.2f})'
			}
		}
		if cns.len > 0 {
			kvs << 'ControlNets: ${cns.join(';')}'
		}
	}
	return kvs
}

fn format_png_parameters_text(plan &core.WorkflowPlan, seed i64, model_name string, arch core.DiffusionArch, out_w int, out_h int) string {
	mut lines := []string{}
	lines << plan.prompt
	if plan.negative_prompt.trim_space().len > 0 {
		lines << 'Negative prompt: ${plan.negative_prompt}'
	}
	if plan.stages.len == 0 {
		lines << format_png_stage_kvs(&core.WorkflowStage{}, seed, model_name, arch, out_w, out_h).join(', ')
		return lines.join('\n')
	}
	last_idx := plan.stages.len - 1
	for idx, st in plan.stages {
		sw := if idx == last_idx && out_w > 0 { out_w } else { st.width }
		sh := if idx == last_idx && out_h > 0 { out_h } else { st.height }
		kvs := format_png_stage_kvs(&st, seed, model_name, arch, sw, sh)
		if idx == 0 {
			lines << kvs.join(', ')
		} else {
			lines << 'Stage ${idx + 1}: ${kvs.join(', ')}'
		}
	}
	return lines.join('\n')
}

fn attach_png_metadata(img core.EncodedImage, plan &core.WorkflowPlan, seed i64, model_name string, arch core.DiffusionArch) core.EncodedImage {
	if img.format != .png || img.data.len < 8 {
		return img
	}
	meta := format_png_parameters_text(plan, seed, model_name, arch, img.width, img.height)
	with_txt := imaging.embed_png_text_chunk(img.data, 'parameters', meta) or { return img }
	return core.EncodedImage{
		...img
		data: with_txt
	}
}

// edit validates req through the canonical build_edit_workflow_plan helper and
// executes img2img or masked inpaint completely in memory with zero disk writes.
pub fn (mut e DiffusionEngine) edit(req core.ImageEditRequest) !ImageGenResult {
	t0 := time.sys_mono_now()
	target_name := e.resolve_target_name(req.base.model) or {
		e.errors_total++
		return err
	}
	target_arch := e.resolve_model_arch(target_name) or {
		e.errors_total++
		return err
	}
	raw_plan := build_edit_workflow_plan(&req, target_arch) or {
		e.errors_total++
		return err
	}
	target, arch, backend := e.resolve_target_model_and_backend(target_name) or {
		e.errors_total++
		return err
	}
	_, raw_init := imaging.decode_base64_image(req.image_b64) or {
		e.errors_total++
		return err
	}
	raw_init_px := imaging.decode_image(raw_init) or {
		e.errors_total++
		return err
	}
	plan, target_w, target_h, use_stage_dims := resolve_edit_plan_and_dims(&raw_plan,
		raw_init_px.width, raw_init_px.height, req.tiled_upscale.enabled)
	if !req.tiled_upscale.enabled && target_w >= 64 && target_h >= 64 && req.base.width > 0
		&& req.base.height > 0 && req.base.stages.len == 0 {
		snapped := core.ImageEditRequest{
			...req
			base: core.ImageGenRequest{
				...req.base
				width:  target_w
				height: target_h
			}
		}
		snapped.validate(target_arch) or {
			e.errors_total++
			return err
		}
	}
	init_px := prepare_edit_init_px(&raw_init_px, &plan, target_w, target_h, req.resize_mode) or {
		e.errors_total++
		return err
	}
	mut mask_opt := ?core.DecodedPixels(none)
	if req.mask_b64.trim_space().len > 0 {
		_, raw_mask := imaging.decode_base64_image(req.mask_b64) or {
			e.errors_total++
			return err
		}
		mask_px := imaging.decode_image(raw_mask) or {
			e.errors_total++
			return err
		}
		mask_opt = mask_px
	}
	for lu in collect_effective_plan_loras(&plan) {
		e.touch_lora(lu.name) or {
			e.errors_total++
			return err
		}
	}
	ctrl_maps := e.prepare_control_previews(&plan) or {
		e.errors_total++
		return err
	}
	mut work_ctrl_maps := if use_stage_dims && ctrl_maps.len > 0 {
		resize_control_maps_to(ctrl_maps, target_w, target_h, req.resize_mode) or {
			e.errors_total++
			return err
		}
	} else {
		ctrl_maps.clone()
	}
	base_seed := e.next_seed(req.base.seed)
	mut work_init := init_px
	mut work_mask := ?core.DecodedPixels(none)
	mut full_res_active := false
	mut crop_box := core.InpaintCropBox{}
	mut processed_mask := core.DecodedPixels{}
	mut edit_plan := plan
	mut ctx_stitch := imaging.ContextStitchRecord{}
	mut ctx_stitch_active := false
	if raw_mask := mask_opt {
		stride := arch.inpaint_crop_align()
		work_init, processed_mask, ctx_stitch, crop_box, ctx_stitch_active = ops.engine_prepare_mask_and_fill(&init_px,
			&raw_mask, &req, stride, base_seed) or {
			e.errors_total++
			return err
		}
		if req.inpaint_full_res {
			if req.tiled_upscale.enabled {
				e.errors_total++
				return error('image edit: inpaint_full_res and tiled_upscale cannot be combined')
			}
			if !ctx_stitch_active {
				crop_box = imaging.compute_inpaint_crop_box_aligned(&processed_mask,
					req.inpaint_full_res_padding, init_px.width, init_px.height, stride) or {
					e.errors_total++
					return err
				}
			}
			if crop_box.w < init_px.width || crop_box.h < init_px.height {
				work_init = imaging.crop_pixels(&work_init, crop_box) or {
					e.errors_total++
					return err
				}
				// Avoid boundary double-blending (alpha_1 * alpha_2): keep inner latent
				// blend binary when stitch_context_crop performs the outer feathered blend.
				inner_mask := if ctx_stitch_active {
					imaging.binarize_mask_for_paste(&processed_mask)
				} else {
					processed_mask
				}
				work_mask = imaging.crop_pixels(&inner_mask, crop_box) or {
					e.errors_total++
					return err
				}
				work_ctrl_maps = imaging.crop_control_maps_for_box(work_ctrl_maps, crop_box, init_px.width,
					init_px.height) or {
					e.errors_total++
					return err
				}
				if edit_plan.stages.len > 0 && crop_box.w % stride == 0 && crop_box.h % stride == 0 {
					mut c_stages := edit_plan.stages.clone()
					bw, bh := c_stages[0].width, c_stages[0].height
					for si, st in c_stages {
						if si > 0 && (st.width != bw || st.height != bh) {
							e.errors_total++
							return error('image edit: inpaint_full_res does not support multi-stage size mismatch')
						}
						c_stages[si] = core.WorkflowStage{
							...st
							width:  crop_box.w
							height: crop_box.h
						}
					}
					edit_plan = core.WorkflowPlan{
						...edit_plan
						stages: c_stages
					}
				}
				full_res_active = true
			} else {
				work_mask = processed_mask
			}
		} else {
			work_mask = processed_mask
		}
	}
	mut images := []core.EncodedImage{cap: req.base.n}
	for i := 0; i < req.base.n; i++ {
		if e.cancel_check != unsafe { nil } && e.cancel_check() {
			if e.progress_cb != unsafe { nil } {
				e.progress_cb(false, i, req.base.n, 0.0)
			}
			return error('image edit cancelled')
		}
		if e.progress_cb != unsafe { nil } {
			e.progress_cb(true, i, req.base.n, 0.0)
		}
		img_seed := base_seed + i64(i)
		mut img := if req.tiled_upscale.enabled {
			canvas_w := int(math.round(f64(work_init.width) * f64(req.tiled_upscale.scale)))
			canvas_h := int(math.round(f64(work_init.height) * f64(req.tiled_upscale.scale)))
			tile_cb := fn [backend, edit_plan, img_seed, work_mask, work_ctrl_maps, canvas_w, canvas_h, req, arch] (tile_px core.DecodedPixels, spec core.TileSpec) !core.DecodedPixels {
				gen_px, t_mask, t_ctrl, need_pad := imaging.prepare_tiled_upscale_tile(tile_px,
					spec, work_mask, work_ctrl_maps, canvas_w, canvas_h, arch)!
				mut t_plan := edit_plan
				if t_plan.stages.len > 0 {
					mut t_stages := t_plan.stages.clone()
					t_stages[0] = core.WorkflowStage{
						...t_stages[0]
						width:  gen_px.width
						height: gen_px.height
					}
					t_plan = core.WorkflowPlan{
						...t_plan
						stages: t_stages
					}
				}
				tile_img := backend.generate_fn(t_plan, img_seed, gen_px, t_mask, t_ctrl,
					req.tiled_upscale.denoise, 0)!
				out_tile := imaging.decode_image(tile_img.data)!
				return if need_pad && (out_tile.width != spec.w || out_tile.height != spec.h) {
					imaging.crop_pixels(&out_tile, core.InpaintCropBox{ x: 0, y: 0, w: spec.w, h: spec.h })!
				} else {
					out_tile
				}
			}
			tiled_px := run_tiled_upscale_pixels_with_spec(&work_init, req.tiled_upscale,
				tile_cb) or {
				if e.progress_cb != unsafe { nil } {
					e.progress_cb(false, i, req.base.n, 0.0)
				}
				e.errors_total++
				return err
			}
			imaging.encode_image(tiled_px.pixels, tiled_px.width, tiled_px.height, tiled_px.channels,
				plan.output_format, plan.output_compression, img_seed) or {
				e.errors_total++
				return err
			}
		} else {
			backend.generate_fn(edit_plan, img_seed, work_init, work_mask, work_ctrl_maps,
				req.strength, 0) or {
				if e.progress_cb != unsafe { nil } {
					e.progress_cb(false, i, req.base.n, 0.0)
				}
				e.errors_total++
				return err
			}
		}
		// Keep pixels decoded across color_match and full_res paste (single final encode).
		need_cm := plan.color_match in ['histogram', 'stats', 'mkl']
		if need_cm || full_res_active {
			mut work_px := imaging.decode_image(img.data) or {
				e.errors_total++
				return err
			}
			if need_cm {
				ref_px := if full_res_active { imaging.crop_pixels(&init_px, crop_box)! } else { init_px }
				work_px = if plan.color_match == 'histogram' {
					imaging.match_color_histogram(&work_px, &ref_px, f32(1.0))!
				} else if plan.color_match == 'mkl' {
					imaging.apply_color_match_mkl(&work_px, &ref_px, f32(1.0))!
				} else {
					imaging.match_color_stats(&work_px, &ref_px, f32(1.0))!
				}
			}
			if full_res_active {
				paste_mask := if req.inpaint_fill == .original {
					imaging.binarize_mask_for_paste(&processed_mask)
				} else {
					processed_mask
				}
				work_px = if ctx_stitch_active {
					imaging.stitch_context_crop(&init_px, &work_px, &ctx_stitch) or {
						e.errors_total++
						return err
					}
				} else {
					imaging.paste_feathered_crop(&init_px, &work_px, &paste_mask, crop_box) or {
						e.errors_total++
						return err
					}
				}
			}
			img = imaging.encode_image(work_px.pixels, work_px.width, work_px.height,
				work_px.channels, plan.output_format, plan.output_compression, img_seed) or {
				e.errors_total++
				return err
			}
		}
		images << attach_png_metadata(img, &plan, img_seed, target, arch)
	}
	if e.progress_cb != unsafe { nil } {
		e.progress_cb(false, req.base.n, req.base.n, 0.0)
	}
	mut total_steps := 0
	for st in plan.stages {
		total_steps += st.steps
	}
	e.edits_total++
	elapsed_ms := f64(time.sys_mono_now() - t0) / 1_000_000.0
	return ImageGenResult{
		images:           images
		model:            target
		arch:             arch
		plan:             plan
		control_previews: if req.base.return_control_preview { ctrl_maps } else { []core.EncodedImage{} }
		seed:             base_seed
		steps_completed:  total_steps
		duration_ms:      elapsed_ms
		stateless:        true
	}
}
