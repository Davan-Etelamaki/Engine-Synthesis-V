module engine

import cuda
import math
import media
import diffusion.core
import diffusion.cpu_arch_te
import diffusion.gpu_pipeline
import diffusion.gpu_qwen
import diffusion.gpu_sd_flux
import diffusion.gpu_weights
import diffusion.imaging

fn crop_tile_decoded(src &core.DecodedPixels, tile core.TileSpec) core.DecodedPixels {
	mut out := []u8{len: tile.w * tile.h * src.channels}
	row_bytes := tile.w * src.channels
	for ly := 0; ly < tile.h; ly++ {
		src_off := ((tile.y + ly) * src.width + tile.x) * src.channels
		dst_off := ly * row_bytes
		copy(mut out[dst_off..dst_off + row_bytes], src.pixels[src_off..src_off + row_bytes])
	}
	return core.DecodedPixels{
		pixels:   out
		width:    tile.w
		height:   tile.h
		channels: src.channels
	}
}

const max_tiled_upscale_pixels = i64(8192) * 8192

const max_tiled_upscale_tiles = 256

fn stream_accumulate_tile(mut acc []f32, mut wsum []f32, canvas_w int, tile core.TileSpec, tile_px &core.DecodedPixels, ov_x int, ov_y int, seam_mask []f32, ch int) ! {
	weights := core.raised_cosine_tile_weight(tile.w, tile.h, ov_x, ov_y)
	inv255 := f32(1.0 / 255.0)
	for ly := 0; ly < tile.h; ly++ {
		gy := tile.y + ly
		g_row := gy * canvas_w
		l_row := ly * tile.w
		for lx := 0; lx < tile.w; lx++ {
			gp := g_row + tile.x + lx
			mut w := weights[l_row + lx]
			if seam_mask.len > 0 {
				w *= seam_mask[gp]
				if w <= 0.0 {
					continue
				}
			}
			if math.is_nan(f64(w)) || math.is_inf(f64(w), 0) || w <= 0.0 {
				return error('run_tiled_upscale_pixels: non-positive tile weight at (${lx},${ly})')
			}
			wsum[gp] += w
			lp := (l_row + lx) * ch
			dst := gp * ch
			for c := 0; c < ch; c++ {
				acc[dst + c] += w * (f32(tile_px.pixels[lp + c]) * inv255)
			}
		}
	}
}

fn finalize_tile_canvas(acc []f32, wsum []f32, base &core.DecodedPixels, w int, h int, ch int, use_seam bool) !core.DecodedPixels {
	n_px := w * h
	mut out := []u8{len: n_px * ch}
	for p := 0; p < n_px; p++ {
		ws := wsum[p]
		base_off := p * ch
		if ws <= 0.0 {
			if use_seam {
				for c := 0; c < ch; c++ {
					out[base_off + c] = base.pixels[base_off + c]
				}
				continue
			}
			return error('run_tiled_upscale_pixels: uncovered pixel at index ${p}')
		}
		inv := 1.0 / f64(ws)
		for c := 0; c < ch; c++ {
			mut v := f64(acc[base_off + c]) * inv
			if use_seam {
				s := if ws < 1.0 { ws } else { 1.0 }
				orig := f64(base.pixels[base_off + c]) / 255.0
				v = orig * (1.0 - s) + v * s
			}
			scaled := v * 255.0
			out[base_off + c] = if scaled <= 0.0 {
				u8(0)
			} else if scaled >= 255.0 {
				u8(255)
			} else {
				u8(math.round(scaled))
			}
		}
	}
	return core.DecodedPixels{
		pixels:   out
		width:    w
		height:   h
		channels: ch
	}
}

fn build_pass1_seam_mask(plan &core.TilePlan) []f32 {
	n_px := plan.width * plan.height
	mut seam := []f32{len: n_px}
	half_ov := if plan.overlap > 0 { plan.overlap / 2 } else { 4 }
	band := if half_ov < 2 { 2 } else { half_ov }
	for tile in plan.tiles {
		for ly := 0; ly < tile.h; ly++ {
			gy := tile.y + ly
			dy_edge := if tile.y > 0 && ly < band {
				1.0 - f32(ly) / f32(band)
			} else if tile.y + tile.h < plan.height && tile.h - 1 - ly < band {
				1.0 - f32(tile.h - 1 - ly) / f32(band)
			} else {
				f32(0.0)
			}
			row := gy * plan.width
			for lx := 0; lx < tile.w; lx++ {
				dx_edge := if tile.x > 0 && lx < band {
					1.0 - f32(lx) / f32(band)
				} else if tile.x + tile.w < plan.width && tile.w - 1 - lx < band {
					1.0 - f32(tile.w - 1 - lx) / f32(band)
				} else {
					f32(0.0)
				}
				w := if dx_edge > dy_edge { dx_edge } else { dy_edge }
				if w > seam[row + tile.x + lx] {
					seam[row + tile.x + lx] = w
				}
			}
		}
	}
	return seam
}

// run_tiled_upscale_pixels_with_spec resamples init_px by cfg.scale using Lanczos-3,
// invokes process_tile with each tile's pixel crop and TileSpec window, stream-blends
// tiles with raised-cosine windows, and optionally blends a half-shifted seam pass.
pub fn run_tiled_upscale_pixels_with_spec(init_px &core.DecodedPixels, cfg core.TiledUpscaleConfig, process_tile fn (core.DecodedPixels, core.TileSpec) !core.DecodedPixels) !core.DecodedPixels {
	if !core.is_finite_f32(cfg.scale) || cfg.scale < 1.0 || cfg.scale > 4.0 {
		return error('run_tiled_upscale_pixels: scale=${cfg.scale} must be finite in [1.0, 4.0]')
	}
	target_w := int(math.round(f64(init_px.width) * f64(cfg.scale)))
	target_h := int(math.round(f64(init_px.height) * f64(cfg.scale)))
	if target_w <= 0 || target_h <= 0 || i64(target_w) * i64(target_h) > max_tiled_upscale_pixels {
		return error('run_tiled_upscale_pixels: output ${target_w}x${target_h} exceeds pixel limit ${max_tiled_upscale_pixels}')
	}
	mut canvas := if target_w != init_px.width || target_h != init_px.height {
		imaging.resize_lanczos3(init_px, target_w, target_h)!
	} else {
		core.DecodedPixels{
			pixels:   init_px.pixels.clone()
			width:    init_px.width
			height:   init_px.height
			channels: init_px.channels
		}
	}
	plan := core.build_tile_plan(canvas.width, canvas.height, cfg.tile_size, cfg.overlap)!
	if plan.tiles.len > max_tiled_upscale_tiles {
		return error('run_tiled_upscale_pixels: tile count ${plan.tiles.len} exceeds cap ${max_tiled_upscale_tiles}')
	}
	ov_x := if plan.width > plan.tile_size { plan.overlap } else { 0 }
	ov_y := if plan.height > plan.tile_size { plan.overlap } else { 0 }
	acc_len := core.checked_mul_u64(u64(canvas.width * canvas.height), u64(canvas.channels))!
	mut acc := []f32{len: int(acc_len)}
	mut wsum := []f32{len: canvas.width * canvas.height}
	empty_seam := []f32{}
	for tile in plan.tiles {
		crop := crop_tile_decoded(&canvas, tile)
		done := process_tile(crop, tile)!
		tile_px := if done.width != tile.w || done.height != tile.h {
			imaging.resize_lanczos3(&done, tile.w, tile.h)!
		} else {
			done
		}
		if tile_px.channels != canvas.channels {
			return error('run_tiled_upscale_pixels: tile channel mismatch (${tile_px.channels} vs ${canvas.channels})')
		}
		tx := if tile.pad_x > 0 { tile.pad_x } else { ov_x }
		ty := if tile.pad_y > 0 { tile.pad_y } else { ov_y }
		stream_accumulate_tile(mut acc, mut wsum, canvas.width, tile, &tile_px, tx, ty,
			empty_seam, canvas.channels)!
	}
	canvas = finalize_tile_canvas(acc, wsum, &canvas, canvas.width, canvas.height, canvas.channels,
		false)!
	if cfg.seam_pass && plan.tiles.len > 1 {
		seam_plan := core.build_seam_tile_plan(canvas.width, canvas.height, cfg.tile_size, cfg.overlap)!
		if seam_plan.tiles.len > max_tiled_upscale_tiles {
			return error('run_tiled_upscale_pixels: seam tile count ${seam_plan.tiles.len} exceeds cap ${max_tiled_upscale_tiles}')
		}
		seam_mask := build_pass1_seam_mask(&plan)
		for i := 0; i < acc.len; i++ {
			acc[i] = 0.0
		}
		for i := 0; i < wsum.len; i++ {
			wsum[i] = 0.0
		}
		s_ov_x := if seam_plan.width > seam_plan.tile_size { seam_plan.overlap } else { 0 }
		s_ov_y := if seam_plan.height > seam_plan.tile_size { seam_plan.overlap } else { 0 }
		for tile in seam_plan.tiles {
			crop := crop_tile_decoded(&canvas, tile)
			done := process_tile(crop, tile)!
			tile_px := if done.width != tile.w || done.height != tile.h {
				imaging.resize_lanczos3(&done, tile.w, tile.h)!
			} else {
				done
			}
			if tile_px.channels != canvas.channels {
				return error('run_tiled_upscale_pixels: seam tile channel mismatch (${tile_px.channels} vs ${canvas.channels})')
			}
			tx := if tile.pad_x > 0 { tile.pad_x } else { s_ov_x }
			ty := if tile.pad_y > 0 { tile.pad_y } else { s_ov_y }
			stream_accumulate_tile(mut acc, mut wsum, canvas.width, tile, &tile_px, tx,
				ty, seam_mask, canvas.channels)!
		}
		canvas = finalize_tile_canvas(acc, wsum, &canvas, canvas.width, canvas.height,
			canvas.channels, true)!
	}
	return canvas
}

// run_tiled_upscale_pixels resamples init_px by cfg.scale using Lanczos-3, runs
// process_tile over every overlapping window from build_tile_plan, stream-blends
// tiles with raised-cosine windows, and optionally blends a half-shifted seam pass.
pub fn run_tiled_upscale_pixels(init_px &core.DecodedPixels, cfg core.TiledUpscaleConfig, process_tile fn (core.DecodedPixels) !core.DecodedPixels) !core.DecodedPixels {
	wrap := fn [process_tile] (tile_px core.DecodedPixels, spec core.TileSpec) !core.DecodedPixels {
		_ = spec
		return process_tile(tile_px)
	}
	return run_tiled_upscale_pixels_with_spec(init_px, cfg, wrap)
}

fn apply_cond_cutoff_and_tome(prompt string, cond []f32, cond_len int, cutoff &core.AttributeCutoff, tome_ratio f32) !([]f32, int) {
	if cond_len <= 0 || cond.len == 0 || cond.len % cond_len != 0 {
		return cond, cond_len
	}
	dim := cond.len / cond_len
	mut out := cond.clone()
	if cutoff != unsafe { nil } && cutoff.targets.len > 0 && cutoff.weight > 0.0 {
		out, _ = gpu_pipeline.qp_apply_attribute_cutoff_host_f32(prompt, out, cond_len, dim, cutoff)!
	}
	mp, merged := gpu_pipeline.qp_apply_tome_to_tokens_f32(out, cond_len, dim, tome_ratio)!
	return merged, mp.merged_len
}

struct StagePromptCondCache {
	schedule []core.StepPromptEntry
	fallback string
mut:
	host_cache gpu_pipeline.QwenHostPromptCache
	len_cache  map[string]int
}

fn prepare_stage_prompt_cond(plan &core.WorkflowPlan, stage_steps int, te core.DiffusionTextEncoder) !(StagePromptCondCache, []f32, int) {
	raw_cond, uncond, raw_cond_len := te.encode_prompt(plan.prompt, plan.negative_prompt,
		plan.embeddings)!
	base_cond, base_cond_len := apply_cond_cutoff_and_tome(plan.prompt, raw_cond, raw_cond_len,
		&plan.attribute_cutoff, plan.token_merge_ratio)!
	raw_uncond_len := if raw_cond_len > 0 && raw_cond.len > 0 && raw_cond.len % raw_cond_len == 0 {
		uncond.len / (raw_cond.len / raw_cond_len)
	} else {
		raw_cond_len
	}
	eff_uncond, uncond_len := apply_cond_cutoff_and_tome('', uncond, raw_uncond_len,
		unsafe { nil }, plan.token_merge_ratio)!
	sched := gpu_pipeline.qp_compile_stage_prompt_schedule(plan, stage_steps)!
	mut hc := gpu_pipeline.QwenHostPromptCache{}
	hc.entries[plan.prompt] = base_cond
	hc.order << plan.prompt
	mut lc := map[string]int{}
	lc[plan.prompt] = base_cond_len
	return StagePromptCondCache{
		schedule:   sched
		fallback:   plan.prompt
		host_cache: hc
		len_cache:  lc
	}, eff_uncond, uncond_len
}

fn (mut c StagePromptCondCache) cond_for_step(step int, plan &core.WorkflowPlan, te core.DiffusionTextEncoder) !([]f32, int) {
	p := gpu_pipeline.qp_resolve_scheduled_prompt(c.schedule, c.fallback, step)
	misses_before := c.host_cache.misses
	mut len_box := [0]
	emb := c.host_cache.get_or_encode(p, fn [plan, te, mut len_box] (prompt string) ![]f32 {
		raw, _, raw_len := te.encode_prompt(prompt, plan.negative_prompt, plan.embeddings)!
		adj, adj_len := apply_cond_cutoff_and_tome(prompt, raw, raw_len, &plan.attribute_cutoff,
			plan.token_merge_ratio)!
		len_box[0] = adj_len
		return adj
	})!
	if c.host_cache.misses > misses_before {
		if c.len_cache.len >= gpu_pipeline.qwen_host_prompt_cache_max_entries {
			for k in c.len_cache.keys() {
				if k !in c.host_cache.entries {
					c.len_cache.delete(k)
				}
			}
		}
		c.len_cache[p] = len_box[0]
	}
	return emb, c.len_cache[p] or { 0 }
}

// bind_qwen_control_lora resolves, loads, and binds a single Control-LoRA adapter
// (and optional VAE-encoded latent control hint) onto active_rt for one request.
// Returns allocated temporary rank buffers that the caller must release via
// free_live_gpu_lora_temps after calling active_rt.clear_control_lora().
fn bind_qwen_control_lora(mut eng DiffusionEngine, mut active_rt gpu_pipeline.GpuQwenImageRuntime, plan &core.WorkflowPlan, arch core.DiffusionArch) ![]gpu_weights.GpuLoraAdapter {
	if plan.control_lora.len == 0 {
		return []gpu_weights.GpuLoraAdapter{}
	}
	if plan.control_lora.len > 1 {
		return error('multiple simultaneous Control-LoRA adapters are not supported (${plan.control_lora.len})')
	}
	spec := plan.control_lora[0]
	if !core.is_finite_f32(spec.scale) || spec.scale < f32(-4.0) || spec.scale > f32(4.0) {
		return error('Control-LoRA ${spec.name}: scale must be finite in [-4.0, 4.0], got ${spec.scale}')
	}
	path := media.resolve_confined_safetensors_path(eng.cfg.lora_dir, spec.path)!
	parsed := core.parse_lora_safetensors(path, spec.name)!
	mut max_rows := u64(4096)
	stride := arch.spatial_stride()
	for st in plan.stages {
		if st.width > 0 && st.height > 0 && stride > 0 {
			tok := u64((st.width / stride) * (st.height / stride)) + u64(512)
			if tok * u64(2) > max_rows {
				max_rows = tok * u64(2)
			}
		}
	}
	if max_rows > u64(65536) {
		max_rows = u64(65536)
	}
	mut max_tmp_bytes := u64(0)
	mut has_standard := false
	for pair in parsed.pairs {
		if pair.format in [.lycoris_locon, .lycoris_loha, .lycoris_lokr, .lycoris_dora] {
			return error('Control-LoRA ${spec.name} uses ${pair.format.str()} format; only standard low-rank LoRA pairs are supported on Qwen GPU runtime')
		}
		if pair.format in [.kohya, .diffusers_peft] {
			has_standard = true
			need := core.checked_mul_u64(core.checked_mul_u64(max_rows, u64(pair.rank))!, u64(sizeof(f32)))!
			if need > max_tmp_bytes {
				max_tmp_bytes = need
			}
		}
	}
	if !has_standard {
		return error('Control-LoRA ${spec.name} contains zero loadable LoRA weight pairs')
	}
	cache_key := 'ctrl_lora:${path}'
	mut pinned := map[string]bool{}
	pinned[cache_key] = true
	for lu in collect_effective_plan_loras(plan) {
		if lu.weight != 0.0 {
			pinned[lu.name.trim_space()] = true
		}
	}
	$if cuda ? {
		eng.load_gpu_lora_cached_pinned(cache_key, path, pinned, active_rt.stream)!
		gw := eng.gpu_lora_cache[cache_key] or {
			return error('Control-LoRA ${spec.name} missing from GPU cache after load')
		}
		mut shared_tmp := voidptr(unsafe { nil })
		mut shared_tmp_transferred := false
		defer {
			if !shared_tmp_transferred && shared_tmp != unsafe { nil } {
				core.sync_stream_log(active_rt.stream, 'bind_qwen_control_lora.drop_tmp')
				cuda.free_device(shared_tmp)
			}
		}
		if max_tmp_bytes > 0 {
			shared_tmp = cuda.malloc_device(max_tmp_bytes)!
		}
		mut acc := gpu_weights.LiveLoraAccum{}
		if parsed.pairs.len > 0 {
			acc.by_key.reserve(u32(parsed.pairs.len))
		}
		acc.flat = []gpu_weights.GpuLoraAdapter{cap: parsed.pairs.len}
		for pair in parsed.pairs {
			if pair.format !in [.kohya, .diffusers_peft] {
				continue
			}
			a_buf := gw.dense_tensors[pair.down_key] or { continue }
			b_buf := gw.dense_tensors[pair.up_key] or { continue }
			if !gpu_weights.is_bf16_dtype(a_buf.dtype) || !gpu_weights.is_bf16_dtype(b_buf.dtype) {
				return error('Control-LoRA ${spec.name} tensor ${pair.target_key} must be BF16 in gpu_lora_cache (got ${a_buf.dtype}/${b_buf.dtype})')
			}
			mapped_key := core.remap_lora_key(pair.target_key, arch)
			ad := gpu_weights.GpuLoraAdapter{
				a_mat:          a_buf.dev_ptr
				b_mat:          b_buf.dev_ptr
				in_dim:         pair.in_dim
				out_dim:        pair.out_dim
				rank:           pair.rank
				scale:          pair.scale * spec.scale
				tmp_rank:       unsafe { &f32(shared_tmp) }
				tmp_rank_bytes: max_tmp_bytes
			}
			mut bucket := acc.by_key[mapped_key] or { []gpu_weights.GpuLoraAdapter{cap: 1} }
			bucket << ad
			acc.by_key[mapped_key] = bucket
			acc.flat << ad
		}
		if acc.by_key.len == 0 || acc.flat.len == 0 {
			return error('Control-LoRA ${spec.name} contains zero loadable LoRA weights')
		}
		mut ctrl_hint := []f32{}
		if spec.image_b64.trim_space().len > 0 {
			if plan.stages.len == 0 {
				return error('Control-LoRA ${spec.name}: workflow plan has zero stages')
			}
			mut target_w := 0
			mut target_h := 0
			for i, st in plan.stages {
				if i == 0 {
					target_w = st.width
					target_h = st.height
				} else if st.width != target_w || st.height != target_h {
					return error('Control-LoRA ${spec.name}: image_b64 hint requires uniform stage dimensions (${target_w}x${target_h} vs ${st.width}x${st.height})')
				}
			}
			_, raw_img := imaging.decode_base64_image(spec.image_b64)!
			px := imaging.decode_image(raw_img)!
			sized := if px.width != target_w || px.height != target_h {
				imaging.resize_pixels_with_mode(&px, target_w, target_h, .crop)
			} else {
				px
			}
			lat, _, _ := gpu_qwen.gpu_qwen_vae_encode(mut active_rt.vae_weights, &active_rt.vae_cfg,
				&sized, unsafe { &int(active_rt.d_nonfinite) }, active_rt.stream)!
			ctrl_hint = lat.clone()
		}
		active_rt.set_control_lora(acc.by_key, ctrl_hint, spec.scale)!
		shared_tmp_transferred = true
		return acc.flat
	} $else {
		return error('Control-LoRA ${spec.name} requires CUDA build')
	}
}

fn decode_control_maps_nchw(control_maps []core.EncodedImage, target_w int, target_h int) ![][]f32 {
	if control_maps.len == 0 {
		return [][]f32{}
	}
	mut sized_list := []core.DecodedPixels{cap: control_maps.len}
	mut total_elems := 0
	for i, cm in control_maps {
		px := imaging.decode_image(cm.data) or {
			return error('decode_control_maps_nchw: control_maps[${i}] decode failed: ${err}')
		}
		sized := if target_w > 0 && target_h > 0 && (px.width != target_w || px.height != target_h) {
			imaging.resize_pixels_with_mode(&px, target_w, target_h, .crop)
		} else {
			px
		}
		ch := if sized.channels >= 3 { 3 } else { 1 }
		total_elems += ch * sized.width * sized.height
		sized_list << sized
	}
	mut flat := []f32{len: total_elems}
	mut out := [][]f32{cap: sized_list.len}
	mut off := 0
	for sized in sized_list {
		ch := if sized.channels >= 3 { 3 } else { 1 }
		hw := sized.width * sized.height
		n := ch * hw
		for y := 0; y < sized.height; y++ {
			for x := 0; x < sized.width; x++ {
				src_i := (y * sized.width + x) * sized.channels
				dst_i := y * sized.width + x
				for c := 0; c < ch; c++ {
					flat[off + c * hw + dst_i] = f32(sized.pixels[src_i + c]) / f32(255.0)
				}
			}
		}
		out << flat[off..off + n]
		off += n
	}
	return out
}

fn apply_regional_and_ref_cond(base_cond_pred []f32, uncond_pred []f32, latent []f32, sigma f32, lat_ch int, lat_h int, lat_w int, stage &core.WorkflowStage, plan &core.WorkflowPlan, te core.DiffusionTextEncoder, backbone core.DiffusionBackbone, ref_lat []f32, pred_type core.PredictionType, zone_cond_cache map[string]([]f32), zone_len_cache map[string]int, ctrl_nchw [][]f32) !([]f32, []f32) {
	mut eff_cond := base_cond_pred.clone()
	mut eff_uncond := uncond_pred.clone()
	if plan.regional_zones.len > 0 && lat_ch * lat_h * lat_w == base_cond_pred.len {
		zone_masks := core.build_zone_spatial_masks(plan.regional_zones, lat_w, lat_h)!
		mut zone_preds := [][]f32{cap: plan.regional_zones.len}
		for z in plan.regional_zones {
			mut zc := zone_cond_cache[z.prompt] or { []f32{} }
			mut zc_len := zone_len_cache[z.prompt] or { 0 }
			if zc.len == 0 || zc_len == 0 {
				enc_zc, _, enc_len := te.encode_prompt(z.prompt, plan.negative_prompt,
					plan.embeddings)!
				zc = enc_zc.clone()
				zc_len = enc_len
			}
			zp := backbone.predict(latent, sigma, zc, zc_len, stage.width, stage.height,
				ctrl_nchw)!
			zone_preds << zp
		}
		eff_cond = core.blend_regional_latents_f32(eff_cond, zone_preds, zone_masks, lat_ch, lat_h,
			lat_w)!
	}
	// Apply reference AdaIN in x0-compatible latent coordinates using convert_pred_to_x0_f64
	// (handling .eps, .flow, and .v_prediction) and invert exactly back to prediction space.
	if plan.reference_guide.weight > 0.0 && ref_lat.len == eff_cond.len
		&& lat_ch * lat_h * lat_w == eff_cond.len && sigma > 1e-6 && latent.len == eff_cond.len {
		s64 := f64(sigma)
		denom := 1.0 + s64 * s64
		sqrt_denom := math.sqrt(denom)
		mut lat64 := []f64{len: eff_cond.len}
		mut c64 := []f64{len: eff_cond.len}
		for i := 0; i < eff_cond.len; i++ {
			lat64[i] = f64(latent[i])
			c64[i] = f64(eff_cond[i])
		}
		cond_x0_64 := core.convert_pred_to_x0_f64(lat64, c64, s64, pred_type)!
		mut cond_x0 := []f32{len: eff_cond.len}
		for i := 0; i < eff_cond.len; i++ {
			cond_x0[i] = f32(cond_x0_64[i])
		}
		inv_s := 1.0 / s64
		if eff_uncond.len == eff_cond.len {
			mut u64_arr := []f64{len: eff_uncond.len}
			for i := 0; i < eff_uncond.len; i++ {
				u64_arr[i] = f64(eff_uncond[i])
			}
			uncond_x0_64 := core.convert_pred_to_x0_f64(lat64, u64_arr, s64, pred_type)!
			mut uncond_x0 := []f32{len: eff_uncond.len}
			for i := 0; i < eff_uncond.len; i++ {
				uncond_x0[i] = f32(uncond_x0_64[i])
			}
			adj_c, adj_u := core.apply_reference_adain_cfg_f32(cond_x0, uncond_x0, ref_lat, lat_ch,
				lat_h * lat_w, plan.reference_guide)!
			if pred_type == .v_prediction {
				inv_vs := 1.0 / (s64 * sqrt_denom)
				for i := 0; i < eff_cond.len; i++ {
					eff_cond[i] = f32((lat64[i] - denom * f64(adj_c[i])) * inv_vs)
					eff_uncond[i] = f32((lat64[i] - denom * f64(adj_u[i])) * inv_vs)
				}
			} else {
				for i := 0; i < eff_cond.len; i++ {
					eff_cond[i] = f32((lat64[i] - f64(adj_c[i])) * inv_s)
					eff_uncond[i] = f32((lat64[i] - f64(adj_u[i])) * inv_s)
				}
			}
		} else {
			adj_c := core.apply_reference_adain_f32(cond_x0, ref_lat, lat_ch, lat_h * lat_w,
				plan.reference_guide)!
			if pred_type == .v_prediction {
				inv_vs := 1.0 / (s64 * sqrt_denom)
				for i := 0; i < eff_cond.len; i++ {
					eff_cond[i] = f32((lat64[i] - denom * f64(adj_c[i])) * inv_vs)
				}
			} else {
				for i := 0; i < eff_cond.len; i++ {
					eff_cond[i] = f32((lat64[i] - f64(adj_c[i])) * inv_s)
				}
			}
		}
	}
	return eff_cond, eff_uncond
}

// ResolvedLiveAdapters holds loaded optional T2I/IP/Control-LoRA adapters resolved
// through confined safetensors paths for one generation request.
pub struct ResolvedLiveAdapters {
pub:
	has_t2i      bool
	t2i_adapter  cpu_arch_te.SpatialHintAdapter
	t2i_scale    f32 = 1.0
	t2i_hint     []f32
	t2i_hint_h   int
	t2i_hint_w   int
	has_ip       bool
	ip_adapter   cpu_arch_te.VisualConditionAdapter
	ip_scale     f32 = 1.0
	ip_image     []f32
	has_cr       bool
	control_rank cpu_arch_te.ControlRankAdapter
	cr_scale     f32 = 1.0
}

fn decode_adapter_hint_nchw(image_b64 string, label string) !([]f32, int, int) {
	if image_b64.trim_space().len == 0 {
		return []f32{}, 0, 0
	}
	_, raw := imaging.decode_base64_image(image_b64)!
	px := imaging.decode_image(raw)!
	if px.width <= 0 || px.height <= 0 || px.channels < 3 {
		return error('${label}: invalid decoded image dimensions ${px.width}x${px.height}x${px.channels}')
	}
	hw := px.width * px.height
	mut out := []f32{len: 3 * hw}
	inv := f32(1.0 / 255.0)
	for y := 0; y < px.height; y++ {
		for x := 0; x < px.width; x++ {
			off := (y * px.width + x) * px.channels
			idx := y * px.width + x
			out[idx] = f32(px.pixels[off]) * inv
			out[hw + idx] = f32(px.pixels[off + 1]) * inv
			out[2 * hw + idx] = f32(px.pixels[off + 2]) * inv
		}
	}
	return out, px.height, px.width
}

pub fn resolve_live_optional_adapters(eng &DiffusionEngine, plan &core.WorkflowPlan, arch core.DiffusionArch) !ResolvedLiveAdapters {
	mut out := ResolvedLiveAdapters{}
	if plan.t2i_adapters.len > 0 {
		if plan.t2i_adapters.len > 1 {
			return error('multiple simultaneous T2I adapters are not supported (${plan.t2i_adapters.len})')
		}
		spec := plan.t2i_adapters[0]
		if spec.image_b64.trim_space().len == 0 {
			return error('T2I adapter "${spec.name}" requires non-empty image_b64 spatial hint')
		}
		rel := if spec.path.trim_space().len > 0 { spec.path } else { spec.name }
		path := media.resolve_confined_safetensors_path(eng.cfg.controlnet_dir, rel)!
		if arch != .sd15 && arch != .sdxl {
			return error('T2I adapter requires SD1.5 or SDXL UNet architecture, got ${arch.str()}')
		}
		hint_cfg := cpu_arch_te.default_spatial_hint_config()
		adapter := cpu_arch_te.load_spatial_hint_adapter_safetensors(path, &hint_cfg)!
		hint_nchw, hint_h, hint_w := decode_adapter_hint_nchw(spec.image_b64, 't2i_adapter')!
		out = ResolvedLiveAdapters{
			...out
			has_t2i:     true
			t2i_adapter: adapter
			t2i_scale:   spec.scale
			t2i_hint:    hint_nchw
			t2i_hint_h:  hint_h
			t2i_hint_w:  hint_w
		}
	}
	if plan.ip_adapters.len > 0 {
		if plan.ip_adapters.len > 1 {
			return error('multiple simultaneous IP-Adapters are not supported (${plan.ip_adapters.len})')
		}
		spec := plan.ip_adapters[0]
		if spec.image_b64.trim_space().len == 0 {
			return error('IP-Adapter "${spec.name}" requires non-empty image_b64 reference image')
		}
		if arch != .sd15 && arch != .sdxl {
			return error('IP-Adapter requires SD1.5 or SDXL UNet architecture, got ${arch.str()}')
		}
		rel := if spec.path.trim_space().len > 0 { spec.path } else { spec.name }
		path := media.resolve_confined_safetensors_path(eng.cfg.controlnet_dir, rel)!
		cross_dim := if arch == .sdxl { 2048 } else { 768 }
		kv_layers := if arch == .sdxl { 70 } else { 16 }
		adapter := cpu_arch_te.load_visual_condition_adapter_safetensors(path, &cpu_arch_te.VisualProjConfig{
			cross_attn_dim: cross_dim
		}, kv_layers)!
		return error('IP-Adapter "${spec.name}" (cross_attn_dim=${adapter.proj_config.cross_attn_dim}) requires CLIP visual encoder weights (ip_encoder) which are not loaded in the active runtime')
	}
	if plan.control_lora.len > 0 {
		if plan.control_lora.len > 1 {
			return error('multiple simultaneous Control-LoRA adapters are not supported (${plan.control_lora.len})')
		}
		spec := plan.control_lora[0]
		path := media.resolve_confined_safetensors_path(eng.cfg.lora_dir, spec.path)!
		hdr := core.read_safetensors_header(path)!
		mut hint_keys := []string{}
		for k, _ in hdr.tensors {
			if (k.starts_with('input_hint_block.') || k.starts_with('controlnet_cond_embedding.'))
				&& k.ends_with('.weight') {
				hint_keys << k[..k.len - '.weight'.len]
			}
		}
		hint_keys.sort()
		if hint_keys.len == 0 {
			return error('Control-LoRA checkpoint ${spec.name} contains no input_hint_block or controlnet_cond_embedding weight keys')
		}
		cr := cpu_arch_te.load_control_rank_adapter_safetensors(path, hint_keys, []string{})!
		out = ResolvedLiveAdapters{
			...out
			has_cr:       true
			control_rank: cr
			cr_scale:     spec.scale
		}
	}
	return out
}

fn (a &ResolvedLiveAdapters) apply_to_multi_cfg(base &gpu_pipeline.GpuMultiArchGenerateConfig) gpu_pipeline.GpuMultiArchGenerateConfig {
	return gpu_pipeline.GpuMultiArchGenerateConfig{
		...(*base)
		t2i_adapter:        if a.has_t2i { &a.t2i_adapter } else { base.t2i_adapter }
		t2i_hint:           if a.has_t2i { a.t2i_hint } else { base.t2i_hint }
		t2i_hint_h:         if a.has_t2i { a.t2i_hint_h } else { base.t2i_hint_h }
		t2i_hint_w:         if a.has_t2i { a.t2i_hint_w } else { base.t2i_hint_w }
		t2i_scale:          if a.has_t2i { a.t2i_scale } else { base.t2i_scale }
		ip_adapter:         if a.has_ip { &a.ip_adapter } else { base.ip_adapter }
		ip_image:           if a.has_ip { a.ip_image } else { base.ip_image }
		ip_scale:           if a.has_ip { a.ip_scale } else { base.ip_scale }
		control_rank:       if a.has_cr { &a.control_rank } else { base.control_rank }
		control_rank_scale: if a.has_cr { a.cr_scale } else { base.control_rank_scale }
	}
}

fn lora_unit_signature(u core.LoraUnit) string {
	return '${u.name.trim_space()}|${u.weight:.6f}|${u.text_weight:.6f}|${u.start_step:.6f}|${u.end_step:.6f}|${u.block_weights.len}'
}

// collect_effective_plan_loras merges top-level plan.loras with per-stage
// stages[].loras, deduplicating identical entries while preserving order.
pub fn collect_effective_plan_loras(plan &core.WorkflowPlan) []core.LoraUnit {
	if plan == unsafe { nil } {
		return []core.LoraUnit{}
	}
	mut out := []core.LoraUnit{cap: plan.loras.len}
	mut seen := map[string]bool{}
	for u in plan.loras {
		sig := lora_unit_signature(u)
		if sig !in seen {
			seen[sig] = true
			out << u
		}
	}
	for st in plan.stages {
		for u in st.loras {
			sig := lora_unit_signature(u)
			if sig !in seen {
				seen[sig] = true
				out << u
			}
		}
	}
	return out
}

fn is_te_lora_target_key(key string) bool {
	lk := key.to_lower()
	return lk.contains('lora_te_') || lk.contains('lora_te1_') || lk.contains('lora_te2_')
		|| lk.contains('text_encoder') || lk.starts_with('clip_l.') || lk.starts_with('clip_g.')
		|| lk.starts_with('t5.')
}

pub fn validate_lora_unit_runtime_support(entry core.ResolvedLoraPlanEntry) ! {
	lu := entry.unit
	if lu.start_step > 0.0 || lu.end_step < 1.0 {
		return error('LoRA ${lu.name}: partial step window [${lu.start_step}, ${lu.end_step}] is unsupported without per-step GPU LoRA gating')
	}
	if math.abs(f64(lu.text_weight) - f64(lu.weight)) > 1e-6 {
		for pair in entry.parsed.pairs {
			if is_te_lora_target_key(pair.target_key) {
				return error('LoRA ${lu.name}: distinct text_weight (${lu.text_weight}) != weight (${lu.weight}) with text-encoder LoRA pairs is unsupported without a GPU text-encoder LoRA hook')
			}
		}
	}
}

pub fn resolve_arch_neg_embedding_patch(reg &core.EmbeddingRegistry, plan &core.WorkflowPlan, arch core.DiffusionArch) !core.PromptEmbeddingPatch {
	if plan == unsafe { nil } || reg == unsafe { nil } {
		return core.PromptEmbeddingPatch{}
	}
	if plan.negative_prompt.trim_space().len == 0 || reg.entries.len == 0 {
		return core.PromptEmbeddingPatch{}
	}
	return core.resolve_arch_embedding_patch(reg, plan.negative_prompt, []core.EmbeddingUnit{}, arch)
}

fn resolve_gen_color_match_ref(plan &core.WorkflowPlan) !(bool, core.DecodedPixels) {
	if plan == unsafe { nil } {
		return false, core.DecodedPixels{}
	}
	cm := plan.color_match.trim_space().to_lower()
	if cm.len == 0 || cm == 'none' {
		return false, core.DecodedPixels{}
	}
	if cm !in ['histogram', 'stats', 'mkl'] {
		return error('generate: unsupported color_match mode "${plan.color_match}" (expected histogram, stats, mkl, or none)')
	}
	if plan.reference_images_b64.len == 0 || plan.reference_images_b64[0].trim_space().len == 0 {
		return error('generate: color_match="${cm}" requires at least one image in reference_images_b64')
	}
	_, raw := imaging.decode_base64_image(plan.reference_images_b64[0])!
	ref_px := imaging.decode_image(raw)!
	return true, ref_px
}

fn apply_color_match_encoded(img core.EncodedImage, ref_px &core.DecodedPixels, mode string, fmt core.OutputFormat, comp int, seed i64) !core.EncodedImage {
	cm := mode.trim_space().to_lower()
	mut work_px := imaging.decode_image(img.data)!
	work_px = if cm == 'histogram' {
		imaging.match_color_histogram(&work_px, ref_px, f32(1.0))!
	} else if cm == 'mkl' {
		imaging.apply_color_match_mkl(&work_px, ref_px, f32(1.0))!
	} else {
		imaging.match_color_stats(&work_px, ref_px, f32(1.0))!
	}
	return imaging.encode_image(work_px.pixels, work_px.width, work_px.height, work_px.channels, fmt, comp,
		seed)
}

fn run_multi_arch_wired_generate(mut eng DiffusionEngine, model_name string, arch core.DiffusionArch, is_distilled bool, plan &core.WorkflowPlan, seed i64, init_image ?core.DecodedPixels, mask ?core.DecodedPixels, control_maps []core.EncodedImage, strength f32, mask_feather int) !core.EncodedImage {
	eff_plan, eff_mask := imaging.prepare_wired_edit_args(plan, init_image, mask, strength, mask_feather)!
	if eng.active_multi_rt == unsafe { nil } {
		return error('${arch.str()} GPU runtime is not loaded for ${model_name}')
	}
	mut active_rt := eng.active_multi_rt
	loras_by_key, loras_flat, overlays, _, emb_patch := resolve_live_lora_and_adapters(mut eng,
		&eff_plan, arch, active_rt.backbone_weights, active_rt.stream)!
	defer {
		restore_and_free_lycoris_overlays(mut active_rt.backbone_weights, overlays,
			active_rt.stream)
		free_live_gpu_lora_temps(loras_flat, active_rt.stream)
	}
	neg_emb_patch := resolve_arch_neg_embedding_patch(&eng.embeddings, &eff_plan, arch)!
	if neg_emb_patch.slices.len > 0 {
		return error('${arch.str()} GPU runtime: negative_prompt textual inversion triggers (${neg_emb_patch.embedding_names.join(', ')}) require neg_emb_patch support in GpuMultiArchRuntime')
	}
	unet_cns := if arch == .sd15 || arch == .sdxl {
		resolve_live_unet_controlnets(&eng, eng.cfg.controlnet_dir, &eff_plan, arch,
			active_rt.stream)!
	} else {
		[]gpu_sd_flux.GpuClassicControlNet{}
	}
	sd35_cns := if arch == .sd35 {
		resolve_live_sd35_controlnets(&eng, eng.cfg.controlnet_dir, &eff_plan, active_rt.stream)!
	} else {
		[]gpu_sd_flux.GpuSd35ControlNet{}
	}
	qwen_taps := if arch == .flux3_klein {
		gpu_pipeline.flux3_klein_default_tap_layers.clone()
	} else {
		[]int{}
	}
	opt_adapters := resolve_live_optional_adapters(&eng, &eff_plan, arch)!
	multi_cfg := opt_adapters.apply_to_multi_cfg(&gpu_pipeline.GpuMultiArchGenerateConfig{
			loras_flat:       loras_flat
			loras_by_key:     loras_by_key
			sd35_controlnets: sd35_cns
			unet_controlnets: unet_cns
			qwen_tap_layers:  qwen_taps
			is_distilled:     is_distilled
		})
	return active_rt.generate_gpu_full(&eff_plan, seed, init_image, eff_mask, control_maps,
		&emb_patch, &multi_cfg)
}
