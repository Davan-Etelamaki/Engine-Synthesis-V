module core

import math

// ControlNetKind classifies how conditioning residuals are injected into a backbone.
pub enum ControlNetKind {
	dit_block_inject
	control_lora
	unet_residual
}

// ControlNetSchedule captures the resolved per-step, per-block conditioning weight.
pub struct ControlNetSchedule {
pub:
	model            string
	kind             ControlNetKind
	weight           f32
	effective_weight f32
	control_mode     ControlMode
	active           bool
}

// compatible_controlnet_kind returns the canonical ControlNet injection topology
// for the given diffusion backbone architecture.
pub fn compatible_controlnet_kind(arch DiffusionArch) ControlNetKind {
	return match arch {
		.qwen_image_21, .qwen_image_v1, .flux1, .flux2, .flux3_klein, .sd35 {
			ControlNetKind.dit_block_inject
		}
		.sdxl, .sd15 {
			ControlNetKind.unet_residual
		}
	}
}

// effective_canny_thresholds resolves the canonical [0.0, 1.0] Canny thresholds
// for unit, honoring preprocessor_low/preprocessor_high when > 0 (and scaling
// both values together by 1/255 when either is in (1.0, 255.0]).
pub fn effective_canny_thresholds(unit &ControlNetUnit) (f32, f32) {
	raw_low := if unit.preprocessor_low > 0.0 { unit.preprocessor_low } else { unit.low_thresh }
	raw_high := if unit.preprocessor_high > 0.0 { unit.preprocessor_high } else { unit.high_thresh }
	if (raw_low > 1.0 && raw_low <= 255.0) || (raw_high > 1.0 && raw_high <= 255.0) {
		return raw_low / f32(255.0), raw_high / f32(255.0)
	}
	return raw_low, raw_high
}

// validate_controlnet_unit enforces default-DENY bounds on a ControlNetUnit before
// any preprocessor or inference stage runs. Disabled units are skipped cleanly.
pub fn validate_controlnet_unit(unit ControlNetUnit, arch DiffusionArch) ! {
	_ = compatible_controlnet_kind(arch)
	if !unit.enabled {
		return
	}
	if unit.model.trim_space().len == 0 {
		return error('controlnet model must not be empty')
	}
	if unit.image_b64.trim_space().len == 0 {
		return error('controlnet image_b64 must not be empty')
	}
	if !is_finite_f32(unit.weight) || unit.weight < 0.0 || unit.weight > 4.0 {
		return error('controlnet weight must be finite in [0.0, 4.0], got ${unit.weight}')
	}
	if !is_finite_f32(unit.guidance_start) || unit.guidance_start < 0.0 || unit.guidance_start > 1.0 {
		return error('controlnet guidance_start must be finite in [0.0, 1.0], got ${unit.guidance_start}')
	}
	if !is_finite_f32(unit.guidance_end) || unit.guidance_end < 0.0 || unit.guidance_end > 1.0 {
		return error('controlnet guidance_end must be finite in [0.0, 1.0], got ${unit.guidance_end}')
	}
	if unit.guidance_start > unit.guidance_end {
		return error('controlnet guidance_start (${unit.guidance_start}) exceeds guidance_end (${unit.guidance_end})')
	}
	if unit.dilate_radius < 0 {
		return error('controlnet dilate_radius must be >= 0, got ${unit.dilate_radius}')
	}
	if unit.blur_radius < 0 {
		return error('controlnet blur_radius must be >= 0, got ${unit.blur_radius}')
	}
	if unit.preprocessor == .canny {
		low, high := effective_canny_thresholds(&unit)
		if !is_finite_f32(low) || !is_finite_f32(high) || low < 0.0 || high > 1.0 || high < low {
			return error('invalid canny thresholds [${low}, ${high}]')
		}
	}
}

// controlnet_timestep_envelope evaluates the per-step schedule envelope in [0.0, 1.0]
// for unit at normalized denoising step step_frac.
pub fn controlnet_timestep_envelope(unit &ControlNetUnit, step_frac f32) f32 {
	if !is_finite_f32(step_frac) || !is_finite_f32(unit.guidance_start)
		|| !is_finite_f32(unit.guidance_end) {
		return 0.0
	}
	if step_frac < unit.guidance_start || step_frac > unit.guidance_end {
		return 0.0
	}
	span := unit.guidance_end - unit.guidance_start
	rin := if is_finite_f32(unit.ramp_in) && unit.ramp_in > 0.0 { unit.ramp_in } else { f32(0.0) }
	rout := if is_finite_f32(unit.ramp_out) && unit.ramp_out > 0.0 {
		unit.ramp_out
	} else {
		f32(0.0)
	}
	return match unit.timestep_curve {
		.step {
			f32(1.0)
		}
		.cosine_taper {
			if span <= 0.0 {
				f32(1.0)
			} else if rin <= 0.0 && rout <= 0.0 {
				u := (step_frac - unit.guidance_start) / span
				v := f32(0.5 * (1.0 + math.cos(math.pi * f64(u))))
				clamp_unit_f32(v)
			} else {
				t_in := if rin > 0.0 && step_frac < unit.guidance_start + rin {
					f32(0.5 * (1.0 - math.cos(math.pi * f64((step_frac - unit.guidance_start) / rin))))
				} else {
					f32(1.0)
				}
				t_out := if rout > 0.0 && step_frac > unit.guidance_end - rout {
					f32(0.5 * (1.0 - math.cos(math.pi * f64((unit.guidance_end - step_frac) / rout))))
				} else {
					f32(1.0)
				}
				clamp_unit_f32(if t_in < t_out { t_in } else { t_out })
			}
		}
		.piecewise_linear {
			if span <= 0.0 {
				f32(1.0)
			} else if rin <= 0.0 && rout <= 0.0 {
				clamp_unit_f32(f32(1.0) - (step_frac - unit.guidance_start) / span)
			} else {
				t_in := if rin > 0.0 && step_frac < unit.guidance_start + rin {
					(step_frac - unit.guidance_start) / rin
				} else {
					f32(1.0)
				}
				t_out := if rout > 0.0 && step_frac > unit.guidance_end - rout {
					(unit.guidance_end - step_frac) / rout
				} else {
					f32(1.0)
				}
				clamp_unit_f32(if t_in < t_out { t_in } else { t_out })
			}
		}
		.early_structure {
			if step_frac <= f32(0.45) {
				f32(1.0)
			} else if step_frac >= f32(0.75) {
				f32(0.0)
			} else {
				clamp_unit_f32((f32(0.75) - step_frac) / f32(0.30))
			}
		}
		.mid_detail {
			if step_frac <= f32(0.0) || step_frac >= f32(0.90) {
				f32(0.0)
			} else if step_frac < f32(0.25) {
				clamp_unit_f32(step_frac / f32(0.25))
			} else if step_frac <= f32(0.65) {
				f32(1.0)
			} else {
				clamp_unit_f32((f32(0.90) - step_frac) / f32(0.25))
			}
		}
	}
}

fn clamp_unit_f32(v f32) f32 {
	if !is_finite_f32(v) || v < 0.0 {
		return 0.0
	}
	if v > 1.0 {
		return 1.0
	}
	return v
}

// controlnet_effective_weight computes the effective residual scale for a ControlNet
// unit at normalized denoising step step_frac and transformer/UNet block index.
pub fn controlnet_effective_weight(unit &ControlNetUnit, step_frac f32, block_index int, total_blocks int) f32 {
	if !unit.enabled || !is_finite_f32(unit.weight) || !is_finite_f32(step_frac)
		|| unit.weight <= 0.0 {
		return 0.0
	}
	env := controlnet_timestep_envelope(unit, step_frac)
	if env <= 0.0 {
		return 0.0
	}
	mut depth := f32(0.5)
	if total_blocks > 1 {
		raw_d := f32(block_index) / f32(total_blocks - 1)
		depth = if raw_d < 0.0 {
			f32(0.0)
		} else if raw_d > 1.0 {
			f32(1.0)
		} else {
			raw_d
		}
	}
	base := match unit.control_mode {
		.balanced {
			unit.weight
		}
		.control_priority {
			// Boost mid and late structural/refinement layers.
			unit.weight * (f32(1.0) + f32(0.35) * depth)
		}
		.prompt_priority {
			// Taper early semantic layers while preserving structural core later.
			unit.weight * (f32(0.25) + f32(0.75) * depth)
		}
	}
	return base * env
}

// resolve_multi_branch_weights computes effective weights across active ControlNet
// branches and softly normalizes them when their sum exceeds the conflict budget.
pub fn resolve_multi_branch_weights(units []ControlNetUnit, step_frac f32, block_index int, total_blocks int, budget f32) []f32 {
	mut weights := []f32{len: units.len}
	mut total := f32(0.0)
	for i, u in units {
		w := controlnet_effective_weight(&u, step_frac, block_index, total_blocks)
		weights[i] = w
		total += w
	}
	eff_budget := if is_finite_f32(budget) && budget > 0.0 { budget } else { f32(1.25) }
	if total > eff_budget && total > 0.0 {
		scale := eff_budget / total
		for i := 0; i < weights.len; i++ {
			weights[i] *= scale
		}
	}
	return weights
}

// schedule_controlnets_for_step resolves scheduling descriptors for all units at
// a given denoising step fraction and block index.
pub fn schedule_controlnets_for_step(units []ControlNetUnit, arch DiffusionArch, step_frac f32, block_index int, total_blocks int) []ControlNetSchedule {
	kind := compatible_controlnet_kind(arch)
	resolved := if units.len >= 2 {
		resolve_multi_branch_weights(units, step_frac, block_index, total_blocks, 0.0)
	} else {
		[]f32{}
	}
	mut out := []ControlNetSchedule{cap: units.len}
	for i, u in units {
		eff := if units.len >= 2 {
			resolved[i]
		} else {
			controlnet_effective_weight(&u, step_frac, block_index, total_blocks)
		}
		out << ControlNetSchedule{
			model:            u.model
			kind:             kind
			weight:           u.weight
			effective_weight: eff
			control_mode:     u.control_mode
			active:           eff > 0.0
		}
	}
	return out
}

// accumulate_control_residuals_f32 adds weighted ControlNet residuals onto dst in-place.
// Entries with weight == 0.0 are skipped for exact bit-for-bit identity preservation.
pub fn accumulate_control_residuals_f32(mut dst []f32, residuals [][]f32, weights []f32) ! {
	if residuals.len != weights.len {
		return error('controlnet residual/weight count mismatch: ${residuals.len} vs ${weights.len}')
	}
	for idx, w in weights {
		if !is_finite_f32(w) {
			return error('non-finite controlnet residual weight at index ${idx}')
		}
		res := residuals[idx]
		if res.len != dst.len {
			return error('controlnet residual ${idx} shape mismatch: got ${res.len}, expected ${dst.len}')
		}
		if w == 0.0 {
			continue
		}
		for i := 0; i < dst.len; i++ {
			v := res[i]
			if !is_finite_f32(v) {
				return error('non-finite controlnet residual value at index ${idx}[${i}]')
			}
			dst[i] += w * v
		}
	}
}

pub fn split_controlnet_param_suffix(key string) (string, string) {
	for sfx in ['.q_weight', '.trellis', '.suh', '.svh', '.su', '.sv', '.mcg', '.mul1', '.weight',
		'.bias'] {
		if key.ends_with(sfx) {
			return key[..key.len - sfx.len], sfx
		}
	}
	return key, ''
}

pub fn is_ascii_digits(s string) bool {
	if s.len == 0 {
		return false
	}
	for b in s.bytes() {
		if b < `0` || b > `9` {
			return false
		}
	}
	return true
}

fn map_classic_cn_resnet_subkey(sub string) string {
	if sub == 'time_emb_proj' {
		return 'time_proj'
	}
	if sub.starts_with('time_emb_proj.') {
		return 'time_proj.' + sub['time_emb_proj.'.len..]
	}
	return sub
}

fn replace_subkey_segment(s string, from string, to string) string {
	mut out := s
	if out.ends_with(from) {
		out = out[..out.len - from.len] + to
	}
	out = out.replace(from + '.', to + '.')
	return out
}

fn map_classic_cn_transformer_subkey(sub string) string {
	mut s := replace_subkey_segment(sub, '.ff.net.0.proj', '.ff.net.0')
	s = replace_subkey_segment(s, '.attn1.to_out.0', '.attn1.to_out')
	s = replace_subkey_segment(s, '.attn2.to_out.0', '.attn2.to_out')
	return s
}

// normalize_classic_controlnet_key maps Diffusers Classic ControlNet tensor
// keys (dense or EXL3) to the canonical keys consumed by gpu_controlnet_sd_forward
// while preserving EXL3 (.q_weight/.su/.sv/.trellis/.suh/.svh/.mcg/.mul1) and
// dense (.weight/.bias) suffixes verbatim.
pub fn normalize_classic_controlnet_key(key string) string {
	raw_base, sfx := split_controlnet_param_suffix(key)
	base := if raw_base.starts_with('controlnet.') {
		raw_base['controlnet.'.len..]
	} else {
		raw_base
	}
	if base == 'controlnet_cond_embedding.conv_in' {
		return 'cond_embed_convs.0${sfx}'
	}
	if base == 'controlnet_cond_embedding.conv_out' {
		return 'cond_embed_convs.7${sfx}'
	}
	if base.starts_with('controlnet_cond_embedding.blocks.') {
		rest := base['controlnet_cond_embedding.blocks.'.len..]
		dot := rest.index_u8(`.`)
		idx_str := if dot >= 0 { rest[..dot] } else { rest }
		tail := if dot >= 0 { rest[dot..] } else { '' }
		if is_ascii_digits(idx_str) {
			return 'cond_embed_convs.${idx_str.int() + 1}${tail}${sfx}'
		}
		return '${base}${sfx}'
	}
	if base.starts_with('controlnet_down_blocks.') {
		rest := base['controlnet_down_blocks.'.len..]
		return 'down_zero_convs.${rest}${sfx}'
	}
	if base == 'controlnet_mid_block' {
		return 'mid_zero_conv${sfx}'
	}
	if base.starts_with('down_blocks.') {
		parts := base.split('.')
		if parts.len >= 4 && is_ascii_digits(parts[1]) {
			lvl := parts[1]
			kind := parts[2]
			if kind == 'downsamplers' && parts.len == 5 && parts[3] == '0' && parts[4] == 'conv' {
				return 'down_blocks.${lvl}.downsample${sfx}'
			}
			if kind == 'resnets' && parts.len >= 5 && is_ascii_digits(parts[3]) {
				rest := parts[4..].join('.')
				return 'down_blocks.${lvl}.resnets.${parts[3]}.${map_classic_cn_resnet_subkey(rest)}${sfx}'
			}
			if kind == 'attentions' && parts.len >= 5 && is_ascii_digits(parts[3]) {
				rest := parts[4..].join('.')
				return 'down_blocks.${lvl}.attentions.${parts[3]}.${map_classic_cn_transformer_subkey(rest)}${sfx}'
			}
		}
		return '${base}${sfx}'
	}
	if base.starts_with('mid_block.') {
		parts := base.split('.')
		if parts.len >= 4 && parts[1] == 'resnets' && is_ascii_digits(parts[2]) {
			rest := parts[3..].join('.')
			target := if parts[2] == '0' {
				'resnet1'
			} else if parts[2] == '1' {
				'resnet2'
			} else {
				return '${base}${sfx}'
			}
			return 'mid_block.${target}.${map_classic_cn_resnet_subkey(rest)}${sfx}'
		}
		if parts.len >= 3 && (parts[1] == 'resnet1' || parts[1] == 'resnet2') {
			rest := parts[2..].join('.')
			return 'mid_block.${parts[1]}.${map_classic_cn_resnet_subkey(rest)}${sfx}'
		}
		if parts.len >= 4 && parts[1] == 'attentions' && is_ascii_digits(parts[2]) {
			rest := parts[3..].join('.')
			return 'mid_block.attentions.${parts[2]}.${map_classic_cn_transformer_subkey(rest)}${sfx}'
		}
	}
	return '${base}${sfx}'
}

pub fn parse_controlnet_arch_label(raw string) string {
	val := raw.trim_space().to_lower()
	if val.len == 0 {
		return ''
	}
	if val.contains('qwen') {
		return 'qwen_image_21'
	}
	if val.contains('sdxl') || val.contains('sd_xl') || val.contains('stable-diffusion-xl') {
		return 'sdxl'
	}
	if val.contains('sd15') || val.contains('sd1.5') || val.contains('sd_15') || val.contains('sd_1_5')
		|| val.contains('stable-diffusion-v1') {
		return 'sd15'
	}
	if val.contains('flux') {
		return 'flux1'
	}
	if val.contains('sd35') || val.contains('sd3.5') || val.contains('sd_35') || val.contains('sd_3_5')
		|| val.contains('sd3') {
		return 'sd35'
	}
	return ''
}

// classify_controlnet_arch_from_header inspects safetensors metadata and key
// signatures only (zero weight load) and returns one of:
// "qwen_image_21" | "sdxl" | "sd15" | "flux1" | "sd35" | "unknown".
pub fn classify_controlnet_arch_from_header(hdr &SafetensorsHeader) string {
	for meta_key in ['exl3_arch', 'modelspec.architecture', 'arch'] {
		if raw := hdr.metadata[meta_key] {
			parsed := parse_controlnet_arch_label(raw)
			if parsed.len > 0 {
				return parsed
			}
		}
	}
	has_ctrl_img_in := 'control_img_in.weight' in hdr.tensors
		|| 'control_img_in.trellis' in hdr.tensors
	mut has_qwen_ctrl_blk := false
	mut has_sdxl_emb := false
	mut has_sd_block := false
	mut has_cond_emb := false
	mut has_flux_blk := false
	mut has_sd35_blk := false
	mut attn2_ctx_dim := 0
	for k, info in hdr.tensors {
		if k.starts_with('control_blocks.0.after_proj.') || k.starts_with('control_blocks.0.before_proj.') {
			has_qwen_ctrl_blk = true
		}
		if k.starts_with('label_emb.0.0.') || k.starts_with('add_embedding.linear_1.') {
			has_sdxl_emb = true
		}
		if k.starts_with('single_blocks.') || k.starts_with('double_blocks.') {
			has_flux_blk = true
		}
		if k.starts_with('joint_blocks.') {
			has_sd35_blk = true
		}
		if k.starts_with('input_blocks.') || k.starts_with('down_blocks.') {
			has_sd_block = true
		}
		if k.starts_with('controlnet_cond_embedding.') || k.starts_with('cond_embed_convs.') {
			has_cond_emb = true
		}
		norm := normalize_classic_controlnet_key(k)
		if norm.contains('.attn2.to_k.') {
			if norm.ends_with('.attn2.to_k.weight') && info.shape.len == 2 {
				if info.shape[1] > 0 && info.shape[1] <= i64(2147483647) {
					attn2_ctx_dim = int(info.shape[1])
				}
			} else if (norm.ends_with('.attn2.to_k.suh') || norm.ends_with('.attn2.to_k.su'))
				&& info.shape.len >= 1 {
				if info.shape[0] > 0 && info.shape[0] <= i64(2147483647) {
					attn2_ctx_dim = int(info.shape[0])
				}
			}
		}
	}
	if has_ctrl_img_in && has_qwen_ctrl_blk {
		return 'qwen_image_21'
	}
	if has_sdxl_emb {
		return 'sdxl'
	}
	if has_flux_blk {
		return 'flux1'
	}
	if has_sd35_blk {
		return 'sd35'
	}
	if attn2_ctx_dim == 2048 {
		return 'sdxl'
	}
	if has_sd_block && has_cond_emb {
		return 'sd15'
	}
	if attn2_ctx_dim == 768 {
		return 'sd15'
	}
	return 'unknown'
}

pub fn has_unsupported_exl3_qweight_suffix(hdr &SafetensorsHeader) string {
	for k, _ in hdr.tensors {
		if k.ends_with('.q_weight') || k.ends_with('.su') || k.ends_with('.sv') {
			return k
		}
	}
	return ''
}

pub fn has_unsupported_exl3_qweight_suffix_opt(hdr &SafetensorsHeader) ?string {
	bad := has_unsupported_exl3_qweight_suffix(hdr)
	if bad.len > 0 {
		return bad
	}
	return none
}

fn snap_dim_64_clamped(v f64) int {
	snapped := int(math.round(v / 64.0)) * 64
	if snapped < 64 {
		return 64
	}
	if snapped > 4096 {
		return 4096
	}
	return snapped
}

// compute_optimal_control_size computes the aspect-preserving pixel-perfect
// annotator resolution for src_w x src_h mapped to target_w x target_h under mode.
// Output dimensions are snapped to multiples of 64 (hence also 8) and clamped to [64, 4096].
pub fn compute_optimal_control_size(src_w int, src_h int, target_w int, target_h int, mode ControlResizeMode) !(int, int) {
	if src_w <= 0 || src_h <= 0 || src_w > 16384 || src_h > 16384 {
		return error('compute_optimal_control_size: invalid source dims ${src_w}x${src_h} (expected [1, 16384])')
	}
	if target_w <= 0 || target_h <= 0 || target_w > 16384 || target_h > 16384 {
		return error('compute_optimal_control_size: invalid target dims ${target_w}x${target_h} (expected [1, 16384])')
	}
	if mode == .just_resize {
		return snap_dim_64_clamped(f64(target_w)), snap_dim_64_clamped(f64(target_h))
	}
	k_h := f64(target_h) / f64(src_h)
	k_w := f64(target_w) / f64(src_w)
	k := if mode == .crop { math.max(k_h, k_w) } else { math.min(k_h, k_w) }
	out_w := snap_dim_64_clamped(f64(src_w) * k)
	out_h := snap_dim_64_clamped(f64(src_h) * k)
	return out_w, out_h
}
