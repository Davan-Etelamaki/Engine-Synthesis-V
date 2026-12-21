// Scope: Spatial zone prompt mask construction, regional latent blending, and reference AdaIN guidance.
// Targets: build_zone_spatial_masks, blend_regional_latents_f32, apply_reference_adain_f32, apply_reference_adain_cfg_f32.
// Invariants: masks normalized <= 1.0, weight==0 bit-exact identity, weight==1 transfers exact per-channel mean/std, non-finite/OOB bounds rejected.
// Edge cases: empty zones, overlapping zones, sharp vs feathered edges, style_fidelity CFG split.
module diffusion

import math

fn rc_channel_mean_std(data []f32, ch int, hw int) (f64, f64) {
	off := ch * hw
	mut sum := 0.0
	for i := 0; i < hw; i++ {
		sum += f64(data[off + i])
	}
	mean := sum / f64(hw)
	mut v := 0.0
	for i := 0; i < hw; i++ {
		d := f64(data[off + i]) - mean
		v += d * d
	}
	return mean, math.sqrt(v / f64(hw))
}

fn test_build_zone_spatial_masks_normalization_and_feathering() {
	assert (build_zone_spatial_masks([]PromptZone{}, 8, 8) or { panic(err) }).len == 0

	// Non-overlapping hard left/right halves.
	zones := [
		PromptZone{ x1: 0.0, y1: 0.0, x2: 0.5, y2: 1.0, prompt: 'left', weight: 1.0, feather: 0.0 },
		PromptZone{ x1: 0.5, y1: 0.0, x2: 1.0, y2: 1.0, prompt: 'right', weight: 1.0, feather: 0.0 },
	]
	masks := build_zone_spatial_masks(zones, 8, 4) or { panic(err) }
	assert masks.len == 2
	assert masks[0].len == 32 && masks[1].len == 32
	for y := 0; y < 4; y++ {
		for x := 0; x < 8; x++ {
			p := y * 8 + x
			if x < 4 {
				assert masks[0][p] == f32(1.0) && masks[1][p] == f32(0.0)
			} else {
				assert masks[0][p] == f32(0.0) && masks[1][p] == f32(1.0)
			}
		}
	}

	// Overlapping feathered zones stay strictly normalized <= 1.0 and smooth across boundary.
	ov_zones := [
		PromptZone{ x1: 0.0, y1: 0.0, x2: 0.7, y2: 1.0, prompt: 'a', weight: 1.0, feather: 0.1 },
		PromptZone{ x1: 0.3, y1: 0.0, x2: 1.0, y2: 1.0, prompt: 'b', weight: 1.0, feather: 0.1 },
	]
	ov_masks := build_zone_spatial_masks(ov_zones, 10, 4) or { panic(err) }
	for p := 0; p < 40; p++ {
		assert ov_masks[0][p] >= f32(0.0) && ov_masks[1][p] >= f32(0.0)
		assert ov_masks[0][p] + ov_masks[1][p] <= f32(1.0001)
	}
	// At center x=5 (nx=0.55), both zones overlap equally -> ~0.5 each.
	assert math.abs(f64(ov_masks[0][5] - 0.5)) <= 0.05
	assert math.abs(f64(ov_masks[1][5] - 0.5)) <= 0.05

	// Invalid bounds/feather/weight rejected.
	if _ := build_zone_spatial_masks(zones, 0, 4) {
		assert false
	}
	if _ := build_zone_spatial_masks([PromptZone{ x1: 0.6, y1: 0.0, x2: 0.4, y2: 1.0 }], 4, 4) {
		assert false
	}
	if _ := build_zone_spatial_masks([PromptZone{ x1: 0.0, y1: 0.0, x2: 1.0, y2: 1.0, feather: 0.9 }], 4, 4) {
		assert false
	}
	if _ := build_zone_spatial_masks([PromptZone{ x1: 0.0, y1: 0.0, x2: 1.0, y2: 1.0, weight: -0.1 }], 4, 4) {
		assert false
	}
	if _ := build_zone_spatial_masks([PromptZone{ x1: f32(math.nan()), y1: 0.0, x2: 1.0, y2: 1.0 }], 4, 4) {
		assert false
	}
	if _ := build_zone_spatial_masks([PromptZone{ x1: f32(math.inf(1)), y1: 0.0, x2: 1.0, y2: 1.0 }], 4, 4) {
		assert false
	}
	if _ := build_zone_spatial_masks([PromptZone{ x1: -0.1, y1: 0.0, x2: 1.0, y2: 1.0 }], 4, 4) {
		assert false
	}
	if _ := build_zone_spatial_masks([PromptZone{ x1: 0.0, y1: 0.0, x2: 1.1, y2: 1.0 }], 4, 4) {
		assert false
	}
	if _ := build_zone_spatial_masks([PromptZone{ x1: 0.5, y1: 0.0, x2: 0.5, y2: 1.0 }], 4, 4) {
		assert false
	}
	if _ := build_zone_spatial_masks([PromptZone{ x1: 0.0, y1: 0.5, x2: 1.0, y2: 0.5 }], 4, 4) {
		assert false
	}
	if _ := build_zone_spatial_masks([PromptZone{ x1: 0.0, y1: 0.0, x2: 1.0, y2: 1.0, feather: -0.1 }], 4, 4) {
		assert false
	}
	// 3+ overlapping zones stay strictly normalized <= 1.0 everywhere.
	z3 := [
		PromptZone{ x1: 0.0, y1: 0.0, x2: 0.8, y2: 1.0, prompt: 'a', weight: 0.9, feather: 0.1 },
		PromptZone{ x1: 0.1, y1: 0.0, x2: 0.9, y2: 1.0, prompt: 'b', weight: 0.8, feather: 0.1 },
		PromptZone{ x1: 0.2, y1: 0.0, x2: 1.0, y2: 1.0, prompt: 'c', weight: 0.7, feather: 0.1 },
	]
	m3 := build_zone_spatial_masks(z3, 10, 4) or { panic(err) }
	assert m3.len == 3
	for p := 0; p < 40; p++ {
		s := m3[0][p] + m3[1][p] + m3[2][p]
		assert s >= f32(0.0) && s <= f32(1.0001), '3-zone mask sum exceeded 1.0 at ${p}: ${s}'
	}
}

fn test_blend_regional_latents_f32() {
	ch := 2
	h := 2
	w := 4
	hw := h * w
	base := []f32{len: ch * hw, init: f32(1.0)}
	// Empty zones -> bit-exact base.
	id := blend_regional_latents_f32(base, [][]f32{}, [][]f32{}, ch, h, w) or { panic(err) }
	assert id == base

	z0 := []f32{len: ch * hw, init: f32(10.0)}
	z1 := []f32{len: ch * hw, init: f32(20.0)}
	zones := [
		PromptZone{ x1: 0.0, y1: 0.0, x2: 0.5, y2: 1.0, prompt: 'l', weight: 1.0, feather: 0.0 },
		PromptZone{ x1: 0.75, y1: 0.0, x2: 1.0, y2: 1.0, prompt: 'r', weight: 0.5, feather: 0.0 },
	]
	masks := build_zone_spatial_masks(zones, w, h) or { panic(err) }
	out := blend_regional_latents_f32(base, [z0, z1], masks, ch, h, w) or { panic(err) }
	for c := 0; c < ch; c++ {
		off := c * hw
		// Cols 0, 1: z0 full (10.0).
		assert out[off + 0] == f32(10.0) && out[off + 1] == f32(10.0)
		// Col 2: neither zone -> base bit-exact (1.0).
		assert out[off + 2] == f32(1.0)
		// Col 3: 0.5 * 20.0 + 0.5 * 1.0 = 10.5.
		assert math.abs(f64(out[off + 3]) - 10.5) <= 1e-5
	}

	// Negative guards.
	if _ := blend_regional_latents_f32(base, [z0], masks, ch, h, w) {
		assert false
	}
	if _ := blend_regional_latents_f32(base, [z0], [[f32(-0.1), 0, 0, 0, 0, 0, 0, 0]], ch, h, w) {
		assert false
	}
	if _ := blend_regional_latents_f32([f32(math.nan())], [][]f32{}, [][]f32{}, 1, 1, 1) {
		assert false
	}
	if _ := blend_regional_latents_f32(base, [z0], [[f32(1.1), 0, 0, 0, 0, 0, 0, 0]], ch, h, w) {
		assert false
	}
	if _ := blend_regional_latents_f32(base, [z0[..4]], [masks[0]], ch, h, w) {
		assert false
	}
	if _ := blend_regional_latents_f32(base, [z0], [masks[0]], 0, h, w) {
		assert false
	}
}

fn test_apply_reference_adain_f32_identity_transfer_and_cfg() {
	ch := 2
	hw := 4
	target := [
		f32(1.0),
		2.0,
		3.0,
		4.0,
		f32(-2.0),
		-1.0,
		1.0,
		2.0,
	]
	ref_feat := [
		f32(10.0),
		14.0,
		18.0,
		22.0,
		f32(-10.0),
		-10.0,
		0.0,
		0.0,
	]

	// weight == 0 is bit-exact identity.
	id := apply_reference_adain_f32(target, ref_feat, ch, hw, ReferenceGuideConfig{
		weight:         0.0
		style_fidelity: 0.5
	}) or { panic(err) }
	assert id == target

	// weight == 1 transfers exact per-channel mean and std from ref_feat.
	full := apply_reference_adain_f32(target, ref_feat, ch, hw, ReferenceGuideConfig{
		weight:         1.0
		style_fidelity: 0.5
	}) or { panic(err) }
	for c := 0; c < ch; c++ {
		rm, rs := rc_channel_mean_std(ref_feat, c, hw)
		om, os := rc_channel_mean_std(full, c, hw)
		assert math.abs(om - rm) <= 1e-4
		assert math.abs(os - rs) <= 1e-4
	}

	// CFG split with style_fidelity == 1.0 keeps uncond bit-exact while cond gets full AdaIN.
	c_out, u_out := apply_reference_adain_cfg_f32(target, target, ref_feat, ch, hw, ReferenceGuideConfig{
		weight:         1.0
		style_fidelity: 1.0
	}) or { panic(err) }
	assert c_out == full
	assert u_out == target

	// Guards.
	if _ := apply_reference_adain_f32(target, ref_feat, ch, hw, ReferenceGuideConfig{
		weight: 1.2
	}) {
		assert false
	}
	if _ := apply_reference_adain_f32(target, ref_feat, ch, hw, ReferenceGuideConfig{
		weight:         0.5
		style_fidelity: -0.1
	}) {
		assert false
	}
	if _ := apply_reference_adain_f32(target, [f32(1.0)], ch, hw, ReferenceGuideConfig{
		weight: 0.5
	}) {
		assert false
	}
	if _ := apply_reference_adain_f32(target, [f32(math.nan()), 0, 0, 0, 0, 0, 0, 0], ch, hw, ReferenceGuideConfig{
		weight: 0.5
	}) {
		assert false
	}
	if _ := apply_reference_adain_f32(target, [f32(math.inf(1)), 0, 0, 0, 0, 0, 0, 0], ch, hw, ReferenceGuideConfig{
		weight: 0.5
	}) {
		assert false
	}
	if _ := apply_reference_adain_f32(target, ref_feat, ch, 0, ReferenceGuideConfig{
		weight: 0.5
	}) {
		assert false
	}
	// Constant (zero-std) target & ref_feat channels must not produce NaN/Inf.
	const_t := [f32(5.0), 5.0, 5.0, 5.0]
	const_r := [f32(9.0), 9.0, 9.0, 9.0]
	zc := apply_reference_adain_f32(const_t, const_r, 1, 4, ReferenceGuideConfig{
		weight: 1.0
	}) or { panic(err) }
	for v in zc {
		assert !math.is_nan(f64(v)) && !math.is_inf(f64(v), 0)
	}
	// Intermediate style_fidelity=0.5 interpolates between cond and uncond.
	c_half, u_half := apply_reference_adain_cfg_f32(target, target, ref_feat, ch, hw, ReferenceGuideConfig{
		weight:         1.0
		style_fidelity: 0.5
	}) or { panic(err) }
	assert c_half == full
	assert u_half != target && u_half != full
	c_zero, u_zero := apply_reference_adain_cfg_f32(target, target, ref_feat, ch, hw, ReferenceGuideConfig{
		weight:         1.0
		style_fidelity: 0.0
	}) or { panic(err) }
	assert c_zero == full && u_zero == full
}
