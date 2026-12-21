// Scope: Unit tests for vision cache config hashing and elastic vision controller initialization.
// Targets: vision_cache_config_hash, new_elastic_vision_controller.
// Invariants: FNV-1a config hash is deterministic, normalizes -0.0 == +0.0, and changes on every field; controller clamps negative/inverted budgets.
// Roofline: O(1) constant-time hash and struct construction.
module multimodal

fn test_vision_cache_config_hash_sensitivity_and_zero_norm() {
	base := VisionModelConfig{
		patch_size:          16
		temporal_patch_size: 2
		spatial_merge_size:  2
		is_pixtral:          false
		image_mean:          [f32(0.5), f32(0.5), f32(0.5)]!
		image_std:           [f32(0.5), f32(0.5), f32(0.5)]!
	}
	h0 := vision_cache_config_hash(base)
	assert h0 != 0
	assert vision_cache_config_hash(base) == h0

	mut diff_patch := base
	diff_patch.patch_size = 14
	assert vision_cache_config_hash(diff_patch) != h0

	mut diff_tp := base
	diff_tp.temporal_patch_size = 1
	assert vision_cache_config_hash(diff_tp) != h0

	mut diff_merge := base
	diff_merge.spatial_merge_size = 4
	assert vision_cache_config_hash(diff_merge) != h0

	mut diff_pixtral := base
	diff_pixtral.is_pixtral = true
	assert vision_cache_config_hash(diff_pixtral) != h0

	mut diff_mean := base
	diff_mean.image_mean[0] = f32(0.485)
	assert vision_cache_config_hash(diff_mean) != h0

	mut diff_std := base
	diff_std.image_std[2] = f32(0.225)
	assert vision_cache_config_hash(diff_std) != h0

	// -0.0 must normalize to the same hash as +0.0.
	mut pos_zero := base
	pos_zero.image_mean[1] = f32(0.0)
	mut neg_zero := base
	neg_zero.image_mean[1] = f32(-0.0)
	assert vision_cache_config_hash(pos_zero) == vision_cache_config_hash(neg_zero)
}

fn test_new_elastic_vision_controller_clamping() {
	c := new_elastic_vision_controller(2048, 8192, 1024, 15000)
	assert c.state == .unloaded
	assert c.vision_need_mb == 2048
	assert c.expert_cache_mb == 8192
	assert c.min_expert_cache_mb == 1024
	assert c.idle_timeout_ms == 15000

	// Non-positive vision_need_mb/idle_timeout_ms use defaults; negative budgets clamp to 0.
	c_def := new_elastic_vision_controller(0, -100, -50, 0)
	assert c_def.vision_need_mb == 1024
	assert c_def.expert_cache_mb == 0
	assert c_def.min_expert_cache_mb == 0
	assert c_def.idle_timeout_ms == 30000

	// min_expert_cache_mb > expert_cache_mb clamps down to expert_cache_mb.
	c_inv := new_elastic_vision_controller(512, 2048, 4096, 5000)
	assert c_inv.expert_cache_mb == 2048
	assert c_inv.min_expert_cache_mb == 2048
}

fn test_preprocess_qwen3_vl_frame_pair_strict_validation_and_modes() {
	mut vcfg := VisionModelConfig{
		patch_size:          4
		temporal_patch_size: 2
		spatial_merge_size:  2
		min_pixels:          64
		max_pixels:          256
		image_mean:          [f32(0.5), f32(0.5), f32(0.5)]!
		image_std:           [f32(0.5), f32(0.5), f32(0.5)]!
	}
	img_a := DecodedImage{
		width:  8
		height: 8
		rgb:    []u8{len: 8 * 8 * 3, init: u8(0)}
	}
	img_b := DecodedImage{
		width:  8
		height: 8
		rgb:    []u8{len: 8 * 8 * 3, init: u8(255)}
	}

	// Validation errors fail fast.
	mut bad_ps := vcfg
	bad_ps.patch_size = 0
	if _, _, _, _ := preprocess_qwen3_vl_frame_pair_strict(img_a, img_b, bad_ps) {
		assert false, 'expected error for patch_size=0'
	}
	mut bad_merge := vcfg
	bad_merge.spatial_merge_size = 0
	if _, _, _, _ := preprocess_qwen3_vl_frame_pair_strict(img_a, img_b, bad_merge) {
		assert false, 'expected error for spatial_merge_size=0'
	}
	mut bad_std := vcfg
	bad_std.image_std = [f32(0.5), f32(0.0), f32(0.5)]!
	if _, _, _, _ := preprocess_qwen3_vl_frame_pair_strict(img_a, img_b, bad_std) {
		assert false, 'expected error for zero image_std'
	}

	// temporal_patch_size=2 packs A and B into grid_t=1 with distinct t_slot values.
	flat2, gt2, gh2, gw2 := preprocess_qwen3_vl_frame_pair_strict(img_a, img_b, vcfg) or { panic(err) }
	assert gt2 == 1 && gh2 == 2 && gw2 == 2
	patch_dim2 := 3 * 2 * 4 * 4
	assert flat2.len == gt2 * gh2 * gw2 * patch_dim2
	// First pixel of channel 0, t_slot=0 (0.0 -> -1.0) differs from t_slot=1 (1.0 -> +1.0).
	assert flat2[0] != flat2[4 * 4]

	// temporal_patch_size=1 emits grid_t=2 for distinct frames and grid_t=1 for identical frames.
	mut tp1 := vcfg
	tp1.temporal_patch_size = 1
	flat_d, gt_d, gh_d, gw_d := preprocess_qwen3_vl_frame_pair_strict(img_a, img_b, tp1) or { panic(err) }
	assert gt_d == 2 && gh_d == 2 && gw_d == 2
	assert flat_d.len == 2 * 2 * 2 * (3 * 1 * 4 * 4)

	flat_s, gt_s, _, _ := preprocess_qwen3_vl_frame_pair_strict(img_a, img_a, tp1) or { panic(err) }
	assert gt_s == 1
	assert flat_s.len == 2 * 2 * (3 * 1 * 4 * 4)
}
