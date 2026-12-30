// Multimodal vision guards and Pixtral config: PNG zlib bomb guard,
// aspect-preserving resize, Pixtral params/pos-embed/cache-key, video cache.
module multimodal

import compress.zlib
import contracts
import cuda
import encoding.base64
import encoding.binary
import math
import os

struct PixtralTestVisionSource {
	shards []contracts.VisionShardView
}

fn (s PixtralTestVisionSource) find_tensor(name string) ?contracts.VisionTensorLoc {
	for si, sh in s.shards {
		if meta := sh.tensors[name] {
			return contracts.VisionTensorLoc{
				shard_idx:   si
				shard_path:  sh.path
				data_offset: sh.data_offset
				meta:        meta
			}
		}
	}
	return none
}

fn (s PixtralTestVisionSource) read_bytes(loc contracts.VisionTensorLoc) ![]u8 {
	return error('test vision source has no backing shard for ${loc.meta.name}')
}

fn (s PixtralTestVisionSource) is_fitq() bool {
	return false
}

fn (s PixtralTestVisionSource) shards_view() []contracts.VisionShardView {
	return s.shards
}

fn (s PixtralTestVisionSource) resolve_quant_tensor(base_name string) ?contracts.VisionQuantTensorDesc {
	return none
}

fn decode_image_bytes_for_test(mime string, raw []u8, fallback_w int, fallback_h int) !DecodedImage {
	return decode_image_bytes_with_stream(mime, raw, fallback_w, fallback_h, cuda.Stream(unsafe { nil }))
}

fn build_test_png_chunk(ctype string, payload []u8) []u8 {
	mut out := []u8{cap: 12 + payload.len}
	mut len_b := []u8{len: 4}
	binary.big_endian_put_u32(mut len_b, u32(payload.len))
	out << len_b
	out << ctype.bytes()
	out << payload
	out << [u8(0), 0, 0, 0] // dummy CRC (not checked by pre-decode inflate guard)
	return out
}

fn test_png_zlib_bomb_predecode_guard() {
	// Craft a 16x16 RGB PNG (expected raw = (16*3+1)*16 = 784 bytes -> limit = 1 MiB)
	// whose IDAT inflates to 2 MiB of zeros (classic zlib bomb).
	mut ihdr := []u8{len: 13}
	binary.big_endian_put_u32(mut ihdr[0..4], u32(16))
	binary.big_endian_put_u32(mut ihdr[4..8], u32(16))
	ihdr[8] = 8 // bit_depth
	ihdr[9] = 2 // RGB

	bomb_raw := []u8{len: 2 * 1024 * 1024}
	bomb_z := zlib.compress(bomb_raw) or { panic(err.msg()) }
	mut bomb_png := [u8(0x89), 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A]
	bomb_png << build_test_png_chunk('IHDR', ihdr)
	bomb_png << build_test_png_chunk('IDAT', bomb_z)
	bomb_png << build_test_png_chunk('IEND', []u8{})

	mut rejected := false
	if _ := check_png_zlib_bomb(bomb_png) {
	} else {
		rejected = err.msg().contains('zlib bomb')
	}
	assert rejected

	// decode_image_bytes must reject the bomb BEFORE stbi.load_from_memory.
	mut dec_rejected := false
	if _ := decode_image_bytes_for_test('image/png', bomb_png, 0, 0) {
	} else {
		dec_rejected = err.msg().contains('zlib bomb')
	}
	assert dec_rejected

	// Benign 16x16 PNG (784 bytes raw) passes the guard cleanly.
	ok_raw := []u8{len: (16 * 3 + 1) * 16}
	ok_z := zlib.compress(ok_raw) or { panic(err.msg()) }
	mut ok_png := [u8(0x89), 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A]
	ok_png << build_test_png_chunk('IHDR', ihdr)
	ok_png << build_test_png_chunk('IDAT', ok_z)
	ok_png << build_test_png_chunk('IEND', []u8{})
	check_png_zlib_bomb(ok_png) or { panic('benign PNG should pass: ${err}') }
}

fn test_qwen2_smart_resize_aspect_preserving_tiny_upscale_and_error_propagation() {
	// Tiny 16x32 image with factor=28: uniform scale=ceil(28/16)=2 -> 32x64 -> 28x56 (exact 1:2 aspect ratio).
	h, w := qwen2_smart_resize(16, 32, 28, 0, 1048576) or { panic(err.msg()) }
	assert h == 28 && w == 56

	// Extreme >200:1 aspect ratio must fail in qwen2_smart_resize AND propagate through preprocess_qwen3_vl_image.
	mut sr_err := false
	if _, _ := qwen2_smart_resize(1, 250, 28, 0, 1048576) {
	} else {
		sr_err = err.msg().contains('200:1')
	}
	assert sr_err

	vcfg := VisionModelConfig{
		patch_size:          16
		temporal_patch_size: 2
		spatial_merge_size:  2
		min_pixels:          1024
		max_pixels:          1048576
		image_mean:          [f32(0.5), f32(0.5), f32(0.5)]!
		image_std:           [f32(0.5), f32(0.5), f32(0.5)]!
	}
	extreme_img := DecodedImage{
		mime:     'image/raw-rgb'
		width:    500
		height:   2
		channels: 3
		rgb:      []u8{len: 500 * 2 * 3}
	}
	mut pp_err := false
	if _, _, _, _ := preprocess_qwen3_vl_image(extreme_img, vcfg) {
	} else {
		pp_err = err.msg().contains('200:1')
	}
	assert pp_err
}

fn test_image_guard_mode_and_guard_image_or_note() {
	assert parse_image_guard_mode('upscale') == .upscale
	assert parse_image_guard_mode('REPLACE') == .replace
	assert parse_image_guard_mode(' reject ') == .reject
	assert parse_image_guard_mode('unknown') == .upscale

	// Minimal valid PNG header: 100x100 (aspect ratio 1:1).
	mut ok_png := [u8(0x89), 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A, 0, 0, 0, 13, `I`, `H`, `D`,
		`R`, 0, 0, 0, 100, 0, 0, 0, 100]
	ok1, msg1 := guard_image_or_note(ok_png, contracts.ImageGuardMode.reject)
	assert ok1 && msg1 == ''

	// Extreme aspect ratio PNG header: 500x2 (250:1 > 200:1).
	mut wide_png := [u8(0x89), 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A, 0, 0, 0, 13, `I`, `H`,
		`D`, `R`, 0, 0, 0x01, 0xF4, 0, 0, 0, 2]
	ok_up, msg_up := guard_image_or_note(wide_png, contracts.ImageGuardMode.upscale)
	assert ok_up && msg_up == ''
	ok_rep, msg_rep := guard_image_or_note(wide_png, contracts.ImageGuardMode.replace)
	assert !ok_rep && msg_rep.starts_with('[Image omitted:')
	ok_rej, msg_rej := guard_image_or_note(wide_png, contracts.ImageGuardMode.reject)
	assert !ok_rej && msg_rej.starts_with('error:')

	// Invalid header bytes.
	bad := [u8(1), 2, 3, 4]
	ok_b_rep, msg_b_rep := guard_image_or_note(bad, contracts.ImageGuardMode.replace)
	assert !ok_b_rep && msg_b_rep.starts_with('[Image omitted:')
	ok_b_rej, msg_b_rej := guard_image_or_note(bad, contracts.ImageGuardMode.reject)
	assert !ok_b_rej && msg_b_rej.starts_with('error:')
}

fn test_load_vision_model_config_pixtral_params_json() {
	tmp_dir := os.join_path(os.temp_dir(), 'es_pixtral_cfg_${os.getpid()}')
	os.mkdir_all(tmp_dir) or { assert false, 'mkdir failed: ${err}' }
	defer {
		os.rmdir_all(tmp_dir) or {}
	}

	params_json := '{
		"dim": 3072,
		"vision_encoder": {
			"hidden_size": 2048,
			"intermediate_size": 6144,
			"num_hidden_layers": 30,
			"num_attention_heads": 16,
			"patch_size": 14,
			"image_size": 1540,
			"rope_theta": 10000.0,
			"spatial_merge_size": 2,
			"image_token_id": 10,
			"image_break_token_id": 12,
			"image_end_token_id": 13,
			"add_pre_mm_projector_layer_norm": true,
			"projector_gelu_tanh": true
		}
	}'
	os.write_file(os.join_path(tmp_dir, 'params.json'), params_json) or {
		assert false, 'write params.json failed: ${err}'
	}

	cfg := load_vision_model_config(tmp_dir, 3072)
	assert cfg.is_pixtral
	assert cfg.key_prefix == 'vision_encoder'
	assert cfg.hidden_size == 2048
	assert cfg.intermediate_size == 6144
	assert cfg.depth == 30
	assert cfg.num_heads == 16
	assert cfg.head_dim == 128
	assert cfg.patch_size == 14
	assert cfg.temporal_patch_size == 1
	assert cfg.spatial_merge_size == 2
	assert cfg.rope_theta == f32(10000.0)
	assert cfg.layernorm_eps == f32(1e-5)
	assert cfg.out_hidden_size == 3072
	assert cfg.vision_start_token_id == 0
	assert cfg.image_token_id == 10
	assert cfg.image_break_token_id == 12
	assert cfg.vision_end_token_id == 13
	assert cfg.add_pre_mm_projector_layer_norm
	assert cfg.projector_gelu_tanh
	assert cfg.max_pixels == max_vision_pixels_cap
	assert cfg.image_mean[0] > 0.48 && cfg.image_mean[0] < 0.49
	assert cfg.image_mean[1] > 0.45 && cfg.image_mean[1] < 0.46
	assert cfg.image_mean[2] > 0.40 && cfg.image_mean[2] < 0.41
	assert cfg.image_std[0] > 0.26 && cfg.image_std[0] < 0.27
	assert cfg.image_std[1] > 0.26 && cfg.image_std[1] < 0.27
	assert cfg.image_std[2] > 0.27 && cfg.image_std[2] < 0.28

	// Verify explicit false booleans override Pixtral defaults.
	params_no_norm := '{
		"vision_encoder": {
			"hidden_size": 2048,
			"intermediate_size": 6144,
			"num_hidden_layers": 30,
			"num_attention_heads": 16,
			"add_pre_mm_projector_layer_norm": false,
			"projector_gelu_tanh": false
		}
	}'
	os.write_file(os.join_path(tmp_dir, 'params.json'), params_no_norm) or {
		assert false, 'write params.json (override) failed: ${err}'
	}
	cfg2 := load_vision_model_config(tmp_dir, 3072)
	assert cfg2.is_pixtral
	assert !cfg2.add_pre_mm_projector_layer_norm
	assert !cfg2.projector_gelu_tanh

	// Verify build_vision_tensor_index recognizes Pixtral layers.<id>. naming.
	manifest := PixtralTestVisionSource{
		shards: [
			contracts.VisionShardView{
				path:        'consolidated-00003-of-00004.safetensors'
				data_offset: 0
				tensors:     {
					'vision_encoder.patch_conv.weight':                         contracts.VisionTensorMeta{
						name:   'vision_encoder.patch_conv.weight'
						dtype:  'BF16'
						shape:  [i64(2048), 3, 14, 14]
						length: 2048 * 3 * 14 * 14 * 2
					}
					'vision_encoder.ln_pre.weight':                             contracts.VisionTensorMeta{
						name:   'vision_encoder.ln_pre.weight'
						dtype:  'BF16'
						shape:  [i64(2048)]
						length: 2048 * 2
					}
					'vision_encoder.transformer.layers.29.attention.wo.weight': contracts.VisionTensorMeta{
						name:   'vision_encoder.transformer.layers.29.attention.wo.weight'
						dtype:  'BF16'
						shape:  [i64(2048), 2048]
						length: 2048 * 2048 * 2
					}
					'patch_merger.merging_layer.weight':                        contracts.VisionTensorMeta{
						name:   'patch_merger.merging_layer.weight'
						dtype:  'BF16'
						shape:  [i64(2048), 8192]
						length: 2048 * 8192 * 2
					}
					'vision_language_adapter.w_in.weight':                      contracts.VisionTensorMeta{
						name:   'vision_language_adapter.w_in.weight'
						dtype:  'BF16'
						shape:  [i64(3072), 2048]
						length: 3072 * 2048 * 2
					}
					'vision_language_adapter.w_out.weight':                     contracts.VisionTensorMeta{
						name:   'vision_language_adapter.w_out.weight'
						dtype:  'BF16'
						shape:  [i64(3072), 3072]
						length: 3072 * 3072 * 2
					}
					'pre_mm_projector_norm.weight':                             contracts.VisionTensorMeta{
						name:   'pre_mm_projector_norm.weight'
						dtype:  'BF16'
						shape:  [i64(2048)]
						length: 2048 * 2
					}
				}
			},
		]
	}
	vidx := build_vision_tensor_index(manifest)
	assert vidx.has_vision()
	assert vidx.num_vision_blocks == 30
	assert vidx.patch_embed_proj != none
	assert vidx.merger_proj != none
	assert vidx.find_tensor('vision_encoder.patch_conv.weight') != none
	assert vidx.find_tensor('pre_mm_projector_norm.weight') != none
}

fn test_pixtral_position_embedding_grid_2d() {
	head_dim := 128
	half_d := head_dim / 2
	quarter_d := half_d / 2
	theta := f32(10000.0)
	grid := pixtral_position_embedding_grid_2d(1, 4, 4, head_dim, 2, theta)
	assert grid.len == 16 * half_d

	// Spatial-merge order (bh=0, bw=0, mh=0, mw=0) -> (y=0, x=0): all zero angles.
	for j := 0; j < half_d; j++ {
		assert grid[j] == 0.0
	}
	// row 1: (bh=0, bw=0, mh=0, mw=1) -> (y=0, x=1): H half zero, W half = 1 / theta^((4k+2)/128).
	for k := 0; k < quarter_d; k++ {
		assert grid[half_d + k] == 0.0
		exp_w := f32(1.0 / math.pow(f64(theta), f64(4 * k + 2) / f64(head_dim)))
		assert math.abs(f64(grid[half_d + quarter_d + k] - exp_w)) < 1e-6
	}
	// row 2: (bh=0, bw=0, mh=1, mw=0) -> (y=1, x=0): H half = 1 / theta^(4k/128), W half zero.
	for k := 0; k < quarter_d; k++ {
		exp_h := f32(1.0 / math.pow(f64(theta), f64(4 * k) / f64(head_dim)))
		assert math.abs(f64(grid[2 * half_d + k] - exp_h)) < 1e-6
		assert grid[2 * half_d + quarter_d + k] == 0.0
	}
	// row 3: (bh=0, bw=0, mh=1, mw=1) -> (y=1, x=1): H[0]=1.0, W[0]=theta^(-2/128) (distinct from H[0]!).
	assert math.abs(f64(grid[3 * half_d] - 1.0)) < 1e-6
	assert grid[3 * half_d + quarter_d] < grid[3 * half_d]

	// Qwen2/3-VL path uses same frequencies for H and W and must remain distinct from Pixtral.
	qgrid := qwen2_position_embedding_grid_2d(1, 4, 4, head_dim, 2, theta)
	assert math.abs(f64(qgrid[3 * half_d + quarter_d] - 1.0)) < 1e-6
	assert math.abs(f64(grid[3 * half_d + quarter_d] - qgrid[3 * half_d + quarter_d])) > 0.1

	// Edge guards.
	assert pixtral_position_embedding_grid_2d(0, 4, 4, head_dim, 2, theta).len == 0
	assert pixtral_position_embedding_grid_2d(1, 4, 4, 2, 2, theta).len == 16
	assert pixtral_position_embedding_grid_2d(1, 4, 4, head_dim, 0, theta).len == 16 * half_d
}

fn test_pixtral_promotion_defaults_and_config_json_tokens() {
	tmp_dir := os.join_path(os.temp_dir(), 'es_pixtral_promote_${os.getpid()}')
	os.mkdir_all(tmp_dir) or { assert false, 'mkdir failed: ${err}' }
	defer {
		os.rmdir_all(tmp_dir) or {}
	}

	// Build a minimal Pixtral VisionTensorIndex with NO params.json and NO config.json.
	manifest := PixtralTestVisionSource{
		shards: [
			contracts.VisionShardView{
				path:        'consolidated.safetensors'
				data_offset: 0
				tensors:     {
					'vision_encoder.patch_conv.weight': contracts.VisionTensorMeta{
						name:   'vision_encoder.patch_conv.weight'
						dtype:  'BF16'
						shape:  [i64(2048), 3, 14, 14]
						length: 2048 * 3 * 14 * 14 * 2
					}
					'pre_mm_projector_norm.weight':     contracts.VisionTensorMeta{
						name:   'pre_mm_projector_norm.weight'
						dtype:  'BF16'
						shape:  [i64(2048)]
						length: 2048 * 2
					}
				}
			},
		]
	}
	vidx := build_vision_tensor_index(manifest)
	mut ve := new_vision_encoder(tmp_dir, manifest, vidx, 3072, 0)
	defer {
		ve.close()
	}
	assert ve.vcfg.is_pixtral
	assert ve.vcfg.key_prefix == 'vision_encoder'
	assert ve.vcfg.vision_start_token_id == 0
	assert ve.vcfg.image_token_id == 10
	assert ve.vcfg.image_break_token_id == 12
	assert ve.vcfg.vision_end_token_id == 13
	assert ve.vcfg.patch_size == 14
	assert ve.vcfg.temporal_patch_size == 1
	assert ve.vcfg.layernorm_eps == f32(1e-5)
	assert ve.vcfg.add_pre_mm_projector_layer_norm
	assert ve.vcfg.projector_gelu_tanh
	assert math.abs(f64(ve.vcfg.image_mean[0] - f32(0.48145466))) < 1e-6
	assert math.abs(f64(ve.vcfg.image_mean[1] - f32(0.4578275))) < 1e-6
	assert math.abs(f64(ve.vcfg.image_mean[2] - f32(0.40821073))) < 1e-6
	assert math.abs(f64(ve.vcfg.image_std[0] - f32(0.26862954))) < 1e-6
	assert math.abs(f64(ve.vcfg.image_std[1] - f32(0.26130258))) < 1e-6
	assert math.abs(f64(ve.vcfg.image_std[2] - f32(0.27577711))) < 1e-6

	// config.json loader parses image_break_token_id and image_end_token_id and preserves them on promotion.
	cfg_json := '{
		"image_token_id": 101,
		"image_break_token_id": 102,
		"image_end_token_id": 103
	}'
	os.write_file(os.join_path(tmp_dir, 'config.json'), cfg_json) or {
		assert false, 'write config.json failed: ${err}'
	}
	cfg_loaded := load_vision_model_config(tmp_dir, 3072)
	assert cfg_loaded.image_token_id == 101
	assert cfg_loaded.image_break_token_id == 102
	assert cfg_loaded.vision_end_token_id == 103

	mut ve2 := new_vision_encoder(tmp_dir, manifest, vidx, 3072, 0)
	defer {
		ve2.close()
	}
	assert ve2.vcfg.is_pixtral
	assert ve2.vcfg.image_token_id == 101
	assert ve2.vcfg.image_break_token_id == 102
	assert ve2.vcfg.vision_end_token_id == 103
	assert ve2.vcfg.vision_start_token_id == 0
	assert ve2.vcfg.patch_size == 14
	assert ve2.vcfg.temporal_patch_size == 1
	assert ve2.vcfg.layernorm_eps == f32(1e-5)

	// Explicit vision_end_token_id takes precedence over image_end_token_id in config.json.
	cfg_both := '{
		"image_break_token_id": 202,
		"image_end_token_id": 203,
		"vision_end_token_id": 204
	}'
	os.write_file(os.join_path(tmp_dir, 'config.json'), cfg_both) or {
		assert false, 'write config.json (both) failed: ${err}'
	}
	cfg_loaded2 := load_vision_model_config(tmp_dir, 3072)
	assert cfg_loaded2.image_break_token_id == 202
	assert cfg_loaded2.vision_end_token_id == 204
}

fn test_vision_config_dimension_validation_guards() {
	img := DecodedImage{
		mime:     'image/raw-rgb'
		width:    32
		height:   32
		channels: 3
		rgb:      []u8{len: 32 * 32 * 3, init: u8(100)}
	}
	// build_vit_packed_layout rejects <= 0 patch_size, spatial_merge_size, num_heads.
	if _ := build_vit_packed_layout([img], VisionModelConfig{ patch_size: 0 }, .fp16) {
		assert false, 'expected error for patch_size=0'
	}
	if _ := build_vit_packed_layout([img], VisionModelConfig{ spatial_merge_size: 0 }, .fp16) {
		assert false, 'expected error for spatial_merge_size=0'
	}
	if _ := build_vit_packed_layout([img], VisionModelConfig{ num_heads: 0 }, .fp16) {
		assert false, 'expected error for num_heads=0'
	}
	// preprocess_qwen3_vl_image rejects <= 0 patch_size and spatial_merge_size.
	if _, _, _, _ := preprocess_qwen3_vl_image(img, VisionModelConfig{ patch_size: -1 }) {
		assert false, 'expected error for patch_size=-1'
	}
	if _, _, _, _ := preprocess_qwen3_vl_image(img, VisionModelConfig{ spatial_merge_size: 0 }) {
		assert false, 'expected error for spatial_merge_size=0'
	}
	// fast_pos_embed_interpolate and qwen2_position_embedding_grid_2d guard merge_size <= 0 and non-divisible grids.
	table := []f32{len: 16 * 8, init: f32(1.0)}
	zero_pos := fast_pos_embed_interpolate(table, 16, 8, 0, 1, 4, 4)
	for v in zero_pos {
		assert v == 0
	}
	nondiv_pos := fast_pos_embed_interpolate(table, 16, 8, 3, 1, 4, 4)
	for v in nondiv_pos {
		assert v == 0
	}
	zero_rope := qwen2_position_embedding_grid_2d(1, 4, 4, 72, 0, 10000.0)
	for v in zero_rope {
		assert v == 0.0
	}
	nondiv_rope := qwen2_position_embedding_grid_2d(1, 4, 4, 72, 3, 10000.0)
	for v in nondiv_rope {
		assert v == 0.0
	}

	// preprocessor_config.json ignores non-positive patch_size/temporal_patch_size/merge_size.
	tmp_dir := os.join_path(os.temp_dir(), 'es_pp_invalid_dims_${os.getpid()}')
	os.mkdir_all(tmp_dir) or { assert false, 'mkdir failed: ${err}' }
	defer {
		os.rmdir_all(tmp_dir) or {}
	}
	pp_json := '{"patch_size": 0, "temporal_patch_size": -2, "merge_size": 0}'
	os.write_file(os.join_path(tmp_dir, 'preprocessor_config.json'), pp_json) or {
		assert false, 'write preprocessor_config.json failed: ${err}'
	}
	cfg := load_vision_model_config(tmp_dir, 2048)
	assert cfg.patch_size == 16
	assert cfg.temporal_patch_size == 2
	assert cfg.spatial_merge_size == 2
}

fn test_vision_cache_key_includes_all_config_fields() {
	patches := [u16(0x3C00), 0x4000, 0x4200, 0x4400]
	mut bytes := []u8{cap: patches.len * 2}
	for w in patches {
		bytes << u8(w & 0xFF)
		bytes << u8((w >> 8) & 0xFF)
	}
	base := VisionModelConfig{
		patch_size:          16
		temporal_patch_size: 2
		spatial_merge_size:  2
		is_pixtral:          false
		image_mean:          [f32(0.5), f32(0.5), f32(0.5)]!
		image_std:           [f32(0.5), f32(0.5), f32(0.5)]!
	}
	h_base := vision_patch_f16_content_hash_with_config(4, 4, patches, base)
	assert h_base == vision_patch_content_hash_with_config(4, 4, bytes, base)

	mut c_mean := base
	c_mean.image_mean = [f32(0.48145466), f32(0.5), f32(0.5)]!
	assert vision_patch_f16_content_hash_with_config(4, 4, patches, c_mean) != h_base

	mut c_std := base
	c_std.image_std = [f32(0.5), f32(0.26130258), f32(0.5)]!
	assert vision_patch_f16_content_hash_with_config(4, 4, patches, c_std) != h_base

	mut c_ps := base
	c_ps.patch_size = 14
	assert vision_patch_f16_content_hash_with_config(4, 4, patches, c_ps) != h_base

	mut c_tp := base
	c_tp.temporal_patch_size = 1
	assert vision_patch_f16_content_hash_with_config(4, 4, patches, c_tp) != h_base

	mut c_sm := base
	c_sm.spatial_merge_size = 4
	assert vision_patch_f16_content_hash_with_config(4, 4, patches, c_sm) != h_base

	mut c_pix := base
	c_pix.is_pixtral = true
	assert vision_patch_f16_content_hash_with_config(4, 4, patches, c_pix) != h_base

	// -0.0 and +0.0 normalize to the same hash.
	mut c_neg0 := base
	c_neg0.image_mean = [f32(-0.0), f32(0.5), f32(0.5)]!
	mut c_pos0 := base
	c_pos0.image_mean = [f32(0.0), f32(0.5), f32(0.5)]!
	assert vision_patch_f16_content_hash_with_config(4, 4, patches, c_neg0) == vision_patch_f16_content_hash_with_config(4, 4, patches, c_pos0)
}

fn test_preprocessor_config_missing_longest_edge_preserves_cfg_max_pixels() {
	tmp_dir := os.join_path(os.temp_dir(), 'es_pp_le_default_${os.getpid()}')
	os.mkdir_all(tmp_dir) or { assert false, 'mkdir failed: ${err}' }
	defer {
		os.rmdir_all(tmp_dir) or {}
	}
	params_json := '{
		"vision_encoder": {
			"hidden_size": 2048,
			"intermediate_size": 6144,
			"num_hidden_layers": 30,
			"num_attention_heads": 16,
			"image_size": 896
		}
	}'
	pp_json := '{"size": {"shortest_edge": 3136}}'
	os.write_file(os.join_path(tmp_dir, 'params.json'), params_json) or {
		assert false, 'write params.json failed: ${err}'
	}
	os.write_file(os.join_path(tmp_dir, 'preprocessor_config.json'), pp_json) or {
		assert false, 'write preprocessor_config.json failed: ${err}'
	}
	cfg := load_vision_model_config(tmp_dir, 3072)
	assert cfg.min_pixels == 3136
	assert cfg.max_pixels == 896 * 896
	assert cfg.max_pixels < max_vision_pixels_cap
}

fn test_video_sequence_cache_hit_and_temporal_patch_size_one() {
	// 1. URL-list path checks video_sequence_hash BEFORE decoding image bytes.
	corrupt_png_0 := [u8(0x89), 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A, 0xDE, 0xAD, 0xBE, 0xEF]
	corrupt_png_1 := [u8(0x89), 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A, 0xCA, 0xFE, 0xBA, 0xBE]
	h0 := fnv1a_hash_bytes(corrupt_png_0)
	h1 := fnv1a_hash_bytes(corrupt_png_1)
	url0 := 'data:image/png;base64,' + base64.encode(corrupt_png_0)
	url1 := 'data:image/png;base64,' + base64.encode(corrupt_png_1)

	vcfg_tp2 := VisionModelConfig{
		temporal_patch_size: 2
		video_token_id:      248057
	}
	mut ve2 := VisionEncoder{
		vcfg:  vcfg_tp2
		cache: new_multimodal_cache(ImagePatchConfig{
			enabled:         true
			sysmem_cache_mb: 16
		})
	}
	id2 := vision_cache_identity_digest(ve2.model_dir, '', vcfg_tp2)
	pair_hash_tp2 := mix_vision_identity_u64(video_pair_hash(h0, h1), u64(0x5649445041495231), id2)
	seq_hash_tp2 := mix_vision_identity_u64(video_sequence_hash([pair_hash_tp2], f32(2.0)),
		u64(0x5649445345513131), id2)
	expected_vid := EncodedVideoTokens{
		frames:         [
			EncodedImageTokens{
				embeds_f16:  [u16(0x3C00), 0x3C00]
				num_tokens:  1
				hidden_size: 2
				grid_t:      1
				grid_h:      2
				grid_w:      2
				img_hash:    pair_hash_tp2
			},
		]
		timestamps_sec: [f32(0.0)]
		total_tokens:   1
		video_token_id: 248057
		timestamp_tags: ['<0.0 s>']
	}
	ve2.cache.insert_video_embeds(seq_hash_tp2, expected_vid)
	got_vid := ve2.encode_video_frames_gpu([url0, url1], 2.0) or {
		assert false, 'expected video_sequence_hash hit before decode: ${err}'
		return
	}
	assert got_vid.total_tokens == 1
	assert got_vid.frames.len == 1
	assert got_vid.frames[0].embeds_f16 == [u16(0x3C00), 0x3C00]

	// 2. temporal_patch_size == 1 preserves every frame and does not pair/drop adjacent frames.
	corrupt_png_2 := [u8(0x89), 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A, 0x11, 0x22, 0x33, 0x44]
	h2 := fnv1a_hash_bytes(corrupt_png_2)
	url2 := 'data:image/png;base64,' + base64.encode(corrupt_png_2)
	vcfg_tp1 := VisionModelConfig{
		patch_size:          16
		temporal_patch_size: 1
		spatial_merge_size:  2
		min_pixels:          1024
		max_pixels:          1048576
		video_token_id:      248057
	}
	mut ve1 := VisionEncoder{
		vcfg:  vcfg_tp1
		cache: new_multimodal_cache(ImagePatchConfig{
			enabled:         true
			sysmem_cache_mb: 16
		})
	}
	id1 := vision_cache_identity_digest(ve1.model_dir, '', vcfg_tp1)
	key0 := mix_vision_identity_u64(h0, u64(0x5649445041495231), id1)
	key1 := mix_vision_identity_u64(h1, u64(0x5649445041495231), id1)
	key2 := mix_vision_identity_u64(h2, u64(0x5649445041495231), id1)
	for i, h in [key0, key1, key2] {
		ve1.cache.insert_embeds(h, EncodedImageTokens{
			embeds_f16:  [u16(0x3C00 + i)]
			num_tokens:  1
			hidden_size: 1
			grid_t:      1
			grid_h:      2
			grid_w:      2
			img_hash:    h
		})
	}
	vid1 := ve1.encode_video_frames_gpu([url0, url1, url2], 2.0) or {
		assert false, 'encode_video_frames_gpu tp=1 failed: ${err}'
		return
	}
	assert vid1.frames.len == 3
	assert vid1.total_tokens == 3
	assert vid1.timestamp_tags == ['<0.0 s>', '<0.5 s>', '<1.0 s>']
	assert vid1.frames[0].img_hash == key0
	assert vid1.frames[1].img_hash == key1
	assert vid1.frames[2].img_hash == key2
	assert vid1.frames[0].img_hash != mix_vision_identity_u64(video_pair_hash(h0, h0),
		u64(0x5649445041495231), id1)
	// mix_vision_identity_u64 must avalanche strongly on single-bit flips and never return 0.
	m_a := mix_vision_identity_u64(u64(0x1000), u64(0x5649445041495231), 'id_a')
	m_b := mix_vision_identity_u64(u64(0x1001), u64(0x5649445041495231), 'id_a')
	m_c := mix_vision_identity_u64(u64(0x1000), u64(0x5649445041495232), 'id_a')
	m_d := mix_vision_identity_u64(u64(0x1000), u64(0x5649445041495231), 'id_b')
	assert m_a != 0 && m_b != 0 && m_c != 0 && m_d != 0
	assert m_a != m_b && m_a != m_c && m_a != m_d
	mut diff_bits := 0
	mut x := m_a ^ m_b
	for x != 0 {
		diff_bits += int(x & 1)
		x >>= 1
	}
	assert diff_bits >= 16, 'expected strong splitmix64 avalanche, got ${diff_bits} differing bits'

	// 3. preprocess_qwen3_vl_frame_pair_strict with tp=1 emits grid_t=2 for distinct frames (never drops img_b).
	img_w := DecodedImage{
		mime:     'image/raw-rgb'
		width:    32
		height:   32
		channels: 3
		rgb:      []u8{len: 32 * 32 * 3, init: u8(255)}
	}
	img_k := DecodedImage{
		mime:     'image/raw-rgb'
		width:    32
		height:   32
		channels: 3
		rgb:      []u8{len: 32 * 32 * 3, init: u8(0)}
	}
	pair_tp1, gt1, gh1, gw1 := preprocess_qwen3_vl_frame_pair_strict(img_w, img_k, vcfg_tp1) or {
		assert false, 'preprocess_qwen3_vl_frame_pair_strict(distinct) failed: ${err}'
		return
	}
	assert gt1 == 2 && gh1 == 2 && gw1 == 2
	frame_elems := gh1 * gw1 * 3 * 16 * 16
	assert pair_tp1.len == 2 * frame_elems
	assert math.abs(f16_bits_to_f32(pair_tp1[0]) - 1.0) < 1e-3
	assert math.abs(f16_bits_to_f32(pair_tp1[frame_elems]) - (-1.0)) < 1e-3

	_, gt_same, _, _ := preprocess_qwen3_vl_frame_pair_strict(img_w, img_w, vcfg_tp1) or {
		assert false, 'preprocess_qwen3_vl_frame_pair_strict(same) failed: ${err}'
		return
	}
	assert gt_same == 1
}
