// Unit tests for universal single-file .safetensors checkpoint loading:
// architecture auto-detection across all 8 diffusion families (dense and EXL3),
// namespace partitioning (backbone, CLIP-L/CLIP-G, VAE), incomplete EXL3 triplet
// default-DENY, quantizable-vs-retained classification, and DiffusionEngine
// single-file hot-swap discovery with shared-component reuse.
module engine

import encoding.binary
import os
import diffusion.core
import diffusion.cpu_arch

struct SyntheticTensorSpec {
	name  string
	dtype string
	shape []i64
}

fn sf_dtype_bytes(dtype string) u64 {
	return match dtype {
		'F32', 'I32', 'U32' { u64(4) }
		'F16', 'BF16', 'I16', 'U16' { u64(2) }
		'F64', 'I64', 'U64' { u64(8) }
		'F8_E4M3', 'F8_E5M2', 'U8', 'I8', 'BOOL' { u64(1) }
		else { u64(2) }
	}
}

fn write_synthetic_safetensors(path string, tensors []SyntheticTensorSpec, meta map[string]string) {
	parent := os.dir(path)
	os.mkdir_all(parent) or { panic(err) }
	mut parts := []string{}
	if meta.len > 0 {
		mut mparts := []string{}
		for k, v in meta {
			mparts << '"${k}":"${v}"'
		}
		parts << '"__metadata__":{${mparts.join(',')}}'
	}
	mut offset := u64(0)
	for t in tensors {
		mut elems := u64(1)
		mut dims := []string{cap: t.shape.len}
		for d in t.shape {
			elems *= u64(d)
			dims << d.str()
		}
		nbytes := elems * sf_dtype_bytes(t.dtype)
		end := offset + nbytes
		parts << '"${t.name}":{"dtype":"${t.dtype}","shape":[${dims.join(',')}],"data_offsets":[${offset},${end}]}'
		offset = end
	}
	header_json := '{${parts.join(',')}}'
	hdr_bytes := header_json.bytes()
	mut out := []u8{len: 8 + hdr_bytes.len + int(offset), init: u8(0)}
	mut len_buf := []u8{len: 8}
	binary.little_endian_put_u64(mut len_buf, u64(hdr_bytes.len))
	for i := 0; i < 8; i++ {
		out[i] = len_buf[i]
	}
	for i := 0; i < hdr_bytes.len; i++ {
		out[8 + i] = hdr_bytes[i]
	}
	os.write_file_array(path, out) or { panic(err) }
}

fn sf_temp_dir(tag string) string {
	d := os.join_path(os.temp_dir(), 'esv_sf_loader_${tag}_${os.getpid()}')
	os.rmdir_all(d) or {}
	os.mkdir_all(d) or { panic(err) }
	return d
}

fn sd15_fixture_tensors(extra_dim i64) []SyntheticTensorSpec {
	return [
		SyntheticTensorSpec{
			name:  'model.diffusion_model.input_blocks.1.1.transformer_blocks.0.attn2.to_k.weight'
			dtype: 'F16'
			shape: [i64(4), 768]
		},
		SyntheticTensorSpec{
			name:  'model.diffusion_model.input_blocks.0.0.weight'
			dtype: 'F16'
			shape: [extra_dim, 4, 3, 3]
		},
		SyntheticTensorSpec{
			name:  'cond_stage_model.transformer.text_model.encoder.layers.0.self_attn.q_proj.weight'
			dtype: 'F16'
			shape: [i64(4), 4]
		},
		SyntheticTensorSpec{
			name:  'cond_stage_model.transformer.text_model.embeddings.token_embedding.weight'
			dtype: 'F16'
			shape: [i64(4), 4]
		},
		SyntheticTensorSpec{
			name:  'first_stage_model.encoder.conv_out.weight'
			dtype: 'F16'
			shape: [i64(8), 4, 3, 3]
		},
		SyntheticTensorSpec{
			name:  'first_stage_model.post_quant_conv.weight'
			dtype: 'F16'
			shape: [i64(4), 4, 1, 1]
		},
	]
}

fn sdxl_fixture_tensors(extra_dim i64) []SyntheticTensorSpec {
	return [
		SyntheticTensorSpec{
			name:  'model.diffusion_model.input_blocks.4.1.transformer_blocks.0.attn2.to_k.weight'
			dtype: 'BF16'
			shape: [i64(4), 2048]
		},
		SyntheticTensorSpec{
			name:  'model.diffusion_model.label_emb.0.0.weight'
			dtype: 'BF16'
			shape: [extra_dim, 4]
		},
		SyntheticTensorSpec{
			name:  'conditioner.embedders.0.transformer.text_model.encoder.layers.0.self_attn.q_proj.weight'
			dtype: 'BF16'
			shape: [i64(4), 4]
		},
		SyntheticTensorSpec{
			name:  'conditioner.embedders.1.model.transformer.resblocks.0.attn.out_proj.weight'
			dtype: 'BF16'
			shape: [i64(4), 4]
		},
		SyntheticTensorSpec{
			name:  'first_stage_model.quant_conv.weight'
			dtype: 'BF16'
			shape: [i64(8), 8, 1, 1]
		},
	]
}

fn test_single_file_detect_all_8_arches_and_exl3() {
	root := sf_temp_dir('detect8')
	defer {
		os.rmdir_all(root) or {}
	}

	sd15_path := os.join_path(root, 'sd15.safetensors')
	write_synthetic_safetensors(sd15_path, sd15_fixture_tensors(4), map[string]string{})
	sd15_hdr := core.read_safetensors_header(sd15_path)!
	assert core.detect_single_file_arch(&sd15_hdr)! == .sd15
	assert core.detect_single_file_arch_from_path(sd15_path)! == .sd15
	assert detect_diffusion_arch(sd15_path)! == .sd15

	sdxl_path := os.join_path(root, 'sdxl.safetensors')
	write_synthetic_safetensors(sdxl_path, sdxl_fixture_tensors(4), map[string]string{})
	assert detect_diffusion_arch(sdxl_path)! == .sdxl

	flux1_path := os.join_path(root, 'flux1.safetensors')
	write_synthetic_safetensors(flux1_path, [
		SyntheticTensorSpec{
			name:  'double_blocks.0.img_attn.qkv.weight'
			dtype: 'F8_E4M3'
			shape: [i64(4), 4]
		},
		SyntheticTensorSpec{
			name:  'single_blocks.0.linear1.weight'
			dtype: 'F8_E4M3'
			shape: [i64(4), 4]
		},
		SyntheticTensorSpec{
			name:  'vae.quant_conv.weight'
			dtype: 'BF16'
			shape: [i64(32), 32, 1, 1]
		},
	], map[string]string{})
	part_f1 := core.partition_single_file_safetensors(flux1_path)!
	assert part_f1.arch == .flux1
	assert !part_f1.is_exl3
	assert part_f1.precision == 'fp8'
	assert part_f1.vae_channels == 16

	flux2_path := os.join_path(root, 'flux2.safetensors')
	write_synthetic_safetensors(flux2_path, [
		SyntheticTensorSpec{
			name:  'double_blocks.0.img_attn.qkv.weight'
			dtype: 'BF16'
			shape: [i64(4), 4]
		},
		SyntheticTensorSpec{
			name:  'double_stream_modulation_img.lin.weight'
			dtype: 'BF16'
			shape: [i64(4), 4]
		},
	], map[string]string{})
	assert detect_diffusion_arch(flux2_path)! == .flux2

	flux3_path := os.join_path(root, 'flux3_klein_5bit.safetensors')
	write_synthetic_safetensors(flux3_path, [
		SyntheticTensorSpec{
			name:  'transformer.mode_blocks.image.0.attn.to_q.trellis'
			dtype: 'I16'
			shape: [i64(2), 2, 80]
		},
		SyntheticTensorSpec{
			name:  'transformer.mode_blocks.image.0.attn.to_q.suh'
			dtype: 'F16'
			shape: [i64(32)]
		},
		SyntheticTensorSpec{
			name:  'transformer.mode_blocks.image.0.attn.to_q.svh'
			dtype: 'F16'
			shape: [i64(32)]
		},
		SyntheticTensorSpec{
			name:  'transformer.single_transformer_blocks.0.ff.linear_in.trellis'
			dtype: 'I16'
			shape: [i64(2), 2, 80]
		},
		SyntheticTensorSpec{
			name:  'transformer.single_transformer_blocks.0.ff.linear_in.suh'
			dtype: 'F16'
			shape: [i64(32)]
		},
		SyntheticTensorSpec{
			name:  'transformer.single_transformer_blocks.0.ff.linear_in.svh'
			dtype: 'F16'
			shape: [i64(32)]
		},
		SyntheticTensorSpec{
			name:  'transformer.cond_in.weight'
			dtype: 'BF16'
			shape: [i64(4), 128]
		},
	], map[string]string{})
	part_f3 := core.partition_single_file_safetensors(flux3_path)!
	assert part_f3.arch == .flux3_klein
	assert part_f3.is_exl3
	assert part_f3.precision == 'exl3'
	assert part_f3.backbone_exl3.len == 2
	assert part_f3.backbone_exl3[0].bits_per_weight == 5
	assert part_f3.backbone_exl3[0].codebook_id == core.exl3_codebook_id(false, false)
	assert part_f3.backbone_dense == ['transformer.cond_in.weight']
	assert part_f3.total_trellis_bytes > 0

	sd35_path := os.join_path(root, 'sd35.safetensors')
	write_synthetic_safetensors(sd35_path, [
		SyntheticTensorSpec{
			name:  'model.diffusion_model.joint_blocks.0.x_block.attn.qkv.weight'
			dtype: 'BF16'
			shape: [i64(4), 4]
		},
	], map[string]string{})
	assert detect_diffusion_arch(sd35_path)! == .sd35

	q21_path := os.join_path(root, 'qwen21.safetensors')
	write_synthetic_safetensors(q21_path, [
		SyntheticTensorSpec{
			name:  'transformer.transformer_blocks.0.img_mod.1.weight'
			dtype: 'BF16'
			shape: [i64(4), 4]
		},
		SyntheticTensorSpec{
			name:  'transformer.img_in.weight'
			dtype: 'BF16'
			shape: [i64(4), 64]
		},
		SyntheticTensorSpec{
			name:  'vae.post_quant_conv.weight'
			dtype: 'BF16'
			shape: [i64(64), 64, 1, 1]
		},
	], map[string]string{})
	part_q21 := core.partition_single_file_safetensors(q21_path)!
	assert part_q21.arch == .qwen_image_21
	assert part_q21.vae_channels == 64

	qv1_path := os.join_path(root, 'qwenv1.safetensors')
	write_synthetic_safetensors(qv1_path, [
		SyntheticTensorSpec{
			name:  'transformer.transformer_blocks.40.txt_mlp.net.0.proj.weight'
			dtype: 'BF16'
			shape: [i64(4), 4]
		},
		SyntheticTensorSpec{
			name:  'vae.post_quant_conv.weight'
			dtype: 'BF16'
			shape: [i64(16), 16, 1, 1]
		},
	], map[string]string{})
	assert detect_diffusion_arch(qv1_path)! == .qwen_image_v1
}

fn test_single_file_partition_and_incomplete_triplet_deny() {
	root := sf_temp_dir('part')
	defer {
		os.rmdir_all(root) or {}
	}
	sdxl_path := os.join_path(root, 'sdxl_bundled.safetensors')
	mut tensors := sdxl_fixture_tensors(4)
	tensors << SyntheticTensorSpec{
		name:  'model.diffusion_model.input_blocks.4.1.transformer_blocks.0.attn1.to_q.trellis'
		dtype: 'I16'
		shape: [i64(2), 2, 80]
	}
	tensors << SyntheticTensorSpec{
		name:  'model.diffusion_model.input_blocks.4.1.transformer_blocks.0.attn1.to_q.suh'
		dtype: 'F16'
		shape: [i64(32)]
	}
	tensors << SyntheticTensorSpec{
		name:  'model.diffusion_model.input_blocks.4.1.transformer_blocks.0.attn1.to_q.svh'
		dtype: 'F16'
		shape: [i64(32)]
	}
	tensors << SyntheticTensorSpec{
		name:  'model.diffusion_model.input_blocks.4.1.transformer_blocks.0.attn1.to_q.mcg'
		dtype: 'I8'
		shape: [i64(1)]
	}
	tensors << SyntheticTensorSpec{
		name:  'conditioner.embedders.0.transformer.text_model.encoder.layers.0.mlp.fc1.trellis'
		dtype: 'I16'
		shape: [i64(2), 2, 80]
	}
	tensors << SyntheticTensorSpec{
		name:  'conditioner.embedders.0.transformer.text_model.encoder.layers.0.mlp.fc1.suh'
		dtype: 'F16'
		shape: [i64(32)]
	}
	tensors << SyntheticTensorSpec{
		name:  'conditioner.embedders.0.transformer.text_model.encoder.layers.0.mlp.fc1.svh'
		dtype: 'F16'
		shape: [i64(32)]
	}
	tensors << SyntheticTensorSpec{
		name:  'custom_meta_tensor'
		dtype: 'F32'
		shape: [i64(2)]
	}
	write_synthetic_safetensors(sdxl_path, tensors, map[string]string{})
	part := core.partition_single_file_safetensors(sdxl_path)!
	assert part.arch == .sdxl
	assert part.is_exl3
	assert part.backbone_exl3.len == 1
	assert part.backbone_exl3[0].codebook_id == core.exl3_codebook_id(true, false)
	assert part.text_encoder_exl3.len == 1
	assert part.text_encoder_clip_l_keys.len == 2
	assert part.text_encoder_clip_g_keys.len == 1
	assert part.vae_keys.len == 1
	assert part.vae_channels == 4
	assert part.other_keys == ['custom_meta_tensor']

	// Default-DENY on incomplete EXL3 triplet (missing .svh)
	bad_path := os.join_path(root, 'bad_exl3.safetensors')
	write_synthetic_safetensors(bad_path, [
		SyntheticTensorSpec{
			name:  'model.diffusion_model.input_blocks.1.1.transformer_blocks.0.attn2.to_k.trellis'
			dtype: 'I16'
			shape: [i64(2), 2, 80]
		},
		SyntheticTensorSpec{
			name:  'model.diffusion_model.input_blocks.1.1.transformer_blocks.0.attn2.to_k.suh'
			dtype: 'F16'
			shape: [i64(32)]
		},
	], map[string]string{})
	if _ := core.partition_single_file_safetensors(bad_path) {
		assert false, 'incomplete EXL3 triplet must fail default-DENY'
	}

	// Default-DENY on EXL3-quantized VAE tensor
	bad_vae_path := os.join_path(root, 'bad_vae_exl3.safetensors')
	write_synthetic_safetensors(bad_vae_path, [
		SyntheticTensorSpec{
			name:  'model.diffusion_model.joint_blocks.0.x_block.attn.qkv.weight'
			dtype: 'BF16'
			shape: [i64(4), 4]
		},
		SyntheticTensorSpec{
			name:  'first_stage_model.decoder.conv_out.trellis'
			dtype: 'I16'
			shape: [i64(2), 2, 80]
		},
		SyntheticTensorSpec{
			name:  'first_stage_model.decoder.conv_out.suh'
			dtype: 'F16'
			shape: [i64(32)]
		},
		SyntheticTensorSpec{
			name:  'first_stage_model.decoder.conv_out.svh'
			dtype: 'F16'
			shape: [i64(32)]
		},
	], map[string]string{})
	if _ := core.partition_single_file_safetensors(bad_vae_path) {
		assert false, 'EXL3-quantized VAE tensor must fail default-DENY'
	}
}

fn test_exl3_quantizable_layer_keys_all_8_arches() {
	// SD1.5
	q_sd15, r_sd15 := core.exl3_quantizable_layer_keys(.sd15, [
		'model.diffusion_model.input_blocks.1.1.transformer_blocks.0.attn1.to_q.weight',
		'model.diffusion_model.input_blocks.1.1.transformer_blocks.0.attn2.to_k.bias',
		'model.diffusion_model.input_blocks.0.0.weight',
		'model.diffusion_model.time_embed.0.weight',
		'cond_stage_model.transformer.text_model.embeddings.token_embedding.weight',
		'cond_stage_model.transformer.text_model.encoder.layers.0.self_attn.q_proj.weight',
		'first_stage_model.decoder.conv_out.weight',
	])
	assert q_sd15.len == 2
	assert r_sd15.len == 5

	// SDXL
	q_sdxl, r_sdxl := core.exl3_quantizable_layer_keys(.sdxl, [
		'model.diffusion_model.input_blocks.4.1.transformer_blocks.0.ff.net.0.proj.weight',
		'model.diffusion_model.label_emb.0.0.weight',
		'conditioner.embedders.0.transformer.text_model.encoder.layers.0.mlp.fc1.weight',
		'first_stage_model.quant_conv.weight',
	])
	assert q_sdxl.len == 2
	assert r_sdxl.len == 2

	// FLUX.1 & FLUX.2
	flux_keys := [
		'double_blocks.0.img_attn.qkv.weight',
		'double_blocks.0.img_mod.lin.weight',
		'single_blocks.0.linear1.weight',
		'single_blocks.0.norm.q_norm.weight',
		'img_in.weight',
	]
	q_f1, r_f1 := core.exl3_quantizable_layer_keys(.flux1, flux_keys)
	q_f2, r_f2 := core.exl3_quantizable_layer_keys(.flux2, flux_keys)
	assert q_f1.len == 2 && r_f1.len == 3
	assert q_f2.len == 2 && r_f2.len == 3

	// FLUX.3 Klein exact parity with flux3_klein_expected_exl3_keys
	f3_cfg := cpu_arch.flux3_klein_default_config()
	f3_expected := cpu_arch.flux3_klein_expected_exl3_keys(&f3_cfg)
	mut f3_input := []string{cap: f3_expected.len + 2}
	for k in f3_expected {
		f3_input << '${k}.weight'
	}
	f3_input << 'final_mod.weight'
	f3_input << 'cond_in.weight'
	q_f3, r_f3 := core.exl3_quantizable_layer_keys(.flux3_klein, f3_input)
	assert q_f3.len == f3_expected.len, 'expected ${f3_expected.len} quantizable flux3_klein layers, got ${q_f3.len}'
	assert r_f3.len == 2

	// SD3.5
	q_s35, r_s35 := core.exl3_quantizable_layer_keys(.sd35, [
		'joint_blocks.0.x_block.attn.qkv.weight',
		'joint_blocks.0.x_block.mlp.fc1.weight',
		'joint_blocks.0.x_block.adaLN_modulation.1.weight',
		'y_embedder.mlp.0.weight',
	])
	assert q_s35.len == 2 && r_s35.len == 2

	// Qwen-Image 2.1 & v1
	qwen_keys := [
		'blocks.0.to_q.weight',
		'blocks.0.mlp_gate.weight',
		'blocks.0.norm_q.weight',
		'modulation.weight',
		'img_in.weight',
		'transformer_blocks.0.img_mlp.net.0.proj.weight',
		'transformer_blocks.0.img_mod.1.weight',
	]
	q_q21, r_q21 := core.exl3_quantizable_layer_keys(.qwen_image_21, qwen_keys)
	q_qv1, r_qv1 := core.exl3_quantizable_layer_keys(.qwen_image_v1, qwen_keys)
	assert q_q21.len == 3 && r_q21.len == 4
	assert q_qv1.len == 3 && r_qv1.len == 4
}

fn test_engine_single_file_discovery_and_hotswap_reuse() {
	root := sf_temp_dir('engine_sf')
	defer {
		os.rmdir_all(root) or {}
	}
	models_dir := os.join_path(root, 'models')
	write_synthetic_safetensors(os.join_path(models_dir, 'sd15_a.safetensors'),
		sd15_fixture_tensors(4), map[string]string{})
	write_synthetic_safetensors(os.join_path(models_dir, 'sd15_b.safetensors'),
		sd15_fixture_tensors(8), map[string]string{})
	write_synthetic_safetensors(os.join_path(models_dir, 'sdxl_a.safetensors'),
		sdxl_fixture_tensors(4), map[string]string{})

	mut eng := new_diffusion_engine(DiffusionEngineConfig{
		models_dir:        models_dir
		vram_budget_bytes: 1024 * 1024
	})
	rep := eng.refresh_assets()!
	assert rep.models_count == 3
	assert rep.errors.len == 0

	st1 := eng.load_model('sd15_a.safetensors')!
	assert st1.loaded && st1.arch == 'sd15'
	assert st1.loaded_components == 3 && st1.reused_components == 0

	// Hot-swap between two SD1.5 single-file checkpoints: CLIP-L + VAE reused!
	st2 := eng.load_model('sd15_b.safetensors')!
	assert st2.loaded && st2.arch == 'sd15'
	assert st2.reused_components == 2, 'expected shared TE+VAE reused, got ${st2.reused_components}'
	assert st2.loaded_components == 1, 'expected only backbone loaded, got ${st2.loaded_components}'
	assert st2.evicted_components == 1, 'expected old backbone evicted, got ${st2.evicted_components}'

	// Swap to SDXL single-file checkpoint: new TE+VAE+backbone loaded!
	st3 := eng.load_model('sdxl_a.safetensors')!
	assert st3.loaded && st3.arch == 'sdxl'
	assert st3.loaded_components == 3 && st3.reused_components == 0

	// Unmaterialized single-file weights must fail explicitly on generate.
	if _ := eng.generate(&core.ImageGenRequest{
		model:  'sdxl_a.safetensors'
		prompt: 'test'
	}) {
		assert false, 'unmaterialized single-file generate must fail explicitly'
	}

	// Distinguish 32-ch Flux.2/Flux.3 VAE from 64-ch Qwen-Image 2.1 VAE and expose exl3_uncalibrated_fallback.
	f3_vae_path := os.join_path(root, 'flux3_vae32.safetensors')
	write_synthetic_safetensors(f3_vae_path, [
		SyntheticTensorSpec{
			name:  'transformer.mode_blocks.image.0.attn.to_q.weight'
			dtype: 'BF16'
			shape: [i64(4), 4]
		},
		SyntheticTensorSpec{
			name:  'vae.encoder.conv_out.weight'
			dtype: 'BF16'
			shape: [i64(64), 4, 3, 3]
		},
		SyntheticTensorSpec{
			name:  'vae.decoder.conv_in.weight'
			dtype: 'BF16'
			shape: [i64(4), 32, 3, 3]
		},
	], {
		'exl3_uncalibrated_fallback': 'true'
	})
	part_f3v := core.partition_single_file_safetensors(f3_vae_path)!
	assert part_f3v.vae_channels == 32
	assert part_f3v.exl3_uncalibrated_fallback

	q21_vae_path := os.join_path(root, 'qwen21_vae64.safetensors')
	write_synthetic_safetensors(q21_vae_path, [
		SyntheticTensorSpec{
			name:  'transformer.transformer_blocks.0.img_mod.1.weight'
			dtype: 'BF16'
			shape: [i64(4), 4]
		},
		SyntheticTensorSpec{
			name:  'vae.post_quant_conv.weight'
			dtype: 'BF16'
			shape: [i64(64), 64, 1, 1]
		},
	], map[string]string{})
	part_q21v := core.partition_single_file_safetensors(q21_vae_path)!
	assert part_q21v.vae_channels == 64
	assert !part_q21v.exl3_uncalibrated_fallback

	// Explicit call to wire_model_runtime_backend must fail-fast with honest error.
	if _ := wire_model_runtime_backend(mut eng, 'sdxl_a.safetensors', .sdxl, os.join_path(models_dir,
		'sdxl_a.safetensors')) {
		assert false, 'unmaterialized wire_model_runtime_backend must fail explicitly'
	}
}
