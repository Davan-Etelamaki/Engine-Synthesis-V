// Scope: Header-based LoRA arch classification and upfront arch/dim compatibility validation.
// Targets: classify_lora_arch, validate_lora_arch_and_dims, mislabeled metadata immunity.
// Invariants: metadata tags never override tensor key/shape classification; mismatches fail fast.
module diffusion

import encoding.binary
import os

struct ArchTestTensorSpec {
	name  string
	dtype string
	shape []i64
}

fn make_lora_arch_tmp_dir(tag string) string {
	dir := os.join_path(os.temp_dir(), 'es_diff_lora_arch_${tag}_${os.getpid()}')
	os.rmdir_all(dir) or {}
	os.mkdir_all(dir) or { panic(err) }
	return dir
}

fn write_arch_test_safetensors(path string, metadata map[string]string, tensors []ArchTestTensorSpec) {
	mut meta_parts := []string{}
	for k, v in metadata {
		meta_parts << '"${k}":"${v}"'
	}
	mut entries := []string{}
	if meta_parts.len > 0 {
		entries << '"__metadata__":{${meta_parts.join(',')}}'
	}
	mut off := u64(0)
	for t in tensors {
		elem_bytes := match t.dtype {
			'F32', 'I32', 'U32' { u64(4) }
			'F16', 'BF16', 'I16', 'U16' { u64(2) }
			else { u64(1) }
		}
		mut count := u64(1)
		mut shape_parts := []string{}
		for d in t.shape {
			count *= u64(d)
			shape_parts << '${d}'
		}
		nbytes := count * elem_bytes
		start := off
		end := off + nbytes
		off = end
		entries << '"${t.name}":{"dtype":"${t.dtype}","shape":[${shape_parts.join(',')}],"data_offsets":[${start},${end}]}'
	}
	hdr_json := '{${entries.join(',')}}'
	hdr_bytes := hdr_json.bytes()
	mut buf := []u8{len: 8 + hdr_bytes.len + int(off)}
	binary.little_endian_put_u64(mut buf[0..8], u64(hdr_bytes.len))
	copy(mut buf[8..8 + hdr_bytes.len], hdr_bytes)
	os.write_file_array(path, buf) or { panic(err) }
}

fn test_classify_lora_arch_header_ignores_mislabeled_metadata() {
	dir := make_lora_arch_tmp_dir('cls')
	defer {
		os.rmdir_all(dir) or {}
	}

	// Mislabeled Flux.1 LoRA claiming ss_base_model_version=sd_1.5.
	flux_mislabeled := os.join_path(dir, 'flux_mislabeled.safetensors')
	write_arch_test_safetensors(flux_mislabeled, {
		'ss_base_model_version':  'sd_1.5'
		'modelspec.architecture': 'sd15'
	}, [
		ArchTestTensorSpec{
			name:  'transformer.single_transformer_blocks.0.attn.to_k.lora_A.weight'
			dtype: 'BF16'
			shape: [i64(16), i64(3072)]
		},
		ArchTestTensorSpec{
			name:  'transformer.single_transformer_blocks.0.attn.to_k.lora_B.weight'
			dtype: 'BF16'
			shape: [i64(3072), i64(16)]
		},
	])
	assert classify_lora_arch(flux_mislabeled) == 'flux1'

	// Flux.1 double_blocks marker with img_mlp must stay flux1 (not qwen_image_21).
	flux_dbl := os.join_path(dir, 'flux_double.safetensors')
	write_arch_test_safetensors(flux_dbl, map[string]string{}, [
		ArchTestTensorSpec{
			name:  'transformer.double_blocks.0.img_mlp.0.lora_A.weight'
			dtype: 'BF16'
			shape: [i64(16), i64(3072)]
		},
		ArchTestTensorSpec{
			name:  'transformer.double_blocks.0.img_mlp.0.lora_B.weight'
			dtype: 'BF16'
			shape: [i64(3072), i64(16)]
		},
	])
	assert classify_lora_arch(flux_dbl) == 'flux1'

	// Flux Klein marker.
	klein_p := os.join_path(dir, 'klein.safetensors')
	write_arch_test_safetensors(klein_p, map[string]string{}, [
		ArchTestTensorSpec{
			name:  'diffusion_model.flux2_klein.blocks.0.attn.qkv.lora_A.weight'
			dtype: 'BF16'
			shape: [i64(8), i64(3072)]
		},
		ArchTestTensorSpec{
			name:  'diffusion_model.flux2_klein.blocks.0.attn.qkv.lora_B.weight'
			dtype: 'BF16'
			shape: [i64(3072), i64(8)]
		},
	])
	assert classify_lora_arch(klein_p) == 'flux3_klein'

	// Qwen-Image 2.1 keys (img_mlp / txt_mlp / 4096) with misleading metadata.
	qwen_p := os.join_path(dir, 'qwen.safetensors')
	write_arch_test_safetensors(qwen_p, {
		'ss_base_model_version': 'flux'
	}, [
		ArchTestTensorSpec{
			name:  'transformer.transformer_blocks.0.img_mlp.net.0.proj.lora_A.weight'
			dtype: 'BF16'
			shape: [i64(16), i64(3072)]
		},
		ArchTestTensorSpec{
			name:  'transformer.transformer_blocks.0.txt_mlp.net.0.proj.lora_B.weight'
			dtype: 'BF16'
			shape: [i64(4096), i64(16)]
		},
	])
	assert classify_lora_arch(qwen_p) == 'qwen_image_21'

	// SDXL keys (lora_te2_ / down_blocks_2 / 2048 context dim).
	sdxl_p := os.join_path(dir, 'sdxl.safetensors')
	write_arch_test_safetensors(sdxl_p, map[string]string{}, [
		ArchTestTensorSpec{
			name:  'lora_te2_text_model_encoder_layers_0_self_attn_q_proj.lora_down.weight'
			dtype: 'BF16'
			shape: [i64(8), i64(1280)]
		},
		ArchTestTensorSpec{
			name:  'lora_unet_down_blocks_2_attentions_0_transformer_blocks_0_attn2_to_k.lora_down.weight'
			dtype: 'BF16'
			shape: [i64(8), i64(2048)]
		},
	])
	assert classify_lora_arch(sdxl_p) == 'sdxl'

	// SD1.5 keys (lora_te_ with 768 + up_blocks_3).
	sd15_p := os.join_path(dir, 'sd15.safetensors')
	write_arch_test_safetensors(sd15_p, map[string]string{}, [
		ArchTestTensorSpec{
			name:  'lora_te_text_model_encoder_layers_0_self_attn_q_proj.lora_down.weight'
			dtype: 'BF16'
			shape: [i64(8), i64(768)]
		},
		ArchTestTensorSpec{
			name:  'lora_unet_up_blocks_3_attentions_0_transformer_blocks_0_attn2_to_k.lora_down.weight'
			dtype: 'BF16'
			shape: [i64(8), i64(768)]
		},
	])
	assert classify_lora_arch(sd15_p) == 'sd15'

	// SD1.5 LoRA containing BOTH up_blocks_2 and up_blocks_3 must classify as sd15 (not sdxl).
	sd15_both_blocks := os.join_path(dir, 'sd15_both_blocks.safetensors')
	write_arch_test_safetensors(sd15_both_blocks, map[string]string{}, [
		ArchTestTensorSpec{
			name:  'lora_unet_up_blocks_2_attentions_0_transformer_blocks_0_attn1_to_q.lora_down.weight'
			dtype: 'BF16'
			shape: [i64(8), i64(640)]
		},
		ArchTestTensorSpec{
			name:  'lora_unet_up_blocks_3_attentions_0_transformer_blocks_0_attn1_to_q.lora_down.weight'
			dtype: 'BF16'
			shape: [i64(8), i64(320)]
		},
	])
	assert classify_lora_arch(sd15_both_blocks) == 'sd15'

	// SD1.5 LoRA with lora_te_ dim 768 and up_blocks_2 (no up_blocks_3) must classify as sd15.
	sd15_te_up2 := os.join_path(dir, 'sd15_te_up2.safetensors')
	write_arch_test_safetensors(sd15_te_up2, map[string]string{}, [
		ArchTestTensorSpec{
			name:  'lora_te_text_model_encoder_layers_0_self_attn_q_proj.lora_down.weight'
			dtype: 'BF16'
			shape: [i64(8), i64(768)]
		},
		ArchTestTensorSpec{
			name:  'lora_unet_up_blocks_2_attentions_0_transformer_blocks_0_attn1_to_q.lora_down.weight'
			dtype: 'BF16'
			shape: [i64(8), i64(640)]
		},
	])
	assert classify_lora_arch(sd15_te_up2) == 'sd15'

	// SDXL LoRA with up_blocks_2 and attn2 dim 2048 (no up_blocks_3) must classify as sdxl.
	sdxl_up2_2048 := os.join_path(dir, 'sdxl_up2_2048.safetensors')
	write_arch_test_safetensors(sdxl_up2_2048, map[string]string{}, [
		ArchTestTensorSpec{
			name:  'lora_unet_up_blocks_2_attentions_0_transformer_blocks_0_attn2_to_k.lora_down.weight'
			dtype: 'BF16'
			shape: [i64(8), i64(2048)]
		},
		ArchTestTensorSpec{
			name:  'lora_unet_up_blocks_2_attentions_0_transformer_blocks_0_attn2_to_k.lora_up.weight'
			dtype: 'BF16'
			shape: [i64(640), i64(8)]
		},
	])
	assert classify_lora_arch(sdxl_up2_2048) == 'sdxl'

	// Flux2 Klein 9B LoRA with diffusion_model + img_in/txt_in + dim 4096 classifies as flux3_klein.
	klein_9b := os.join_path(dir, 'klein_9b.safetensors')
	write_arch_test_safetensors(klein_9b, map[string]string{}, [
		ArchTestTensorSpec{
			name:  'diffusion_model.double_blocks.0.img_attn.qkv.lora_A.weight'
			dtype: 'BF16'
			shape: [i64(16), i64(4096)]
		},
		ArchTestTensorSpec{
			name:  'diffusion_model.img_in.lora_B.weight'
			dtype: 'BF16'
			shape: [i64(4096), i64(16)]
		},
	])
	assert classify_lora_arch(klein_9b) == 'flux3_klein'

	// Flux.1 LoRA with diffusion_model + img_in + dim 3072 stays flux1.
	flux1_dm := os.join_path(dir, 'flux1_dm.safetensors')
	write_arch_test_safetensors(flux1_dm, map[string]string{}, [
		ArchTestTensorSpec{
			name:  'diffusion_model.double_blocks.0.img_attn.qkv.lora_A.weight'
			dtype: 'BF16'
			shape: [i64(16), i64(3072)]
		},
		ArchTestTensorSpec{
			name:  'diffusion_model.img_in.lora_B.weight'
			dtype: 'BF16'
			shape: [i64(3072), i64(16)]
		},
	])
	assert classify_lora_arch(flux1_dm) == 'flux1'

	// Unknown keys and missing path.
	unk_p := os.join_path(dir, 'unknown.safetensors')
	write_arch_test_safetensors(unk_p, map[string]string{}, [
		ArchTestTensorSpec{
			name:  'custom.layer.0.lora_A.weight'
			dtype: 'BF16'
			shape: [i64(4), i64(128)]
		},
	])
	assert classify_lora_arch(unk_p) == 'unknown'
	assert classify_lora_arch(os.join_path(dir, 'does_not_exist.safetensors')) == 'unknown'
}

fn test_validate_lora_arch_and_dims_rejects_mismatches() {
	dir := make_lora_arch_tmp_dir('val')
	defer {
		os.rmdir_all(dir) or {}
	}

	flux_p := os.join_path(dir, 'nsfw_flux.safetensors')
	write_arch_test_safetensors(flux_p, {
		'ss_base_model_version': 'sd_1.5'
	}, [
		ArchTestTensorSpec{
			name:  'transformer.single_transformer_blocks.0.attn.to_k.lora_A.weight'
			dtype: 'BF16'
			shape: [i64(16), i64(3072)]
		},
		ArchTestTensorSpec{
			name:  'transformer.single_transformer_blocks.0.attn.to_k.lora_B.weight'
			dtype: 'BF16'
			shape: [i64(3072), i64(16)]
		},
	])
	parsed_flux := parse_lora_safetensors(flux_p, 'nsfw_flux') or { panic(err) }

	// Reject flux1 LoRA on qwen_image_21 with exact actionable message.
	mut rejected := false
	validate_lora_arch_and_dims('nsfw_flux', flux_p, &parsed_flux, .qwen_image_21,
		unsafe { nil }) or {
		rejected = true
		assert err.msg() == 'LoRA "nsfw_flux" is arch=flux1 and incompatible with active model arch=qwen_image_21'
	}
	assert rejected

	// Reject sdxl LoRA on sd15.
	sdxl_p := os.join_path(dir, 'sdxl_style.safetensors')
	write_arch_test_safetensors(sdxl_p, map[string]string{}, [
		ArchTestTensorSpec{
			name:  'lora_unet_down_blocks_2_attentions_0_transformer_blocks_0_attn2_to_k.lora_down.weight'
			dtype: 'BF16'
			shape: [i64(8), i64(2048)]
		},
		ArchTestTensorSpec{
			name:  'lora_unet_down_blocks_2_attentions_0_transformer_blocks_0_attn2_to_k.lora_up.weight'
			dtype: 'BF16'
			shape: [i64(640), i64(8)]
		},
	])
	parsed_sdxl := parse_lora_safetensors(sdxl_p, 'sdxl_style') or { panic(err) }
	mut sdxl_rej := false
	validate_lora_arch_and_dims('sdxl_style', sdxl_p, &parsed_sdxl, .sd15, unsafe { nil }) or {
		sdxl_rej = true
		assert err.msg() == 'LoRA "sdxl_style" is arch=sdxl and incompatible with active model arch=sd15'
	}
	assert sdxl_rej

	// Matching arch passes when shapes match.
	mut bb_match := GpuModelWeights{
		dense_tensors: {
			'single_blocks.0.attn.to_k.weight': GpuTensorBuf{
				name:  'single_blocks.0.attn.to_k.weight'
				shape: [i64(3072), i64(3072)]
			}
		}
	}
	validate_lora_arch_and_dims('nsfw_flux', flux_p, &parsed_flux, .flux1, &bb_match) or {
		panic('expected matching flux1 LoRA to pass: ${err}')
	}

	// Matching arch fails fast on incompatible backbone linear shape.
	mut bb_bad_dim := GpuModelWeights{
		dense_tensors: {
			'single_blocks.0.attn.to_k.weight': GpuTensorBuf{
				name:  'single_blocks.0.attn.to_k.weight'
				shape: [i64(4096), i64(4096)]
			}
		}
	}
	mut dim_rej := false
	validate_lora_arch_and_dims('nsfw_flux', flux_p, &parsed_flux, .flux1, &bb_bad_dim) or {
		dim_rej = true
		assert err.msg().contains('mismatches active backbone')
		assert err.msg().contains('(3072->3072)')
		assert err.msg().contains('(4096->4096)')
	}
	assert dim_rej
}
