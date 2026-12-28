// Header-based LoRA architecture classification and upfront compatibility checks.
// Classifies LoRAs strictly from safetensors tensor keys and shapes (never trusting
// potentially mislabeled trainer metadata such as ss_base_model_version).
module diffusion

import os
import x.json2

fn lora_shape_has_dim(shape []i64, target i64) bool {
	for d in shape {
		if d == target {
			return true
		}
	}
	return false
}

fn classify_lora_arch_from_header(hdr &SafetensorsHeader) string {
	mut has_transformer_prefix := false
	mut has_diff_model_prefix := false
	mut has_single_tf_blocks := false
	mut has_flux_blocks := false
	mut has_sd35_marker := false
	mut has_flux2_marker := false
	mut has_flux1_marker := false
	mut has_klein_marker := false
	mut has_img_or_txt_in := false
	mut has_qwen_marker := false
	mut has_sdxl_te2 := false
	mut has_unet_block2 := false
	mut has_sd15_block3 := false
	mut has_lora_te := false
	mut has_te_768 := false
	mut has_attn2_2048 := false
	mut has_attn2_768 := false
	mut has_dim_1536 := false
	mut has_dim_2432 := false
	mut has_dim_3072 := false
	mut has_dim_4096 := false
	mut has_dim_6144 := false

	for k, info in hdr.tensors {
		lk := k.to_lower()
		if lk.starts_with('transformer.') || lk.contains('.transformer.')
			|| lk.starts_with('lora_transformer_') {
			has_transformer_prefix = true
		}
		if lk.contains('diffusion_model') {
			has_diff_model_prefix = true
		}
		if lk.contains('joint_blocks') || lk.contains('context_block') || lk.contains('x_block') {
			has_sd35_marker = true
		}
		if lk.contains('single_transformer_blocks') {
			has_single_tf_blocks = true
		}
		if lk.contains('double_blocks') || lk.contains('single_blocks') {
			has_flux_blocks = true
		}
		if (lk.contains('flux2') || lk.contains('flux_2')) && !lk.contains('klein') {
			has_flux2_marker = true
		}
		if lk.contains('flux1') || lk.contains('flux_1') {
			has_flux1_marker = true
		}
		if lk.contains('flux2_klein') || lk.contains('flux3_klein') || lk.contains('klein') {
			has_klein_marker = true
		}
		if lk.contains('img_in') || lk.contains('txt_in') {
			has_img_or_txt_in = true
		}
		if lk.contains('img_mlp') || lk.contains('txt_mlp') || lk.contains('img_mod')
			|| lk.contains('txt_mod') {
			has_qwen_marker = true
		}
		if lk.contains('lora_te2_') {
			has_sdxl_te2 = true
		}
		if lk.contains('down_blocks_2') || lk.contains('down_blocks.2')
			|| lk.contains('up_blocks_2') || lk.contains('up_blocks.2') {
			has_unet_block2 = true
		}
		if lk.contains('up_blocks_3') || lk.contains('up_blocks.3')
			|| lk.contains('down_blocks_3') || lk.contains('down_blocks.3') {
			has_sd15_block3 = true
		}
		if lk.contains('lora_te_') && !lk.contains('lora_te1_') && !lk.contains('lora_te2_') {
			has_lora_te = true
			if lora_shape_has_dim(info.shape, 768) {
				has_te_768 = true
			}
		}
		if lk.contains('attn2') {
			if lora_shape_has_dim(info.shape, 2048) {
				has_attn2_2048 = true
			}
			if lora_shape_has_dim(info.shape, 768) {
				has_attn2_768 = true
			}
		}
		if lora_shape_has_dim(info.shape, 1536) {
			has_dim_1536 = true
		}
		if lora_shape_has_dim(info.shape, 2432) {
			has_dim_2432 = true
		}
		if lora_shape_has_dim(info.shape, 3072) {
			has_dim_3072 = true
		}
		if lora_shape_has_dim(info.shape, 4096) {
			has_dim_4096 = true
		}
		if lora_shape_has_dim(info.shape, 6144) {
			has_dim_6144 = true
		}
	}

	if has_klein_marker
		|| (!has_sd35_marker && has_diff_model_prefix && (has_dim_4096
			|| (has_img_or_txt_in && !has_dim_3072 && !has_dim_6144))) {
		return 'flux3_klein'
	}
	if has_flux2_marker || ((has_flux_blocks || has_single_tf_blocks) && has_dim_6144) {
		return 'flux2'
	}
	if (has_transformer_prefix && has_single_tf_blocks && has_dim_3072)
		|| (has_single_tf_blocks && has_dim_3072) || has_flux_blocks || has_flux1_marker {
		return 'flux1'
	}
	if has_sd35_marker
		|| ((has_transformer_prefix || has_diff_model_prefix)
			&& (has_dim_1536 || has_dim_2432) && !has_single_tf_blocks && !has_flux_blocks
			&& !has_qwen_marker) {
		return 'sd35'
	}
	if has_qwen_marker {
		return 'qwen_image_21'
	}
	if has_sdxl_te2 || has_attn2_2048 {
		return 'sdxl'
	}
	if has_sd15_block3 || (has_lora_te && has_te_768) || has_attn2_768 {
		return 'sd15'
	}
	if has_unet_block2 {
		return 'sdxl'
	}
	return 'unknown'
}

// classify_lora_arch inspects only the safetensors header tensor keys and shapes
// to determine the target architecture without loading tensor payloads or trusting
// misleading metadata tags.
pub fn classify_lora_arch(path string) string {
	clean := path.trim_space()
	if clean.len == 0 || !os.is_file(clean) {
		return 'unknown'
	}
	hdr := read_safetensors_header(clean) or { return 'unknown' }
	return classify_lora_arch_from_header(&hdr)
}

fn is_lora_arch_compatible(lora_arch string, active_arch DiffusionArch) bool {
	if lora_arch == '' || lora_arch == 'unknown' {
		return true
	}
	if lora_arch == 'qwen_image_21' {
		return active_arch == .qwen_image_21 || active_arch == .qwen_image_v1
	}
	if lora_arch == 'flux1' {
		return active_arch == .flux1 || active_arch == .flux2
	}
	if lora_arch == 'flux2' {
		return active_arch == .flux2
	}
	return lora_arch == active_arch.str()
}

fn validate_lora_tensor_dtype_supported(dtype string, tensor_name string) !string {
	dt := dtype.trim_space().to_upper()
	if dt in ['BF16', 'BFLOAT16'] {
		return 'BF16'
	}
	if dt in ['F16', 'FP16', 'FLOAT16'] {
		return 'F16'
	}
	if dt in ['F32', 'FP32', 'FLOAT32'] {
		return 'F32'
	}
	return error('load_gpu_lora_cached: unsupported LoRA tensor dtype "${dtype}" for ${tensor_name} (expected BF16, F16, or F32)')
}

fn arch_lora_total_blocks(arch DiffusionArch, mapped_key string) int {
	return match arch {
		.qwen_image_21 {
			32
		}
		.qwen_image_v1 {
			60
		}
		.flux1, .flux2 {
			if mapped_key.contains('double_blocks.') {
				19
			} else {
				38
			}
		}
		.flux3_klein {
			if mapped_key.contains('double_blocks.') {
				5
			} else {
				20
			}
		}
		.sd35 {
			38
		}
		.sdxl {
			3
		}
		.sd15 {
			4
		}
	}
}

struct LoraTagCount {
	tag   string
	count f64
}

fn append_unique_trigger(mut out []string, mut seen map[string]bool, raw string) {
	t := raw.trim_space()
	if t.len == 0 {
		return
	}
	lk := t.to_lower()
	if lk in seen {
		return
	}
	seen[lk] = true
	out << t
}

fn extract_lora_trigger_words_from_metadata(meta map[string]string) []string {
	mut out := []string{}
	mut seen := map[string]bool{}
	for k in ['modelspec.trigger_phrase', 'trigger_word', 'trigger_words'] {
		if raw := meta[k] {
			for part in raw.split(',') {
				append_unique_trigger(mut out, mut seen, part)
			}
		}
	}
	if raw_freq := meta['ss_tag_frequency'] {
		trimmed := raw_freq.trim_space()
		if trimmed.len > 0 {
			if root := json2.decode[json2.Any](trimmed) {
				if root is map[string]json2.Any {
					mut counts := map[string]f64{}
					for _, ds_any in root {
						if ds_any is map[string]json2.Any {
							for tag, cnt_any in ds_any {
								ct := tag.trim_space()
								if ct.len == 0 {
									continue
								}
								counts[ct] = (counts[ct] or { 0.0 }) + cnt_any.f64()
							}
						}
					}
					mut ranked := []LoraTagCount{cap: counts.len}
					for tag, cnt in counts {
						ranked << LoraTagCount{
							tag:   tag
							count: cnt
						}
					}
					ranked.sort_with_compare(fn (a &LoraTagCount, b &LoraTagCount) int {
						if a.count > b.count {
							return -1
						}
						if a.count < b.count {
							return 1
						}
						if a.tag < b.tag {
							return -1
						}
						if a.tag > b.tag {
							return 1
						}
						return 0
					})
					limit := if ranked.len < 8 { ranked.len } else { 8 }
					for i := 0; i < limit; i++ {
						append_unique_trigger(mut out, mut seen, ranked[i].tag)
					}
				}
			}
		}
	}
	return out
}

fn inspect_lora_arch_and_triggers(path string) (string, []string) {
	clean := path.trim_space()
	if clean.len == 0 || !os.is_file(clean) {
		return 'unknown', []string{}
	}
	hdr := read_safetensors_header(clean) or { return 'unknown', []string{} }
	return classify_lora_arch_from_header(&hdr), extract_lora_trigger_words_from_metadata(hdr.metadata)
}

fn validate_lora_arch_and_dims(lora_name string, lora_path string, parsed &ParsedLora, arch DiffusionArch, bb_opt &GpuModelWeights) ! {
	lora_arch := classify_lora_arch(lora_path)
	if !is_lora_arch_compatible(lora_arch, arch) {
		return error('LoRA "${lora_name}" is arch=${lora_arch} and incompatible with active model arch=${arch.str()}')
	}
	if bb_opt == unsafe { nil } {
		return
	}
	for pair in parsed.pairs {
		if pair.format !in [.kohya, .diffusers_peft] || pair.in_dim <= 0 || pair.out_dim <= 0 {
			continue
		}
		mapped_key := remap_lora_key(pair.target_key, arch)
		exl3_base := if mapped_key.ends_with('.weight') {
			mapped_key.all_before_last('.weight')
		} else {
			mapped_key
		}
		if layer := bb_opt.exl3_layers[exl3_base] {
			if layer.in_features > 0 && layer.out_features > 0 {
				if layer.out_features != pair.out_dim || layer.in_features != pair.in_dim {
					return error('LoRA "${lora_name}" tensor "${mapped_key}" shape (${pair.in_dim}->${pair.out_dim}) mismatches active EXL3 backbone "${exl3_base}" shape (${layer.in_features}->${layer.out_features})')
				}
			}
			continue
		}
		for cand in [mapped_key, '${mapped_key}.weight'] {
			if buf := bb_opt.dense_tensors[cand] {
				if buf.shape.len == 2 && buf.shape[0] > 0 && buf.shape[1] > 0 {
					if int(buf.shape[0]) != pair.out_dim || int(buf.shape[1]) != pair.in_dim {
						return error('LoRA "${lora_name}" tensor "${mapped_key}" shape (${pair.in_dim}->${pair.out_dim}) mismatches active backbone "${cand}" shape (${buf.shape[1]}->${buf.shape[0]})')
					}
				}
				break
			}
		}
	}
}

fn validate_resolved_lora_compat(entries []ResolvedLoraPlanEntry, arch DiffusionArch, bb_opt &GpuModelWeights) ! {
	for entry in entries {
		validate_lora_arch_and_dims(entry.unit.name.trim_space(), entry.path, &entry.parsed,
			arch, bb_opt)!
	}
}
