module infra

import os

// D2-14: Multi-family vision towers & sibling mmproj auto-discovery.

pub enum VisionTowerFamily {
	unknown
	qwen_vl
	deepseek_v41
	hy4f
	c_radio_nemotron_h
	gemma4_v
	glm4_v
	glm53_v
	looped_vit
	mimo_v
	mistral_large4
	lfm3_v
}

pub enum VisionProjectorKind {
	mlp2x_gelu
	pixel_shuffle_mlp
	perceiver_resampler
	c_radio_adapt
	linear_rmsnorm
	patch_merger_swiglu
}

pub struct VisionTowerSpec {
pub:
	family             VisionTowerFamily
	canonical_name     string
	patch_size         int
	spatial_merge      int
	uses_mrope         bool
	uses_deepstack     bool
	max_grid_tokens    int
	projector_kind     VisionProjectorKind
	default_image_size int
	norm_mean          [3]f32
	norm_std           [3]f32
	tensor_prefixes    []string
	model_type_hints   []string
}

pub struct MmprojCandidate {
pub:
	path            string
	filename        string
	family          VisionTowerFamily
	precision_rank  int // higher is better (bf16/f16=30, q8=20, q4=10, other=5)
	score           int
	is_gguf         bool
	is_safetensors  bool
}

pub fn all_vision_tower_specs() []VisionTowerSpec {
	clip_mean := [f32(0.48145466), f32(0.4578275), f32(0.40821073)]!
	clip_std := [f32(0.26862954), f32(0.26130258), f32(0.27577711)]!
	siglip_mean := [f32(0.5), f32(0.5), f32(0.5)]!
	siglip_std := [f32(0.5), f32(0.5), f32(0.5)]!
	return [
		VisionTowerSpec{
			family:             .qwen_vl
			canonical_name:     'qwen_vl'
			patch_size:         14
			spatial_merge:      2
			uses_mrope:         true
			uses_deepstack:     true
			max_grid_tokens:    16384
			projector_kind:     .patch_merger_swiglu
			default_image_size: 448
			norm_mean:          clip_mean
			norm_std:           clip_std
			tensor_prefixes:    ['visual.', 'model.visual.', 'vision_tower.']
			model_type_hints:   ['qwen2_vl', 'qwen2_5_vl', 'qwen3_vl', 'qwen4_vl', 'qwen4']
		},
		VisionTowerSpec{
			family:             .deepseek_v41
			canonical_name:     'deepseek_v41'
			patch_size:         14
			spatial_merge:      2
			uses_mrope:         false
			uses_deepstack:     false
			max_grid_tokens:    8192
			projector_kind:     .pixel_shuffle_mlp
			default_image_size: 384
			norm_mean:          siglip_mean
			norm_std:           siglip_std
			tensor_prefixes:    ['ds_vision.', 'vision_model.ds4.', 'aligner.']
			model_type_hints:   ['deepseek_v4', 'deepseek_v41', 'deepseek_vl']
		},
		VisionTowerSpec{
			family:             .hy4f
			canonical_name:     'hy4f'
			patch_size:         14
			spatial_merge:      2
			uses_mrope:         true
			uses_deepstack:     false
			max_grid_tokens:    8192
			projector_kind:     .perceiver_resampler
			default_image_size: 448
			norm_mean:          clip_mean
			norm_std:           clip_std
			tensor_prefixes:    ['hy4f_vision.', 'hunyuan_vision.']
			model_type_hints:   ['hy4f', 'hy4_flash', 'hunyuan_vl']
		},
		VisionTowerSpec{
			family:             .c_radio_nemotron_h
			canonical_name:     'c_radio_nemotron_h'
			patch_size:         16
			spatial_merge:      2
			uses_mrope:         false
			uses_deepstack:     false
			max_grid_tokens:    4096
			projector_kind:     .c_radio_adapt
			default_image_size: 512
			norm_mean:          siglip_mean
			norm_std:           siglip_std
			tensor_prefixes:    ['radio_model.', 'c_radio.', 'nemotron_vision.']
			model_type_hints:   ['nemotron_h', 'c_radio', 'nemotron_vl']
		},
		VisionTowerSpec{
			family:             .gemma4_v
			canonical_name:     'gemma4_v'
			patch_size:         14
			spatial_merge:      2
			uses_mrope:         false
			uses_deepstack:     false
			max_grid_tokens:    4096
			projector_kind:     .linear_rmsnorm
			default_image_size: 896
			norm_mean:          siglip_mean
			norm_std:           siglip_std
			tensor_prefixes:    ['vision_tower.vision_model.', 'multi_modal_projector.mm_soft_emb_norm']
			model_type_hints:   ['gemma4', 'gemma4_v', 'gemma3']
		},
		VisionTowerSpec{
			family:             .glm4_v
			canonical_name:     'glm4_v'
			patch_size:         14
			spatial_merge:      2
			uses_mrope:         true
			uses_deepstack:     false
			max_grid_tokens:    8192
			projector_kind:     .mlp2x_gelu
			default_image_size: 448
			norm_mean:          clip_mean
			norm_std:           clip_std
			tensor_prefixes:    ['glm4v_vision.', 'transformer.vision.']
			model_type_hints:   ['glm4v', 'glm4_v']
		},
		VisionTowerSpec{
			family:             .glm53_v
			canonical_name:     'glm53_v'
			patch_size:         14
			spatial_merge:      2
			uses_mrope:         true
			uses_deepstack:     true
			max_grid_tokens:    12288
			projector_kind:     .patch_merger_swiglu
			default_image_size: 448
			norm_mean:          clip_mean
			norm_std:           clip_std
			tensor_prefixes:    ['glm53_vision.', 'glm5_vision.']
			model_type_hints:   ['glm53', 'glm5_3', 'glm53_v']
		},
		VisionTowerSpec{
			family:             .looped_vit
			canonical_name:     'looped_vit'
			patch_size:         16
			spatial_merge:      2
			uses_mrope:         true
			uses_deepstack:     false
			max_grid_tokens:    8192
			projector_kind:     .mlp2x_gelu
			default_image_size: 512
			norm_mean:          siglip_mean
			norm_std:           siglip_std
			tensor_prefixes:    ['looped_vision.', 'looped_vit.']
			model_type_hints:   ['looped_attnres', 'looped_vit']
		},
		VisionTowerSpec{
			family:             .mimo_v
			canonical_name:     'mimo_v'
			patch_size:         14
			spatial_merge:      2
			uses_mrope:         true
			uses_deepstack:     false
			max_grid_tokens:    8192
			projector_kind:     .mlp2x_gelu
			default_image_size: 448
			norm_mean:          clip_mean
			norm_std:           clip_std
			tensor_prefixes:    ['mimo_vision.', 'model.mimo_visual.']
			model_type_hints:   ['mimo', 'mimo_vl', 'mimo_v']
		},
		VisionTowerSpec{
			family:             .mistral_large4
			canonical_name:     'mistral_large4'
			patch_size:         14
			spatial_merge:      2
			uses_mrope:         false
			uses_deepstack:     false
			max_grid_tokens:    8192
			projector_kind:     .mlp2x_gelu
			default_image_size: 1024
			norm_mean:          clip_mean
			norm_std:           clip_std
			tensor_prefixes:    ['pixtral.', 'vision_encoder.transformer.layers.', 'mistral_vision.']
			model_type_hints:   ['mistral_large4', 'pixtral', 'mistral3']
		},
		VisionTowerSpec{
			family:             .lfm3_v
			canonical_name:     'lfm3_v'
			patch_size:         16
			spatial_merge:      2
			uses_mrope:         false
			uses_deepstack:     false
			max_grid_tokens:    4096
			projector_kind:     .pixel_shuffle_mlp
			default_image_size: 512
			norm_mean:          siglip_mean
			norm_std:           siglip_std
			tensor_prefixes:    ['lfm3_vision.', 'lfm_vl.']
			model_type_hints:   ['lfm3', 'lfm3_v', 'lfm3_omni']
		},
	]
}

fn unknown_vision_tower_spec() VisionTowerSpec {
	return VisionTowerSpec{
		family:         .unknown
		canonical_name: 'unknown'
	}
}

pub fn vision_tower_spec_for(family VisionTowerFamily) VisionTowerSpec {
	for s in all_vision_tower_specs() {
		if s.family == family {
			return s
		}
	}
	return unknown_vision_tower_spec()
}

// detect_vision_tower_family resolves a vision tower family first by explicit model_type/arch
// hint, then by tensor prefix signatures, returning .unknown when nothing matches.
pub fn detect_vision_tower_family(arch_or_model_type string, tensor_names []string) VisionTowerSpec {
	specs := all_vision_tower_specs()
	key := arch_or_model_type.to_lower().trim_space()
	if key.len > 0 {
		for s in specs {
			if key == s.canonical_name {
				return s
			}
			for h in s.model_type_hints {
				if key.contains(h) {
					return s
				}
			}
		}
	}
	for s in specs {
		for tn in tensor_names {
			tl := tn.to_lower()
			for pref in s.tensor_prefixes {
				if tl.starts_with(pref) {
					return s
				}
			}
		}
	}
	return unknown_vision_tower_spec()
}

// compute_vision_grid_tokens returns (grid_t, merged_h, merged_w, total_tokens) enforcing
// patch_size, spatial_merge, and spec.max_grid_tokens invariants.
pub fn compute_vision_grid_tokens(spec &VisionTowerSpec, width int, height int, frames int) !(int, int, int, int) {
	if width <= 0 || height <= 0 || frames <= 0 {
		return error('invalid vision dimensions: w=${width} h=${height} frames=${frames}')
	}
	if spec.patch_size <= 0 || spec.spatial_merge <= 0 {
		return error('invalid vision tower spec: patch=${spec.patch_size} merge=${spec.spatial_merge}')
	}
	unit := spec.patch_size * spec.spatial_merge
	mut merged_w := (width + unit - 1) / unit
	mut merged_h := (height + unit - 1) / unit
	if merged_w < 1 {
		merged_w = 1
	}
	if merged_h < 1 {
		merged_h = 1
	}
	grid_t := if frames > 1 { (frames + 1) / 2 } else { 1 }
	total := grid_t * merged_h * merged_w
	if spec.max_grid_tokens > 0 && total > spec.max_grid_tokens {
		return error('vision token count ${total} exceeds ${spec.canonical_name} max_grid_tokens=${spec.max_grid_tokens}')
	}
	return grid_t, merged_h, merged_w, total
}

fn mmproj_precision_rank(name_lower string) int {
	if name_lower.contains('bf16') || name_lower.contains('f16') || name_lower.contains('fp16') {
		return 30
	}
	if name_lower.contains('f32') || name_lower.contains('fp32') {
		return 25
	}
	if name_lower.contains('q8') || name_lower.contains('fp8') {
		return 20
	}
	if name_lower.contains('q4') {
		return 10
	}
	return 5
}

// discover_sibling_mmproj scans model_dir for a sibling mmproj / vision projector artifact
// matching the target family and optional model_stem, rejecting path traversal.
pub fn discover_sibling_mmproj(model_dir string, model_stem string, family VisionTowerFamily) !MmprojCandidate {
	if model_dir.len == 0 || model_dir.contains('..') {
		return error('invalid model_dir for mmproj discovery: ${model_dir}')
	}
	if !os.is_dir(model_dir) {
		return error('model_dir does not exist: ${model_dir}')
	}
	spec := vision_tower_spec_for(family)
	if family == .unknown || spec.family == .unknown {
		return error('unknown vision tower family for mmproj discovery in ${model_dir}')
	}
	stem_l := model_stem.to_lower().trim_space()
	entries := os.ls(model_dir) or { return error('failed to list ${model_dir}: ${err}') }

	mut best := MmprojCandidate{}
	mut found := false
	for ent in entries {
		if ent.contains('..') || ent.contains('/') || ent.contains('\\') {
			continue
		}
		el := ent.to_lower()
		is_gguf := el.ends_with('.gguf')
		is_st := el.ends_with('.safetensors')
		if !is_gguf && !is_st {
			continue
		}
		if !el.contains('mmproj') && !el.contains('vision') && !el.contains('projector') {
			continue
		}
		full_path := os.join_path(model_dir, ent)
		if !os.is_file(full_path) {
			continue
		}
		prec := mmproj_precision_rank(el)
		mut score := prec
		if el.contains('mmproj') {
			score += 100
		} else {
			score += 40
		}
		if stem_l.len > 0 && el.contains(stem_l) {
			score += 80
		}
		if el.contains(spec.canonical_name) {
			score += 60
		} else {
			for h in spec.model_type_hints {
				if el.contains(h) {
					score += 50
					break
				}
			}
		}
		cand := MmprojCandidate{
			path:           full_path
			filename:       ent
			family:         family
			precision_rank: prec
			score:          score
			is_gguf:        is_gguf
			is_safetensors: is_st
		}
		if !found || cand.score > best.score || (cand.score == best.score && cand.filename < best.filename) {
			best = cand
			found = true
		}
	}
	if !found {
		return error('no sibling mmproj found in ${model_dir} for family ${spec.canonical_name}')
	}
	return best
}
