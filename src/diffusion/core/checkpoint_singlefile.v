module core

import contracts
import crypto.sha256
import media
import os

// SingleFilePartition describes the validated component namespace breakdown of a
// single-file .safetensors checkpoint (dense F16/BF16/FP8 or single-file EXL3).
pub struct SingleFilePartition {
pub:
	path                       string
	arch                       DiffusionArch
	is_exl3                    bool
	exl3_uncalibrated_fallback bool
	precision                  string
	backbone_exl3              []Exl3LinearDesc
	backbone_dense             []string
	text_encoder_exl3          []Exl3LinearDesc
	text_encoder_dense         []string
	text_encoder_clip_l_keys   []string
	text_encoder_clip_g_keys   []string
	vae_keys                   []string
	vae_channels               int
	other_keys                 []string
	metadata                   map[string]string
	total_tensors              int
	total_trellis_bytes        u64
	backbone_bytes             u64
	text_encoder_bytes         u64
	vae_bytes                  u64
	text_encoder_fingerprint   string
	vae_fingerprint            string
	quantizable_keys           []string
	retained_keys              []string
}

pub enum SingleFileNamespace {
	backbone
	text_encoder
	vae
	other
}

pub fn classify_single_file_namespace(key string) (SingleFileNamespace, string) {
	if key.starts_with('model.diffusion_model.') {
		return .backbone, key['model.diffusion_model.'.len..]
	}
	if key.starts_with('diffusion_model.') {
		return .backbone, key['diffusion_model.'.len..]
	}
	if key.starts_with('transformer.') {
		return .backbone, key['transformer.'.len..]
	}
	if key.starts_with('unet.') {
		return .backbone, key['unet.'.len..]
	}
	if key.starts_with('cond_stage_model.') || key.starts_with('conditioner.embedders.')
		|| key.starts_with('text_encoder.') || key.starts_with('text_encoder_2.') {
		return .text_encoder, key
	}
	if key.starts_with('first_stage_model.') || key.starts_with('vae.') {
		return .vae, key
	}
	// Bare top-level diffusion backbone namespaces commonly found in single-file DiT checkpoints.
	for pfx in ['double_blocks.', 'single_blocks.', 'single_transformer_blocks.', 'transformer_blocks.',
		'blocks.', 'joint_blocks.', 'mode_blocks.', 'txt_mode_blocks.', 'img_blocks.', 'cond_blocks.',
		'txt_blocks.', 'input_blocks.', 'middle_block.', 'output_blocks.', 'down_blocks.', 'mid_block.',
		'up_blocks.', 'img_in.', 'cond_in.', 'txt_in.', 'time_in.', 'time_mlp.', 'target_time_mlp.',
		'vector_in.', 'guidance_in.', 'final_layer.', 'final_mod.', 'final_out.', 'label_emb.',
		'add_embedding.', 'x_embedder.', 't_embedder.', 'y_embedder.', 'context_embedder.', 'pos_embed',
		'modulation.', 'norm_out.', 'proj_out.', 'conv_in.', 'conv_out.', 'time_embed.'] {
		if key.starts_with(pfx) {
			return .backbone, key
		}
	}
	return .other, key
}

pub fn is_exl3_aux_suffix(key string) bool {
	return key.ends_with('.trellis') || key.ends_with('.suh') || key.ends_with('.svh')
		|| key.ends_with('.mcg') || key.ends_with('.mul1')
}

fn strip_exl3_or_param_suffix(key string) string {
	for sfx in ['.trellis', '.suh', '.svh', '.mcg', '.mul1', '.weight', '.bias'] {
		if key.ends_with(sfx) {
			return key[..key.len - sfx.len]
		}
	}
	return key
}

fn classify_precision(hdr &SafetensorsHeader, has_exl3 bool) string {
	if has_exl3 {
		return 'exl3'
	}
	mut has_fp8 := false
	mut has_bf16 := false
	mut has_f16 := false
	mut has_f32 := false
	for _, info in hdr.tensors {
		dt := info.dtype.to_upper()
		if dt.starts_with('F8_') || dt == 'FP8' {
			has_fp8 = true
		} else if dt == 'BF16' {
			has_bf16 = true
		} else if dt == 'F16' {
			has_f16 = true
		} else if dt == 'F32' {
			has_f32 = true
		}
	}
	kinds := int(has_fp8) + int(has_bf16) + int(has_f16) + int(has_f32)
	if kinds == 0 {
		return 'unknown'
	}
	if has_fp8 {
		return 'fp8'
	}
	if kinds > 1 {
		if has_bf16 && !has_f16 {
			return 'bf16'
		}
		if has_f16 && !has_bf16 {
			return 'f16'
		}
		return 'mixed'
	}
	if has_bf16 {
		return 'bf16'
	}
	if has_f16 {
		return 'f16'
	}
	return 'f32'
}

fn infer_single_file_vae_channels(hdr &SafetensorsHeader, vae_keys []string) int {
	// Pass 1: unambiguous latent-channel tensors distinguish 32-ch Flux.2/Flux.3 from 64-ch Qwen-Image 2.1.
	for k in vae_keys {
		lk := k.to_lower()
		info := hdr.tensors[k] or { continue }
		if (lk.ends_with('post_quant_conv.weight') || lk.ends_with('decoder.conv_in.weight'))
			&& info.shape.len >= 2 {
			in_c := int(info.shape[1])
			if in_c == 64 || in_c == 32 || in_c == 16 || in_c == 4 {
				return in_c
			}
		}
	}
	// Pass 2: fallback to encoder.conv_out / quant_conv (typically [2*z, ...]).
	for k in vae_keys {
		lk := k.to_lower()
		info := hdr.tensors[k] or { continue }
		if (lk.ends_with('quant_conv.weight') || lk.ends_with('encoder.conv_out.weight'))
			&& info.shape.len >= 1 {
			out_c := int(info.shape[0])
			if out_c == 128 {
				return 64
			}
			if out_c == 64 {
				return 32
			}
			if out_c == 32 || out_c == 16 {
				return 16
			}
			if out_c == 8 || out_c == 4 {
				return 4
			}
		}
	}
	return 0
}

fn parse_meta_bool_true(meta map[string]string, keys []string) bool {
	for k in keys {
		if v := meta[k] {
			lv := v.trim_space().to_lower()
			if lv == 'true' || lv == '1' || lv == 'yes' {
				return true
			}
		}
	}
	return false
}

fn component_structure_fingerprint(hdr &SafetensorsHeader, keys []string, tag string) string {
	if keys.len == 0 {
		return '${tag}:none'
	}
	mut sorted := keys.clone()
	sorted.sort()
	mut sig_parts := []string{cap: sorted.len}
	for k in sorted {
		if info := hdr.tensors[k] {
			mut dims := []string{cap: info.shape.len}
			for d in info.shape {
				dims << d.str()
			}
			sig_parts << '${k}:${info.dtype}:[${dims.join(',')}]:${info.length}'
		} else {
			sig_parts << k
		}
	}
	digest := sha256.hexhash(sig_parts.join('|'))
	return '${tag}:${digest[..16]}:${sorted.len}'
}

fn detect_arch_from_metadata(meta map[string]string) ?DiffusionArch {
	for key in ['modelspec.architecture', 'ss_base_model_version', 'architecture', 'arch', 'model_type',
		'pipeline_class', 'base_model', 'family'] {
		val := meta[key] or { continue }
		if val.trim_space().len == 0 {
			continue
		}
		s := val.to_lower()
		if s.contains('flux3') || s.contains('flux.3') || s.contains('flux_3')
			|| s.contains('flux-3') || s.contains('klein') {
			return .flux3_klein
		}
		if s.contains('flux2') || s.contains('flux.2') || s.contains('flux_2')
			|| s.contains('flux-2') {
			return .flux2
		}
		if s.contains('flux1') || s.contains('flux.1') || s.contains('flux_1')
			|| s.contains('flux-1') || s.contains('fluxpipeline') || s.contains('fluxtransformer') {
			return .flux1
		}
		if s.contains('qwen') {
			if s.contains('2.1') || s.contains('2_1') || s.contains('2-1') || s.contains('21')
				|| s.contains('rgba') {
				return .qwen_image_21
			}
			if s.contains('image') || s.contains('qwenimage') || s.contains('v1') {
				return .qwen_image_v1
			}
		}
		if s.contains('sd35') || s.contains('sd3.5') || s.contains('sd3_5') || s.contains('sd-3.5')
			|| s.contains('sd3transformer') || s.contains('stablediffusion3') || s.contains('sd3') {
			return .sd35
		}
		if s.contains('sdxl') || s.contains('stablediffusionxl') {
			return .sdxl
		}
		if s.contains('sd15') || s.contains('sd1.5') || s.contains('sd_1_5') || s.contains('sd-1.5')
			|| s.contains('stablediffusion1') || s.contains('v1-5')
			|| s.contains('stablediffusionpipeline') {
			return .sd15
		}
	}
	return none
}

fn tensor_input_dim(hdr &SafetensorsHeader, key string) int {
	info := hdr.tensors[key] or { return 0 }
	if key.ends_with('.suh') && info.shape.len >= 1 {
		return int(info.shape[0])
	}
	if key.ends_with('.weight') && info.shape.len >= 2 {
		return int(info.shape[1])
	}
	return 0
}

// detect_single_file_arch detects one of the 8 DiffusionArch variants directly
// from a single-file .safetensors header (dense F16/BF16/FP8 or single-file EXL3).
pub fn detect_single_file_arch(hdr &SafetensorsHeader) !DiffusionArch {
	if hdr.tensors.len == 0 {
		return error('safetensors checkpoint contains zero tensors: ${hdr.path}')
	}
	if arch := detect_arch_from_metadata(hdr.metadata) {
		return arch
	}
	mut has_double_blocks := false
	mut has_single_blocks := false
	mut has_joint_blocks := false
	mut has_mode_blocks := false
	mut has_cond_in := false
	mut has_target_time := false
	mut has_flux2_mod := false
	mut has_qwen_sig := false
	mut has_qwen_v1_sig := false
	mut has_qwen_21_sig := false
	mut has_unet_blocks := false
	mut has_sdxl_cond := false
	mut has_sdxl_label := false
	mut has_sd15_cond := false
	mut cross_attn_in_dim := 0
	mut img_in_dim := 0
	mut vae_ch := 0
	mut max_qwen_layer := -1

	for k, _ in hdr.tensors {
		_, norm := classify_single_file_namespace(k)
		lk := k.to_lower()
		ln := norm.to_lower()

		if ln.starts_with('double_blocks.') {
			has_double_blocks = true
		}
		if ln.starts_with('single_blocks.') || ln.starts_with('single_transformer_blocks.') {
			has_single_blocks = true
		}
		if ln.starts_with('joint_blocks.') {
			has_joint_blocks = true
		}
		if ln.starts_with('mode_blocks.') || ln.starts_with('txt_mode_blocks.')
			|| ln.starts_with('img_blocks.') || ln.starts_with('cond_blocks.') {
			has_mode_blocks = true
		}
		if ln.starts_with('cond_in.') || ln.starts_with('cond_in_') {
			has_cond_in = true
		}
		if ln.contains('target_time_mlp') || ln.contains('target_time_in') {
			has_target_time = true
		}
		if ln.contains('double_stream_modulation') || ln.contains('single_stream_modulation')
			|| ln.contains('flux2') {
			has_flux2_mod = true
		}
		if (ln.starts_with('transformer_blocks.') || ln.starts_with('blocks.'))
			&& (ln.contains('img_mod') || ln.contains('txt_mod') || ln.contains('img_mlp')
				|| ln.contains('txt_mlp') || ln.contains('mlp_gate') || ln.contains('mlp_proj')
				|| ln.contains('txt_in_layer') || ln.contains('txt_out_layer')) {
			has_qwen_sig = true
		}
		if ln.contains('qwen_image_21') || ln.contains('qwen21') || ln.contains('modulation.weight') {
			has_qwen_21_sig = true
		}
		if ln.contains('qwen_image_v1') || ln.contains('txt_mlp.') {
			has_qwen_v1_sig = true
		}
		if has_qwen_sig || ln.starts_with('transformer_blocks.') || ln.starts_with('blocks.') {
			parts := ln.split('.')
			if parts.len >= 2 && (parts[0] == 'transformer_blocks' || parts[0] == 'blocks') {
				if parts[1].is_int() {
					idx := parts[1].int()
					if idx > max_qwen_layer {
						max_qwen_layer = idx
					}
				}
			}
		}
		if ln.starts_with('input_blocks.') || ln.starts_with('middle_block.')
			|| ln.starts_with('output_blocks.') || ln.starts_with('down_blocks.')
			|| ln.starts_with('mid_block.') || ln.starts_with('up_blocks.') {
			has_unet_blocks = true
		}
		if lk.starts_with('conditioner.embedders.1.') || lk.starts_with('text_encoder_2.') {
			has_sdxl_cond = true
		}
		if ln.starts_with('label_emb.') || ln.starts_with('add_embedding.') {
			has_sdxl_label = true
		}
		if lk.starts_with('cond_stage_model.transformer.text_model.')
			|| lk.starts_with('text_encoder.text_model.') {
			has_sd15_cond = true
		}
		if (ln.contains('attn2.to_k.') || ln.contains('attn2.k_proj.')) && cross_attn_in_dim == 0 {
			d := tensor_input_dim(hdr, k)
			if d > 0 {
				cross_attn_in_dim = d
			}
		}
		if ln.starts_with('img_in.') && img_in_dim == 0 {
			d := tensor_input_dim(hdr, k)
			if d > 0 {
				img_in_dim = d
			}
		}
	}
	mut vae_keys := []string{}
	for k, _ in hdr.tensors {
		ns, _ := classify_single_file_namespace(k)
		if ns == .vae {
			vae_keys << k
		}
	}
	if vae_keys.len > 0 {
		vae_ch = infer_single_file_vae_channels(hdr, vae_keys)
	}

	// FLUX.3 Klein has distinct mode_blocks / cond_in / target_time_mlp / 128-ch latent input.
	if has_mode_blocks || (has_single_blocks && (has_cond_in || has_target_time))
		|| (has_single_blocks && img_in_dim == 128) {
		return .flux3_klein
	}
	// Qwen-Image 2.1 vs v1.
	if has_qwen_sig {
		if vae_ch == 64 || img_in_dim == 64 || img_in_dim == 256 || has_qwen_21_sig {
			return .qwen_image_21
		}
		if vae_ch == 16 || has_qwen_v1_sig || max_qwen_layer >= 32 {
			return .qwen_image_v1
		}
		return .qwen_image_21
	}
	// Flux.2 vs Flux.1.
	if has_double_blocks || (has_single_blocks && !has_unet_blocks) {
		if has_flux2_mod {
			return .flux2
		}
		return .flux1
	}
	// SD3.5 joint MMDiT.
	if has_joint_blocks {
		return .sd35
	}
	// SDXL vs SD1.5 UNet.
	if has_unet_blocks {
		if has_sdxl_cond || has_sdxl_label || cross_attn_in_dim == 2048 {
			return .sdxl
		}
		if has_sd15_cond || cross_attn_in_dim == 768 {
			return .sd15
		}
		return .sd15
	}
	return error('unable to detect diffusion architecture from single-file checkpoint: ${hdr.path}')
}

// detect_single_file_arch_from_path reads only the safetensors header at path
// and classifies the checkpoint architecture.
pub fn detect_single_file_arch_from_path(path string) !DiffusionArch {
	hdr := read_safetensors_header(path)!
	return detect_single_file_arch(&hdr)
}

pub fn build_single_file_exl3_desc(hdr &SafetensorsHeader, pfx string) !Exl3LinearDesc {
	t_key := '${pfx}.trellis'
	suh_key := '${pfx}.suh'
	svh_key := '${pfx}.svh'
	t_info := hdr.tensors[t_key] or {
		return error('incomplete EXL3 triplet for ${pfx}: missing ${t_key}')
	}
	suh_info := hdr.tensors[suh_key] or {
		return error('incomplete EXL3 triplet for ${pfx}: missing ${suh_key}')
	}
	svh_info := hdr.tensors[svh_key] or {
		return error('incomplete EXL3 triplet for ${pfx}: missing ${svh_key}')
	}
	bpw := infer_exl3_bpw_from_shape(t_info.shape)!
	in_feat := if suh_info.shape.len >= 1 { int(suh_info.shape[0]) } else { 0 }
	out_feat := if svh_info.shape.len >= 1 { int(svh_info.shape[0]) } else { 0 }
	if in_feat <= 0 || out_feat <= 0 {
		return error('invalid EXL3 suh/svh dimensions for ${pfx}: in=${in_feat}, out=${out_feat}')
	}
	exl3_validate_suh_svh_meta(pfx, &suh_info, in_feat, &svh_info, out_feat)!
	has_mcg := '${pfx}.mcg' in hdr.tensors
	has_mul1 := '${pfx}.mul1' in hdr.tensors
	has_bias := '${pfx}.bias' in hdr.tensors
	cb_id := exl3_read_mul1_codebook_id(hdr.path, hdr, pfx, has_mcg)!
	return contracts.Exl3LinearDesc{
		name:            pfx
		bits_per_weight: bpw
		codebook_id:     cb_id
		in_features:     in_feat
		out_features:    out_feat
		has_suh:         true
		has_svh:         true
		has_bias:        has_bias
		mcg:             has_mcg
		mul1:            has_mul1
		trellis_shard:   hdr.path
		suh_shard:       hdr.path
		svh_shard:       hdr.path
		trellis_key:     t_key
		suh_key:         suh_key
		svh_key:         svh_key
	}
}

// partition_single_file_safetensors validates and partitions a single-file
// .safetensors checkpoint into backbone, text encoder (CLIP-L/CLIP-G), VAE, and
// other namespaces. Enforces default-DENY on any incomplete EXL3 triplet.
pub fn partition_single_file_safetensors(path string) !SingleFilePartition {
	hdr := read_safetensors_header(path)!
	arch := detect_single_file_arch(&hdr)!

	mut exl3_prefixes := []string{}
	mut exl3_seen := map[string]bool{}
	for k, _ in hdr.tensors {
		for sfx in ['.trellis', '.suh', '.svh'] {
			if k.ends_with(sfx) {
				pfx := k[..k.len - sfx.len]
				if pfx.len == 0 {
					return error('empty layer prefix for EXL3 tensor ${k} in ${path}')
				}
				if pfx !in exl3_seen {
					exl3_seen[pfx] = true
					exl3_prefixes << pfx
				}
			}
		}
	}
	exl3_prefixes.sort()

	mut backbone_exl3 := []Exl3LinearDesc{}
	mut text_encoder_exl3 := []Exl3LinearDesc{}
	mut backbone_dense := []string{}
	mut text_encoder_dense := []string{}
	mut clip_l_keys := []string{}
	mut clip_g_keys := []string{}
	mut vae_keys := []string{}
	mut other_keys := []string{}
	mut total_trellis_bytes := u64(0)
	mut backbone_bytes := u64(0)
	mut text_encoder_bytes := u64(0)
	mut vae_bytes := u64(0)
	mut te_fp_keys := []string{}

	for pfx in exl3_prefixes {
		desc := build_single_file_exl3_desc(&hdr, pfx)!
		t_info := hdr.tensors[desc.trellis_key] or { continue }
		suh_info := hdr.tensors[desc.suh_key] or { continue }
		svh_info := hdr.tensors[desc.svh_key] or { continue }
		triplet_bytes := t_info.length + suh_info.length + svh_info.length
		total_trellis_bytes += t_info.length
		ns, _ := classify_single_file_namespace(pfx)
		match ns {
			.backbone {
				backbone_exl3 << desc
				backbone_bytes += triplet_bytes
			}
			.text_encoder {
				text_encoder_exl3 << desc
				text_encoder_bytes += triplet_bytes
				te_fp_keys << desc.trellis_key
				te_fp_keys << desc.suh_key
				te_fp_keys << desc.svh_key
				if pfx.starts_with('conditioner.embedders.1.') || pfx.starts_with('text_encoder_2.') {
					clip_g_keys << pfx
				} else {
					clip_l_keys << pfx
				}
			}
			.vae {
				return error('VAE tensor ${pfx} must remain high-precision and must not be EXL3-quantized')
			}
			.other {
				other_keys << pfx
			}
		}
	}

	for k, info in hdr.tensors {
		if is_exl3_aux_suffix(k) {
			continue
		}
		ns, _ := classify_single_file_namespace(k)
		match ns {
			.backbone {
				backbone_dense << k
				backbone_bytes += info.length
			}
			.text_encoder {
				text_encoder_dense << k
				text_encoder_bytes += info.length
				te_fp_keys << k
				if k.starts_with('conditioner.embedders.1.') || k.starts_with('text_encoder_2.') {
					clip_g_keys << k
				} else {
					clip_l_keys << k
				}
			}
			.vae {
				vae_keys << k
				vae_bytes += info.length
			}
			.other {
				other_keys << k
			}
		}
	}

	backbone_dense.sort()
	text_encoder_dense.sort()
	clip_l_keys.sort()
	clip_g_keys.sort()
	vae_keys.sort()
	other_keys.sort()

	has_exl3 := exl3_prefixes.len > 0
	uncal_fallback := parse_meta_bool_true(hdr.metadata, [
		'exl3_uncalibrated_fallback',
		'exl3.uncalibrated_fallback',
		'uncalibrated_fallback',
	])
	if uncal_fallback {
		eprintln('[checkpoint_singlefile] WARNING: checkpoint ${path} flagged exl3_uncalibrated_fallback=true (outputs may be degraded)')
	}
	precision := classify_precision(&hdr, has_exl3)
	vae_ch := infer_single_file_vae_channels(&hdr, vae_keys)
	te_fp := component_structure_fingerprint(&hdr, te_fp_keys, 'sf_te_${arch.str()}')
	vae_fp := component_structure_fingerprint(&hdr, vae_keys, 'sf_vae_${arch.str()}')
	mut all_keys := []string{cap: hdr.tensors.len}
	for k, _ in hdr.tensors {
		all_keys << k
	}
	quantizable_keys, retained_keys := exl3_quantizable_layer_keys(arch, all_keys)

	return SingleFilePartition{
		path:                       path
		arch:                       arch
		is_exl3:                    has_exl3
		exl3_uncalibrated_fallback: uncal_fallback
		precision:                  precision
		backbone_exl3:              backbone_exl3
		backbone_dense:             backbone_dense
		text_encoder_exl3:          text_encoder_exl3
		text_encoder_dense:         text_encoder_dense
		text_encoder_clip_l_keys:   clip_l_keys
		text_encoder_clip_g_keys:   clip_g_keys
		vae_keys:                   vae_keys
		vae_channels:               vae_ch
		other_keys:                 other_keys
		metadata:                   hdr.metadata.clone()
		total_tensors:              hdr.tensors.len
		total_trellis_bytes:        total_trellis_bytes
		backbone_bytes:             backbone_bytes
		text_encoder_bytes:         text_encoder_bytes
		vae_bytes:                  vae_bytes
		text_encoder_fingerprint:   te_fp
		vae_fingerprint:            vae_fp
		quantizable_keys:           quantizable_keys
		retained_keys:              retained_keys
	}
}

fn is_always_retained_tensor(raw_key string, norm_key string) bool {
	if raw_key.ends_with('.bias') || raw_key.ends_with('.scale') || raw_key.ends_with('.zero_point') {
		return true
	}
	if raw_key.ends_with('.mcg') || raw_key.ends_with('.mul1') || raw_key.ends_with('.suh')
		|| raw_key.ends_with('.svh') || raw_key.ends_with('.trellis') {
		return true
	}
	lk := raw_key.to_lower()
	ln := strip_exl3_or_param_suffix(norm_key).to_lower()

	// Convolutions, shortcuts, and patch/spatial embeddings stay high precision.
	for tok in ['conv_in', 'conv_out', 'conv1', 'conv2', 'conv_shortcut', 'nin_shortcut', 'downsample',
		'upsample', 'patch_embed', 'x_embedder.proj', '.conv.', '.op', 'input_blocks.0.0', '.out.2',
		'.out.0'] {
		if ln.contains(tok) {
			return true
		}
	}
	// Normalization tensors stay high precision.
	for tok in ['layer_norm', 'layernorm', 'rms_norm', 'rmsnorm', 'group_norm', 'norm_q', 'norm_k',
		'q_norm', 'k_norm', 'qk_norm', 'norm_out', 'norm1', 'norm2', 'norm3', 'input_norm', 'post_norm',
		'pre_norm', '.ln_', 'ln_f', 'final_layer_norm', '.norm.'] {
		if ln.contains(tok) || ln.ends_with('.norm') || ln == 'norm' {
			return true
		}
	}
	// Embeddings, timestep/guidance/label conditioning, modulations, and final heads stay high precision.
	for tok in ['embed_tokens', 'token_embedding', 'position_embedding', 'pos_embed', 'embeddings.',
		'time_embed', 'time_in', 'time_mlp', 'target_time_mlp', 'target_time_in', 'timestep_embed',
		'label_emb', 'add_embedding', 'vector_in', 'guidance_in', 'y_embedder', 't_embedder', 'img_in',
		'cond_in', 'txt_in', 'txt_out_layer', 'txt_in_layer', 'context_embedder', 'final_layer',
		'final_mod', 'final_out', 'final_linear', 'adaln', 'modulation', 'img_mod.', 'img_mod_',
		'txt_mod.', 'txt_mod_', '.mod.', 'union_mode_emb', 'proj_in', 'proj_out'] {
		if ln.contains(tok) || lk.contains('token_embedding') || lk.contains('position_embedding')
			|| lk.contains('embed_tokens') {
			return true
		}
	}
	if ln.ends_with('.mod') || ln.ends_with('img_mod') || ln.ends_with('txt_mod')
		|| ln.starts_with('mod_') {
		return true
	}
	return false
}

fn is_arch_quantizable_linear(arch DiffusionArch, norm_key string, ns SingleFileNamespace) bool {
	if ns == .vae || ns == .other {
		return false
	}
	ln := strip_exl3_or_param_suffix(norm_key).to_lower()
	if ns == .text_encoder {
		in_enc_layer := ln.contains('encoder.layers.') || ln.contains('model.layers.')
		if !in_enc_layer {
			return false
		}
		for sfx in ['q_proj', 'k_proj', 'v_proj', 'out_proj', 'o_proj', 'fc1', 'fc2', 'gate_proj',
			'up_proj', 'down_proj', 'wi_0', 'wi_1', 'wo', '.q', '.k', '.v', '.o'] {
			if ln.ends_with(sfx) {
				return true
			}
		}
		return false
	}
	return match arch {
		.sd15, .sdxl {
			// Note: SD1.5 ch=320 layers (320 % 128 == 64) cannot execute Hadamard-128
			// suh/svh EXL3 kernels without padding; GPU loader rejects non-128-aligned
			// EXL3 suh/svh dims loudly so those layers must stay dense BF16/FP16.
			(ln.contains('transformer_blocks.') || ln.contains('attentions.'))
				&& (ln.ends_with('to_q') || ln.ends_with('to_k') || ln.ends_with('to_v')
					|| ln.ends_with('to_out.0') || ln.ends_with('to_out')
					|| ln.ends_with('ff.net.0.proj') || ln.ends_with('ff.net.2'))
		}
		.flux1, .flux2 {
			(ln.starts_with('double_blocks.')
				&& (ln.ends_with('.qkv') || ln.ends_with('.proj') || ln.ends_with('.mlp.0')
					|| ln.ends_with('.mlp.2') || ln.ends_with('.img_mlp.0')
					|| ln.ends_with('.img_mlp.2') || ln.ends_with('.txt_mlp.0')
					|| ln.ends_with('.txt_mlp.2') || ln.ends_with('to_q') || ln.ends_with('to_k')
					|| ln.ends_with('to_v') || ln.ends_with('to_out.0') || ln.ends_with('add_q_proj')
					|| ln.ends_with('add_k_proj') || ln.ends_with('add_v_proj')
					|| ln.ends_with('to_add_out') || ln.ends_with('ff.net.0.proj')
					|| ln.ends_with('ff.net.2') || ln.ends_with('ff_context.net.0.proj')
					|| ln.ends_with('ff_context.net.2')))
				|| (ln.starts_with('single_blocks.')
					&& (ln.ends_with('.linear1') || ln.ends_with('.linear2') || ln.ends_with('to_q')
						|| ln.ends_with('to_k') || ln.ends_with('to_v') || ln.ends_with('proj_mlp')))
				|| (ln.starts_with('transformer_blocks.') || ln.starts_with('single_transformer_blocks.'))
					&& (ln.ends_with('to_q') || ln.ends_with('to_k') || ln.ends_with('to_v')
						|| ln.ends_with('to_out.0') || ln.ends_with('add_q_proj')
						|| ln.ends_with('add_k_proj') || ln.ends_with('add_v_proj')
						|| ln.ends_with('to_add_out') || ln.ends_with('proj_mlp')
						|| ln.ends_with('ff.net.0.proj') || ln.ends_with('ff.net.2')
						|| ln.ends_with('ff_context.net.0.proj') || ln.ends_with('ff_context.net.2'))
		}
		.flux3_klein {
			(ln.starts_with('mode_blocks.image.') || ln.starts_with('mode_blocks.image_cond.')
				|| ln.starts_with('txt_mode_blocks.')
				|| ln.starts_with('single_transformer_blocks.') || ln.starts_with('img_blocks.')
				|| ln.starts_with('cond_blocks.') || ln.starts_with('txt_blocks.')
				|| ln.starts_with('single_blocks.'))
				&& (ln.ends_with('attn.to_q') || ln.ends_with('attn.to_k')
					|| ln.ends_with('attn.to_v') || ln.ends_with('attn.to_out.0')
					|| ln.ends_with('to_q') || ln.ends_with('to_k') || ln.ends_with('to_v')
					|| ln.ends_with('to_out') || ln.ends_with('ff.linear_in')
					|| ln.ends_with('ff.linear_out') || ln.ends_with('ff_in') || ln.ends_with('ff_out'))
		}
		.sd35 {
			(ln.starts_with('joint_blocks.') || ln.starts_with('transformer_blocks.'))
				&& (ln.ends_with('.qkv') || ln.ends_with('.proj') || ln.ends_with('.mlp.fc1')
					|| ln.ends_with('.mlp.fc2') || ln.ends_with('to_q') || ln.ends_with('to_k')
					|| ln.ends_with('to_v') || ln.ends_with('to_out.0') || ln.ends_with('add_q_proj')
					|| ln.ends_with('add_k_proj') || ln.ends_with('add_v_proj')
					|| ln.ends_with('to_add_out') || ln.ends_with('ff.net.0.proj')
					|| ln.ends_with('ff.net.2') || ln.ends_with('ff_context.net.0.proj')
					|| ln.ends_with('ff_context.net.2'))
		}
		.qwen_image_21, .qwen_image_v1 {
			(ln.starts_with('transformer_blocks.') || ln.starts_with('blocks.'))
				&& (ln.ends_with('to_q') || ln.ends_with('to_k') || ln.ends_with('to_v')
					|| ln.ends_with('to_out') || ln.ends_with('to_out.0')
					|| ln.ends_with('add_q_proj') || ln.ends_with('add_k_proj')
					|| ln.ends_with('add_v_proj') || ln.ends_with('to_add_out')
					|| ln.ends_with('mlp_gate') || ln.ends_with('mlp_proj') || ln.ends_with('mlp_out')
					|| ln.ends_with('img_mlp.net.0.proj') || ln.ends_with('img_mlp.net.2')
					|| ln.ends_with('txt_mlp.net.0.proj') || ln.ends_with('txt_mlp.net.2')
					|| ln.ends_with('gate_proj') || ln.ends_with('up_proj') || ln.ends_with('down_proj')
					|| ln.ends_with('q_proj') || ln.ends_with('k_proj') || ln.ends_with('v_proj')
					|| ln.ends_with('o_proj'))
		}
	}
}

// exl3_quantizable_layer_keys classifies checkpoint tensor keys into
// (quantizable_2d_linear_keys, retained_high_precision_keys) across all 8
// supported DiffusionArch variants so offline 5-bit EXL3 quantization maps
// 1-to-1 into our runtime loader.
pub fn exl3_quantizable_layer_keys(arch DiffusionArch, keys []string) ([]string, []string) {
	mut quantizable := []string{}
	mut retained := []string{}
	for k in keys {
		ns, norm := classify_single_file_namespace(k)
		if ns == .vae || is_always_retained_tensor(k, norm) {
			retained << k
			continue
		}
		if is_arch_quantizable_linear(arch, norm, ns) {
			quantizable << k
		} else {
			retained << k
		}
	}
	quantizable.sort()
	retained.sort()
	return quantizable, retained
}

// single_file_model_id strips the trailing .safetensors extension for catalog names.
pub fn single_file_model_id(name string) string {
	if name.ends_with('.safetensors') {
		return name[..name.len - '.safetensors'.len]
	}
	return name
}

pub fn dir_or_file_size_bytes(path string) u64 {
	if os.is_file(path) {
		sz := os.file_size(path)
		return if sz > 0 { sz } else { u64(0) }
	}
	if !os.is_dir(path) {
		return 0
	}
	mut total := u64(0)
	items := os.ls(path) or {
		eprintln('[diffusion] os.ls failed for ${path}: ${err}')
		return 0
	}
	for item in items {
		if item.starts_with('.') {
			continue
		}
		sub := os.join_path(path, item)
		total += dir_or_file_size_bytes(sub)
	}
	return total
}

pub fn shared_family_tag(arch DiffusionArch) string {
	return '${arch_strategy(arch).name}_shared'
}

pub fn shared_component_id(prefix string, fam string, fp string, size_bytes u64) string {
	h := sha256.hexhash('${fp}:${size_bytes}')[..12]
	return '${prefix}_${fam}_${h}'
}

// build_single_file_component_specs constructs residency specs for a single-file
// checkpoint using structural fingerprints for bundled TE/VAE so compatible
// checkpoints (e.g., two SD1.5 or two SDXL checkpoints) reuse shared components.
pub fn build_single_file_component_specs(name string, path string, shared_te_dir string, total_bytes u64) ![]media.ComponentSpec {
	part := partition_single_file_safetensors(path)!
	fam := shared_family_tag(part.arch)
	use_shared_te := shared_te_dir.trim_space().len > 0 && os.is_dir(shared_te_dir)
	te_fp, te_raw_bytes := if use_shared_te {
		sz := dir_or_file_size_bytes(shared_te_dir)
		'text_encoder_shared:${sha256.hexhash(shared_te_dir)[..12]}:${sz}', sz
	} else {
		part.text_encoder_fingerprint, part.text_encoder_bytes
	}
	vae_fp := part.vae_fingerprint
	vae_raw_bytes := part.vae_bytes
	te_bytes := if te_raw_bytes > 0 { te_raw_bytes } else { total_bytes / 5 }
	vae_bytes := if vae_raw_bytes > 0 { vae_raw_bytes } else { total_bytes / 10 }
	used_shared := te_bytes + vae_bytes
	bb_bytes := if part.backbone_bytes > 0 {
		part.backbone_bytes
	} else if total_bytes > used_shared {
		total_bytes - used_shared
	} else {
		u64(0)
	}
	bb_fp := 'backbone:${name}:${sha256.hexhash('${name}:${path}:${total_bytes}')[..16]}'
	return [
		media.ComponentSpec{
			id:          shared_component_id('te', fam, te_fp, te_bytes)
			role:        .text_encoder
			fingerprint: te_fp
			size_bytes:  te_bytes
			path:        if use_shared_te { shared_te_dir } else { path }
			shared:      true
		},
		media.ComponentSpec{
			id:          shared_component_id('vae', fam, vae_fp, vae_bytes)
			role:        .vae
			fingerprint: vae_fp
			size_bytes:  vae_bytes
			path:        path
			shared:      true
		},
		media.ComponentSpec{
			id:          'bb_${name}'
			role:        .backbone
			fingerprint: bb_fp
			size_bytes:  bb_bytes
			path:        path
			shared:      false
		},
	]
}
