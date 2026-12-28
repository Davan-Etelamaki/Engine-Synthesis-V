module diffusion

import cuda
import media
import os

// classic_controlnet_hint_strides returns the canonical 8-conv Diffusers
// ControlNet conditioning stem strides ([1, 1, 2, 1, 2, 1, 2, 1], total 8x).
pub fn classic_controlnet_hint_strides() []int {
	return canonical_controlnet_hint_strides.clone()
}

fn split_controlnet_param_suffix(key string) (string, string) {
	for sfx in ['.q_weight', '.trellis', '.suh', '.svh', '.su', '.sv', '.mcg', '.mul1', '.weight',
		'.bias'] {
		if key.ends_with(sfx) {
			return key[..key.len - sfx.len], sfx
		}
	}
	return key, ''
}

fn is_ascii_digits(s string) bool {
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

fn check_candidate_confined(root_real string, cand string) ! {
	if os.is_link(cand) || os.exists(cand) {
		if !media.path_is_inside_allowed_roots(root_real, cand) {
			return error('controlnet path escapes controlnet_dir: ${cand}')
		}
	}
}

fn is_safetensors_filename(path string) bool {
	return path.to_lower().ends_with('.safetensors')
}

// resolve_controlnet_safetensors_path safely resolves a ControlNet unit model
// name to a real .safetensors file strictly confined inside controlnet_dir.
pub fn resolve_controlnet_safetensors_path(controlnet_dir string, model_name string) !string {
	clean_dir := controlnet_dir.trim_space()
	clean_name := model_name.trim_space()
	if clean_dir.len == 0 {
		return error('controlnet_dir is not configured for controlnet ${clean_name}')
	}
	if clean_name.len == 0 {
		return error('controlnet model name must not be empty')
	}
	if clean_dir.contains('\x00') || clean_name.contains('\x00') {
		return error('controlnet path must not contain NUL bytes')
	}
	if os.is_abs_path(clean_name) || clean_name.starts_with('/') || clean_name.starts_with('\\') {
		return error('controlnet model name must be relative: ${clean_name}')
	}
	for seg in clean_name.replace('\\', '/').split('/') {
		if seg.len == 0 || seg == '..' {
			return error('controlnet model name contains invalid path segment: ${clean_name}')
		}
	}
	if !os.is_dir(clean_dir) {
		return error('controlnet_dir does not exist or is not a directory: ${clean_dir}')
	}
	root_real := os.real_path(clean_dir)
	if root_real.len == 0 {
		return error('failed to resolve canonical path for controlnet_dir: ${clean_dir}')
	}

	norm_name := clean_name.replace('\\', '/')
	mut file_candidates := []string{cap: 2}
	if is_safetensors_filename(norm_name) {
		file_candidates << os.join_path(root_real, norm_name)
	} else {
		file_candidates << os.join_path(root_real, norm_name)
		file_candidates << os.join_path(root_real, '${norm_name}.safetensors')
	}
	for cand in file_candidates {
		check_candidate_confined(root_real, cand)!
		if os.is_file(cand) && is_safetensors_filename(cand) {
			return os.real_path(cand)
		}
	}

	dir_cand := os.join_path(root_real, norm_name)
	check_candidate_confined(root_real, dir_cand)!
	if os.is_dir(dir_cand) {
		dir_real := os.real_path(dir_cand)
		model_file := os.join_path(dir_real, 'model.safetensors')
		check_candidate_confined(root_real, model_file)!
		if os.is_file(model_file) {
			return os.real_path(model_file)
		}
		mut entries := os.ls(dir_real) or { []string{} }
		entries.sort()
		for e in entries {
			if !is_safetensors_filename(e) {
				continue
			}
			full := os.join_path(dir_real, e)
			check_candidate_confined(root_real, full)!
			if os.is_file(full) {
				return os.real_path(full)
			}
		}
	}

	mut root_entries := os.ls(root_real) or { []string{} }
	root_entries.sort()
	mut ci_match := ''
	q_low := norm_name.to_lower()
	q_stem := strip_asset_quant_and_ext(norm_name)
	mut stem_matches := []string{}
	for e in root_entries {
		if !is_safetensors_filename(e) {
			continue
		}
		e_low := e.to_lower()
		base_low := e_low.all_before_last('.safetensors')
		is_ci := e_low == q_low || base_low == q_low
		is_stem := q_stem.len > 0 && strip_asset_quant_and_ext(e) == q_stem
		if !is_ci && !is_stem {
			continue
		}
		full := os.join_path(root_real, e)
		check_candidate_confined(root_real, full)!
		if !os.is_file(full) {
			continue
		}
		if is_ci {
			ci_match = full
			break
		}
		stem_matches << full
	}
	if ci_match.len > 0 {
		return os.real_path(ci_match)
	}
	if stem_matches.len == 1 {
		return os.real_path(stem_matches[0])
	}
	if stem_matches.len > 1 {
		return error('controlnet name "${clean_name}" is ambiguous in ${clean_dir} (${stem_matches.len} quant-stem matches)')
	}
	return error('controlnet safetensors not found for "${clean_name}" in ${clean_dir}')
}

fn parse_controlnet_metadata_arch(raw string) !DiffusionArch {
	val := raw.trim_space().to_lower()
	return match val {
		'sd15', 'sd1.5', 'sd_15', 'sd15_controlnet', 'sd_1_5' { .sd15 }
		'sdxl', 'sd_xl', 'sdxl_controlnet' { .sdxl }
		else { error('unsupported ControlNet exl3_arch metadata "${raw}"') }
	}
}

fn controlnet_expected_ctx_dim(arch DiffusionArch) int {
	return match arch {
		.sd15 { 768 }
		.sdxl { 2048 }
		else { 0 }
	}
}

// validate_classic_controlnet_arch verifies that a ControlNet safetensors header
// matches the target SD1.5 or SDXL UNet architecture (metadata and tensor shapes).
pub fn validate_classic_controlnet_arch(hdr &SafetensorsHeader, expected_arch DiffusionArch) ! {
	if expected_arch != .sd15 && expected_arch != .sdxl {
		return error('validate_classic_controlnet_arch: unsupported target arch ${expected_arch.str()}')
	}
	expected_ctx := controlnet_expected_ctx_dim(expected_arch)
	meta_raw := (hdr.metadata['exl3_arch'] or { '' }).trim_space()
	has_meta := meta_raw.len > 0
	if has_meta {
		meta_arch := parse_controlnet_metadata_arch(meta_raw)!
		if meta_arch != expected_arch {
			return error('ControlNet arch mismatch: file declares ${meta_arch.str()}, target runtime is ${expected_arch.str()}')
		}
	}
	mut has_add_emb := false
	mut ctx_dim := 0
	for k, info in hdr.tensors {
		norm := normalize_classic_controlnet_key(k)
		if norm.starts_with('add_embedding.') || norm.starts_with('label_emb.') {
			has_add_emb = true
		}
		if norm.contains('.attn2.to_k.') {
			mut detected := 0
			if norm.ends_with('.attn2.to_k.weight') && info.shape.len == 2 {
				if info.shape[1] <= 0 || info.shape[1] > i64(2147483647) {
					return error('ControlNet header has invalid attn2.to_k.weight dim ${info.shape[1]}')
				}
				detected = int(info.shape[1])
			} else if (norm.ends_with('.attn2.to_k.suh') || norm.ends_with('.attn2.to_k.su'))
				&& info.shape.len >= 1 {
				if info.shape[0] <= 0 || info.shape[0] > i64(2147483647) {
					return error('ControlNet header has invalid attn2.to_k dim ${info.shape[0]}')
				}
				detected = int(info.shape[0])
			}
			if detected > 0 {
				if ctx_dim > 0 && ctx_dim != detected {
					return error('ControlNet header has inconsistent attn2.to_k cross-attention dims (${ctx_dim} vs ${detected})')
				}
				ctx_dim = detected
			}
		}
	}
	if expected_arch == .sd15 && has_add_emb {
		return error('ControlNet arch mismatch: add_embedding present (SDXL), target runtime is sd15')
	}
	if ctx_dim > 0 && ctx_dim != expected_ctx {
		return error('ControlNet arch mismatch: cross-attention dim ${ctx_dim} != expected ${expected_ctx} for ${expected_arch.str()}')
	}
	if !has_meta && !has_add_emb && ctx_dim == 0 {
		return error('ControlNet arch verification failed: no exl3_arch, add_embedding, or attn2.to_k tensors found')
	}
}

fn parse_controlnet_arch_label(raw string) string {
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

// classify_controlnet_arch_from_path performs a fast header-only safetensors
// inspection (supporting direct .safetensors files or directories containing
// model.safetensors / *.safetensors). Never loads tensor payloads.
pub fn classify_controlnet_arch_from_path(path string) string {
	clean := path.trim_space()
	if clean.len == 0 {
		return 'unknown'
	}
	mut target := clean
	if os.is_dir(clean) {
		model_file := os.join_path(clean, 'model.safetensors')
		if os.is_file(model_file) {
			target = model_file
		} else {
			mut entries := os.ls(clean) or { return 'unknown' }
			entries.sort()
			mut found := ''
			for e in entries {
				if is_safetensors_filename(e) {
					full := os.join_path(clean, e)
					if os.is_file(full) {
						found = full
						break
					}
				}
			}
			if found.len == 0 {
				return 'unknown'
			}
			target = found
		}
	}
	if !os.is_file(target) || !is_safetensors_filename(target) {
		return 'unknown'
	}
	hdr := read_safetensors_header(target) or { return 'unknown' }
	return classify_controlnet_arch_from_header(&hdr)
}

fn collect_active_unet_controlnet_models(plan &WorkflowPlan) ![]string {
	mut seen := map[string]bool{}
	mut models := []string{}
	if plan == unsafe { nil } {
		return models
	}
	for st in plan.stages {
		for u in st.controlnets {
			if !u.enabled {
				continue
			}
			if !is_finite_f32(u.weight) || u.weight < 0.0 || u.weight > 4.0 {
				return error('controlnet "${u.model}" has invalid weight ${u.weight} (must be finite in [0, 4])')
			}
			if u.weight == 0.0 {
				continue
			}
			name := u.model.trim_space()
			if name.len == 0 {
				return error('active controlnet unit has empty model name')
			}
			if name !in seen {
				seen[name] = true
				models << name
			}
		}
	}
	return models
}

fn has_unsupported_exl3_qweight_suffix(hdr &SafetensorsHeader) string {
	for k, _ in hdr.tensors {
		if k.ends_with('.q_weight') || k.ends_with('.su') || k.ends_with('.sv') {
			return k
		}
	}
	return ''
}

fn track_max_bf16_tensor_bytes(cur_max u64, dtype string, bytes u64) u64 {
	if is_bf16_dtype(dtype) && bytes > cur_max {
		return bytes
	}
	return cur_max
}

fn load_gpu_classic_controlnet_weights(path string, arch DiffusionArch, stream cuda.Stream) !GpuModelWeights {
	hdr := read_safetensors_header(path)!
	validate_classic_controlnet_arch(&hdr, arch)!
	if bad_key := has_unsupported_exl3_qweight_suffix_opt(&hdr) {
		return error('controlnet ${path} uses unsupported EXL3 tensor layout (${bad_key}); runtime requires .trellis/.suh/.svh triplets')
	}
	mut exl3_prefixes := []string{}
	mut exl3_seen := map[string]bool{}
	mut keys := hdr.tensors.keys()
	keys.sort()
	for k in keys {
		for sfx in ['.trellis', '.suh', '.svh'] {
			if k.ends_with(sfx) {
				pfx := k[..k.len - sfx.len]
				if pfx.len == 0 {
					return error('controlnet ${path} has empty EXL3 layer prefix for ${k}')
				}
				if pfx !in exl3_seen {
					exl3_seen[pfx] = true
					exl3_prefixes << pfx
				}
				break
			}
		}
	}
	mut w := GpuModelWeights{
		arch:                arch
		fp8_stream:          stream
		allow_unscaled_fp8:  detect_unscaled_fp8_policy(&hdr)
		use_native_fp8_gemm: detect_native_fp8_gemm_policy(&hdr)
		svdquant_group_size: detect_svdquant_group_size(&hdr)
	}
	mut extra_ptrs := []voidptr{}
	mut stage := []u8{len: int(gpu_weights_chunk_bytes)}
	mut max_bf16 := u64(0)
	mut exl3_descs := []Exl3LinearDesc{cap: exl3_prefixes.len}

	mut f := os.open(path)!
	defer {
		f.close()
	}

	for pfx in exl3_prefixes {
		desc := build_single_file_exl3_desc(&hdr, pfx) or {
			rollback_gpu_load(mut w, mut extra_ptrs)
			return err
		}
		norm_name := normalize_classic_controlnet_key(desc.name)
		if norm_name in w.exl3_layers {
			rollback_gpu_load(mut w, mut extra_ptrs)
			return error('controlnet ${path} has duplicate normalized EXL3 key ${norm_name}')
		}
		t_buf := stream_tensor_to_gpu(mut f, &hdr, desc.trellis_key, mut stage, stream) or {
			rollback_gpu_load(mut w, mut extra_ptrs)
			return err
		}
		extra_ptrs << t_buf.dev_ptr
		suh_buf := stream_tensor_to_gpu(mut f, &hdr, desc.suh_key, mut stage, stream) or {
			rollback_gpu_load(mut w, mut extra_ptrs)
			return err
		}
		extra_ptrs << suh_buf.dev_ptr
		svh_buf := stream_tensor_to_gpu(mut f, &hdr, desc.svh_key, mut stage, stream) or {
			rollback_gpu_load(mut w, mut extra_ptrs)
			return err
		}
		extra_ptrs << svh_buf.dev_ptr
		layer_bytes := checked_add_u64(checked_add_u64(t_buf.bytes, suh_buf.bytes) or {
			rollback_gpu_load(mut w, mut extra_ptrs)
			return err
		}, svh_buf.bytes) or {
			rollback_gpu_load(mut w, mut extra_ptrs)
			return err
		}
		w.total_vram_bytes = checked_add_u64(w.total_vram_bytes, layer_bytes) or {
			rollback_gpu_load(mut w, mut extra_ptrs)
			return err
		}
		w.exl3_layers[norm_name] = GpuExl3Layer{
			name:         norm_name
			trellis:      t_buf.dev_ptr
			suh:          suh_buf.dev_ptr
			svh:          svh_buf.dev_ptr
			in_features:  desc.in_features
			out_features: desc.out_features
			bits:         desc.bits_per_weight
			codebook_id:  desc.codebook_id
			total_bytes:  layer_bytes
		}
		extra_ptrs.clear()
		exl3_descs << desc
	}

	for k in keys {
		if is_exl3_aux_suffix(k) {
			continue
		}
		norm_k := normalize_classic_controlnet_key(k)
		if norm_k in w.dense_tensors {
			rollback_gpu_load(mut w, mut extra_ptrs)
			return error('controlnet ${path} has duplicate normalized dense key ${norm_k}')
		}
		buf := stream_tensor_to_gpu(mut f, &hdr, k, mut stage, stream) or {
			rollback_gpu_load(mut w, mut extra_ptrs)
			return err
		}
		norm_buf := GpuTensorBuf{
			name:    norm_k
			dev_ptr: buf.dev_ptr
			bytes:   buf.bytes
			dtype:   buf.dtype
			shape:   buf.shape
		}
		max_bf16 = track_max_bf16_tensor_bytes(max_bf16, norm_buf.dtype, norm_buf.bytes)
		w.total_vram_bytes = checked_add_u64(w.total_vram_bytes, norm_buf.bytes) or {
			cuda.free_device(norm_buf.dev_ptr)
			rollback_gpu_load(mut w, mut extra_ptrs)
			return err
		}
		w.dense_tensors[norm_k] = norm_buf
	}

	ws_bytes := if exl3_descs.len > 0 {
		compute_exl3_workspace_bytes(exl3_descs, max_bf16, gpu_weights_default_workspace_rows) or {
			rollback_gpu_load(mut w, mut extra_ptrs)
			return err
		}
	} else {
		compute_bounded_cast_bytes(max_bf16)
	}
	if ws_bytes > 0 {
		ensure_gpu_workspace(mut w, ws_bytes) or {
			rollback_gpu_load(mut w, mut extra_ptrs)
			return err
		}
	}
	return w
}

fn has_unsupported_exl3_qweight_suffix_opt(hdr &SafetensorsHeader) ?string {
	bad := has_unsupported_exl3_qweight_suffix(hdr)
	if bad.len > 0 {
		return bad
	}
	return none
}

// resolve_live_unet_controlnets resolves, validates, and loads all active
// (weight > 0) Classic ControlNet safetensors referenced by plan for SD1.5/SDXL.
// When eng != nil, weights are cached in eng.gpu_controlnet_cache under LRU
// control (caller must NOT free cached weights per request); when eng == nil,
// weights are loaded uncached and owned by the caller.
pub fn resolve_live_unet_controlnets(eng_opt &DiffusionEngine, controlnet_dir string, plan &WorkflowPlan, arch DiffusionArch, stream cuda.Stream) ![]GpuClassicControlNet {
	models := collect_active_unet_controlnet_models(plan)!
	if models.len == 0 {
		return []GpuClassicControlNet{}
	}
	if arch != .sd15 && arch != .sdxl {
		return error('resolve_live_unet_controlnets: unsupported arch ${arch.str()}')
	}
	mut paths := []string{cap: models.len}
	mut pinned := map[string]bool{}
	for name in models {
		path := resolve_controlnet_safetensors_path(controlnet_dir, name)!
		hdr := read_safetensors_header(path)!
		validate_classic_controlnet_arch(&hdr, arch)!
		paths << path
		pinned[name.trim_space()] = true
	}
	if eng_opt != unsafe { nil } {
		mut eng := unsafe { eng_opt }
		for i, name in models {
			eng.load_gpu_controlnet_cached_pinned(name, paths[i], arch, pinned, stream)!
		}
		mut out := []GpuClassicControlNet{cap: models.len}
		for name in models {
			key := name.trim_space()
			w := eng.gpu_controlnet_cache[key] or {
				return error('resolve_live_unet_controlnets: ${key} missing from gpu_controlnet_cache after load')
			}
			out << GpuClassicControlNet{
				name:         name
				hint_strides: classic_controlnet_hint_strides()
				weights:      w
			}
		}
		return out
	}
	$if cuda ? {
		mut loaded := []GpuClassicControlNet{cap: models.len}
		for i, name in models {
			w_val := load_gpu_classic_controlnet_weights(paths[i], arch, stream) or {
				free_live_unet_controlnets(mut loaded, stream)
				return err
			}
			w_ptr := &GpuModelWeights{
				...w_val
			}
			loaded << GpuClassicControlNet{
				name:         name
				hint_strides: classic_controlnet_hint_strides()
				weights:      w_ptr
			}
		}
		return loaded
	} $else {
		return error('resolve_live_unet_controlnets: loading ControlNet weights onto GPU requires a CUDA build (${models.join(', ')})')
	}
}

// load_gpu_controlnet_cached_pinned loads a validated classic ControlNet into
// e.gpu_controlnet_cache (or updates its LRU position on hit) while keeping
// pinned keys resident under e.cfg.controlnet_cache_bytes.
fn (mut e DiffusionEngine) load_gpu_controlnet_cached_pinned(name string, path string, arch DiffusionArch, pinned map[string]bool, stream cuda.Stream) ! {
	key := name.trim_space()
	if key.len == 0 {
		return error('load_gpu_controlnet_cached: controlnet name must not be empty')
	}
	if path.trim_space().len == 0 || !os.is_file(path) {
		return error('load_gpu_controlnet_cached: file does not exist for ${key}: ${path}')
	}
	file_sz := os.file_size(path)
	if e.cfg.controlnet_cache_bytes > 0 && file_sz > e.cfg.controlnet_cache_bytes {
		return error('load_gpu_controlnet_cached: controlnet ${key} (${file_sz}B) exceeds controlnet_cache_bytes (${e.cfg.controlnet_cache_bytes}B)')
	}
	if key in e.gpu_controlnet_cache {
		e.controlnet_seq++
		mut meta := e.controlnet_lru[key] or { CachedAssetMeta{} }
		if w := e.gpu_controlnet_cache[key] {
			if w.total_vram_bytes > 0 {
				meta.size_bytes = w.total_vram_bytes
			}
		}
		meta.seq = e.controlnet_seq
		e.controlnet_lru[key] = meta
		return
	}
	hdr := read_safetensors_header(path)!
	validate_classic_controlnet_arch(&hdr, arch)!
	$if cuda ? {
		w_val := load_gpu_classic_controlnet_weights(path, arch, stream)!
		e.controlnet_seq++
		sz := if w_val.total_vram_bytes > 0 { w_val.total_vram_bytes } else { file_sz }
		e.gpu_controlnet_cache[key] = &GpuModelWeights{
			...w_val
		}
		e.controlnet_lru[key] = CachedAssetMeta{
			size_bytes: sz
			seq:        e.controlnet_seq
		}
		evict_gpu_cache_lru(mut e.gpu_controlnet_cache, mut e.controlnet_lru,
			e.cfg.controlnet_cache_bytes, pinned, stream)
	} $else {
		return error('load_gpu_controlnet_cached: loading ControlNet weights onto GPU requires a CUDA build (${key})')
	}
}

// free_live_unet_controlnets synchronizes stream and frees all device-resident
// weights owned by cns, clearing the slice so callers cannot double-free.
fn free_live_unet_controlnets(mut cns []GpuClassicControlNet, stream cuda.Stream) {
	if cns.len == 0 {
		return
	}
	$if cuda ? {
		if stream != unsafe { nil } {
			sync_stream_log(stream, 'free_live_unet_controlnets')
		}
	}
	for cn in cns {
		if cn.weights != unsafe { nil } {
			mut w := unsafe { cn.weights }
			free_gpu_weights(mut w)
		}
	}
	cns.clear()
}

// normalize_sd35_controlnet_key maps Diffusers or native SD3.5 ControlNet keys
// to the canonical keys consumed by sd35_controlnet_residuals_gpu.
fn normalize_sd35_controlnet_key(key string) string {
	raw_base, sfx := split_controlnet_param_suffix(key)
	base := if raw_base.starts_with('controlnet.') {
		raw_base['controlnet.'.len..]
	} else {
		raw_base
	}
	if base == 'pos_embed.proj' || base == 'controlnet_cond_embedding' {
		return 'control_proj${sfx}'
	}
	if base.starts_with('transformer_blocks.') {
		return 'joint_blocks.' + base['transformer_blocks.'.len..] + sfx
	}
	if base.starts_with('controlnet_blocks.') {
		return 'zero_out_projs.' + base['controlnet_blocks.'.len..] + sfx
	}
	return '${base}${sfx}'
}

// validate_sd35_controlnet_header verifies that hdr describes a valid SD3.5
// MMDiT ControlNet checkpoint and returns its joint block count (>= 1).
fn validate_sd35_controlnet_header(hdr &SafetensorsHeader) !int {
	for meta_key in ['exl3_arch', 'modelspec.architecture', 'arch'] {
		if raw := hdr.metadata[meta_key] {
			parsed := parse_controlnet_arch_label(raw)
			if parsed.len > 0 && parsed != 'sd35' {
				return error('SD3.5 ControlNet arch mismatch: file declares ${parsed}, expected sd35')
			}
		}
	}
	mut has_control_proj := false
	mut max_block_idx := -1
	for k, _ in hdr.tensors {
		norm := normalize_sd35_controlnet_key(k)
		if norm.starts_with('control_proj.') {
			has_control_proj = true
		}
		for pfx in ['joint_blocks.', 'zero_out_projs.'] {
			if norm.starts_with(pfx) {
				rest := norm[pfx.len..]
				dot := rest.index_u8(`.`)
				idx_str := if dot >= 0 { rest[..dot] } else { rest }
				if is_ascii_digits(idx_str) {
					bi := idx_str.int()
					if bi > max_block_idx {
						max_block_idx = bi
					}
				}
			}
		}
	}
	if !has_control_proj {
		return error('SD3.5 ControlNet header missing control_proj (or pos_embed.proj) tensor')
	}
	if max_block_idx < 0 {
		return error('SD3.5 ControlNet header contains zero joint_blocks / zero_out_projs layers')
	}
	return max_block_idx + 1
}

fn load_gpu_sd35_controlnet_weights(path string, stream cuda.Stream) !(GpuModelWeights, int) {
	hdr := read_safetensors_header(path)!
	num_blocks := validate_sd35_controlnet_header(&hdr)!
	if bad_key := has_unsupported_exl3_qweight_suffix_opt(&hdr) {
		return error('SD3.5 controlnet ${path} uses unsupported EXL3 tensor layout (${bad_key}); runtime requires .trellis/.suh/.svh triplets')
	}
	mut exl3_prefixes := []string{}
	mut exl3_seen := map[string]bool{}
	mut keys := hdr.tensors.keys()
	keys.sort()
	for k in keys {
		for sfx in ['.trellis', '.suh', '.svh'] {
			if k.ends_with(sfx) {
				pfx := k[..k.len - sfx.len]
				if pfx.len == 0 {
					return error('SD3.5 controlnet ${path} has empty EXL3 layer prefix for ${k}')
				}
				if pfx !in exl3_seen {
					exl3_seen[pfx] = true
					exl3_prefixes << pfx
				}
				break
			}
		}
	}
	mut w := GpuModelWeights{
		arch:                .sd35
		fp8_stream:          stream
		allow_unscaled_fp8:  detect_unscaled_fp8_policy(&hdr)
		use_native_fp8_gemm: detect_native_fp8_gemm_policy(&hdr)
		svdquant_group_size: detect_svdquant_group_size(&hdr)
	}
	mut extra_ptrs := []voidptr{}
	mut stage := []u8{len: int(gpu_weights_chunk_bytes)}
	mut max_bf16 := u64(0)
	mut exl3_descs := []Exl3LinearDesc{cap: exl3_prefixes.len}
	mut f := os.open(path)!
	defer { f.close() }
	for pfx in exl3_prefixes {
		desc := build_single_file_exl3_desc(&hdr, pfx) or {
			rollback_gpu_load(mut w, mut extra_ptrs)
			return err
		}
		norm_name := normalize_sd35_controlnet_key(desc.name)
		t_buf := stream_tensor_to_gpu(mut f, &hdr, desc.trellis_key, mut stage, stream) or {
			rollback_gpu_load(mut w, mut extra_ptrs)
			return err
		}
		extra_ptrs << t_buf.dev_ptr
		suh_buf := stream_tensor_to_gpu(mut f, &hdr, desc.suh_key, mut stage, stream) or {
			rollback_gpu_load(mut w, mut extra_ptrs)
			return err
		}
		extra_ptrs << suh_buf.dev_ptr
		svh_buf := stream_tensor_to_gpu(mut f, &hdr, desc.svh_key, mut stage, stream) or {
			rollback_gpu_load(mut w, mut extra_ptrs)
			return err
		}
		extra_ptrs << svh_buf.dev_ptr
		layer_bytes := checked_add_u64(checked_add_u64(t_buf.bytes, suh_buf.bytes) or {
			rollback_gpu_load(mut w, mut extra_ptrs)
			return err
		}, svh_buf.bytes) or {
			rollback_gpu_load(mut w, mut extra_ptrs)
			return err
		}
		w.total_vram_bytes = checked_add_u64(w.total_vram_bytes, layer_bytes) or {
			rollback_gpu_load(mut w, mut extra_ptrs)
			return err
		}
		w.exl3_layers[norm_name] = GpuExl3Layer{
			name:         norm_name
			trellis:      t_buf.dev_ptr
			suh:          suh_buf.dev_ptr
			svh:          svh_buf.dev_ptr
			in_features:  desc.in_features
			out_features: desc.out_features
			bits:         desc.bits_per_weight
			codebook_id:  desc.codebook_id
			total_bytes:  layer_bytes
		}
		extra_ptrs.clear()
		exl3_descs << desc
	}
	for k in keys {
		if is_exl3_aux_suffix(k) {
			continue
		}
		norm_k := normalize_sd35_controlnet_key(k)
		buf := stream_tensor_to_gpu(mut f, &hdr, k, mut stage, stream) or {
			rollback_gpu_load(mut w, mut extra_ptrs)
			return err
		}
		norm_buf := GpuTensorBuf{
			name:    norm_k
			dev_ptr: buf.dev_ptr
			bytes:   buf.bytes
			dtype:   buf.dtype
			shape:   buf.shape
		}
		max_bf16 = track_max_bf16_tensor_bytes(max_bf16, norm_buf.dtype, norm_buf.bytes)
		w.total_vram_bytes = checked_add_u64(w.total_vram_bytes, norm_buf.bytes) or {
			cuda.free_device(norm_buf.dev_ptr)
			rollback_gpu_load(mut w, mut extra_ptrs)
			return err
		}
		w.dense_tensors[norm_k] = norm_buf
	}
	ws_bytes := if exl3_descs.len > 0 {
		compute_exl3_workspace_bytes(exl3_descs, max_bf16, gpu_weights_default_workspace_rows) or {
			rollback_gpu_load(mut w, mut extra_ptrs)
			return err
		}
	} else {
		compute_bounded_cast_bytes(max_bf16)
	}
	if ws_bytes > 0 {
		ensure_gpu_workspace(mut w, ws_bytes) or {
			rollback_gpu_load(mut w, mut extra_ptrs)
			return err
		}
	}
	return w, num_blocks
}

fn (mut e DiffusionEngine) load_gpu_sd35_controlnet_cached_pinned(name string, path string, pinned map[string]bool, stream cuda.Stream) !int {
	key := name.trim_space()
	if key.len == 0 {
		return error('load_gpu_sd35_controlnet_cached: controlnet name must not be empty')
	}
	if path.trim_space().len == 0 || !os.is_file(path) {
		return error('load_gpu_sd35_controlnet_cached: file does not exist for ${key}: ${path}')
	}
	hdr := read_safetensors_header(path)!
	num_blocks := validate_sd35_controlnet_header(&hdr)!
	file_sz := os.file_size(path)
	if e.cfg.controlnet_cache_bytes > 0 && file_sz > e.cfg.controlnet_cache_bytes {
		return error('load_gpu_sd35_controlnet_cached: controlnet ${key} (${file_sz}B) exceeds controlnet_cache_bytes (${e.cfg.controlnet_cache_bytes}B)')
	}
	if key in e.gpu_controlnet_cache {
		e.controlnet_seq++
		mut meta := e.controlnet_lru[key] or { CachedAssetMeta{} }
		if w := e.gpu_controlnet_cache[key] {
			if w.total_vram_bytes > 0 {
				meta.size_bytes = w.total_vram_bytes
			}
		}
		meta.seq = e.controlnet_seq
		e.controlnet_lru[key] = meta
		return num_blocks
	}
	$if cuda ? {
		w_val, nb := load_gpu_sd35_controlnet_weights(path, stream)!
		e.controlnet_seq++
		sz := if w_val.total_vram_bytes > 0 { w_val.total_vram_bytes } else { file_sz }
		e.gpu_controlnet_cache[key] = &GpuModelWeights{
			...w_val
		}
		e.controlnet_lru[key] = CachedAssetMeta{
			size_bytes: sz
			seq:        e.controlnet_seq
		}
		evict_gpu_cache_lru(mut e.gpu_controlnet_cache, mut e.controlnet_lru,
			e.cfg.controlnet_cache_bytes, pinned, stream)
		return nb
	} $else {
		return error('load_gpu_sd35_controlnet_cached: loading SD3.5 ControlNet weights onto GPU requires a CUDA build (${key})')
	}
}

fn free_live_sd35_controlnets(mut cns []GpuSd35ControlNet, stream cuda.Stream) {
	if cns.len == 0 {
		return
	}
	$if cuda ? {
		if stream != unsafe { nil } {
			sync_stream_log(stream, 'free_live_sd35_controlnets')
		}
	}
	for cn in cns {
		if cn.weights != unsafe { nil } {
			mut w := unsafe { cn.weights }
			free_gpu_weights(mut w)
		}
	}
	cns.clear()
}

// resolve_live_sd35_controlnets resolves, validates, and loads all active
// (weight > 0) SD3.5 MMDiT ControlNet safetensors referenced by plan.
fn resolve_live_sd35_controlnets(eng_opt &DiffusionEngine, controlnet_dir string, plan &WorkflowPlan, stream cuda.Stream) ![]GpuSd35ControlNet {
	models := collect_active_unet_controlnet_models(plan)!
	if models.len == 0 {
		return []GpuSd35ControlNet{}
	}
	mut paths := []string{cap: models.len}
	mut block_counts := []int{cap: models.len}
	mut pinned := map[string]bool{}
	for name in models {
		path := resolve_controlnet_safetensors_path(controlnet_dir, name)!
		hdr := read_safetensors_header(path)!
		nb := validate_sd35_controlnet_header(&hdr)!
		paths << path
		block_counts << nb
		pinned[name.trim_space()] = true
	}
	if eng_opt != unsafe { nil } {
		mut eng := unsafe { eng_opt }
		for i, name in models {
			block_counts[i] = eng.load_gpu_sd35_controlnet_cached_pinned(name, paths[i], pinned,
				stream)!
		}
		mut out := []GpuSd35ControlNet{cap: models.len}
		for i, name in models {
			key := name.trim_space()
			w := eng.gpu_controlnet_cache[key] or {
				return error('resolve_live_sd35_controlnets: ${key} missing from gpu_controlnet_cache after load')
			}
			out << GpuSd35ControlNet{
				name:       name
				num_blocks: block_counts[i]
				weights:    w
			}
		}
		return out
	}
	$if cuda ? {
		mut loaded := []GpuSd35ControlNet{cap: models.len}
		for i, name in models {
			w_val, nb := load_gpu_sd35_controlnet_weights(paths[i], stream) or {
				free_live_sd35_controlnets(mut loaded, stream)
				return err
			}
			w_ptr := &GpuModelWeights{
				...w_val
			}
			loaded << GpuSd35ControlNet{
				name:       name
				num_blocks: nb
				weights:    w_ptr
			}
		}
		return loaded
	} $else {
		return error('resolve_live_sd35_controlnets: loading SD3.5 ControlNet weights onto GPU requires a CUDA build (${models.join(', ')})')
	}
}
