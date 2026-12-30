module engine

import crypto.sha256
import cuda
import os
import media
import diffusion.core
import diffusion.gpu_pipeline
import diffusion.gpu_weights
import diffusion.imaging
import diffusion.preproc

fn component_fingerprint(model_dir string, subdir string, fallback_tag string) (string, u64) {
	sub_path := os.join_path(model_dir, subdir)
	if os.is_dir(sub_path) {
		cfg_path := os.join_path(sub_path, 'config.json')
		sz := core.dir_or_file_size_bytes(sub_path)
		if os.is_file(cfg_path) {
			if cfg_bytes := os.read_bytes(cfg_path) {
				digest := sha256.hexhash(cfg_bytes.bytestr())
				return '${subdir}:${digest[..16]}:${sz}', sz
			}
		}
		return '${subdir}:${fallback_tag}:${sz}', sz
	}
	return '${subdir}:${fallback_tag}', 0
}

fn build_model_component_specs(name string, model_dir string, shared_te_dir string, arch core.DiffusionArch, total_bytes u64) []media.ComponentSpec {
	fam := core.shared_family_tag(arch)
	use_shared_te := shared_te_dir.trim_space().len > 0 && os.is_dir(shared_te_dir)
	te_base_dir := if use_shared_te { shared_te_dir } else { model_dir }
	te_sub := if use_shared_te { '' } else { 'text_encoder' }
	te_fp, te_dir_sz := if use_shared_te {
		sz := core.dir_or_file_size_bytes(shared_te_dir)
		'text_encoder_shared:${sha256.hexhash(shared_te_dir)[..12]}:${sz}', sz
	} else {
		component_fingerprint(model_dir, 'text_encoder', fam)
	}
	vae_fp, vae_dir_sz := component_fingerprint(model_dir, 'vae', fam)
	// When component subdirs are empty/metadata-only, partition total_bytes conservatively.
	te_bytes := if te_dir_sz > 0 { te_dir_sz } else { total_bytes / 5 }
	vae_bytes := if vae_dir_sz > 0 { vae_dir_sz } else { total_bytes / 10 }
	used_shared := te_bytes + vae_bytes
	bb_bytes := if total_bytes > used_shared { total_bytes - used_shared } else { u64(0) }
	bb_fp := 'backbone:${name}:${sha256.hexhash('${name}:${model_dir}:${total_bytes}')[..16]}'
	return [
		media.ComponentSpec{
			id:          core.shared_component_id('te', fam, te_fp, te_bytes)
			role:        .text_encoder
			fingerprint: te_fp
			size_bytes:  te_bytes
			path:        if te_sub.len > 0 {
				os.join_path(te_base_dir, te_sub)
			} else {
				te_base_dir
			}
			shared:      true
		},
		media.ComponentSpec{
			id:          core.shared_component_id('vae', fam, vae_fp, vae_bytes)
			role:        .vae
			fingerprint: vae_fp
			size_bytes:  vae_bytes
			path:        os.join_path(model_dir, 'vae')
			shared:      true
		},
		media.ComponentSpec{
			id:          'bb_${name}'
			role:        .backbone
			fingerprint: bb_fp
			size_bytes:  bb_bytes
			path:        model_dir
			shared:      false
		},
	]
}

// refresh_assets performs mtime-based auto-discovery across models, LoRAs,
// embeddings, and ControlNets with zero restart required.
pub fn (mut e DiffusionEngine) refresh_assets() !AssetRefreshReport {
	mut errs := []string{}
	changed := e.residency.refresh() or {
		errs << 'residency refresh error: ${err}'
		0
	}
	mut emb_updated := 0
	if e.cfg.embeddings_dir.len > 0 && os.is_dir(e.cfg.embeddings_dir) {
		emb_updated = e.embeddings.refresh_dir(e.cfg.embeddings_dir) or {
			errs << 'embeddings refresh error: ${err}'
			0
		}
	}
	// Detect architectures for newly discovered or modified model dirs or single-file .safetensors.
	model_assets := e.residency.list_assets(.backbone)
	mut live_names := map[string]bool{}
	for a in model_assets {
		is_sf := os.is_file(a.path) && a.path.ends_with('.safetensors')
		display_name := if is_sf { core.single_file_model_id(a.name) } else { a.name }
		live_names[a.name] = true
		live_names[display_name] = true
		prev_mtime := e.model_mtimes[a.name] or { i64(-1) }
		if prev_mtime != a.mtime_sec || a.name !in e.model_archs {
			if os.is_dir(a.path) {
				arch_name := detect_diffusion_arch_name(a.path) or {
					errs << 'arch detection failed for ${a.name}: ${err}'
					continue
				}
				arch := core.parse_diffusion_arch(arch_name) or {
					errs << 'arch parse failed for ${a.name}: ${err}'
					continue
				}
				e.model_archs[a.name] = arch
				if gpu_pipeline.resolve_nested_quant_dir(a.path).len > 0 {
					_ = inspect_exl3_model_dir(a.path, arch) or {
						errs << 'exl3 manifest validation warning for ${a.name}: ${err}'
						0
					}
				}
			} else if is_sf {
				part := core.partition_single_file_safetensors(a.path) or {
					errs << 'single-file validation failed for ${a.name}: ${err}'
					continue
				}
				e.model_archs[a.name] = part.arch
			}
			e.model_paths[a.name] = a.path
			e.model_sizes[a.name] = a.size_bytes
			e.model_mtimes[a.name] = a.mtime_sec
			if arch := e.model_archs[a.name] {
				e.pipelines.register(media.MediaPipelineInfo{
					id:                  a.name
					kind:                .image
					arch:                arch.str()
					supports_rgba:       arch.supports_rgba()
					supports_edit:       true
					supports_controlnet: true
				}) or {
					errs << 'pipeline registration failed for ${a.name}: ${err}'
				}
			}
		}
	}
	nested_changed := scan_nested_manifest_models(mut e, mut live_names, mut errs)
	// Remove deleted disk-only pipelines so catalog stays synchronized.
	for info in e.pipelines.list_by_kind(.image) {
		if info.id !in live_names && info.id !in e.backends_by_model {
			e.pipelines.unregister(info.id)
		}
	}
	mut stale_paths := []string{}
	for name, _ in e.model_paths {
		if name !in live_names && name !in e.backends_by_model {
			stale_paths << name
		}
	}
	for name in stale_paths {
		e.model_paths.delete(name)
		e.model_archs.delete(name)
		e.model_sizes.delete(name)
		e.model_mtimes.delete(name)
	}
	// Prune deleted LoRA and ControlNet adapters from GPU/LRU caches.
	mut live_loras := map[string]bool{}
	mut live_lora_paths := map[string]bool{}
	for a in e.residency.list_assets(.lora) {
		live_loras[a.name] = true
		live_loras[a.name.all_before_last('.safetensors')] = true
		live_lora_paths[a.path] = true
		if rp := media.resolve_confined_safetensors_path(e.cfg.lora_dir, a.path) {
			live_lora_paths[rp] = true
		}
	}
	mut live_cns := map[string]bool{}
	mut live_cn_paths := map[string]bool{}
	for a in e.residency.list_assets(.controlnet) {
		live_cns[a.name] = true
		live_cns[a.name.all_before_last('.safetensors')] = true
		live_cn_paths[a.path] = true
		if rp := media.resolve_confined_safetensors_path(e.cfg.controlnet_dir, a.path) {
			live_cn_paths[rp] = true
		}
	}
	mut stale_loras := []string{}
	for k in e.gpu_lora_cache.keys() {
		if k in live_loras || is_live_ctrl_lora_cache_key(k, live_lora_paths, live_cn_paths,
			e.cfg.lora_dir, e.cfg.controlnet_dir) {
			continue
		}
		stale_loras << k
	}
	for k in e.lora_lru.keys() {
		if k in live_loras || k in stale_loras || is_live_ctrl_lora_cache_key(k, live_lora_paths,
			live_cn_paths, e.cfg.lora_dir, e.cfg.controlnet_dir) {
			continue
		}
		stale_loras << k
	}
	for k in stale_loras {
		e.evict_adapter('lora', k)
	}
	mut stale_cns := []string{}
	for k in e.gpu_controlnet_cache.keys() {
		if k !in live_cns {
			stale_cns << k
		}
	}
	for k in e.controlnet_lru.keys() {
		if k !in live_cns && k !in stale_cns {
			stale_cns << k
		}
	}
	for k in stale_cns {
		e.evict_adapter('controlnet', k)
	}
	if e.cfg.text_encoder_dir.trim_space().len > 0 && os.is_dir(e.cfg.text_encoder_dir) {
		te_arch := if e.has_active_model { e.active_arch } else { core.DiffusionArch.qwen_image_21 }
		_ = inspect_text_encoder_exl3_dir(e.cfg.text_encoder_dir, te_arch) or {
			errs << 'text_encoder_dir EXL3 validation warning: ${err}'
			0
		}
	}
	return AssetRefreshReport{
		models_count:       e.list_models().len
		loras_count:        e.list_loras().len
		embeddings_count:   e.list_embeddings().len
		controlnets_count:  e.list_controlnets().len
		residency_changed:  changed + nested_changed
		embeddings_updated: emb_updated
		errors:             errs
	}
}

fn is_live_ctrl_lora_cache_key(key string, live_lora_paths map[string]bool, live_cn_paths map[string]bool, lora_dir string, controlnet_dir string) bool {
	if !key.starts_with('ctrl_lora:') {
		return false
	}
	cl_path := key['ctrl_lora:'.len..]
	if cl_path.len == 0 {
		return false
	}
	if cl_path in live_lora_paths || cl_path in live_cn_paths {
		return true
	}
	if !os.is_file(cl_path) {
		return false
	}
	if lora_dir.trim_space().len > 0 && media.path_is_inside_allowed_roots(lora_dir, cl_path) {
		return true
	}
	if controlnet_dir.trim_space().len > 0
		&& media.path_is_inside_allowed_roots(controlnet_dir, cl_path) {
		return true
	}
	return false
}

// strip_asset_quant_and_ext normalizes an asset name or path to a lowercase
// basename with known weight extensions and trailing quantization/dtype tags removed.
pub fn strip_asset_quant_and_ext(raw string) string {
	mut s := raw.trim_space().replace('\\', '/').to_lower()
	if idx := s.last_index('/') {
		s = s[idx + 1..]
	}
	for ext in ['.safetensors', '.gguf', '.ckpt', '.pt', '.bin'] {
		if s.ends_with(ext) {
			s = s[..s.len - ext.len]
			break
		}
	}
	suffixes := [
		'-exl3-2bit',
		'-exl3-3bit',
		'-exl3-4bit',
		'-exl3-5bit',
		'-exl3-6bit',
		'-exl3-7bit',
		'-exl3-8bit',
		'_exl3-2bit',
		'_exl3-3bit',
		'_exl3-4bit',
		'_exl3-5bit',
		'_exl3-6bit',
		'_exl3-7bit',
		'_exl3-8bit',
		'-exl3-2bpw',
		'-exl3-3bpw',
		'-exl3-4bpw',
		'-exl3-5bpw',
		'-exl3-6bpw',
		'-exl3-7bpw',
		'-exl3-8bpw',
		'_exl3-2bpw',
		'_exl3-3bpw',
		'_exl3-4bpw',
		'_exl3-5bpw',
		'_exl3-6bpw',
		'_exl3-7bpw',
		'_exl3-8bpw',
		'-exl3',
		'_exl3',
		'-bf16',
		'_bf16',
		'-fp16',
		'_fp16',
		'-fp8',
		'_fp8',
		'-nvfp4',
		'_nvfp4',
	]
	for {
		mut stripped := false
		for sfx in suffixes {
			if s.ends_with(sfx) {
				s = s[..s.len - sfx.len]
				stripped = true
				break
			}
		}
		if !stripped {
			break
		}
	}
	return s
}

// match_role_asset_entry resolves a role asset query against discovered entries:
// 1) exact name or stem, 2) case-insensitive name or stem,
// 3) unique unambiguous quant-and-ext-stripped stem match.
pub fn match_role_asset_entry(assets []media.AssetEntry, query string) ?media.AssetEntry {
	clean := query.trim_space()
	if clean.len == 0 {
		return none
	}
	for a in assets {
		base := a.name.all_before_last('.safetensors')
		if a.name == clean || base == clean {
			return a
		}
	}
	low := clean.to_lower()
	for a in assets {
		base := a.name.all_before_last('.safetensors')
		if a.name.to_lower() == low || base.to_lower() == low {
			return a
		}
	}
	q_stem := strip_asset_quant_and_ext(clean)
	if q_stem.len == 0 {
		return none
	}
	mut match_count := 0
	mut matched := media.AssetEntry{}
	for a in assets {
		if strip_asset_quant_and_ext(a.name) == q_stem {
			match_count++
			matched = a
			if match_count > 1 {
				return none
			}
		}
	}
	if match_count == 1 {
		return matched
	}
	return none
}

fn (mut e DiffusionEngine) touch_role_cache(role media.ComponentRole, name string) ! {
	clean := name.trim_space()
	if clean.len == 0 {
		return
	}
	mut found_sz := u64(0)
	mut found_path := ''
	mut found_id := ''
	mut found := false
	for attempt := 0; attempt < 2; attempt++ {
		if attempt == 1 {
			_ = e.refresh_assets() or { AssetRefreshReport{} }
		}
		if matched := match_role_asset_entry(e.residency.list_assets(role), clean) {
			found_sz = matched.size_bytes
			found_path = matched.path
			found_id = matched.name.all_before_last('.safetensors')
			if found_id.len == 0 {
				found_id = matched.name
			}
			found = true
			break
		}
	}
	if !found {
		dir_configured := match role {
			.lora { e.cfg.lora_dir.trim_space().len > 0 }
			.controlnet { e.cfg.controlnet_dir.trim_space().len > 0 }
			else { false }
		}
		if dir_configured {
			return error('${role.str()} asset "${clean}" not found in configured directory after refresh')
		}
		return
	}
	if role == .lora && found_path.len > 0 && os.is_file(found_path) {
		lora_keys := inspect_lora_safetensors_header(found_path, found_id, e.active_arch, false)!
		if lora_keys <= 0 {
			return error('lora "${found_id}" header contained zero usable keys')
		}
	}
	spec := media.ComponentSpec{
		id:          found_id
		role:        role
		fingerprint: '${role.str()}:${found_id}:${found_sz}'
		size_bytes:  found_sz
		path:        found_path
		shared:      true
	}
	on_load := fn (s media.ComponentSpec) ! {
		_ = s
	}
	on_evict := fn [mut e] (id string, r media.ComponentRole, sz u64) {
		_ = sz
		e.evict_cached_adapter_by_id(id, r)
	}
	lease := e.residency.acquire(spec, on_load, on_evict)!
	e.residency.release(lease)!
	if role == .lora {
		e.lora_lru_seq++
		e.lora_lru[found_id] = CachedAssetMeta{
			size_bytes: found_sz
			seq:        e.lora_lru_seq
		}
	} else if role == .controlnet {
		e.controlnet_seq++
		e.controlnet_lru[found_id] = CachedAssetMeta{
			size_bytes: found_sz
			seq:        e.controlnet_seq
		}
	}
}

pub fn (mut e DiffusionEngine) touch_lora(name string) ! {
	e.touch_role_cache(.lora, name)!
}

pub fn (mut e DiffusionEngine) touch_controlnet(name string) ! {
	e.touch_role_cache(.controlnet, name)!
}

pub fn (e &DiffusionEngine) list_models() []ModelInfo {
	mut seen := map[string]bool{}
	mut out := []ModelInfo{}
	for a in e.residency.list_assets(.backbone) {
		arch := e.model_archs[a.name] or { core.DiffusionArch.qwen_image_21 }
		arch_str := if a.name in e.model_archs { arch.str() } else { 'unknown' }
		out << ModelInfo{
			name:                a.name
			path:                a.path
			arch:                arch_str
			size_bytes:          a.size_bytes
			mtime_sec:           a.mtime_sec
			loaded:              e.has_active_model && e.active_model == a.name
			supports_rgba:       a.name in e.model_archs && arch.supports_rgba()
			supports_edit:       true
			supports_controlnet: true
		}
		seen[a.name] = true
	}
	for name, be in e.backends_by_model {
		if name in seen {
			continue
		}
		out << ModelInfo{
			name:                name
			path:                e.model_paths[name] or { '' }
			arch:                be.arch.str()
			size_bytes:          e.model_sizes[name] or { u64(0) }
			mtime_sec:           e.model_mtimes[name] or { i64(0) }
			loaded:              e.has_active_model && e.active_model == name
			supports_rgba:       be.arch.supports_rgba()
			supports_edit:       true
			supports_controlnet: true
		}
		seen[name] = true
	}
	for name, path in e.model_paths {
		if name in seen {
			continue
		}
		arch := e.model_archs[name] or { core.DiffusionArch.qwen_image_21 }
		arch_str := if name in e.model_archs { arch.str() } else { 'unknown' }
		out << ModelInfo{
			name:                name
			path:                path
			arch:                arch_str
			size_bytes:          e.model_sizes[name] or { u64(0) }
			mtime_sec:           e.model_mtimes[name] or { i64(0) }
			loaded:              e.has_active_model && e.active_model == name
			supports_rgba:       name in e.model_archs && arch.supports_rgba()
			supports_edit:       true
			supports_controlnet: true
		}
		seen[name] = true
	}
	out.sort(a.name < b.name)
	return out
}

pub fn (e &DiffusionEngine) list_loras() []LoraInfo {
	mut out := []LoraInfo{}
	for a in e.residency.list_assets(.lora) {
		base := a.name.all_before_last('.safetensors')
		cached := base in e.lora_lru || a.name in e.lora_lru || base in e.gpu_lora_cache
			|| a.name in e.gpu_lora_cache
		arch, triggers := core.inspect_lora_arch_and_triggers(a.path)
		out << LoraInfo{
			name:          base
			arch:          arch
			path:          a.path
			size_bytes:    a.size_bytes
			mtime_sec:     a.mtime_sec
			cached:        cached
			trigger_words: triggers
		}
	}
	return out
}

pub fn (e &DiffusionEngine) list_embeddings() []EmbeddingInfo {
	mut out := []EmbeddingInfo{}
	mut seen := map[string]bool{}
	for name in e.embeddings.list() {
		if emb := e.embeddings.get(name) {
			out << EmbeddingInfo{
				name:       emb.name
				trigger:    emb.trigger
				path:       emb.path
				size_bytes: if os.is_file(emb.path) { os.file_size(emb.path) } else { u64(0) }
				mtime_sec:  emb.mtime_sec
				num_tokens: emb.num_tokens
				loaded:     true
			}
			seen[name] = true
		}
	}
	for a in e.residency.list_assets(.embedding) {
		base := a.name.all_before_last('.safetensors')
		if base in seen {
			continue
		}
		out << EmbeddingInfo{
			name:       base
			trigger:    base
			path:       a.path
			size_bytes: a.size_bytes
			mtime_sec:  a.mtime_sec
			num_tokens: 0
			loaded:     false
		}
	}
	return out
}

pub fn (e &DiffusionEngine) list_controlnets() []ControlNetInfo {
	mut out := []ControlNetInfo{}
	for a in e.residency.list_assets(.controlnet) {
		base := a.name.all_before_last('.safetensors')
		cached := base in e.controlnet_lru || a.name in e.controlnet_lru
			|| base in e.gpu_controlnet_cache || a.name in e.gpu_controlnet_cache
		out << ControlNetInfo{
			name:       base
			arch:       classify_controlnet_arch_from_path(a.path)
			path:       a.path
			size_bytes: a.size_bytes
			mtime_sec:  a.mtime_sec
			cached:     cached
		}
	}
	return out
}

pub fn (e &DiffusionEngine) list_samplers() []SamplerInfo {
	all_sched := ['flow_match', 'flow_match_turbo', 'flow_map_klein', 'karras', 'ddim']
	return [
		SamplerInfo{
			id:         'euler'
			name:       'Euler'
			schedulers: all_sched
		},
		SamplerInfo{
			id:         'euler_a'
			name:       'Euler Ancestral'
			schedulers: all_sched
		},
		SamplerInfo{
			id:         'heun'
			name:       'Heun'
			schedulers: all_sched
		},
		SamplerInfo{
			id:         'dpmpp_2m'
			name:       'DPM++ 2M'
			schedulers: all_sched
		},
		SamplerInfo{
			id:         'dpmpp_2m_sde'
			name:       'DPM++ 2M SDE'
			schedulers: all_sched
		},
		SamplerInfo{
			id:         'unipc'
			name:       'UniPC'
			schedulers: all_sched
		},
		SamplerInfo{
			id:         'ddim'
			name:       'DDIM'
			schedulers: all_sched
		},
	]
}

pub fn (e &DiffusionEngine) list_presets() []core.WorkflowPreset {
	return core.builtin_presets()
}

pub fn (e &DiffusionEngine) list_preprocessors() []core.PreprocessorInfo {
	return preproc.all_preprocessors()
}

// snap_dim_to_stride rounds dim to the nearest multiple of stride, clamped to [stride, max_workflow_dim].
// Non-positive strides fall back to 64 (the strictest UNet pixel alignment).
pub fn snap_dim_to_stride(dim int, stride int) int {
	s := if stride > 0 { stride } else { 64 }
	max_dim := (core.max_workflow_dim / s) * s
	if dim <= s {
		return s
	}
	snapped := ((dim + s / 2) / s) * s
	if snapped < s {
		return s
	}
	if snapped > max_dim {
		return max_dim
	}
	return snapped
}

fn resolve_edit_target_dims(stages []core.WorkflowStage, raw_w int, raw_h int, tiled bool) (int, int, bool) {
	if !tiled && stages.len > 0 {
		st := stages.first()
		if st.width > 0 && st.height > 0 {
			return st.width, st.height, true
		}
	}
	return raw_w, raw_h, false
}

// resolve_edit_target_dims_for_arch resolves edit target dims and, for non-tiled edits,
// snaps them to arch_pixel_stride(arch). Returns use_stage_dims=true whenever stage dims
// were chosen or snapping altered (raw_w, raw_h).
pub fn resolve_edit_target_dims_for_arch(stages []core.WorkflowStage, raw_w int, raw_h int, tiled bool, arch core.DiffusionArch) (int, int, bool) {
	base_w, base_h, from_stage := resolve_edit_target_dims(stages, raw_w, raw_h, tiled)
	if tiled {
		return base_w, base_h, from_stage
	}
	stride := core.arch_pixel_stride(arch)
	target_w := snap_dim_to_stride(base_w, stride)
	target_h := snap_dim_to_stride(base_h, stride)
	return target_w, target_h, from_stage || target_w != raw_w || target_h != raw_h
}

fn resolve_edit_plan_and_dims(plan &core.WorkflowPlan, raw_w int, raw_h int, tiled bool) (core.WorkflowPlan, int, int, bool) {
	target_w, target_h, use_stage_dims := resolve_edit_target_dims_for_arch(plan.stages,
		raw_w, raw_h, tiled, plan.arch)
	if tiled || plan.stages.len == 0 {
		return *plan, target_w, target_h, use_stage_dims
	}
	stride := core.arch_pixel_stride(plan.arch)
	mut changed := false
	mut stages := []core.WorkflowStage{cap: plan.stages.len}
	for idx, st in plan.stages {
		mut sw := st.width
		mut sh := st.height
		if idx == 0 && target_w > 0 && target_h > 0 {
			sw = target_w
			sh = target_h
		} else if idx > 0 && st.width > 0 && st.height > 0 {
			sw = snap_dim_to_stride(st.width, stride)
			sh = snap_dim_to_stride(st.height, stride)
		}
		if sw != st.width || sh != st.height {
			changed = true
			stages << core.WorkflowStage{
				...st
				width:  sw
				height: sh
			}
		} else {
			stages << st
		}
	}
	if !changed {
		return *plan, target_w, target_h, use_stage_dims
	}
	return core.WorkflowPlan{
		...(*plan)
		stages: stages
	}, target_w, target_h, use_stage_dims
}

fn resize_control_maps_to(ctrl_maps []core.EncodedImage, target_w int, target_h int, mode core.EditResizeMode) ![]core.EncodedImage {
	mut out := ctrl_maps.clone()
	for idx, cm in out {
		if cm.width != target_w || cm.height != target_h {
			dec_cm := imaging.decode_image(cm.data)!
			rsz := imaging.resize_pixels_for_edit_mode(&dec_cm, target_w, target_h, mode, [
				u8(0),
				0,
				0,
				0,
			]!,
				false)!
			out[idx] = imaging.encode_image(rsz.pixels, rsz.width, rsz.height, rsz.channels, cm.format,
				100, cm.seed)!
		}
	}
	return out
}

fn prepare_edit_init_px(raw_init_px &core.DecodedPixels, plan &core.WorkflowPlan, target_w int, target_h int, mode core.EditResizeMode) !core.DecodedPixels {
	if plan.background == .transparent && raw_init_px.channels == 4 {
		return imaging.resize_pixels_for_edit_mode(raw_init_px, target_w, target_h, mode, [
			u8(0),
			0,
			0,
			0,
		]!,
			false)
	}
	if raw_init_px.width != target_w || raw_init_px.height != target_h {
		rgb := gpu_pipeline.normalize_init_image_rgb(raw_init_px, raw_init_px.width, raw_init_px.height)!
		return imaging.resize_pixels_for_edit_mode(&rgb, target_w, target_h, mode, [u8(0), 0, 0, 0]!,
			true)
	}
	return gpu_pipeline.normalize_init_image_rgb(raw_init_px, target_w, target_h)
}

// detach_runtime_stream clears borrowed fp8_stream pointers matching dead_stream
// across active_gpu_weights and cached GPU adapters before the owning runtime
// destroys that CUDA stream.
fn detach_runtime_stream(mut eng DiffusionEngine, dead_stream cuda.Stream) {
	if dead_stream == unsafe { nil } {
		return
	}
	if eng.active_gpu_weights != unsafe { nil } && eng.active_gpu_weights.fp8_stream == dead_stream {
		eng.active_gpu_weights.fp8_stream = unsafe { nil }
	}
	for k in eng.gpu_lora_cache.keys() {
		if mut w := eng.gpu_lora_cache[k] {
			if w.fp8_stream == dead_stream {
				w.fp8_stream = unsafe { nil }
			}
		}
	}
	for k in eng.gpu_controlnet_cache.keys() {
		if mut w := eng.gpu_controlnet_cache[k] {
			if w.fp8_stream == dead_stream {
				w.fp8_stream = unsafe { nil }
			}
		}
	}
}

// evict_cached_adapter_by_id releases a single cached GPU LoRA or ControlNet
// entry when evicted by VramResidencyManager.
pub fn (mut e DiffusionEngine) evict_cached_adapter_by_id(id string, role media.ComponentRole) {
	act_stream := active_gpu_stream(&e)
	if role == .lora {
		if mut w := e.gpu_lora_cache[id] {
			if act_stream != unsafe { nil } {
				core.sync_stream_log(act_stream, 'evict_cached_adapter_by_id.lora')
				if w.fp8_stream == act_stream {
					w.fp8_stream = unsafe { nil }
				}
			}
			gpu_weights.free_gpu_weights(mut w)
			e.gpu_lora_cache.delete(id)
		}
		e.lora_lru.delete(id)
	} else if role == .controlnet {
		if mut w := e.gpu_controlnet_cache[id] {
			if act_stream != unsafe { nil } {
				core.sync_stream_log(act_stream, 'evict_cached_adapter_by_id.controlnet')
				if w.fp8_stream == act_stream {
					w.fp8_stream = unsafe { nil }
				}
			}
			gpu_weights.free_gpu_weights(mut w)
			e.gpu_controlnet_cache.delete(id)
		}
		e.controlnet_lru.delete(id)
	}
}
