module model

import cuda
import json2
import loader
import os

pub struct DFlashConfig {
pub:
	active                bool
	kind                  string
	num_hidden_layers     int = 5
	block_size            int = 8
	hidden_size           int = 2048
	vocab_size            int = 248320
	target_layer_ids      []int
	host_pinned_codebooks bool
}

pub struct DFlashDrafter {
pub mut:
	cfg               DFlashConfig
	manifest          loader.ModelManifest
	active            bool
	loaded            bool
	gpu_ready         bool
	weight_ptrs       map[string]voidptr
	confidence_thresh f32 = 0.35
	total_drafts      u64
	trimmed_tokens    u64
}

pub fn load_dflash_drafter(dir string, host_pinned_codebooks bool) !DFlashDrafter {
	trimmed := dir.trim_space()
	if trimmed.len == 0 {
		return DFlashDrafter{}
	}
	cfg_path := os.join_path(trimmed, 'config.json')
	txt := os.read_file(cfg_path) or {
		return error('load_dflash_drafter: failed to read ${cfg_path}: ${err}')
	}
	root := json2.decode[json2.Any](txt)!.as_map()
	sub := if 'dflash_config' in root {
		root['dflash_config'] or { json2.Any(root) }.as_map()
	} else {
		root
	}
	model_type := (root['model_type'] or { json2.Any('') }).str().to_lower()
	drafter_type := (sub['drafter_type'] or { json2.Any('') }).str().to_lower()
	archs := (root['architectures'] or { json2.Any([]json2.Any{}) }).as_array()
	mut arch_lower := ''
	if archs.len > 0 {
		arch_lower = archs[0].str().to_lower()
	}
	mut has_hfd := 'hfd' in root || 'hfd_metadata' in root || 'hfd' in sub
	if !has_hfd {
		entries := os.ls(trimmed) or { []string{} }
		for entry in entries {
			if entry.to_lower().ends_with('.hfd') {
				has_hfd = true
				break
			}
		}
	}
	kind := if has_hfd || model_type.contains('dfly') || drafter_type.contains('dfly')
		|| arch_lower.contains('dfly') {
		'dfly2'
	} else {
		'dflash2'
	}
	num_layers_raw := if 'num_hidden_layers' in sub {
		(sub['num_hidden_layers'] or { json2.Any(5) }).int()
	} else {
		(root['num_hidden_layers'] or { json2.Any(5) }).int()
	}
	block_size_raw := if 'block_size' in sub {
		(sub['block_size'] or { json2.Any(8) }).int()
	} else {
		(root['block_size'] or { json2.Any(8) }).int()
	}
	hidden_size_raw := if 'hidden_size' in sub {
		(sub['hidden_size'] or { json2.Any(2048) }).int()
	} else {
		(root['hidden_size'] or { json2.Any(2048) }).int()
	}
	vocab_size_raw := if 'vocab_size' in sub {
		(sub['vocab_size'] or { json2.Any(248320) }).int()
	} else {
		(root['vocab_size'] or { json2.Any(248320) }).int()
	}
	mut target_ids := []int{}
	raw_ids := if 'target_layer_ids' in sub {
		(sub['target_layer_ids'] or { json2.Any([]json2.Any{}) }).as_array()
	} else {
		(root['target_layer_ids'] or { json2.Any([]json2.Any{}) }).as_array()
	}
	for id_any in raw_ids {
		target_ids << id_any.int()
	}
	manifest := loader.load_model_manifest(trimmed)!
	cfg := DFlashConfig{
		active:                true
		kind:                  kind
		num_hidden_layers:     if num_layers_raw > 0 { num_layers_raw } else { 5 }
		block_size:            if block_size_raw > 0 { block_size_raw } else { 8 }
		hidden_size:           if hidden_size_raw > 0 { hidden_size_raw } else { 2048 }
		vocab_size:            if vocab_size_raw > 0 { vocab_size_raw } else { 248320 }
		target_layer_ids:      target_ids
		host_pinned_codebooks: host_pinned_codebooks
	}
	return DFlashDrafter{
		cfg:               cfg
		manifest:          manifest
		active:            true
		loaded:            true
		weight_ptrs:       map[string]voidptr{}
		confidence_thresh: 0.35
	}
}

pub fn (mut d DFlashDrafter) load_gpu_weights(dry_run bool) ! {
	if !d.loaded || !d.active || d.gpu_ready || dry_run || !cuda.is_cuda_enabled() {
		return
	}
	for name, loc in d.manifest.tensor_index {
		if loc.meta.length == 0 {
			continue
		}
		raw := loader.read_tensor_loc_bytes(loc) or {
			d.close()
			return error('dflash load_gpu_weights: failed reading ${name}: ${err}')
		}
		dev := cuda.malloc_device(u64(raw.len)) or {
			d.close()
			return error('dflash load_gpu_weights: malloc failed for ${name}: ${err}')
		}
		rc := cuda.memcpy_sync(dev, raw.data, u64(raw.len), cuda.cuda_memcpy_host_to_device)
		if rc != 0 {
			cuda.free_device(dev)
			d.close()
			return error('dflash load_gpu_weights: H2D copy failed for ${name}: rc=${rc}')
		}
		d.weight_ptrs[name] = dev
	}
	d.gpu_ready = true
}

pub fn (mut d DFlashDrafter) propose_block(candidate_tokens []u32, draft_probs []f32, sum_sq_probs []f32) ([]u32, []f32) {
	if !d.loaded || !d.active || candidate_tokens.len == 0 {
		return []u32{}, []f32{}
	}
	max_len := if d.cfg.block_size > 0 && candidate_tokens.len > d.cfg.block_size {
		d.cfg.block_size
	} else {
		candidate_tokens.len
	}
	toks := candidate_tokens[..max_len]
	probs := if draft_probs.len >= max_len { draft_probs[..max_len] } else { draft_probs }
	sq := if sum_sq_probs.len >= max_len { sum_sq_probs[..max_len] } else { sum_sq_probs }
	return d.trim_draft(toks, probs, sq)
}

pub fn (mut d DFlashDrafter) close() {
	if cuda.is_cuda_enabled() {
		for _, ptr in d.weight_ptrs {
			if ptr != unsafe { nil } {
				cuda.free_device(ptr)
			}
		}
	}
	d.weight_ptrs.clear()
	d.gpu_ready = false
}

pub fn causal_confidence_trim(draft_tokens []u32, draft_probs []f32, sum_sq_probs []f32, thresh f32) ([]u32, []f32) {
	if draft_tokens.len == 0 {
		return []u32{}, []f32{}
	}
	mut n := draft_tokens.len
	if draft_probs.len < n {
		n = draft_probs.len
	}
	if sum_sq_probs.len < n {
		n = sum_sq_probs.len
	}
	if n == 0 {
		p0 := if draft_probs.len > 0 { [draft_probs[0]] } else { [f32(1.0)] }
		return [draft_tokens[0]], p0
	}
	mut cum_prod := f32(1.0)
	mut keep := 0
	for i := 0; i < n; i++ {
		if cum_prod * sum_sq_probs[i] >= thresh {
			keep = i + 1
		} else {
			break
		}
		cum_prod *= draft_probs[i]
	}
	if keep < 1 {
		keep = 1
	}
	return draft_tokens[..keep].clone(), draft_probs[..keep].clone()
}

pub fn (mut d DFlashDrafter) trim_draft(draft_tokens []u32, draft_probs []f32, sum_sq_probs []f32) ([]u32, []f32) {
	kept_toks, kept_probs := causal_confidence_trim(draft_tokens, draft_probs, sum_sq_probs,
		d.confidence_thresh)
	d.total_drafts++
	if draft_tokens.len > kept_toks.len {
		d.trimmed_tokens += u64(draft_tokens.len - kept_toks.len)
	}
	return kept_toks, kept_probs
}
