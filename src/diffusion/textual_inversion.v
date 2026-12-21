module diffusion

import math
import os

// LoadedEmbedding stores parsed textual inversion vectors keyed by encoder slot
// (for example 'default', 'qwen_vl', 'clip_l', 'clip_g', or 't5_xxl').
pub struct LoadedEmbedding {
pub:
	name       string
	trigger    string
	path       string
	mtime_sec  i64
	vectors    map[string][]f32
	dims       map[string]int
	num_tokens int
}

// EmbeddingPatchSlice describes one immutable per-request embedding injection splice.
pub struct EmbeddingPatchSlice {
pub:
	token_pos  int
	trigger    string
	weight     f32
	vectors    []f32
	num_tokens int
	hidden_dim int
}

// PromptSegmentKind distinguishes literal text spans from embedding injection spans.
pub enum PromptSegmentKind {
	text
	embedding
}

// PromptTextSegment represents one ordered span of a prompt so tokenizers can encode
// each text span cleanly and compute exact token indices immune to prefix shifts (e.g. drop_idx=34).
pub struct PromptTextSegment {
pub:
	kind        PromptSegmentKind
	text        string
	slice_index int = -1
}

// PromptEmbeddingPatch is an immutable per-request descriptor carrying zero shared
// mutable state so base tokenizers and embedding tables are never mutated.
pub struct PromptEmbeddingPatch {
pub:
	embedding_names []string
	cleaned_prompt  string
	slices          []EmbeddingPatchSlice
	segments        []PromptTextSegment
	hidden_dim      int
}

// resolve_token_positions encodes each literal text segment cleanly via encode_text
// and returns concatenated token IDs (excluding embedding placeholders) plus exact
// pre-splice token insertion indices shifted by bos_offset.
pub fn (p &PromptEmbeddingPatch) resolve_token_positions(encode_text fn (string) []u32, bos_offset int) ([]u32, []int) {
	mut out_ids := []u32{}
	mut tok_positions := []int{len: p.slices.len, init: -1}
	if p.segments.len == 0 {
		if p.cleaned_prompt.len > 0 {
			out_ids << encode_text(p.cleaned_prompt)
		}
		return out_ids, tok_positions
	}
	for seg in p.segments {
		match seg.kind {
			.text {
				if seg.text.len > 0 {
					out_ids << encode_text(seg.text)
				}
			}
			.embedding {
				if seg.slice_index >= 0 && seg.slice_index < tok_positions.len {
					tok_positions[seg.slice_index] = bos_offset + out_ids.len
				}
			}
		}
	}
	return out_ids, tok_positions
}

// EmbeddingRegistry manages hot-swappable textual inversion embeddings keyed by
// name with file modification-time validation for directory refresh.
pub struct EmbeddingRegistry {
mut:
	entries map[string]LoadedEmbedding
}

// new_embedding_registry returns an empty hot-swappable embedding registry.
pub fn new_embedding_registry() EmbeddingRegistry {
	return EmbeddingRegistry{
		entries: map[string]LoadedEmbedding{}
	}
}

fn classify_encoder_slot(tensor_name string, total_tensors int) string {
	lk := tensor_name.to_lower()
	if lk.contains('clip_l') || lk == 'emb_l' {
		return 'clip_l'
	}
	if lk.contains('clip_g') || lk == 'emb_g' {
		return 'clip_g'
	}
	if lk.contains('t5_xxl') || lk.contains('t5') {
		return 't5_xxl'
	}
	if lk.contains('qwen_vl') || lk.contains('qwen') {
		return 'qwen_vl'
	}
	if total_tensors == 1 || lk == 'emb_params' || lk == 'string_to_param' {
		return 'default'
	}
	return lk
}

// parse_textual_inversion_safetensors parses single-tensor or multi-encoder
// textual inversion safetensors checkpoints into FP32 vectors keyed by encoder slot.
pub fn parse_textual_inversion_safetensors(path string, name string) !LoadedEmbedding {
	hdr := read_safetensors_header(path)!
	if hdr.tensors.len == 0 {
		return error('textual inversion safetensors contains no tensors: ${path}')
	}
	mtime := os.file_last_mod_unix(path)
	mut keys := hdr.tensors.keys()
	keys.sort()

	mut vectors := map[string][]f32{}
	mut dims := map[string]int{}
	mut num_tokens := 0

	for k in keys {
		vals, shape := read_safetensors_tensor_f32(&hdr, k)!
		if vals.len == 0 {
			return error('empty embedding tensor ${k} in ${path}')
		}
		for v in vals {
			if !is_finite_f32(v) {
				return error('non-finite value in embedding tensor ${k}: ${path}')
			}
		}
		mut tok_count := 1
		mut dim := vals.len
		if shape.len == 2 {
			tok_count = int(shape[0])
			dim = int(shape[1])
		} else if shape.len == 1 {
			tok_count = 1
			dim = int(shape[0])
		} else {
			return error('unsupported embedding tensor rank ${shape.len} for ${k}: ${path}')
		}
		if tok_count <= 0 || dim <= 0 || tok_count * dim != vals.len {
			return error('invalid embedding shape [${tok_count}, ${dim}] for ${k}: ${path}')
		}
		if num_tokens == 0 {
			num_tokens = tok_count
		}
		slot := classify_encoder_slot(k, hdr.tensors.len)
		vectors[slot] = vals
		dims[slot] = dim
	}

	final_name := if name.len > 0 {
		name
	} else {
		os.file_name(path).all_before_last('.safetensors')
	}
	return LoadedEmbedding{
		name:       final_name
		trigger:    final_name
		path:       path
		mtime_sec:  mtime
		vectors:    vectors
		dims:       dims
		num_tokens: num_tokens
	}
}

// load_file parses path and registers or updates the embedding under name.
pub fn (mut r EmbeddingRegistry) load_file(path string, name string) !LoadedEmbedding {
	emb := parse_textual_inversion_safetensors(path, name)!
	r.entries[emb.name] = emb
	return emb
}

// refresh_dir scans dir for .safetensors files, loading new files and reloading
// any entry whose mtime_sec changed. Returns the number of loaded/reloaded entries.
pub fn (mut r EmbeddingRegistry) refresh_dir(dir string) !int {
	if dir.len == 0 || !os.is_dir(dir) {
		return error('embedding directory does not exist: ${dir}')
	}
	entries := os.ls(dir)!
	mut files := []string{}
	for e in entries {
		if e.ends_with('.safetensors') {
			files << e
		}
	}
	files.sort()
	mut updated := 0
	mut live_names := map[string]bool{}
	for fname in files {
		full := os.join_path(dir, fname)
		if !os.is_file(full) {
			continue
		}
		name := fname.all_before_last('.safetensors')
		live_names[name] = true
		mtime := os.file_last_mod_unix(full)
		if existing := r.entries[name] {
			if existing.path == full && existing.mtime_sec == mtime {
				continue
			}
		}
		r.load_file(full, name)!
		updated++
	}
	// Prune entries whose backing file inside dir was deleted.
	clean_dir := os.real_path(dir)
	mut stale := []string{}
	for name, existing in r.entries {
		if name in live_names {
			continue
		}
		existing_dir := os.real_path(os.dir(existing.path))
		if existing.path.len > 0 && (os.dir(existing.path) == dir || existing_dir == clean_dir)
			&& !os.is_file(existing.path) {
			stale << name
		}
	}
	for name in stale {
		r.entries.delete(name)
		updated++
	}
	return updated
}

// get returns the loaded embedding registered under name, if present.
pub fn (r &EmbeddingRegistry) get(name string) ?LoadedEmbedding {
	if emb := r.entries[name] {
		return emb
	}
	return none
}

// list returns sorted names of all currently registered embeddings.
pub fn (r &EmbeddingRegistry) list() []string {
	mut names := r.entries.keys()
	names.sort()
	return names
}

// remove deletes name from the registry and reports whether an entry was removed.
pub fn (mut r EmbeddingRegistry) remove(name string) bool {
	if name in r.entries {
		r.entries.delete(name)
		return true
	}
	return false
}

fn is_word_boundary_byte(ch u8) bool {
	return !(ch >= `a` && ch <= `z`) && !(ch >= `A` && ch <= `Z`) && !(ch >= `0` && ch <= `9`)
		&& ch != `_`
}

struct TriggerMatchSpan {
	start int
	end   int
}

fn find_trigger_spans(prompt string, trigger string) []TriggerMatchSpan {
	mut spans := []TriggerMatchSpan{}
	if prompt.len == 0 || trigger.len == 0 {
		return spans
	}
	angle := '<${trigger}>'
	mut pos := 0
	for pos < prompt.len {
		if pos + angle.len <= prompt.len && prompt[pos..pos + angle.len] == angle {
			spans << TriggerMatchSpan{
				start: pos
				end:   pos + angle.len
			}
			pos += angle.len
			continue
		}
		if pos + trigger.len <= prompt.len && prompt[pos..pos + trigger.len] == trigger {
			left_ok := pos == 0 || is_word_boundary_byte(prompt[pos - 1])
			right_ok := pos + trigger.len == prompt.len
				|| is_word_boundary_byte(prompt[pos + trigger.len])
			if left_ok && right_ok {
				spans << TriggerMatchSpan{
					start: pos
					end:   pos + trigger.len
				}
				pos += trigger.len
				continue
			}
		}
		pos++
	}
	return spans
}

struct PendingPatchSlice {
	slice      EmbeddingPatchSlice
	span_start int
	span_end   int
	in_prompt  bool
}

fn resolve_embedding_slot(emb &LoadedEmbedding, encoder_key string) !([]f32, int) {
	if encoder_key in emb.vectors {
		return emb.vectors[encoder_key] or { return error('missing slot ${encoder_key}') }, emb.dims[encoder_key] or {
			0
		}
	}
	if encoder_key != 'default' && 'default' in emb.vectors {
		return emb.vectors['default'] or { return error('missing default slot') }, emb.dims['default'] or {
			0
		}
	}
	return error('embedding ${emb.name} has no vector slot for encoder ${encoder_key}')
}

// resolve_arch_embedding_patch resolves a prompt's textual inversion patch across
// all valid text-encoder slots for arch (including clip_g 1280 and t5_xxl 4096
// on multi-encoder families such as sdxl, sd35, and flux1).
pub fn resolve_arch_embedding_patch(reg &EmbeddingRegistry, prompt string, requested []EmbeddingUnit, arch DiffusionArch) !PromptEmbeddingPatch {
	slots := match arch {
		.qwen_image_21 { [['qwen_vl', '4096']] }
		.qwen_image_v1 { [['qwen_vl', '3584']] }
		.flux3_klein { [['qwen3_vl', '4096']] }
		.sdxl { [['clip_l', '768'], ['clip_g', '1280']] }
		.sd35 { [['clip_l', '768'], ['clip_g', '1280'], ['t5_xxl', '4096']] }
		.flux1 { [['clip_l', '768'], ['t5_xxl', '4096']] }
		else { [['clip_l', '768']] }
	}
	if slots.len == 1 {
		return build_prompt_embedding_patch(reg, prompt, requested, slots[0][0], slots[0][1].int())
	}
	// Collect active embedding names (prompt triggers + explicit requests) without
	// swallowing unrelated errors (e.g. non-finite weights or missing registry entries).
	mut active := []string{}
	for name in reg.list() {
		emb := reg.entries[name] or { continue }
		if find_trigger_spans(prompt, emb.trigger).len > 0 {
			active << name
		}
	}
	for u in requested {
		uname := u.name.trim_space()
		if uname.len == 0 {
			continue
		}
		if uname !in reg.entries {
			return error('requested embedding not found in registry: ${uname}')
		}
		if uname !in active {
			active << uname
		}
	}
	if active.len == 0 {
		return build_prompt_embedding_patch(reg, prompt, requested, slots[0][0], slots[0][1].int())
	}
	mut last_err := ''
	for slot in slots {
		exp_dim := slot[1].int()
		mut all_match := true
		for name in active {
			emb := reg.entries[name] or { continue }
			_, dim := resolve_embedding_slot(&emb, slot[0]) or {
				last_err = err.msg()
				all_match = false
				break
			}
			if dim != exp_dim {
				last_err = 'embedding ${name} hidden dim mismatch for ${slot[0]}: got ${dim}, expected ${exp_dim}'
				all_match = false
				break
			}
		}
		if all_match {
			return build_prompt_embedding_patch(reg, prompt, requested, slot[0], exp_dim)
		}
	}
	return error(last_err)
}

// build_prompt_embedding_patch resolves trigger words and explicit EmbeddingUnits
// into an immutable per-request patch with strict hidden-dimension parity checks.
pub fn build_prompt_embedding_patch(reg &EmbeddingRegistry, prompt string, requested []EmbeddingUnit, encoder_key string, expected_hidden_dim int) !PromptEmbeddingPatch {
	if expected_hidden_dim <= 0 {
		return error('invalid expected_hidden_dim ${expected_hidden_dim}')
	}
	mut weight_overrides := map[string]f32{}
	mut requested_order := []string{}
	for u in requested {
		uname := u.name.trim_space()
		if uname.len == 0 {
			continue
		}
		if !is_finite_f32(u.weight) {
			return error('non-finite weight for embedding ${uname}')
		}
		if uname !in reg.entries {
			return error('requested embedding not found in registry: ${uname}')
		}
		weight_overrides[uname] = u.weight
		if uname !in requested_order {
			requested_order << uname
		}
	}

	mut names := reg.list()
	mut pending := []PendingPatchSlice{}
	mut used_names := []string{}
	mut matched_explicit := map[string]bool{}

	for name in names {
		emb := reg.entries[name] or { continue }
		spans := find_trigger_spans(prompt, emb.trigger)
		if spans.len == 0 {
			continue
		}
		weight := weight_overrides[name] or { f32(1.0) }
		raw_vecs, dim := resolve_embedding_slot(&emb, encoder_key)!
		if dim != expected_hidden_dim {
			return error('embedding ${name} hidden dim mismatch for ${encoder_key}: got ${dim}, expected ${expected_hidden_dim}')
		}
		if math.abs(f64(weight)) == 0.0 {
			continue
		}
		num_toks := raw_vecs.len / dim
		mut scaled := []f32{len: raw_vecs.len}
		for i, v in raw_vecs {
			sv := v * weight
			if !is_finite_f32(sv) {
				return error('scaled embedding ${name} overflowed to non-finite value')
			}
			scaled[i] = sv
		}
		for sp in spans {
			pending << PendingPatchSlice{
				slice:      EmbeddingPatchSlice{
					token_pos:  sp.start
					trigger:    emb.trigger
					weight:     weight
					vectors:    scaled.clone()
					num_tokens: num_toks
					hidden_dim: dim
				}
				span_start: sp.start
				span_end:   sp.end
				in_prompt:  true
			}
		}
		used_names << name
		matched_explicit[name] = true
	}

	// Explicit units not directly written in prompt are appended at prompt tail.
	for name in requested_order {
		if name in matched_explicit {
			continue
		}
		emb := reg.entries[name] or { continue }
		weight := weight_overrides[name] or { f32(1.0) }
		raw_vecs, dim := resolve_embedding_slot(&emb, encoder_key)!
		if dim != expected_hidden_dim {
			return error('embedding ${name} hidden dim mismatch for ${encoder_key}: got ${dim}, expected ${expected_hidden_dim}')
		}
		if math.abs(f64(weight)) == 0.0 {
			continue
		}
		num_toks := raw_vecs.len / dim
		mut scaled := []f32{len: raw_vecs.len}
		for i, v in raw_vecs {
			sv := v * weight
			if !is_finite_f32(sv) {
				return error('scaled embedding ${name} overflowed to non-finite value')
			}
			scaled[i] = sv
		}
		pending << PendingPatchSlice{
			slice:      EmbeddingPatchSlice{
				token_pos:  prompt.len
				trigger:    emb.trigger
				weight:     weight
				vectors:    scaled
				num_tokens: num_toks
				hidden_dim: dim
			}
			span_start: prompt.len
			span_end:   prompt.len
			in_prompt:  false
		}
		used_names << name
	}

	// Sort deterministically by byte position (in-prompt order preserved before tail units).
	for i := 1; i < pending.len; i++ {
		mut j := i
		for j > 0 && pending[j - 1].span_start > pending[j].span_start {
			tmp := pending[j - 1]
			pending[j - 1] = pending[j]
			pending[j] = tmp
			j--
		}
	}

	mut slices := []EmbeddingPatchSlice{cap: pending.len}
	mut segments := []PromptTextSegment{}
	mut cursor := 0
	for item in pending {
		if !item.in_prompt {
			continue
		}
		if item.span_start < cursor {
			return error('overlapping embedding triggers in prompt at byte ${item.span_start}')
		}
		if item.span_start > cursor {
			segments << PromptTextSegment{
				kind: .text
				text: prompt[cursor..item.span_start]
			}
		}
		idx := slices.len
		slices << item.slice
		segments << PromptTextSegment{
			kind:        .embedding
			text:        item.slice.trigger
			slice_index: idx
		}
		cursor = item.span_end
	}
	if cursor < prompt.len {
		segments << PromptTextSegment{
			kind: .text
			text: prompt[cursor..]
		}
	}
	for item in pending {
		if item.in_prompt {
			continue
		}
		idx := slices.len
		slices << item.slice
		segments << PromptTextSegment{
			kind:        .embedding
			text:        item.slice.trigger
			slice_index: idx
		}
	}

	return PromptEmbeddingPatch{
		embedding_names: used_names
		cleaned_prompt:  prompt
		slices:          slices
		segments:        segments
		hidden_dim:      expected_hidden_dim
	}
}
