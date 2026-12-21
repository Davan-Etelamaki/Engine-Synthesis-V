// Extension helpers for Qwen-Image GPU full feature parity:
//   - Control-LoRA adapter merging, cache-epoch hashing, and latent hint conditioning
//   - Per-step prompt_schedule resolution and device/host embedding caching (zero leaks)
//   - Live latent_preview callback emission matching engine.v contract
//   - regional_zones blending, reference_guide AdaIN in flow coordinates,
//     attribute_cutoff token attenuation, and token_merge_ratio (ToMe) consolidation
module diffusion

import crypto.sha256
import cuda
import math

fn qp_key_push_u64(mut buf []u8, v u64) {
	for i := 0; i < 8; i++ {
		buf << u8((v >> u64(i * 8)) & u64(0xff))
	}
}

fn qp_key_push_str(mut buf []u8, s string) {
	qp_key_push_u64(mut buf, u64(s.len))
	buf << s.bytes()
}

// qp_prompt_cache_key derives a collision-resistant composite key over prompt text,
// textual-inversion patches, attribute_cutoff, and token_merge_ratio bits.
pub fn qp_prompt_cache_key(prompt string, emb_patch &PromptEmbeddingPatch, cutoff &AttributeCutoff, tome_ratio f32) string {
	mut buf := []u8{}
	qp_key_push_str(mut buf, prompt)
	qp_key_push_u64(mut buf, u64(math.f32_bits(tome_ratio)))
	if emb_patch != unsafe { nil } {
		buf << u8(1)
		qp_key_push_str(mut buf, emb_patch.cleaned_prompt)
		qp_key_push_u64(mut buf, u64(emb_patch.hidden_dim))
		qp_key_push_u64(mut buf, u64(emb_patch.embedding_names.len))
		for nm in emb_patch.embedding_names {
			qp_key_push_str(mut buf, nm)
		}
		qp_key_push_u64(mut buf, u64(emb_patch.slices.len))
		for sl in emb_patch.slices {
			qp_key_push_u64(mut buf, u64(sl.token_pos))
			qp_key_push_str(mut buf, sl.trigger)
			qp_key_push_u64(mut buf, u64(math.f32_bits(sl.weight)))
			qp_key_push_u64(mut buf, u64(sl.num_tokens))
			qp_key_push_u64(mut buf, u64(sl.hidden_dim))
			qp_key_push_u64(mut buf, u64(sl.vectors.len))
			for v in sl.vectors {
				qp_key_push_u64(mut buf, u64(math.f32_bits(v)))
			}
		}
		qp_key_push_u64(mut buf, u64(emb_patch.segments.len))
		for seg in emb_patch.segments {
			qp_key_push_u64(mut buf, u64(int(seg.kind)))
			qp_key_push_str(mut buf, seg.text)
			qp_key_push_u64(mut buf, u64(seg.slice_index))
		}
	} else {
		buf << u8(0)
	}
	if cutoff != unsafe { nil } {
		buf << u8(1)
		qp_key_push_u64(mut buf, u64(cutoff.targets.len))
		for t in cutoff.targets {
			qp_key_push_str(mut buf, t)
		}
		qp_key_push_str(mut buf, cutoff.padding)
		qp_key_push_u64(mut buf, u64(math.f32_bits(cutoff.weight)))
	} else {
		buf << u8(0)
	}
	return sha256.sum(buf).hex()
}

// QwenPromptEmbCacheEntry holds a single encoded conditioning buffer and its hash.
pub struct QwenPromptEmbCacheEntry {
pub mut:
	buf    GpuTensorBuf
	hash   u64
	length int
}

// QwenPromptEmbCache caches encoded device BF16 prompt embeddings per unique prompt
// string. Only pointers recorded in owned_ptrs are released by free() so externally
// owned base buffers seeded via seed_borrowed() are never double-freed.
pub struct QwenPromptEmbCache {
pub mut:
	entries    map[string]QwenPromptEmbCacheEntry
	owned_ptrs []voidptr
	hits       int
	misses     int
}

// seed_borrowed registers an externally owned prompt buffer in the cache without
// transferring ownership to free().
pub fn (mut c QwenPromptEmbCache) seed_borrowed(prompt string, buf GpuTensorBuf, hash u64, length int) {
	key := qp_prompt_cache_key(prompt, unsafe { nil }, unsafe { nil }, f32(0.0))
	c.entries[key] = QwenPromptEmbCacheEntry{
		buf:    buf
		hash:   hash
		length: length
	}
}

// seed_borrowed_keyed registers an externally owned prompt buffer under the full
// composite conditioning key without transferring ownership to free().
pub fn (mut c QwenPromptEmbCache) seed_borrowed_keyed(prompt string, emb_patch &PromptEmbeddingPatch, cutoff &AttributeCutoff, tome_ratio f32, buf GpuTensorBuf, hash u64, length int) {
	key := qp_prompt_cache_key(prompt, emb_patch, cutoff, tome_ratio)
	c.entries[key] = QwenPromptEmbCacheEntry{
		buf:    buf
		hash:   hash
		length: length
	}
}

// free_all synchronizes stream once (if any owned buffers exist) and releases all
// device buffers allocated by this cache. Safe to call repeatedly.
pub fn (mut c QwenPromptEmbCache) free_all(stream cuda.Stream) {
	if c.owned_ptrs.len > 0 && stream != unsafe { nil } {
		sync_stream_log(stream, 'QwenPromptEmbCache.free_all')
	}
	for ptr in c.owned_ptrs {
		if ptr != unsafe { nil } {
			cuda.free_device(ptr)
		}
	}
	c.owned_ptrs.clear()
	c.entries.clear()
}

// get_or_encode returns cached BF16 prompt embeddings on hit, or encodes, applies
// attribute_cutoff and token_merge_ratio, hashes, stores, and tracks ownership on miss.
pub fn (mut c QwenPromptEmbCache) get_or_encode(mut rt GpuQwenImageRuntime, prompt string, emb_patch &PromptEmbeddingPatch, cutoff &AttributeCutoff, tome_ratio f32) !QwenPromptEmbCacheEntry {
	key := qp_prompt_cache_key(prompt, emb_patch, cutoff, tome_ratio)
	if existing := c.entries[key] {
		c.hits++
		return existing
	}
	c.misses++
	mut buf := rt.encode_prompt_gpu(prompt, emb_patch)!
	mut transferred := false
	defer {
		if !transferred && buf.dev_ptr != unsafe { nil } {
			sync_stream_log(rt.stream, 'QwenPromptEmbCache.get_or_encode.err_cleanup')
			cuda.free_device(buf.dev_ptr)
		}
	}
	buf, _ = qp_apply_prompt_cutoff_and_tome_buf(prompt, buf, rt.dit_cfg.context_in_dim,
		cutoff, tome_ratio, rt.stream)!
	emb_bytes := checked_mul_u64(u64(buf.shape[0]) * u64(rt.dit_cfg.context_in_dim), u64(2))!
	hash := qwen_dit_hash_bf16_device(buf.dev_ptr, emb_bytes, rt.stream)!
	entry := QwenPromptEmbCacheEntry{
		buf:    buf
		hash:   hash
		length: int(buf.shape[0])
	}
	c.owned_ptrs << buf.dev_ptr
	c.entries[key] = entry
	transferred = true
	return entry
}

// QwenHostPromptCache is a CPU-safe embedding cache used to validate prompt_schedule
// switching and hit/miss reuse without requiring CUDA device allocations.
pub struct QwenHostPromptCache {
pub mut:
	entries map[string][]f32
	hits    int
	misses  int
}

// get_or_encode returns cached embeddings on hit or invokes encode_fn once on miss.
pub fn (mut c QwenHostPromptCache) get_or_encode(prompt string, encode_fn fn (string) ![]f32) ![]f32 {
	if existing := c.entries[prompt] {
		c.hits++
		return existing
	}
	c.misses++
	val := encode_fn(prompt)!
	c.entries[prompt] = val
	return val
}

// set_preview_callback configures live latent PNG preview emission every interval steps.
// Passing interval <= 0 disables previews.
pub fn (mut rt GpuQwenImageRuntime) set_preview_callback(preview_cb fn (string), interval int) {
	rt.preview_cb = preview_cb
	rt.preview_interval = if interval > 0 { interval } else { 0 }
}

// set_control_lora binds caller-owned Control-LoRA adapters and an optional flat CHW
// latent control hint residual to be merged into active LoRAs and DiT input latents.
pub fn (mut rt GpuQwenImageRuntime) set_control_lora(adapters map[string][]GpuLoraAdapter, control_hint []f32, scale f32) ! {
	if !is_finite_f32(scale) || scale < f32(-4.0) || scale > f32(4.0) {
		return error('set_control_lora: scale must be finite in [-4.0, 4.0], got ${scale}')
	}
	for i, v in control_hint {
		if !is_finite_f32(v) {
			return error('set_control_lora: non-finite control_hint value at index ${i}')
		}
	}
	rt.control_loras = adapters.clone()
	rt.control_hint = control_hint.clone()
	rt.control_lora_scale = scale
	rt.has_control_lora = adapters.len > 0 || control_hint.len > 0
}

// clear_control_lora removes active Control-LoRA bindings without freeing caller-owned
// device adapter buffers.
pub fn (mut rt GpuQwenImageRuntime) clear_control_lora() {
	rt.control_loras.clear()
	rt.control_hint = []f32{}
	rt.control_lora_scale = f32(1.0)
	rt.has_control_lora = false
}

// qp_merge_lora_maps returns a new map merging extra Control-LoRA adapters after base
// adapters for every target layer key.
pub fn qp_merge_lora_maps(base map[string][]GpuLoraAdapter, extra map[string][]GpuLoraAdapter) map[string][]GpuLoraAdapter {
	mut acc := LiveLoraAccum{}
	if base.len + extra.len > 0 {
		acc.by_key.reserve(u32(base.len + extra.len))
	}
	for k, arr in base {
		acc.by_key[k] = arr.clone()
	}
	for k, arr in extra {
		if arr.len == 0 {
			continue
		}
		if existing := acc.by_key[k] {
			mut combined := existing.clone()
			combined << arr
			acc.by_key[k] = combined
		} else {
			acc.by_key[k] = arr.clone()
		}
	}
	return acc.by_key
}

// qp_effective_lora_epoch derives a deterministic cache epoch mixing active Control-LoRA
// keys, device pointers, ranks, and scales so prefix KV caches invalidate on change.
pub fn qp_effective_lora_epoch(base_epoch u64, control_loras map[string][]GpuLoraAdapter, has_control_lora bool) u64 {
	if !has_control_lora || control_loras.len == 0 {
		return base_epoch
	}
	mut keys := control_loras.keys()
	keys.sort()
	mut h := u64(14695981039346656037) ^ (base_epoch * u64(0x9e3779b97f4a7c15))
	mut any_active := false
	for k in keys {
		adapters := control_loras[k] or { continue }
		mut active_count := u64(0)
		for a in adapters {
			if a.scale == 0.0 {
				continue
			}
			active_count++
		}
		if active_count == 0 {
			continue
		}
		any_active = true
		for b in k.bytes() {
			h = (h ^ u64(b)) * u64(1099511628211)
		}
		h = (h ^ u64(0)) * u64(1099511628211)
		h = (h ^ active_count) * u64(1099511628211)
		for a in adapters {
			if a.scale == 0.0 {
				continue
			}
			h = (h ^ u64(a.a_mat)) * u64(1099511628211)
			h = (h ^ u64(a.b_mat)) * u64(1099511628211)
			h = (h ^ u64(math.f32_bits(a.scale))) * u64(1099511628211)
			h = (h ^ u64(a.in_dim)) * u64(1099511628211)
			h = (h ^ u64(a.out_dim)) * u64(1099511628211)
			h = (h ^ u64(a.rank)) * u64(1099511628211)
		}
	}
	if !any_active {
		return base_epoch
	}
	if h == base_epoch {
		h ^= u64(0x517cc1b727220a95)
	}
	return h
}

// qp_compile_stage_prompt_schedule returns plan.prompt_schedule if precompiled, or
// compiles raw `[from:to:when]` / `[a|b]` syntax for total_steps when present.
pub fn qp_compile_stage_prompt_schedule(plan &WorkflowPlan, total_steps int) ![]StepPromptEntry {
	if plan.prompt_schedule.len > 0 {
		return plan.prompt_schedule.clone()
	}
	if total_steps > 0 && plan.prompt.contains('[') && plan.prompt.contains(']')
		&& (plan.prompt.contains(':') || plan.prompt.contains('|')) {
		return compile_prompt_schedule_entries(plan.prompt, total_steps)
	}
	return []StepPromptEntry{}
}

// qp_resolve_scheduled_prompt returns the active prompt string for step_idx from
// sorted change-point entries, or fallback_prompt if none apply.
pub fn qp_resolve_scheduled_prompt(schedule []StepPromptEntry, fallback_prompt string, step_idx int) string {
	if schedule.len == 0 {
		return fallback_prompt
	}
	mut active := fallback_prompt
	mut matched := false
	for entry in schedule {
		if entry.step <= step_idx {
			active = entry.prompt
			matched = true
		} else {
			break
		}
	}
	if !matched {
		return fallback_prompt
	}
	return active
}

// qp_should_emit_preview returns true when step_idx hits the configured preview
// interval or is the final denoising step.
pub fn qp_should_emit_preview(step_idx int, total_steps int, interval int) bool {
	if interval <= 0 || total_steps <= 0 || step_idx < 0 || step_idx >= total_steps {
		return false
	}
	step_num := step_idx + 1
	return (step_num % interval == 0) || (step_num == total_steps)
}

// qp_emit_latent_preview renders the NCHW latent via render_latent_preview_png_b64
// (matching engine.v max_side=256) and invokes preview_cb when due.
pub fn qp_emit_latent_preview(latent []f32, z_dim int, lat_h int, lat_w int, step_idx int, total_steps int, interval int, preview_cb fn (string)) !bool {
	if preview_cb == unsafe { nil } || !qp_should_emit_preview(step_idx, total_steps, interval) {
		return false
	}
	b64 := render_latent_preview_png_b64(latent, z_dim, lat_h, lat_w, 256)!
	preview_cb(b64)
	return true
}

// qp_apply_regional_zones_f32 validates PromptZone bounds via build_zone_spatial_masks
// and blends base_cond with per-zone predicted latents via blend_regional_latents_f32.
pub fn qp_apply_regional_zones_f32(base_cond []f32, zone_preds [][]f32, zones []PromptZone, ch int, h int, w int) ![]f32 {
	if zones.len == 0 {
		return base_cond.clone()
	}
	if zone_preds.len != zones.len {
		return error('qp_apply_regional_zones_f32: zone_preds len ${zone_preds.len} != zones len ${zones.len}')
	}
	masks := build_zone_spatial_masks(zones, w, h)!
	return blend_regional_latents_f32(base_cond, zone_preds, masks, ch, h, w)
}

// qp_apply_reference_adain_flow_f32 applies AdaIN reference style transfer in x0-space
// for rectified-flow velocity predictions (x0 = x_t - sigma * v, v_adj = (x_t - x0_adj) / sigma).
pub fn qp_apply_reference_adain_flow_f32(cond_vel []f32, uncond_vel []f32, cur_lat []f32, ref_lat []f32, ch int, hw int, sigma f32, use_cfg bool, cfg ReferenceGuideConfig) !([]f32, []f32) {
	if cfg.weight <= f32(0.0) || sigma <= f32(1e-6) {
		return cond_vel.clone(), uncond_vel.clone()
	}
	total := ch * hw
	if cond_vel.len != total || cur_lat.len != total || ref_lat.len != total {
		return error('qp_apply_reference_adain_flow_f32: length mismatch cond=${cond_vel.len} lat=${cur_lat.len} ref=${ref_lat.len} expected=${total}')
	}
	if use_cfg && uncond_vel.len != total {
		return error('qp_apply_reference_adain_flow_f32: uncond_vel len ${uncond_vel.len} != expected ${total}')
	}
	s64 := f64(sigma)
	inv_s := 1.0 / s64
	mut lat64 := []f64{len: total}
	mut c64 := []f64{len: total}
	for i := 0; i < total; i++ {
		lat64[i] = f64(cur_lat[i])
		c64[i] = f64(cond_vel[i])
	}
	cond_x0_64 := convert_pred_to_x0_f64(lat64, c64, s64, .flow)!
	mut cond_x0 := []f32{len: total}
	for i := 0; i < total; i++ {
		cond_x0[i] = f32(cond_x0_64[i])
	}
	mut out_cond := []f32{len: total}
	if use_cfg {
		mut u64_arr := []f64{len: total}
		for i := 0; i < total; i++ {
			u64_arr[i] = f64(uncond_vel[i])
		}
		uncond_x0_64 := convert_pred_to_x0_f64(lat64, u64_arr, s64, .flow)!
		mut uncond_x0 := []f32{len: total}
		for i := 0; i < total; i++ {
			uncond_x0[i] = f32(uncond_x0_64[i])
		}
		adj_c, adj_u := apply_reference_adain_cfg_f32(cond_x0, uncond_x0, ref_lat, ch, hw, cfg)!
		mut out_uncond := []f32{len: total}
		for i := 0; i < total; i++ {
			out_cond[i] = f32((lat64[i] - f64(adj_c[i])) * inv_s)
			out_uncond[i] = f32((lat64[i] - f64(adj_u[i])) * inv_s)
		}
		return out_cond, out_uncond
	}
	adj_c := apply_reference_adain_f32(cond_x0, ref_lat, ch, hw, cfg)!
	for i := 0; i < total; i++ {
		out_cond[i] = f32((lat64[i] - f64(adj_c[i])) * inv_s)
	}
	return out_cond, uncond_vel.clone()
}

fn qp_align_cutoff_mask(prompt string, cond_len int, cutoff &AttributeCutoff) ([]bool, bool) {
	if cutoff == unsafe { nil } || cutoff.targets.len == 0 || cutoff.weight <= f32(0.0)
		|| cond_len <= 0 {
		return []bool{}, false
	}
	mut toks := []string{}
	for tok in prompt.split_any(' \t\n\r,.;:()[]{}') {
		if tok.len > 0 {
			toks << tok
		}
	}
	mut aligned := []string{len: cond_len}
	bos_off := if cond_len > toks.len { 1 } else { 0 }
	for i := 0; i < toks.len && (bos_off + i) < cond_len; i++ {
		aligned[bos_off + i] = toks[i]
	}
	mask := build_cutoff_token_mask(aligned, cutoff)
	mut any_mask := false
	for m in mask {
		if m {
			any_mask = true
			break
		}
	}
	return mask, any_mask
}

// qp_apply_attribute_cutoff_host_f32 attenuates masked prompt attribute tokens toward
// the unmasked mean embedding (or full mean if every row is masked).
pub fn qp_apply_attribute_cutoff_host_f32(prompt string, embeds []f32, cond_len int, dim int, cutoff &AttributeCutoff) !([]f32, bool) {
	if cond_len <= 0 || dim <= 0 || embeds.len != cond_len * dim {
		return error('qp_apply_attribute_cutoff_host_f32: invalid shape embeds=${embeds.len} cond_len=${cond_len} dim=${dim}')
	}
	mask, any_mask := qp_align_cutoff_mask(prompt, cond_len, cutoff)
	if !any_mask {
		return embeds.clone(), false
	}
	mut ref_vec := []f32{len: dim}
	mut ref_cnt := 0
	for i, m in mask {
		if !m {
			ref_cnt++
			base := i * dim
			for d := 0; d < dim; d++ {
				ref_vec[d] += embeds[base + d]
			}
		}
	}
	if ref_cnt > 0 {
		inv := f32(1.0) / f32(ref_cnt)
		for d := 0; d < dim; d++ {
			ref_vec[d] *= inv
		}
	} else {
		inv := f32(1.0) / f32(cond_len)
		for i := 0; i < cond_len; i++ {
			base := i * dim
			for d := 0; d < dim; d++ {
				ref_vec[d] += embeds[base + d]
			}
		}
		for d := 0; d < dim; d++ {
			ref_vec[d] *= inv
		}
	}
	out := apply_attribute_cutoff_f32(embeds, dim, mask, ref_vec, cutoff.weight)!
	return out, true
}

// qp_apply_tome_to_tokens_f32 consolidates cosine-similar conditioning tokens via
// bipartite token merging, returning the merge map and shorter merged tensor.
pub fn qp_apply_tome_to_tokens_f32(tokens []f32, seq_len int, dim int, ratio f32) !(TokenMergeMap, []f32) {
	return build_bipartite_merge_map(tokens, seq_len, dim, ratio)
}

fn qp_bf16_u16_to_f32(b u16) f32 {
	return math.f32_from_bits(u32(b) << 16)
}

fn qp_f32_to_bf16_rne(x f32) u16 {
	u := math.f32_bits(x)
	if (u & 0x7f800000) == 0x7f800000 && (u & 0x007fffff) != 0 {
		return u16((u >> 16) | 0x0040)
	}
	bias := u32(0x00007fff) + ((u >> 16) & 1)
	return u16((u + bias) >> 16)
}

fn qp_d2h_bf16_as_f32(ptr voidptr, count int, stream cuda.Stream, label string) ![]f32 {
	bytes := checked_mul_u64(u64(count), u64(2))!
	mut words := []u16{len: count}
	if cuda.stream_synchronize(stream) != 0 {
		return error('${label}: stream sync before BF16 D2H failed')
	}
	if cuda.memcpy_sync(unsafe { voidptr(words.data) }, ptr, bytes, cuda.cuda_memcpy_device_to_host) != 0 {
		return error('${label}: BF16 D2H copy failed')
	}
	mut out := []f32{len: count}
	for i, w in words {
		out[i] = qp_bf16_u16_to_f32(w)
	}
	return out
}

fn qp_h2d_f32_as_bf16(ptr voidptr, vals []f32, stream cuda.Stream, label string) ! {
	bytes := checked_mul_u64(u64(vals.len), u64(2))!
	mut words := []u16{len: vals.len}
	for i, v in vals {
		words[i] = qp_f32_to_bf16_rne(v)
	}
	if cuda.memcpy_async(ptr, unsafe { voidptr(words.data) }, bytes,
		cuda.cuda_memcpy_host_to_device, stream) != 0 {
		sync_stream_log(stream, '${label}.err_cleanup')
		return error('${label}: BF16 H2D copy failed')
	}
	if cuda.stream_synchronize(stream) != 0 {
		return error('${label}: stream sync after BF16 H2D failed')
	}
}

// qp_apply_prompt_cutoff_and_tome_buf applies optional attribute_cutoff (in-place)
// followed by optional token_merge_ratio (ToMe) sequence consolidation on a device
// BF16 conditioning buffer. On ToMe shrinkage, the old device pointer is freed after
// stream synchronization and the shorter replacement buffer is returned.
fn qp_apply_prompt_cutoff_and_tome_buf(prompt string, cond_buf GpuTensorBuf, dim int, cutoff &AttributeCutoff, tome_ratio f32, stream cuda.Stream) !(GpuTensorBuf, bool) {
	if cond_buf.dev_ptr == unsafe { nil } || cond_buf.shape.len < 1 || dim <= 0 {
		return cond_buf, false
	}
	cond_len := int(cond_buf.shape[0])
	if cond_len <= 0 {
		return cond_buf, false
	}
	if !is_finite_f32(tome_ratio) || tome_ratio < f32(0.0) || tome_ratio > f32(0.7) {
		return error('token_merge_ratio must be finite in [0.0, 0.7], got ${tome_ratio}')
	}
	_, need_cutoff := qp_align_cutoff_mask(prompt, cond_len, cutoff)
	need_tome := tome_ratio > f32(0.0) && cond_len >= 2
	if !need_cutoff && !need_tome {
		return cond_buf, false
	}
	total := cond_len * dim
	mut host := qp_d2h_bf16_as_f32(cond_buf.dev_ptr, total, stream, 'qwen_ext.cond_d2h')!
	mut changed := false
	if need_cutoff {
		adj, did_cut := qp_apply_attribute_cutoff_host_f32(prompt, host, cond_len, dim, cutoff)!
		if did_cut {
			host = adj.clone()
			changed = true
		}
	}
	if need_tome {
		mp, merged := qp_apply_tome_to_tokens_f32(host, cond_len, dim, tome_ratio)!
		if mp.merged_len > 0 && mp.merged_len < cond_len {
			new_bytes := checked_mul_u64(u64(merged.len), u64(2))!
			d_new := cuda.malloc_device(new_bytes)!
			qp_h2d_f32_as_bf16(d_new, merged, stream, 'qwen_ext.tome_h2d') or {
				sync_stream_log(stream, 'qwen_ext.tome_err_cleanup')
				cuda.free_device(d_new)
				return err
			}
			sync_stream_log(stream, 'qwen_ext.tome_replace_old')
			cuda.free_device(cond_buf.dev_ptr)
			return GpuTensorBuf{
				name:    cond_buf.name
				dev_ptr: d_new
				bytes:   new_bytes
				dtype:   'BF16'
				shape:   [i64(mp.merged_len), i64(dim)]
			}, true
		}
	}
	if changed {
		qp_h2d_f32_as_bf16(cond_buf.dev_ptr, host, stream, 'qwen_ext.cutoff_h2d')!
	}
	return cond_buf, changed
}

// qp_apply_control_hint_device applies d_out = cur_lat + scale * d_ctrl_hint on device.
fn qp_apply_control_hint_device(cur_lat voidptr, d_ctrl_hint voidptr, d_out voidptr, lat_elems int, scale f32, stream cuda.Stream) ! {
	qwen_dit_checked_ok(cuda.diff_edm_precond_f32(unsafe { &f32(cur_lat) },
		unsafe { &f32(d_ctrl_hint) }, unsafe { &f32(d_out) }, i64(lat_elems), f32(1.0), scale,
		stream), 'control_lora.hint_add')!
}
