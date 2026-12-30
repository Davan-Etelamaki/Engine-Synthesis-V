module multimodal

import crypto.sha256
import cuda
import sync

// ---- MultimodalCache: separate typed raw / embed / video entries ----

pub struct MultimodalCache {
pub:
	cfg ImagePatchConfig
pub mut:
	mu                &sync.Mutex = sync.new_mutex()
	cached_hashes     map[string]int
	cached_ptrs       map[string]voidptr
	cached_bytes      map[string]u64
	raw_key_hashes    map[string]u64
	raw_pin_counts    map[string]int
	insert_mu         &sync.Mutex = sync.new_mutex()
	cached_embeds     map[u64]EncodedImageTokens
	embed_bytes       map[u64]u64
	owned_image_bytes map[string][]u8
	lru_order         []string
	embed_lru_order   []u64
	sha256_to_hash    map[string]u64
	hash_to_sha256    map[u64]string
	cached_videos     map[u64]EncodedVideoTokens
	video_bytes       map[u64]u64
	video_lru_order   []u64
	used_bytes        u64
}

pub fn new_multimodal_cache(cfg ImagePatchConfig) MultimodalCache {
	return MultimodalCache{
		cfg:               cfg
		mu:                sync.new_mutex()
		cached_hashes:     map[string]int{}
		cached_ptrs:       map[string]voidptr{}
		cached_bytes:      map[string]u64{}
		raw_key_hashes:    map[string]u64{}
		raw_pin_counts:    map[string]int{}
		insert_mu:         sync.new_mutex()
		cached_embeds:     map[u64]EncodedImageTokens{}
		embed_bytes:       map[u64]u64{}
		owned_image_bytes: map[string][]u8{}
		lru_order:         []string{}
		embed_lru_order:   []u64{}
		sha256_to_hash:    map[string]u64{}
		hash_to_sha256:    map[u64]string{}
		cached_videos:     map[u64]EncodedVideoTokens{}
		video_bytes:       map[u64]u64{}
		video_lru_order:   []u64{}
	}
}

const default_multimodal_cache_bytes = u64(512 * 1024 * 1024)

fn (c &MultimodalCache) cache_limit_unlocked() u64 {
	if !c.cfg.enabled {
		return 0
	}
	if c.cfg.sysmem_cache_mb > 0 {
		return u64(c.cfg.sysmem_cache_mb) * 1024 * 1024
	}
	return default_multimodal_cache_bytes
}

fn (mut c MultimodalCache) remove_raw_entry_unlocked(raw_key string) {
	if (c.raw_pin_counts[raw_key] or { 0 }) > 0 {
		return
	}
	if b := c.cached_bytes[raw_key] {
		c.used_bytes -= if c.used_bytes > b { b } else { c.used_bytes }
	}
	c.cached_hashes.delete(raw_key)
	c.cached_ptrs.delete(raw_key)
	c.cached_bytes.delete(raw_key)
	c.raw_key_hashes.delete(raw_key)
	c.raw_pin_counts.delete(raw_key)
	c.owned_image_bytes.delete(raw_key)
	for i, h in c.lru_order {
		if h == raw_key {
			c.lru_order.delete(i)
			break
		}
	}
}

fn (mut c MultimodalCache) evict_oldest_unpinned_raw_unlocked() bool {
	for rk in c.lru_order {
		if (c.raw_pin_counts[rk] or { 0 }) > 0 {
			continue
		}
		c.remove_raw_entry_unlocked(rk)
		return true
	}
	return false
}

fn (mut c MultimodalCache) remove_embed_entry_unlocked(img_hash u64) {
	c.cached_embeds.delete(img_hash)
	if b := c.embed_bytes[img_hash] {
		if c.used_bytes >= b {
			c.used_bytes -= b
		} else {
			c.used_bytes = 0
		}
		c.embed_bytes.delete(img_hash)
	}
	for i, h in c.embed_lru_order {
		if h == img_hash {
			c.embed_lru_order.delete(i)
			break
		}
	}
	if sha := c.hash_to_sha256[img_hash] {
		c.sha256_to_hash.delete(sha)
		c.hash_to_sha256.delete(img_hash)
	}
}

fn (mut c MultimodalCache) remove_video_entry_unlocked(video_hash u64) {
	c.cached_videos.delete(video_hash)
	if b := c.video_bytes[video_hash] {
		c.used_bytes -= if c.used_bytes > b { b } else { c.used_bytes }
		c.video_bytes.delete(video_hash)
	}
	for i, h in c.video_lru_order {
		if h == video_hash {
			c.video_lru_order.delete(i)
			break
		}
	}
}

fn (mut c MultimodalCache) evict_any_until_fit_unlocked(bytes u64) bool {
	limit := c.cache_limit_unlocked()
	if limit == 0 {
		cuda.guard_host_ram_alloc(bytes, 'multimodal.vision_cache') or {
			eprintln('[multimodal] vision_cache guard_host_ram_alloc(${bytes}) rejected: ${err}')
			return false
		}
		return true
	}
	for c.used_bytes + bytes > limit {
		mut evicted := false
		if c.evict_oldest_unpinned_raw_unlocked() {
			evicted = true
		}
		if evicted {
			continue
		}
		if c.embed_lru_order.len > 0 {
			cand := c.embed_lru_order[0]
			c.remove_embed_entry_unlocked(cand)
			evicted = true
		}
		if evicted {
			continue
		}
		if c.video_lru_order.len > 0 {
			cand := c.video_lru_order[0]
			c.remove_video_entry_unlocked(cand)
			evicted = true
		}
		if !evicted {
			return false
		}
	}
	return true
}

fn (mut c MultimodalCache) evict_raw_to_fit_unlocked(raw_key string, bytes u64) bool {
	limit := c.cache_limit_unlocked()
	if raw_key in c.cached_bytes {
		if (c.raw_pin_counts[raw_key] or { 0 }) > 0 {
			return false
		}
		c.remove_raw_entry_unlocked(raw_key)
	}
	if limit == 0 {
		cuda.guard_host_ram_alloc(bytes, 'multimodal.vision_cache') or {
			eprintln('[multimodal] vision_cache guard_host_ram_alloc(${bytes}) rejected: ${err}')
			return false
		}
		return true
	}
	if bytes > limit {
		return false
	}
	// Raw-image registration is auxiliary to the embed/sha cache: reclaim only other
	// unpinned raw entries so a raw insert can never evict embeddings, video frames,
	// or live consumer-held owned_image_bytes.
	for c.used_bytes + bytes > limit {
		if !c.evict_oldest_unpinned_raw_unlocked() {
			break
		}
	}
	return c.used_bytes + bytes <= limit
}

fn (mut c MultimodalCache) evict_embed_to_fit_unlocked(img_hash u64, bytes u64) bool {
	limit := c.cache_limit_unlocked()
	if img_hash in c.embed_bytes {
		c.remove_embed_entry_unlocked(img_hash)
	}
	if limit > 0 && bytes > limit {
		return false
	}
	return c.evict_any_until_fit_unlocked(bytes)
}

fn (mut c MultimodalCache) evict_video_to_fit_unlocked(video_hash u64, bytes u64) bool {
	limit := c.cache_limit_unlocked()
	if video_hash in c.video_bytes {
		c.remove_video_entry_unlocked(video_hash)
	}
	if limit > 0 && bytes > limit {
		return false
	}
	return c.evict_any_until_fit_unlocked(bytes)
}

pub fn (c &MultimodalCache) get_image_tokens(key_in VisionCacheKey) ?int {
	raw_key := vision_cache_key_string(key_in)
	mut mu := c.mu
	mu.lock()
	defer {
		mu.unlock()
	}
	return c.cached_hashes[raw_key] or { return none }
}

// get_image_ptr returns the cached raw pointer and increments raw_pin_counts when
// backed by owned_image_bytes so eviction cannot free it until release_image_ptr.
pub fn (c &MultimodalCache) get_image_ptr(key_in VisionCacheKey) ?voidptr {
	raw_key := vision_cache_key_string(key_in)
	mut mu := c.mu
	mu.lock()
	defer {
		mu.unlock()
	}
	ptr := c.cached_ptrs[raw_key] or { return none }
	if raw_key in c.owned_image_bytes {
		mut pins := unsafe { &c.raw_pin_counts }
		(*pins)[raw_key] = ((*pins)[raw_key] or { 0 }) + 1
	}
	return ptr
}

pub fn (mut c MultimodalCache) release_image_ptr(key_in VisionCacheKey) {
	raw_key := vision_cache_key_string(key_in)
	c.mu.lock()
	defer {
		c.mu.unlock()
	}
	cnt := c.raw_pin_counts[raw_key] or { return }
	if cnt <= 1 {
		c.raw_pin_counts.delete(raw_key)
	} else {
		c.raw_pin_counts[raw_key] = cnt - 1
	}
}

pub fn (mut c MultimodalCache) get_embeds(img_hash u64) ?EncodedImageTokens {
	c.mu.lock()
	defer {
		c.mu.unlock()
	}
	tok := c.cached_embeds[img_hash] or { return none }
	for i, h in c.embed_lru_order {
		if h == img_hash {
			c.embed_lru_order.delete(i)
			c.embed_lru_order << img_hash
			break
		}
	}
	return tok
}

fn (mut c MultimodalCache) insert_raw_locked(raw_key string, num_tokens int, host_ptr voidptr, bytes u64) {
	c.cached_hashes[raw_key] = num_tokens
	c.cached_ptrs[raw_key] = host_ptr
	c.cached_bytes[raw_key] = bytes
	c.lru_order << raw_key
	c.used_bytes += bytes
}

fn (mut c MultimodalCache) insert_image_unlocked(raw_key string, num_tokens int, host_ptr voidptr, bytes u64) bool {
	if raw_key in c.owned_image_bytes {
		existing := c.owned_image_bytes[raw_key]
		if host_ptr != voidptr(existing.data) {
			return false
		}
		if cached_ptr := c.cached_ptrs[raw_key] {
			if cached_ptr != host_ptr {
				return false
			}
			c.cached_hashes[raw_key] = num_tokens
			return true
		}
		// Owned backing store was registered by insert_owned_image but the cache
		// entry itself has not been committed yet: fall through to eviction and
		// insertion under the same mutex.
	}
	if !c.evict_raw_to_fit_unlocked(raw_key, bytes) {
		return false
	}
	c.insert_raw_locked(raw_key, num_tokens, host_ptr, bytes)
	return true
}

pub fn (mut c MultimodalCache) insert_image(key_in VisionCacheKey, num_tokens int, host_ptr voidptr, bytes u64) bool {
	raw_key := vision_cache_key_string(key_in)
	if !c.cfg.enabled {
		return true
	}
	if num_tokens <= 0 {
		return false
	}
	c.mu.lock()
	defer {
		c.mu.unlock()
	}
	return c.insert_image_unlocked(raw_key, num_tokens, host_ptr, bytes)
}

pub fn (mut c MultimodalCache) insert_owned_image(key_in VisionCacheKey, num_tokens int, raw []u8) bool {
	raw_key := vision_cache_key_string(key_in)
	if !c.cfg.enabled {
		return true
	}
	if raw.len == 0 || num_tokens <= 0 {
		return false
	}
	if c.cfg.sysmem_cache_mb <= 0 {
		cuda.guard_host_ram_alloc(u64(raw.len), 'multimodal.vision_cache') or {
			eprintln('[multimodal] vision_cache guard_host_ram_alloc(${raw.len}) rejected: ${err}')
			return false
		}
	}
	owned := raw.clone()
	// Serialize owned-image registration and commit so insert_image runs with the
	// backing buffer pinned via raw_pin_counts (lock order: insert_mu -> mu).
	c.insert_mu.lock()
	defer {
		c.insert_mu.unlock()
	}
	c.mu.lock()
	if raw_key in c.cached_ptrs && raw_key !in c.owned_image_bytes {
		c.mu.unlock()
		return false
	}
	mut ptr := voidptr(unsafe { nil })
	mut bytes := u64(0)
	mut created := false
	if raw_key in c.owned_image_bytes {
		existing := c.owned_image_bytes[raw_key]
		if existing.len != owned.len {
			c.mu.unlock()
			return false
		}
		for i in 0 .. owned.len {
			if existing[i] != owned[i] {
				c.mu.unlock()
				return false
			}
		}
		ptr = voidptr(c.owned_image_bytes[raw_key].data)
		bytes = u64(c.owned_image_bytes[raw_key].len)
	} else {
		c.owned_image_bytes[raw_key] = owned
		created = true
		ptr = voidptr(c.owned_image_bytes[raw_key].data)
		bytes = u64(c.owned_image_bytes[raw_key].len)
	}
	c.raw_pin_counts[raw_key] = (c.raw_pin_counts[raw_key] or { 0 }) + 1
	c.mu.unlock()
	ok := c.insert_image(key_in, num_tokens, ptr, bytes)
	c.mu.lock()
	cnt := c.raw_pin_counts[raw_key] or { 0 }
	if cnt <= 1 {
		c.raw_pin_counts.delete(raw_key)
	} else {
		c.raw_pin_counts[raw_key] = cnt - 1
	}
	if !ok && created {
		if raw_key in c.owned_image_bytes && raw_key !in c.cached_ptrs {
			c.owned_image_bytes.delete(raw_key)
		}
	}
	c.mu.unlock()
	return ok
}

fn (mut c MultimodalCache) insert_embed_locked(img_hash u64, tok EncodedImageTokens, bytes u64) {
	c.cached_embeds[img_hash] = tok
	c.embed_bytes[img_hash] = bytes
	c.embed_lru_order << img_hash
	c.used_bytes += bytes
}

pub fn (mut c MultimodalCache) insert_embeds(img_hash u64, tok EncodedImageTokens) bool {
	if !c.cfg.enabled {
		return true
	}
	mut bytes := u64(tok.embeds_f16.len) * 2
	for ds in tok.deepstack_features {
		bytes += u64(ds.len) * 2
	}
	c.mu.lock()
	defer {
		c.mu.unlock()
	}
	if !c.evict_embed_to_fit_unlocked(img_hash, bytes) {
		return false
	}
	c.insert_embed_locked(img_hash, tok, bytes)
	return true
}

pub fn (mut c MultimodalCache) register_sha256(sha256_hex string, img_hash u64) {
	if !c.cfg.enabled || sha256_hex.len != 64 {
		return
	}
	norm := sha256_hex.to_lower()
	c.mu.lock()
	defer {
		c.mu.unlock()
	}
	if img_hash !in c.cached_embeds {
		return
	}
	if old_sha := c.hash_to_sha256[img_hash] {
		if old_sha != norm {
			c.sha256_to_hash.delete(old_sha)
		}
	}
	c.sha256_to_hash[norm] = img_hash
	c.hash_to_sha256[img_hash] = norm
}

pub fn (mut c MultimodalCache) insert_embeds_with_sha256(img_hash u64, sha256_hex string, tok EncodedImageTokens) bool {
	if !c.insert_embeds(img_hash, tok) {
		return false
	}
	c.register_sha256(sha256_hex, img_hash)
	return true
}

pub fn (mut c MultimodalCache) get_embeds_by_sha256(sha256_hex string) ?EncodedImageTokens {
	if sha256_hex.len != 64 {
		return none
	}
	norm := sha256_hex.to_lower()
	c.mu.lock()
	defer {
		c.mu.unlock()
	}
	img_hash := c.sha256_to_hash[norm] or { return none }
	tok := c.cached_embeds[img_hash] or { return none }
	for i, h in c.embed_lru_order {
		if h == img_hash {
			c.embed_lru_order.delete(i)
			c.embed_lru_order << img_hash
			break
		}
	}
	return tok
}

pub fn (mut c MultimodalCache) get_video_embeds(video_hash u64) ?EncodedVideoTokens {
	c.mu.lock()
	defer {
		c.mu.unlock()
	}
	tok := c.cached_videos[video_hash] or { return none }
	for i, h in c.video_lru_order {
		if h == video_hash {
			c.video_lru_order.delete(i)
			c.video_lru_order << video_hash
			break
		}
	}
	return tok
}

pub fn (mut c MultimodalCache) insert_video_embeds(video_hash u64, tok EncodedVideoTokens) bool {
	if !c.cfg.enabled {
		return true
	}
	mut bytes := u64(0)
	for f in tok.frames {
		bytes += u64(f.embeds_f16.len) * 2
		for ds in f.deepstack_features {
			bytes += u64(ds.len) * 2
		}
	}
	c.mu.lock()
	defer {
		c.mu.unlock()
	}
	if !c.evict_video_to_fit_unlocked(video_hash, bytes) {
		return false
	}
	c.video_bytes[video_hash] = bytes
	c.cached_videos[video_hash] = tok
	c.video_lru_order << video_hash
	c.used_bytes += bytes
	return true
}

pub fn (mut c MultimodalCache) register_raw_key_hash(key_in VisionCacheKey, img_hash u64) {
	if !c.cfg.enabled || img_hash == 0 {
		return
	}
	raw_key := vision_cache_key_string(key_in)
	c.mu.lock()
	defer {
		c.mu.unlock()
	}
	if raw_key in c.cached_ptrs {
		c.raw_key_hashes[raw_key] = img_hash
	}
}

fn (c &MultimodalCache) is_raw_key_pinned_unlocked(raw_key string, pinned_hashes map[u64]bool) bool {
	if (c.raw_pin_counts[raw_key] or { 0 }) > 0 {
		return true
	}
	if pinned_hashes.len == 0 {
		return false
	}
	if h := c.raw_key_hashes[raw_key] {
		if h in pinned_hashes {
			return true
		}
	}
	if raw_key.starts_with('u64:') {
		h := raw_key[4..].u64()
		if h != 0 && h in pinned_hashes {
			return true
		}
	}
	return false
}

fn (c &MultimodalCache) is_video_pinned_unlocked(video_hash u64, pinned_hashes map[u64]bool) bool {
	if pinned_hashes.len == 0 {
		return false
	}
	if video_hash in pinned_hashes {
		return true
	}
	if tok := c.cached_videos[video_hash] {
		for f in tok.frames {
			if f.img_hash != 0 && f.img_hash in pinned_hashes {
				return true
			}
		}
	}
	return false
}

fn (mut c MultimodalCache) evict_unpinned_entries(pinned_hashes map[u64]bool) int {
	c.mu.lock()
	defer {
		c.mu.unlock()
	}
	mut evicted := 0
	mut ri := 0
	for ri < c.lru_order.len {
		rk := c.lru_order[ri]
		if c.is_raw_key_pinned_unlocked(rk, pinned_hashes) {
			ri++
			continue
		}
		c.remove_raw_entry_unlocked(rk)
		evicted++
	}
	mut ei := 0
	for ei < c.embed_lru_order.len {
		h := c.embed_lru_order[ei]
		if h in pinned_hashes {
			ei++
			continue
		}
		c.remove_embed_entry_unlocked(h)
		evicted++
	}
	mut vi := 0
	for vi < c.video_lru_order.len {
		vh := c.video_lru_order[vi]
		if c.is_video_pinned_unlocked(vh, pinned_hashes) {
			vi++
			continue
		}
		c.remove_video_entry_unlocked(vh)
		evicted++
	}
	return evicted
}

// ---- Collision-resistant cache identity / content digests ----

pub type VisionCacheKey = u64 | string

fn vision_cache_key_string(key VisionCacheKey) string {
	if key is u64 {
		return 'u64:${key}'
	}
	if key is string {
		return 's:${key.len}:${key}'
	}
	return ''
}

const fnv1a_offset_64 = u64(0xcbf29ce484222325)
const fnv1a_prime_64 = u64(0x100000001b3)

@[inline]
fn fnv1a_mix_u32_le(h u64, v u32) u64 {
	mut acc := h
	acc ^= u64(v & 0xFF)
	acc *= fnv1a_prime_64
	acc ^= u64((v >> 8) & 0xFF)
	acc *= fnv1a_prime_64
	acc ^= u64((v >> 16) & 0xFF)
	acc *= fnv1a_prime_64
	acc ^= u64((v >> 24) & 0xFF)
	acc *= fnv1a_prime_64
	return acc
}

fn sha256_hex_text(text string) string {
	return sha256.sum(text.bytes()).hex()
}

fn vision_f32_digest_text(v f32) string {
	norm := if v == 0.0 { f32(0.0) } else { v }
	bits := unsafe { *(&u32(&norm)) }
	return '${bits:x8}'
}

// vision_cache_config_hash returns a SHA-256 canonical digest of the complete vision
// preprocessing / tower / projector / deepstack configuration. Every field that can alter
// the encoded image representation is included so config changes never reuse stale entries.
pub fn vision_cache_config_hash(vcfg VisionModelConfig) string {
	mut sb := ''
	sb += 'patch=${vcfg.patch_size}|tp=${vcfg.temporal_patch_size}|merge=${vcfg.spatial_merge_size}|pixtral=${vcfg.is_pixtral}|'
	sb += 'hidden=${vcfg.hidden_size}|out_hidden=${vcfg.out_hidden_size}|heads=${vcfg.num_heads}|head_dim=${vcfg.head_dim}|depth=${vcfg.depth}|intermediate=${vcfg.intermediate_size}|pos_emb=${vcfg.num_position_embeddings}|'
	sb += 'rope_theta=${vision_f32_digest_text(vcfg.rope_theta)}|layernorm_eps=${vision_f32_digest_text(vcfg.layernorm_eps)}|'
	sb += 'ln_norm=${vcfg.add_pre_mm_projector_layer_norm}|proj_gelu=${vcfg.projector_gelu_tanh}|key_prefix=${vcfg.key_prefix}|'
	sb += 'min_pixels=${vcfg.min_pixels}|max_pixels=${vcfg.max_pixels}|max_tokens=${vcfg.max_tokens}|attn=${int(vcfg.attention_mode)}|bypass_prefix=${vcfg.bypass_prefix_cache}|alpha=${int(vcfg.alpha_mode)}|'
	sb += 'vision_start=${vcfg.vision_start_token_id}|vision_end=${vcfg.vision_end_token_id}|image_token=${vcfg.image_token_id}|image_break=${vcfg.image_break_token_id}|video_token=${vcfg.video_token_id}|'
	sb += 'deepstack=['
	for idx in vcfg.deepstack_visual_indexes {
		sb += '${idx},'
	}
	sb += ']|mean=['
	for i in 0 .. 3 {
		sb += vision_f32_digest_text(vcfg.image_mean[i]) + ','
	}
	sb += ']|std=['
	for i in 0 .. 3 {
		sb += vision_f32_digest_text(vcfg.image_std[i]) + ','
	}
	sb += ']'
	return sha256_hex_text(sb)
}

// vision_cache_identity_digest binds model/weights identity and dtype/precision into the
// cache key alongside the full vision configuration.
fn vision_cache_identity_digest(model_dir string, precision string, vcfg VisionModelConfig) string {
	cfg := vision_cache_config_hash(vcfg)
	prec := if precision.len > 0 {
		precision
	} else if vcfg.is_pixtral {
		'bf16'
	} else {
		'fp16'
	}
	return sha256_hex_text('model_dir=${model_dir}|precision=${prec}|config=${cfg}')
}

// vision_patch_content_hash computes a 64-bit FNV-1a content hash of (grid_h, grid_w, patch_bytes).
pub fn vision_patch_content_hash(grid_h int, grid_w int, patch_bytes []u8) u64 {
	mut h := fnv1a_offset_64
	h = fnv1a_mix_u32_le(h, u32(grid_h))
	h = fnv1a_mix_u32_le(h, u32(grid_w))
	for b in patch_bytes {
		h ^= u64(b)
		h *= fnv1a_prime_64
	}
	return h
}

// vision_patch_f16_content_hash computes the same 64-bit FNV-1a content hash over little-endian FP16 patch words.
pub fn vision_patch_f16_content_hash(grid_h int, grid_w int, patches_f16 []u16) u64 {
	mut h := fnv1a_offset_64
	h = fnv1a_mix_u32_le(h, u32(grid_h))
	h = fnv1a_mix_u32_le(h, u32(grid_w))
	for w in patches_f16 {
		h ^= u64(w & 0xFF)
		h *= fnv1a_prime_64
		h ^= u64((w >> 8) & 0xFF)
		h *= fnv1a_prime_64
	}
	return h
}

fn sha256_patch_bytes_digest(grid_h int, grid_w int, patch_bytes []u8, cfg_digest string, fnv u64) string {
	mut h := sha256.new()
	h.write('grid=${grid_h}x${grid_w}|cfg=${cfg_digest}|fnv=${fnv:x}|bytes='.bytes()) or {
		eprintln('[vision_cache] WARN: sha256.write header failed: ${err}')
	}
	h.write(patch_bytes) or {
		eprintln('[vision_cache] WARN: sha256.write patch_bytes failed: ${err}')
	}
	return h.sum([]).hex()
}

fn sha256_patch_f16_digest(grid_h int, grid_w int, patches_f16 []u16, cfg_digest string, fnv u64) string {
	mut bytes := []u8{len: patches_f16.len * 2}
	for i, w in patches_f16 {
		bytes[i * 2] = u8(w & 0xFF)
		bytes[i * 2 + 1] = u8((w >> 8) & 0xFF)
	}
	return sha256_patch_bytes_digest(grid_h, grid_w, bytes, cfg_digest, fnv)
}

// vision_patch_content_hash_with_config returns a collision-resistant SHA-256 digest of
// the byte patches + complete vision config (canonical for single-image and packed paths).
pub fn vision_patch_content_hash_with_config(grid_h int, grid_w int, patch_bytes []u8, vcfg VisionModelConfig) string {
	fnv := vision_patch_content_hash(grid_h, grid_w, patch_bytes)
	return sha256_patch_bytes_digest(grid_h, grid_w, patch_bytes, vision_cache_config_hash(vcfg), fnv)
}

// vision_patch_f16_content_hash_with_config returns the canonical SHA-256 digest of
// FP16 patch words + complete vision config (identical byte-level canonicalization to bytes path).
pub fn vision_patch_f16_content_hash_with_config(grid_h int, grid_w int, patches_f16 []u16, vcfg VisionModelConfig) string {
	fnv := vision_patch_f16_content_hash(grid_h, grid_w, patches_f16)
	return sha256_patch_f16_digest(grid_h, grid_w, patches_f16, vision_cache_config_hash(vcfg), fnv)
}

// vision_image_content_key is the single canonical encoder cache key helper for both
// the single-image and packed GPU paths: model/precision/config identity bound to the
// FP16 patch content digest (never a path-specific RGB or word-format variant).
pub fn vision_image_content_key(identity_digest string, grid_h int, grid_w int, patches_f16 []u16, vcfg VisionModelConfig) string {
	content := vision_patch_f16_content_hash_with_config(grid_h, grid_w, patches_f16, vcfg)
	return vision_combine_image_key(identity_digest, content)
}

// vision_combine_image_key binds model/weights identity + precision with the canonical
// content digest into the final cache key used by both single and packed live paths.
fn vision_combine_image_key(identity_digest string, content_digest string) string {
	return sha256_hex_text('identity=${identity_digest}|content=${content_digest}')
}

// vision_image_content_digest returns the collision-resistant SHA-256 key for raw image
// bytes bound to the full vision model identity / precision / preprocessing config.
pub fn vision_image_content_digest(model_dir string, precision string, raw []u8, vcfg VisionModelConfig) string {
	id := vision_cache_identity_digest(model_dir, precision, vcfg)
	raw_digest := vision_patch_content_hash_with_config(0, 0, raw, vcfg)
	return vision_combine_image_key(id, raw_digest)
}

pub struct VisionEncoderCacheEntry {
pub mut:
	key               string
	tokens            EncodedImageTokens
	bytes             u64
	remaining_rows    map[u64]int // request_id -> remaining unconsumed visual rows
	total_pinned_rows int
}

pub struct VisionEncoderCache {
pub:
	max_entries int = 64
	max_bytes   u64 = 512 * 1024 * 1024
pub mut:
	mu               &sync.Mutex = sync.new_mutex()
	gate_mu          &sync.Mutex = sync.new_mutex() // serializes reverse-index resolution with put/evict
	entries          map[string]VisionEncoderCacheEntry
	img_hash_to_keys map[u64][]string // img_hash -> all alias content keys (single+packed)
	lru_order        []string
	used_bytes       u64
	hits             u64
	misses           u64
	evictions        u64
}

pub fn new_vision_encoder_cache(max_entries int, max_bytes u64) VisionEncoderCache {
	return VisionEncoderCache{
		max_entries:      if max_entries > 0 { max_entries } else { 64 }
		max_bytes:        if max_bytes > 0 { max_bytes } else { default_multimodal_cache_bytes }
		mu:               sync.new_mutex()
		gate_mu:          sync.new_mutex()
		entries:          map[string]VisionEncoderCacheEntry{}
		img_hash_to_keys: map[u64][]string{}
		lru_order:        []string{}
	}
}

fn new_vision_encoder_cache_disabled() VisionEncoderCache {
	return VisionEncoderCache{
		max_entries:      0
		max_bytes:        0
		mu:               sync.new_mutex()
		gate_mu:          sync.new_mutex()
		entries:          map[string]VisionEncoderCacheEntry{}
		img_hash_to_keys: map[u64][]string{}
		lru_order:        []string{}
	}
}

// evict_unpinned_entries_unlocked requires caller to hold c.gate_mu and c.mu.
fn (mut c VisionEncoderCache) evict_unpinned_entries_unlocked() (int, map[u64]bool) {
	mut evicted := 0
	mut idx := 0
	for idx < c.lru_order.len {
		cand_key := c.lru_order[idx]
		entry := c.entries[cand_key] or {
			c.lru_order.delete(idx)
			continue
		}
		if entry.total_pinned_rows > 0 {
			idx++
			continue
		}
		c.lru_order.delete(idx)
		if c.used_bytes >= entry.bytes {
			c.used_bytes -= entry.bytes
		} else {
			c.used_bytes = 0
		}
		c.entries.delete(cand_key)
		c.remove_key_aliases_unlocked(cand_key)
		c.evictions++
		evicted++
	}
	mut pinned := map[u64]bool{}
	for _, entry in c.entries {
		if entry.total_pinned_rows > 0 && entry.tokens.img_hash != 0 {
			pinned[entry.tokens.img_hash] = true
		}
	}
	for h, keys in c.img_hash_to_keys {
		for k in keys {
			if entry := c.entries[k] {
				if entry.total_pinned_rows > 0 {
					pinned[h] = true
					break
				}
			}
		}
	}
	return evicted, pinned
}

fn encoded_image_tokens_bytes(tok EncodedImageTokens) u64 {
	mut b := u64(tok.embeds_f16.len) * 2
	for feat in tok.deepstack_features {
		b += u64(feat.len) * 2
	}
	return b
}

fn (mut c VisionEncoderCache) touch_lru_unlocked(key string) {
	for i, k in c.lru_order {
		if k == key {
			c.lru_order.delete(i)
			c.lru_order << key
			return
		}
	}
	c.lru_order << key
}

fn (mut c VisionEncoderCache) add_img_alias_unlocked(img_hash u64, key string) {
	mut list := c.img_hash_to_keys[img_hash] or { []string{} }
	for k in list {
		if k == key {
			c.img_hash_to_keys[img_hash] = list
			return
		}
	}
	list << key
	c.img_hash_to_keys[img_hash] = list
}

fn (mut c VisionEncoderCache) remove_img_alias_unlocked(img_hash u64, key string) {
	mut list := c.img_hash_to_keys[img_hash] or { return }
	mut out := []string{cap: list.len}
	for k in list {
		if k != key {
			out << k
		}
	}
	if out.len == 0 {
		c.img_hash_to_keys.delete(img_hash)
	} else {
		c.img_hash_to_keys[img_hash] = out
	}
}

fn (mut c VisionEncoderCache) remove_key_aliases_unlocked(key string) {
	mut to_delete := []u64{}
	mut to_update := map[u64][]string{}
	for h, list in c.img_hash_to_keys {
		mut found := false
		for k in list {
			if k == key {
				found = true
				break
			}
		}
		if !found {
			continue
		}
		mut out := []string{cap: list.len}
		for k in list {
			if k != key {
				out << k
			}
		}
		if out.len == 0 {
			to_delete << h
		} else {
			to_update[h] = out
		}
	}
	for h in to_delete {
		c.img_hash_to_keys.delete(h)
	}
	for h, out in to_update {
		c.img_hash_to_keys[h] = out
	}
}

fn (mut c VisionEncoderCache) evict_unpinned_unlocked(incoming_bytes u64, incoming_is_new bool) bool {
	mut idx := 0
	for idx < c.lru_order.len {
		over_entries := c.max_entries > 0 && incoming_is_new && c.entries.len >= c.max_entries
		over_bytes := c.max_bytes > 0 && c.used_bytes + incoming_bytes > c.max_bytes
		if !over_entries && !over_bytes {
			return true
		}
		cand_key := c.lru_order[idx]
		entry := c.entries[cand_key] or {
			c.lru_order.delete(idx)
			continue
		}
		if entry.total_pinned_rows > 0 {
			idx++
			continue
		}
		c.lru_order.delete(idx)
		if c.used_bytes >= entry.bytes {
			c.used_bytes -= entry.bytes
		} else {
			c.used_bytes = 0
		}
		c.entries.delete(cand_key)
		c.remove_key_aliases_unlocked(cand_key)
		c.evictions++
	}
	over_entries := c.max_entries > 0 && incoming_is_new && c.entries.len >= c.max_entries
	over_bytes := c.max_bytes > 0 && c.used_bytes + incoming_bytes > c.max_bytes
	return !over_entries && !over_bytes
}

pub fn (mut c VisionEncoderCache) get(content_key_in VisionCacheKey) ?EncodedImageTokens {
	content_key := vision_cache_key_string(content_key_in)
	c.mu.lock()
	defer {
		c.mu.unlock()
	}
	entry := c.entries[content_key] or {
		c.misses++
		return none
	}
	c.hits++
	c.touch_lru_unlocked(content_key)
	return entry.tokens
}

pub fn (mut c VisionEncoderCache) put(content_key_in VisionCacheKey, tok EncodedImageTokens) bool {
	content_key := vision_cache_key_string(content_key_in)
	entry_bytes := encoded_image_tokens_bytes(tok)
	c.gate_mu.lock()
	defer {
		c.gate_mu.unlock()
	}
	c.mu.lock()
	defer {
		c.mu.unlock()
	}
	if c.max_bytes == 0 || entry_bytes > c.max_bytes {
		return false
	}
	new_img_hash := tok.img_hash
	if mut existing := c.entries[content_key] {
		old_bytes := existing.bytes
		old_img_hash := existing.tokens.img_hash
		// Detach the old entry from entries/LRU and accounting exactly once so eviction
		// below can never remove the same content_key again.
		c.entries.delete(content_key)
		for i, k in c.lru_order {
			if k == content_key {
				c.lru_order.delete(i)
				break
			}
		}
		if c.used_bytes >= old_bytes {
			c.used_bytes -= old_bytes
		} else {
			c.used_bytes = 0
		}
		if !c.evict_unpinned_unlocked(entry_bytes, false) {
			existing.tokens = existing.tokens
			c.entries[content_key] = existing
			c.lru_order << content_key
			c.used_bytes += old_bytes
			return false
		}
		existing.tokens = tok
		existing.bytes = entry_bytes
		c.entries[content_key] = existing
		if old_img_hash != new_img_hash {
			c.remove_img_alias_unlocked(old_img_hash, content_key)
		}
		c.inherit_alias_pins_locked(new_img_hash, content_key)
		c.add_img_alias_unlocked(new_img_hash, content_key)
		c.used_bytes += entry_bytes
		c.lru_order << content_key
		return true
	}
	if !c.evict_unpinned_unlocked(entry_bytes, true) {
		return false
	}
	c.entries[content_key] = VisionEncoderCacheEntry{
		key:               content_key
		tokens:            tok
		bytes:             entry_bytes
		remaining_rows:    map[u64]int{}
		total_pinned_rows: 0
	}
	c.inherit_alias_pins_locked(new_img_hash, content_key)
	c.add_img_alias_unlocked(new_img_hash, content_key)
	c.lru_order << content_key
	c.used_bytes += entry_bytes
	return true
}

// ensure_image_tokens_resident guarantees that an embed hit served from MultimodalCache
// remains pinnable by restoring a dedicated VisionEncoderCache entry when the encoder
// layer was evicted independently.
pub fn (mut c VisionEncoderCache) ensure_image_tokens_resident(tok EncodedImageTokens) bool {
	if tok.img_hash == 0 {
		return false
	}
	key := vision_cache_key_string('mm:${tok.img_hash:x}')
	entry_bytes := encoded_image_tokens_bytes(tok)
	c.gate_mu.lock()
	defer {
		c.gate_mu.unlock()
	}
	c.mu.lock()
	defer {
		c.mu.unlock()
	}
	if keys := c.img_hash_to_keys[tok.img_hash] {
		if keys.len > 0 {
			for k in keys {
				if k in c.entries {
					return true
				}
			}
		}
	}
	if c.max_bytes == 0 || entry_bytes > c.max_bytes {
		return false
	}
	if key in c.entries {
		c.inherit_alias_pins_locked(tok.img_hash, key)
		c.add_img_alias_unlocked(tok.img_hash, key)
		return true
	}
	if !c.evict_unpinned_unlocked(entry_bytes, true) {
		return false
	}
	c.entries[key] = VisionEncoderCacheEntry{
		key:               key
		tokens:            tok
		bytes:             entry_bytes
		remaining_rows:    map[u64]int{}
		total_pinned_rows: 0
	}
	c.inherit_alias_pins_locked(tok.img_hash, key)
	c.add_img_alias_unlocked(tok.img_hash, key)
	c.lru_order << key
	c.used_bytes += entry_bytes
	return true
}

// inherit_alias_pins_locked makes a newly registered alias inherit the currently
// active request pins of its sibling aliases, so a pixel identity that was already
// pinned remains consumable when a cache hit registers an additional alias later.
fn (mut c VisionEncoderCache) inherit_alias_pins_locked(img_hash u64, content_key string) {
	if img_hash == 0 || content_key !in c.entries {
		return
	}
	keys := c.img_hash_to_keys[img_hash] or { return }
	mut inherited := map[u64]int{}
	for key in keys {
		if key == content_key {
			continue
		}
		src_entry := c.entries[key] or { continue }
		for req_id, rows in src_entry.remaining_rows {
			prev := inherited[req_id] or { 0 }
			if rows > prev {
				inherited[req_id] = rows
			}
		}
	}
	if inherited.len == 0 {
		return
	}
	mut entry := c.entries[content_key] or { return }
	for req_id, rows in inherited {
		prev := entry.remaining_rows[req_id] or { 0 }
		if rows > prev {
			entry.remaining_rows[req_id] = rows
		}
	}
	mut total := 0
	for _, rows in entry.remaining_rows {
		total += rows
	}
	entry.total_pinned_rows = total
	c.entries[content_key] = entry
}

fn (mut c VisionEncoderCache) pin_rows_locked(content_key string, req_id u64, rows int) bool {
	mut entry := c.entries[content_key] or { return false }
	prev := entry.remaining_rows[req_id] or { 0 }
	entry.remaining_rows[req_id] = prev + rows
	entry.total_pinned_rows += rows
	c.entries[content_key] = entry
	c.touch_lru_unlocked(content_key)
	return true
}

// consume_rows_locked applies the canonical row-refcount transition under gate_mu + mu.
fn (mut c VisionEncoderCache) consume_rows_locked(content_key string, req_id u64, consumed int) int {
	if consumed <= 0 {
		return 0
	}
	mut entry := c.entries[content_key] or { return 0 }
	cur := entry.remaining_rows[req_id] or { return 0 }
	dec := if consumed >= cur { cur } else { consumed }
	rem := cur - dec
	if rem == 0 {
		entry.remaining_rows.delete(req_id)
	} else {
		entry.remaining_rows[req_id] = rem
	}
	if entry.total_pinned_rows >= dec {
		entry.total_pinned_rows -= dec
	} else {
		entry.total_pinned_rows = 0
	}
	c.entries[content_key] = entry
	return rem
}

// release_request clears all remaining-row pins held by `req_id` across all cached entries.
// The whole current alias set is cleared while holding gate_mu + mu, so a concurrent
// register_image_alias (which also takes gate_mu) can neither inherit pins after a snapshot
// nor leave a newly added alias pinned forever.
pub fn (mut c VisionEncoderCache) release_request(req_id u64) {
	if req_id == 0 {
		return
	}
	c.gate_mu.lock()
	defer {
		c.gate_mu.unlock()
	}
	c.mu.lock()
	defer {
		c.mu.unlock()
	}
	keys := c.entries.keys()
	for k in keys {
		entry := c.entries[k] or { continue }
		if req_id in entry.remaining_rows {
			rem := entry.remaining_rows[req_id] or { continue }
			if rem <= 0 {
				mut e_clean := entry
				e_clean.remaining_rows.delete(req_id)
				c.entries[k] = e_clean
				continue
			}
			_ = c.consume_rows_locked(k, req_id, rem)
		}
	}
}

// pin_rows_for_image resolves ALL alias content keys of img_hash and validates the whole
// alias set before mutating any entry, so failure never leaves partial pins behind.
pub fn (mut c VisionEncoderCache) pin_rows_for_image(img_hash u64, req_id u64, rows int) bool {
	if rows <= 0 || req_id == 0 {
		return false
	}
	// Resolve the complete alias set, validate it, and pin every alias under one
	// gate_mu + mu critical section. register_image_alias and consume_rows_for_image
	// take the same locks, so an alias can never land between resolution and pinning.
	c.gate_mu.lock()
	defer {
		c.gate_mu.unlock()
	}
	c.mu.lock()
	defer {
		c.mu.unlock()
	}
	keys := c.img_hash_to_keys[img_hash] or { return false }
	if keys.len == 0 {
		return false
	}
	for key in keys {
		if key !in c.entries {
			return false
		}
	}
	for key in keys {
		if !c.pin_rows_locked(key, req_id, rows) {
			return false
		}
	}
	return true
}

// consume_rows_for_image validates every alias (existence, pin, agreement) before
// mutating any entry, then consumes all aliases under the same lock.
pub fn (mut c VisionEncoderCache) consume_rows_for_image(img_hash u64, req_id u64, consumed int) !int {
	if consumed <= 0 {
		return error('consume_rows_for_image requires consumed > 0')
	}
	if req_id == 0 {
		return error('consume_rows_for_image requires a non-zero request id')
	}
	c.gate_mu.lock()
	defer {
		c.gate_mu.unlock()
	}
	c.mu.lock()
	defer {
		c.mu.unlock()
	}
	keys := c.img_hash_to_keys[img_hash] or {
		return error('image ${img_hash:x} is not resident in VisionEncoderCache')
	}
	if keys.len == 0 {
		return error('image ${img_hash:x} has no resident cache keys')
	}
	mut expected_cur := -1
	for key in keys {
		entry := c.entries[key] or {
			return error('image ${img_hash:x} alias ${key} is missing')
		}
		cur := entry.remaining_rows[req_id] or {
			return error('request ${req_id} holds no pinned rows for image ${img_hash:x} key ${key}')
		}
		if consumed > cur {
			return error('request ${req_id} consumed ${consumed} rows for image ${img_hash:x}, only ${cur} pinned')
		}
		if expected_cur < 0 {
			expected_cur = cur
		} else if cur != expected_cur {
			return error('request ${req_id} alias pinned row mismatch for image ${img_hash:x}')
		}
	}
	rem := expected_cur - consumed
	for key in keys {
		got_rem := c.consume_rows_locked(key, req_id, consumed)
		if got_rem != rem {
			return error('request ${req_id} alias remaining rows mismatch for image ${img_hash:x}')
		}
	}
	return rem
}

fn vision_cache_key_from_encoded(raw string) VisionCacheKey {
	if raw.starts_with('u64:') {
		return raw[4..].u64()
	}
	if raw.starts_with('s:') {
		idx := raw.index_after_(':', 2)
		if idx >= 0 && idx + 1 <= raw.len {
			return raw[idx + 1..]
		}
	}
	return raw
}

// is_image_pinned reports whether every resident alias of img_hash still has pinned rows.
pub fn (mut c VisionEncoderCache) is_image_pinned(img_hash u64) bool {
	c.gate_mu.lock()
	c.mu.lock()
	keys := (c.img_hash_to_keys[img_hash] or { []string{} }).clone()
	c.mu.unlock()
	c.gate_mu.unlock()
	if keys.len == 0 {
		return false
	}
	for key in keys {
		if c.pinned_rows(vision_cache_key_from_encoded(key)) <= 0 {
			return false
		}
	}
	return true
}

pub fn (mut c VisionEncoderCache) pinned_rows(content_key_in VisionCacheKey) int {
	content_key := vision_cache_key_string(content_key_in)
	c.gate_mu.lock()
	defer {
		c.gate_mu.unlock()
	}
	c.mu.lock()
	defer {
		c.mu.unlock()
	}
	entry := c.entries[content_key] or { return 0 }
	return entry.total_pinned_rows
}

pub fn (mut c VisionEncoderCache) len() int {
	c.mu.lock()
	defer {
		c.mu.unlock()
	}
	return c.entries.len
}

// register_image_alias maps an additional raw-file identity onto one content-key entry.
// The content key remains canonical; aliases only drive pin/consume/eviction ownership.
pub fn (mut c VisionEncoderCache) register_image_alias(img_hash u64, content_key_in VisionCacheKey) bool {
	if img_hash == 0 {
		return false
	}
	content_key := vision_cache_key_string(content_key_in)
	c.gate_mu.lock()
	defer {
		c.gate_mu.unlock()
	}
	c.mu.lock()
	defer {
		c.mu.unlock()
	}
	if content_key !in c.entries {
		return false
	}
	c.inherit_alias_pins_locked(img_hash, content_key)
	c.add_img_alias_unlocked(img_hash, content_key)
	return true
}

fn encoded_image_tokens_with_hash(tok EncodedImageTokens, img_hash u64) EncodedImageTokens {
	return EncodedImageTokens{
		embeds_f16:         tok.embeds_f16
		num_tokens:         tok.num_tokens
		hidden_size:        tok.hidden_size
		grid_t:             tok.grid_t
		grid_h:             tok.grid_h
		grid_w:             tok.grid_w
		img_hash:           img_hash
		embeddings:         tok.embeddings
		deepstack_layers:   tok.deepstack_layers
		deepstack_features: tok.deepstack_features
	}
}
