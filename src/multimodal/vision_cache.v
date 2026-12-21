module multimodal

import sync

pub struct MultimodalCache {
pub:
	cfg ImagePatchConfig
pub mut:
	mu              &sync.Mutex = sync.new_mutex()
	cached_hashes   map[u64]int
	cached_ptrs     map[u64]voidptr
	cached_bytes    map[u64]u64
	cached_embeds   map[u64]EncodedImageTokens
	lru_order       []u64
	sha256_to_hash  map[string]u64
	hash_to_sha256  map[u64]string
	cached_videos   map[u64]EncodedVideoTokens
	video_bytes     map[u64]u64
	video_lru_order []u64
	used_bytes      u64
}

pub fn new_multimodal_cache(cfg ImagePatchConfig) MultimodalCache {
	return MultimodalCache{
		cfg:             cfg
		mu:              sync.new_mutex()
		cached_hashes:   map[u64]int{}
		cached_ptrs:     map[u64]voidptr{}
		cached_bytes:    map[u64]u64{}
		cached_embeds:   map[u64]EncodedImageTokens{}
		lru_order:       []u64{}
		sha256_to_hash:  map[string]u64{}
		hash_to_sha256:  map[u64]string{}
		cached_videos:   map[u64]EncodedVideoTokens{}
		video_bytes:     map[u64]u64{}
		video_lru_order: []u64{}
	}
}

pub fn (c &MultimodalCache) get_image_tokens(img_hash u64) ?int {
	mut mu := c.mu
	mu.lock()
	defer {
		mu.unlock()
	}
	return c.cached_hashes[img_hash] or { return none }
}

pub fn (c &MultimodalCache) get_image_ptr(img_hash u64) ?voidptr {
	mut mu := c.mu
	mu.lock()
	defer {
		mu.unlock()
	}
	return c.cached_ptrs[img_hash] or { return none }
}

pub fn (mut c MultimodalCache) get_embeds(img_hash u64) ?EncodedImageTokens {
	c.mu.lock()
	defer {
		c.mu.unlock()
	}
	tok := c.cached_embeds[img_hash] or { return none }
	// Touch LRU order
	for i, h in c.lru_order {
		if h == img_hash {
			c.lru_order.delete(i)
			c.lru_order << img_hash
			break
		}
	}
	return tok
}

fn (mut c MultimodalCache) remove_image_entry_unlocked(img_hash u64) {
	c.cached_hashes.delete(img_hash)
	c.cached_ptrs.delete(img_hash)
	c.cached_bytes.delete(img_hash)
	c.cached_embeds.delete(img_hash)
	if sha := c.hash_to_sha256[img_hash] {
		c.sha256_to_hash.delete(sha)
		c.hash_to_sha256.delete(img_hash)
	}
}

fn (mut c MultimodalCache) evict_to_fit_unlocked(img_hash u64, bytes u64) bool {
	limit := if c.cfg.sysmem_cache_mb > 0 {
		u64(c.cfg.sysmem_cache_mb) * 1024 * 1024
	} else {
		u64(0)
	}
	if old_bytes := c.cached_bytes[img_hash] {
		if c.used_bytes >= old_bytes {
			c.used_bytes -= old_bytes
		} else {
			c.used_bytes = 0
		}
		for i, h in c.lru_order {
			if h == img_hash {
				c.lru_order.delete(i)
				break
			}
		}
	}
	if limit > 0 && bytes > limit {
		c.remove_image_entry_unlocked(img_hash)
		return false
	}
	if limit > 0 {
		for c.lru_order.len > 0 && c.used_bytes + bytes > limit {
			evict := c.lru_order[0]
			c.lru_order.delete(0)
			if b := c.cached_bytes[evict] {
				if c.used_bytes >= b {
					c.used_bytes -= b
				} else {
					c.used_bytes = 0
				}
			}
			c.remove_image_entry_unlocked(evict)
		}
		for c.video_lru_order.len > 0 && c.used_bytes + bytes > limit {
			evict_v := c.video_lru_order[0]
			c.video_lru_order.delete(0)
			if b := c.video_bytes[evict_v] {
				if c.used_bytes >= b {
					c.used_bytes -= b
				} else {
					c.used_bytes = 0
				}
			}
			c.video_bytes.delete(evict_v)
			c.cached_videos.delete(evict_v)
		}
	}
	return true
}

fn (mut c MultimodalCache) evict_video_to_fit_unlocked(video_hash u64, bytes u64) bool {
	limit := if c.cfg.sysmem_cache_mb > 0 {
		u64(c.cfg.sysmem_cache_mb) * 1024 * 1024
	} else {
		u64(0)
	}
	if old_bytes := c.video_bytes[video_hash] {
		if c.used_bytes >= old_bytes {
			c.used_bytes -= old_bytes
		} else {
			c.used_bytes = 0
		}
		for i, h in c.video_lru_order {
			if h == video_hash {
				c.video_lru_order.delete(i)
				break
			}
		}
	}
	if limit > 0 && bytes > limit {
		c.video_bytes.delete(video_hash)
		c.cached_videos.delete(video_hash)
		return false
	}
	if limit > 0 {
		for c.video_lru_order.len > 0 && c.used_bytes + bytes > limit {
			evict_v := c.video_lru_order[0]
			c.video_lru_order.delete(0)
			if b := c.video_bytes[evict_v] {
				if c.used_bytes >= b {
					c.used_bytes -= b
				} else {
					c.used_bytes = 0
				}
			}
			c.video_bytes.delete(evict_v)
			c.cached_videos.delete(evict_v)
		}
		for c.lru_order.len > 0 && c.used_bytes + bytes > limit {
			evict := c.lru_order[0]
			c.lru_order.delete(0)
			if b := c.cached_bytes[evict] {
				if c.used_bytes >= b {
					c.used_bytes -= b
				} else {
					c.used_bytes = 0
				}
			}
			c.remove_image_entry_unlocked(evict)
		}
	}
	return true
}

pub fn (mut c MultimodalCache) insert_image(img_hash u64, num_tokens int, host_ptr voidptr, bytes u64) {
	if !c.cfg.enabled {
		return
	}
	c.mu.lock()
	defer {
		c.mu.unlock()
	}
	if !c.evict_to_fit_unlocked(img_hash, bytes) {
		return
	}
	c.cached_hashes[img_hash] = num_tokens
	c.cached_ptrs[img_hash] = host_ptr
	c.cached_bytes[img_hash] = bytes
	c.lru_order << img_hash
	c.used_bytes += bytes
}

pub fn (mut c MultimodalCache) insert_embeds(img_hash u64, tok EncodedImageTokens) {
	if !c.cfg.enabled {
		return
	}
	mut bytes := u64(tok.embeds_f16.len) * 2
	for ds in tok.deepstack_features {
		bytes += u64(ds.len) * 2
	}
	c.mu.lock()
	defer {
		c.mu.unlock()
	}
	if !c.evict_to_fit_unlocked(img_hash, bytes) {
		return
	}
	c.cached_hashes[img_hash] = tok.num_tokens
	c.cached_ptrs[img_hash] = if tok.embeds_f16.len > 0 {
		voidptr(tok.embeds_f16.data)
	} else {
		unsafe { nil }
	}
	c.cached_bytes[img_hash] = bytes
	c.cached_embeds[img_hash] = tok
	c.lru_order << img_hash
	c.used_bytes += bytes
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

pub fn (mut c MultimodalCache) insert_embeds_with_sha256(img_hash u64, sha256_hex string, tok EncodedImageTokens) {
	c.insert_embeds(img_hash, tok)
	c.register_sha256(sha256_hex, img_hash)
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
	for i, h in c.lru_order {
		if h == img_hash {
			c.lru_order.delete(i)
			c.lru_order << img_hash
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

pub fn (mut c MultimodalCache) insert_video_embeds(video_hash u64, tok EncodedVideoTokens) {
	if !c.cfg.enabled {
		return
	}
	mut bytes := u64(0)
	for f in tok.frames {
		bytes += u64(f.embeds_f16.len) * 2
	}
	c.mu.lock()
	defer {
		c.mu.unlock()
	}
	if !c.evict_video_to_fit_unlocked(video_hash, bytes) {
		return
	}
	c.video_bytes[video_hash] = bytes
	c.cached_videos[video_hash] = tok
	c.video_lru_order << video_hash
	c.used_bytes += bytes
}

// ---- Content-Hash VisionEncoderCache (Bounded LRU + Per-Request Row Refcounts) ----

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

@[inline]
fn fnv1a_mix_f32_le(h u64, v f32) u64 {
	norm := if v == 0.0 { f32(0.0) } else { v }
	bits := unsafe { *(&u32(&norm)) }
	return fnv1a_mix_u32_le(h, bits)
}

// vision_cache_config_hash hashes preprocessing and architecture parameters that affect
// vision patchification and tower outputs so config changes never reuse stale cached entries.
pub fn vision_cache_config_hash(vcfg VisionModelConfig) u64 {
	mut h := fnv1a_offset_64
	h = fnv1a_mix_u32_le(h, u32(vcfg.patch_size))
	h = fnv1a_mix_u32_le(h, u32(vcfg.temporal_patch_size))
	h = fnv1a_mix_u32_le(h, u32(vcfg.spatial_merge_size))
	h = fnv1a_mix_u32_le(h, if vcfg.is_pixtral { u32(1) } else { u32(0) })
	for i := 0; i < 3; i++ {
		h = fnv1a_mix_f32_le(h, vcfg.image_mean[i])
	}
	for i := 0; i < 3; i++ {
		h = fnv1a_mix_f32_le(h, vcfg.image_std[i])
	}
	return h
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

// vision_patch_content_hash_with_config combines the byte content hash with vision config parameters.
pub fn vision_patch_content_hash_with_config(grid_h int, grid_w int, patch_bytes []u8, vcfg VisionModelConfig) u64 {
	mut h := vision_patch_content_hash(grid_h, grid_w, patch_bytes)
	cfg_h := vision_cache_config_hash(vcfg)
	h = fnv1a_mix_u32_le(h, u32(cfg_h & 0xFFFFFFFF))
	h = fnv1a_mix_u32_le(h, u32((cfg_h >> 32) & 0xFFFFFFFF))
	return h
}

// vision_patch_f16_content_hash_with_config combines the FP16 patch content hash with vision config parameters.
pub fn vision_patch_f16_content_hash_with_config(grid_h int, grid_w int, patches_f16 []u16, vcfg VisionModelConfig) u64 {
	mut h := vision_patch_f16_content_hash(grid_h, grid_w, patches_f16)
	cfg_h := vision_cache_config_hash(vcfg)
	h = fnv1a_mix_u32_le(h, u32(cfg_h & 0xFFFFFFFF))
	h = fnv1a_mix_u32_le(h, u32((cfg_h >> 32) & 0xFFFFFFFF))
	return h
}

pub struct VisionEncoderCacheEntry {
pub mut:
	key               u64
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
	mu         &sync.Mutex = sync.new_mutex()
	entries    map[u64]VisionEncoderCacheEntry
	lru_order  []u64 // oldest at index 0, most-recently-used at end
	used_bytes u64
	hits       u64
	misses     u64
	evictions  u64
}

pub fn new_vision_encoder_cache(max_entries int, max_bytes u64) VisionEncoderCache {
	return VisionEncoderCache{
		max_entries: if max_entries > 0 { max_entries } else { 64 }
		max_bytes:   max_bytes
		mu:          sync.new_mutex()
		entries:     map[u64]VisionEncoderCacheEntry{}
		lru_order:   []u64{}
	}
}

fn encoded_image_tokens_bytes(tok EncodedImageTokens) u64 {
	mut b := u64(tok.embeds_f16.len) * 2
	for feat in tok.deepstack_features {
		b += u64(feat.len) * 2
	}
	return b
}

fn (mut c VisionEncoderCache) touch_lru_unlocked(key u64) {
	for i, k in c.lru_order {
		if k == key {
			c.lru_order.delete(i)
			c.lru_order << key
			return
		}
	}
	c.lru_order << key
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
		c.evictions++
	}
	over_entries := c.max_entries > 0 && incoming_is_new && c.entries.len >= c.max_entries
	over_bytes := c.max_bytes > 0 && c.used_bytes + incoming_bytes > c.max_bytes
	return !over_entries && !over_bytes
}

pub fn (mut c VisionEncoderCache) get(content_hash u64) ?EncodedImageTokens {
	c.mu.lock()
	defer {
		c.mu.unlock()
	}
	entry := c.entries[content_hash] or {
		c.misses++
		return none
	}
	c.hits++
	c.touch_lru_unlocked(content_hash)
	return entry.tokens
}

pub fn (mut c VisionEncoderCache) put(content_hash u64, tok EncodedImageTokens) bool {
	entry_bytes := encoded_image_tokens_bytes(tok)
	c.mu.lock()
	defer {
		c.mu.unlock()
	}
	if c.max_bytes > 0 && entry_bytes > c.max_bytes {
		return false
	}
	if mut existing := c.entries[content_hash] {
		old_bytes := existing.bytes
		if c.used_bytes >= old_bytes {
			c.used_bytes -= old_bytes
		} else {
			c.used_bytes = 0
		}
		if !c.evict_unpinned_unlocked(entry_bytes, false) {
			c.used_bytes += old_bytes
			return false
		}
		existing.tokens = tok
		existing.bytes = entry_bytes
		c.entries[content_hash] = existing
		c.used_bytes += entry_bytes
		c.touch_lru_unlocked(content_hash)
		return true
	}
	if !c.evict_unpinned_unlocked(entry_bytes, true) {
		return false
	}
	c.entries[content_hash] = VisionEncoderCacheEntry{
		key:               content_hash
		tokens:            tok
		bytes:             entry_bytes
		remaining_rows:    map[u64]int{}
		total_pinned_rows: 0
	}
	c.lru_order << content_hash
	c.used_bytes += entry_bytes
	return true
}

// pin_rows pins `rows` remaining visual rows for `req_id` so chunked prefill cannot evict
// the entry before all visual tokens for that request have been consumed.
pub fn (mut c VisionEncoderCache) pin_rows(content_hash u64, req_id u64, rows int) bool {
	if rows <= 0 {
		return false
	}
	c.mu.lock()
	defer {
		c.mu.unlock()
	}
	mut entry := c.entries[content_hash] or { return false }
	prev := entry.remaining_rows[req_id] or { 0 }
	entry.remaining_rows[req_id] = prev + rows
	entry.total_pinned_rows += rows
	c.entries[content_hash] = entry
	c.touch_lru_unlocked(content_hash)
	return true
}

// consume_rows decrements the remaining-row refcount for `req_id` by `consumed` and
// returns the remaining row count for that request (0 once fully consumed).
pub fn (mut c VisionEncoderCache) consume_rows(content_hash u64, req_id u64, consumed int) int {
	if consumed <= 0 {
		return 0
	}
	c.mu.lock()
	defer {
		c.mu.unlock()
	}
	mut entry := c.entries[content_hash] or { return 0 }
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
	c.entries[content_hash] = entry
	return rem
}

// release_request clears all remaining-row pins held by `req_id` across all cached entries.
pub fn (mut c VisionEncoderCache) release_request(req_id u64) {
	c.mu.lock()
	defer {
		c.mu.unlock()
	}
	keys := c.entries.keys()
	for k in keys {
		mut entry := c.entries[k] or { continue }
		if cur := entry.remaining_rows[req_id] {
			entry.remaining_rows.delete(req_id)
			if entry.total_pinned_rows >= cur {
				entry.total_pinned_rows -= cur
			} else {
				entry.total_pinned_rows = 0
			}
			c.entries[k] = entry
		}
	}
}

pub fn (mut c VisionEncoderCache) is_pinned(content_hash u64) bool {
	return c.pinned_rows(content_hash) > 0
}

pub fn (mut c VisionEncoderCache) pinned_rows(content_hash u64) int {
	c.mu.lock()
	defer {
		c.mu.unlock()
	}
	entry := c.entries[content_hash] or { return 0 }
	return entry.total_pinned_rows
}

pub fn (mut c VisionEncoderCache) len() int {
	c.mu.lock()
	defer {
		c.mu.unlock()
	}
	return c.entries.len
}
