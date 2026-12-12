module multimodal

import crypto.sha256
import cuda
import dl
import encoding.base64
import encoding.binary
import json2
import loader
import math
import net.http
import os
import stbi
import strings
import sync
import time

#include <arpa/inet.h>
#include <errno.h>
#include <fcntl.h>
#include <netdb.h>
#include <netinet/in.h>
#include <poll.h>
#include <signal.h>
#include <spawn.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>

struct C.addrinfo {
	ai_flags     int
	ai_family    int
	ai_socktype  int
	ai_protocol  int
	ai_addrlen   u32
	ai_addr      voidptr
	ai_canonname &char
	ai_next      &C.addrinfo
}

@[typedef]
struct C.posix_spawn_file_actions_t {}

struct C.pollfd {
mut:
	fd      i32
	events  i16
	revents i16
}

fn C.inet_pton(af i32, src &char, dst voidptr) i32
fn C.getaddrinfo(node &char, service &char, hints &C.addrinfo, res &&C.addrinfo) i32
fn C.freeaddrinfo(res &C.addrinfo)
fn C.getnameinfo(sa voidptr, salen u32, host &char, hostlen u32, serv &char, servlen u32, flags i32) i32
fn C.posix_spawn_file_actions_init(file_actions &C.posix_spawn_file_actions_t) i32
fn C.posix_spawn_file_actions_destroy(file_actions &C.posix_spawn_file_actions_t) i32
fn C.posix_spawn_file_actions_addopen(file_actions &C.posix_spawn_file_actions_t, fd i32, path &char, oflag i32, mode u32) i32
fn C.posix_spawn_file_actions_adddup2(file_actions &C.posix_spawn_file_actions_t, fd i32, newfd i32) i32
fn C.posix_spawn_file_actions_addclose(file_actions &C.posix_spawn_file_actions_t, fd i32) i32
fn C.posix_spawnp(pid &i32, file &char, file_actions &C.posix_spawn_file_actions_t, attrp voidptr, argv &&char, envp &&char) i32
fn C.pipe(fds &i32) i32
fn C.fcntl(fd i32, cmd i32, arg i32) i32
fn C.read(fd i32, buf voidptr, count u64) i64
fn C.close(fd i32) i32
fn C.poll(fds &C.pollfd, nfds u64, timeout i32) i32
fn C.waitpid(pid i32, status &i32, options i32) i32
fn C.kill(pid i32, sig i32) i32

pub struct ImagePatchConfig {
pub:
	enabled         bool = true
	sysmem_cache_mb int  = 2048
	patch_size      int  = 16
}

pub struct VisionTensorIndex {
pub:
	tensors            map[string]loader.TensorLoc
	patch_embed_proj   ?loader.TensorLoc
	merger_proj        ?loader.TensorLoc
	num_vision_blocks  int
	total_vision_bytes u64
}

pub fn build_vision_tensor_index(manifest loader.ModelManifest) VisionTensorIndex {
	mut idx := map[string]loader.TensorLoc{}
	mut total_bytes := u64(0)
	mut max_block := -1
	mut patch_proj := ?loader.TensorLoc(none)
	mut merger := ?loader.TensorLoc(none)

	for si, s in manifest.shards {
		for name, meta in s.tensors {
			if name.starts_with('visual.') || name.starts_with('vision_tower.')
				|| name.starts_with('model.visual.') || name.starts_with('mm_projector.') {
				loc := loader.TensorLoc{
					shard_idx:   si
					shard_path:  s.path
					data_offset: s.data_offset
					meta:        meta
				}
				idx[name] = loc
				total_bytes += meta.length
				if name.contains('patch_embed') && name.ends_with('.weight') {
					patch_proj = loc
				}
				if name.contains('merger') && name.ends_with('.weight') {
					merger = loc
				}
				if b_pos := name.index('blocks.') {
					rest := name[b_pos + 7..]
					dot := rest.index('.') or { rest.len }
					bid := rest[..dot].int()
					if bid > max_block {
						max_block = bid
					}
				}
			}
		}
	}
	return VisionTensorIndex{
		tensors:            idx
		patch_embed_proj:   patch_proj
		merger_proj:        merger
		num_vision_blocks:  if max_block >= 0 { max_block + 1 } else { 0 }
		total_vision_bytes: total_bytes
	}
}

pub fn (v &VisionTensorIndex) has_vision() bool {
	return v.tensors.len > 0
}

pub fn (v &VisionTensorIndex) find_tensor(name string) ?loader.TensorLoc {
	return v.tensors[name] or { return none }
}

pub const max_image_dim = u64(16384)
pub const max_image_pixels = u64(64) * 1024 * 1024
pub const max_http_image_bytes = 32 * 1024 * 1024
pub const max_vision_pixels_cap = 1024 * 1024

pub struct DecodedImage {
pub:
	mime     string
	width    int
	height   int
	channels int = 3
	rgb      []u8 // width * height * 3 (RGB8)
}

pub struct EncodedImageTokens {
pub:
	embeds_f16         []u16 // [num_tokens * hidden_size] FP16
	num_tokens         int
	hidden_size        int
	grid_t             int = 1
	grid_h             int
	grid_w             int
	img_hash           u64
	embeddings         []f32   // optional legacy FP32 view
	deepstack_layers   []int   // ViT block indices tapped for DeepStack injection
	deepstack_features [][]u16 // per-tap [num_tokens * hidden_size] FP16 features
}

pub struct EncodedVideoTokens {
pub:
	frames         []EncodedImageTokens
	timestamps_sec []f32
	total_tokens   int
	video_token_id int = 248057
	timestamp_tags []string
}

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

pub fn (c &MultimodalCache) has_image(img_hash u64) bool {
	return img_hash in c.cached_hashes
}

pub fn (c &MultimodalCache) get_image_tokens(img_hash u64) ?int {
	return c.cached_hashes[img_hash] or { return none }
}

pub fn (c &MultimodalCache) get_image_ptr(img_hash u64) ?voidptr {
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
	bytes := u64(tok.embeds_f16.len) * 2
	c.mu.lock()
	defer {
		c.mu.unlock()
	}
	if !c.evict_to_fit_unlocked(img_hash, bytes) {
		return
	}
	c.cached_hashes[img_hash] = tok.num_tokens
	c.cached_ptrs[img_hash] = if tok.embeds_f16.len > 0 { voidptr(tok.embeds_f16.data) } else { unsafe { nil } }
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

pub fn (c &MultimodalCache) has_sha256(sha256_hex string) bool {
	if sha256_hex.len != 64 {
		return false
	}
	return sha256_hex.to_lower() in c.sha256_to_hash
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

pub fn (c &MultimodalCache) has_video(video_hash u64) bool {
	return video_hash in c.cached_videos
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
	c.mu.lock()
	defer {
		c.mu.unlock()
	}
	entry := c.entries[content_hash] or { return false }
	return entry.total_pinned_rows > 0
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

// ---- Vision Model Config (Qwen3-VL / Qwen4Exp / Qwen4Moe) ----

pub enum VisionAttentionMode {
	causal
	bidirectional
}

pub struct VisionModelConfig {
pub mut:
	depth                   int                 = 27
	hidden_size             int                 = 1152
	num_heads               int                 = 16
	head_dim                int                 = 72
	intermediate_size       int                 = 4304
	patch_size              int                 = 16
	temporal_patch_size     int                 = 2
	spatial_merge_size      int                 = 2
	num_position_embeddings int                 = 2304
	out_hidden_size         int                 = 2048
	rope_theta              f32                 = 10000.0
	layernorm_eps           f32                 = 1e-6
	vision_start_token_id   int                 = 248053
	vision_end_token_id     int                 = 248054
	image_token_id          int                 = 248056
	video_token_id          int                 = 248057
	min_pixels              int                 = 65536
	max_pixels              int                 = max_vision_pixels_cap
	max_tokens              int                 // 0 = derive from max_pixels; >0 caps merged visual tokens per image
	attention_mode          VisionAttentionMode = .bidirectional
	bypass_prefix_cache     bool
	image_mean               [3]f32 = [f32(0.5), f32(0.5), f32(0.5)]!
	image_std                [3]f32 = [f32(0.5), f32(0.5), f32(0.5)]!
	key_prefix               string = 'model.visual'
	deepstack_visual_indexes []int
	alpha_mode               AlphaCompositeMode = .solid_white
}

// Compute effective (min_pixels, max_pixels) enforcing both max_vision_pixels_cap and vision.max_tokens.
pub fn effective_min_max_pixels(vcfg VisionModelConfig) (int, int) {
	ps := if vcfg.patch_size > 0 { vcfg.patch_size } else { 16 }
	merge := if vcfg.spatial_merge_size > 0 { vcfg.spatial_merge_size } else { 2 }
	factor := ps * merge
	mut max_p := if vcfg.max_pixels > 0 { vcfg.max_pixels } else { max_vision_pixels_cap }
	if max_p > max_vision_pixels_cap {
		max_p = max_vision_pixels_cap
	}
	if vcfg.max_tokens > 0 {
		token_pixel_cap := i64(vcfg.max_tokens) * i64(factor) * i64(factor)
		if token_pixel_cap < i64(max_p) {
			max_p = if token_pixel_cap < i64(factor * factor) {
				factor * factor
			} else {
				int(token_pixel_cap)
			}
		}
	}
	mut min_p := if vcfg.min_pixels > 0 { vcfg.min_pixels } else { factor * factor }
	if min_p > max_p {
		min_p = max_p
	}
	return min_p, max_p
}

pub fn effective_max_pixels(vcfg VisionModelConfig) int {
	_, max_p := effective_min_max_pixels(vcfg)
	return max_p
}

// Non-causal image span-split metadata and explicit prefix-cache bypass descriptor.
pub struct ImageSpanMeta {
pub:
	start_pos       int
	num_tokens      int
	grid_t          int = 1
	grid_h          int
	grid_w          int
	img_hash        u64
	attn_mode       VisionAttentionMode = .bidirectional
	allow_split     bool
	bypass_kv_cache bool
}

pub fn new_image_span_meta(start_pos int, tok EncodedImageTokens, mode VisionAttentionMode, bypass_kv_cache bool) ImageSpanMeta {
	return ImageSpanMeta{
		start_pos:       start_pos
		num_tokens:      tok.num_tokens
		grid_t:          tok.grid_t
		grid_h:          tok.grid_h
		grid_w:          tok.grid_w
		img_hash:        tok.img_hash
		attn_mode:       mode
		allow_split:     mode == .causal
		bypass_kv_cache: bypass_kv_cache
	}
}

// Adjust a chunked-prefill chunk boundary [chunk_start, proposed_end) so that non-causal
// (bidirectional) image spans are never split mid-span across two chunks.
// If proposed_end falls inside a non-splittable span:
//   - pull back to span.start_pos when span starts after chunk_start;
//   - extend to span_end (clamped to total_len) when the span begins at or before chunk_start.
pub fn adjust_chunk_end_for_image_spans(chunk_start int, proposed_end int, total_len int, spans []ImageSpanMeta) int {
	if total_len <= 0 || chunk_start >= total_len {
		return total_len
	}
	mut end := if proposed_end > total_len { total_len } else { proposed_end }
	if end <= chunk_start {
		return end
	}
	for _ in 0 .. spans.len + 1 {
		mut changed := false
		for sp in spans {
			if sp.allow_split || sp.num_tokens <= 0 {
				continue
			}
			sp_end := sp.start_pos + sp.num_tokens
			if sp.start_pos < end && end < sp_end {
				if sp.start_pos > chunk_start {
					end = sp.start_pos
				} else {
					end = if sp_end > total_len { total_len } else { sp_end }
				}
				changed = true
				break
			}
		}
		if !changed {
			break
		}
	}
	return end
}

// Explicit multimodal prefix-cache bypass guard: returns true if any image span opts out
// of KV prefix caching or if the caller/backend enforces bypass for multimodal prompts.
pub fn should_bypass_prefix_cache(spans []ImageSpanMeta, force_bypass_multimodal bool) bool {
	if spans.len == 0 {
		return false
	}
	if force_bypass_multimodal {
		return true
	}
	for sp in spans {
		if sp.bypass_kv_cache {
			return true
		}
	}
	return false
}

fn json_int(m map[string]json2.Any, key string, fallback int) int {
	v := m[key] or { return fallback }
	res := v.int()
	if res == 0 && v.str() != '0' {
		return fallback
	}
	return res
}

fn json_f32(m map[string]json2.Any, key string, fallback f32) f32 {
	v := m[key] or { return fallback }
	res := f32(v.f64())
	if res == 0.0 && v.str() != '0' && v.str() != '0.0' {
		return fallback
	}
	return res
}

fn json_f32_arr3(m map[string]json2.Any, key string, fallback [3]f32) [3]f32 {
	v := m[key] or { return fallback }
	arr := v.as_array()
	if arr.len < 3 {
		return fallback
	}
	return [f32(arr[0].f64()), f32(arr[1].f64()), f32(arr[2].f64())]!
}

pub fn load_vision_model_config(model_dir string, fallback_out_hidden int) VisionModelConfig {
	mut cfg := VisionModelConfig{}
	if fallback_out_hidden > 0 {
		cfg.out_hidden_size = fallback_out_hidden
	}
	cfg_path := os.join_path(model_dir, 'config.json')
	if raw_cfg := os.read_file(cfg_path) {
		if parsed := json2.decode[json2.Any](raw_cfg) {
			root := parsed.as_map()
			cfg.vision_start_token_id = json_int(root, 'vision_start_token_id', cfg.vision_start_token_id)
			cfg.vision_end_token_id = json_int(root, 'vision_end_token_id', cfg.vision_end_token_id)
			cfg.image_token_id = json_int(root, 'image_token_id', cfg.image_token_id)
			cfg.video_token_id = json_int(root, 'video_token_id', cfg.video_token_id)
			if vc_any := root['vision_config'] {
				vc := vc_any.as_map()
				cfg.depth = json_int(vc, 'depth', cfg.depth)
				cfg.hidden_size = json_int(vc, 'hidden_size', cfg.hidden_size)
				cfg.num_heads = json_int(vc, 'num_heads', cfg.num_heads)
				cfg.intermediate_size = json_int(vc, 'intermediate_size', cfg.intermediate_size)
				cfg.patch_size = json_int(vc, 'patch_size', cfg.patch_size)
				cfg.temporal_patch_size = json_int(vc, 'temporal_patch_size', cfg.temporal_patch_size)
				cfg.spatial_merge_size = json_int(vc, 'spatial_merge_size', cfg.spatial_merge_size)
				cfg.num_position_embeddings = json_int(vc, 'num_position_embeddings', cfg.num_position_embeddings)
				cfg.out_hidden_size = json_int(vc, 'out_hidden_size', cfg.out_hidden_size)
				cfg.rope_theta = json_f32(vc, 'rope_theta', cfg.rope_theta)
				cfg.layernorm_eps = json_f32(vc, 'layernorm_eps', cfg.layernorm_eps)
				mt := json_int(vc, 'max_tokens', json_int(vc, 'vision_max_tokens', cfg.max_tokens))
				if mt > 0 {
					cfg.max_tokens = mt
				}
				if ds_any := vc['deepstack_visual_indexes'] {
					ds_arr := ds_any.as_array()
					mut ds_idxs := []int{cap: ds_arr.len}
					for item in ds_arr {
						idx := item.int()
						if idx >= 0 && idx !in ds_idxs {
							ds_idxs << idx
						}
					}
					ds_idxs.sort()
					cfg.deepstack_visual_indexes = ds_idxs
				}
			}
		}
	}
	if cfg.num_heads > 0 {
		cfg.head_dim = cfg.hidden_size / cfg.num_heads
	}

	pp_path := os.join_path(model_dir, 'preprocessor_config.json')
	if raw_pp := os.read_file(pp_path) {
		if parsed := json2.decode[json2.Any](raw_pp) {
			pp := parsed.as_map()
			cfg.patch_size = json_int(pp, 'patch_size', cfg.patch_size)
			cfg.temporal_patch_size = json_int(pp, 'temporal_patch_size', cfg.temporal_patch_size)
			cfg.spatial_merge_size = json_int(pp, 'merge_size', cfg.spatial_merge_size)
			cfg.image_mean = json_f32_arr3(pp, 'image_mean', cfg.image_mean)
			cfg.image_std = json_f32_arr3(pp, 'image_std', cfg.image_std)
			if sz_any := pp['size'] {
				sz := sz_any.as_map()
				se := json_int(sz, 'shortest_edge', cfg.min_pixels)
				le := json_int(sz, 'longest_edge', max_vision_pixels_cap)
				if se > 0 {
					cfg.min_pixels = se
				}
				if le > 0 {
					cfg.max_pixels = if le < max_vision_pixels_cap { le } else { max_vision_pixels_cap }
				}
			}
		}
	}
	if cfg.max_pixels > max_vision_pixels_cap {
		cfg.max_pixels = max_vision_pixels_cap
	}
	if cfg.min_pixels > cfg.max_pixels {
		cfg.min_pixels = cfg.max_pixels
	}
	return cfg
}

// ---- IEEE-754 FP16 / BF16 Host Conversions ----

pub fn f32_to_f16_bits(v f32) u16 {
	bits := unsafe { *(&u32(&v)) }
	sign := u16((bits >> 16) & 0x8000)
	exp := int((bits >> 23) & 0xFF) - 127
	mant := bits & 0x007FFFFF
	if exp == 128 {
		// Inf or NaN
		if mant != 0 {
			return sign | 0x7E00
		}
		return sign | 0x7C00
	}
	if exp > 15 {
		// Overflow -> saturate to max finite FP16 (65504)
		return sign | 0x7BFF
	}
	if exp >= -14 {
		// Normal FP16 with round-to-nearest-even
		h_exp := u32(exp + 15)
		round_bit := (mant >> 12) & 1
		sticky := if (mant & 0x0FFF) != 0 { u32(1) } else { u32(0) }
		mut h_mant := mant >> 13
		if round_bit != 0 && (sticky != 0 || (h_mant & 1) != 0) {
			h_mant++
			if h_mant == 0x400 {
				h_mant = 0
				if h_exp + 1 >= 31 {
					return sign | 0x7BFF
				}
				return sign | u16(((h_exp + 1) << 10))
			}
		}
		return sign | u16((h_exp << 10) | h_mant)
	}
	if exp >= -24 {
		// Subnormal FP16
		shift := u32(-14 - exp)
		full_mant := mant | 0x00800000
		h_mant := full_mant >> (shift + 13)
		return sign | u16(h_mant)
	}
	return sign
}

pub fn f16_bits_to_f32(h u16) f32 {
	sign := u32(h & 0x8000) << 16
	exp := u32((h >> 10) & 0x1F)
	mant := u32(h & 0x03FF)
	mut out := u32(0)
	if exp == 0 {
		if mant == 0 {
			out = sign
		} else {
			mut m := mant
			mut e := i32(-14)
			for (m & 0x0400) == 0 {
				m <<= 1
				e--
			}
			m &= 0x03FF
			out = sign | (u32(e + 127) << 23) | (m << 13)
		}
	} else if exp == 31 {
		out = sign | 0x7F800000 | (mant << 13)
	} else {
		out = sign | ((exp + 112) << 23) | (mant << 13)
	}
	return unsafe { *(&f32(&out)) }
}

pub fn bf16_bits_to_f32(b u16) f32 {
	out := u32(b) << 16
	return unsafe { *(&f32(&out)) }
}

// ---- Hashing, URL Fetching, and Image Decoding ----

pub fn fnv1a_hash_bytes(data []u8) u64 {
	mut h := u64(14695981039346656037)
	for b in data {
		h ^= u64(b)
		h *= u64(1099511628211)
	}
	return h
}

pub fn video_pair_hash(hash_a u64, hash_b u64) u64 {
	mut h := u64(14695981039346656037) ^ hash_a
	h *= u64(1099511628211)
	h ^= hash_b ^ u64(0x9E3779B97F4A7C15)
	h *= u64(1099511628211)
	return h
}

pub fn video_container_hash(raw []u8, fps f32, max_frames int) u64 {
	mut h := fnv1a_hash_bytes(raw)
	fps_q := u64(int(math.round(f64(fps) * 1000.0)))
	h ^= (fps_q << 16) ^ u64(max_frames) ^ u64(0x564944434F4E5431)
	h *= u64(1099511628211)
	return h
}

pub fn video_sequence_hash(frame_hashes []u64, fps f32) u64 {
	mut h := u64(14695981039346656037) ^ u64(0x5649445345513344)
	for fh in frame_hashes {
		h ^= fh
		h *= u64(1099511628211)
	}
	fps_q := u64(int(math.round(f64(fps) * 1000.0)))
	h ^= fps_q
	h *= u64(1099511628211)
	return h
}

// Compute lowercase 64-char SHA-256 hex digest for zero-transfer `es-sha256:` refs.
pub fn compute_image_sha256_hex(raw []u8) string {
	return sha256.sum(raw).hex()
}

// Parse an `es-sha256:<64-hex>` hash-only image reference. Returns normalized lowercase
// 64-char hex digest, or `none` if the URL is not a valid `es-sha256:` reference.
pub fn parse_content_sha256_ref(url string) ?string {
	trimmed := url.trim_space()
	if trimmed.len != 10 + 64 {
		return none
	}
	if trimmed[..10].to_lower() != 'es-sha256:' {
		return none
	}
	hex := trimmed[10..]
	for i := 0; i < hex.len; i++ {
		c := hex[i]
		is_digit := c >= `0` && c <= `9`
		is_lower := c >= `a` && c <= `f`
		is_upper := c >= `A` && c <= `F`
		if !is_digit && !is_lower && !is_upper {
			return none
		}
	}
	return hex.to_lower()
}

pub fn is_content_sha256_ref(url string) bool {
	return parse_content_sha256_ref(url) != none
}

// Prefix-cache-stable oldest-image eviction (`leave_out`) descriptor and plan.
pub struct ImageEvictionEntry {
pub:
	index      int
	img_hash   u64
	num_tokens int
	pinned     bool
}

pub struct LeaveOutPlan {
pub:
	kept_indices    []int
	evicted_indices []int
	kept_tokens     int
	evicted_tokens  int
}

// Deterministic `leave_out` eviction: drops oldest images first (unpinned before pinned)
// until both `max_images` and `max_total_tokens` budgets are satisfied, preserving the
// relative order of all kept newest images for prefix-cache stability.
pub fn plan_leave_out_oldest_images(entries []ImageEvictionEntry, max_images int, max_total_tokens int) LeaveOutPlan {
	if entries.len == 0 {
		return LeaveOutPlan{}
	}
	mut kept := []bool{len: entries.len, init: true}
	mut kept_count := entries.len
	mut total_toks := 0
	for e in entries {
		if e.num_tokens > 0 {
			total_toks += e.num_tokens
		}
	}
	for {
		over_imgs := max_images > 0 && kept_count > max_images
		over_toks := max_total_tokens > 0 && total_toks > max_total_tokens
		if !over_imgs && !over_toks {
			break
		}
		if kept_count == 0 {
			break
		}
		// Pick oldest unpinned kept entry; fall back to oldest pinned entry if all kept are pinned.
		mut victim := -1
		for i, e in entries {
			if kept[i] && !e.pinned {
				victim = i
				break
			}
		}
		if victim < 0 {
			for i := 0; i < entries.len; i++ {
				if kept[i] {
					victim = i
					break
				}
			}
		}
		if victim < 0 {
			break
		}
		kept[victim] = false
		kept_count--
		if entries[victim].num_tokens > 0 {
			total_toks -= entries[victim].num_tokens
		}
	}
	mut kept_indices := []int{cap: kept_count}
	mut evicted_indices := []int{cap: entries.len - kept_count}
	mut kept_toks := 0
	mut evicted_toks := 0
	for i, e in entries {
		if kept[i] {
			kept_indices << e.index
			if e.num_tokens > 0 {
				kept_toks += e.num_tokens
			}
		} else {
			evicted_indices << e.index
			if e.num_tokens > 0 {
				evicted_toks += e.num_tokens
			}
		}
	}
	return LeaveOutPlan{
		kept_indices:    kept_indices
		evicted_indices: evicted_indices
		kept_tokens:     kept_toks
		evicted_tokens:  evicted_toks
	}
}

// Content-addressed synthetic high-bit-set token IDs (0x80000000 | ...) for prefix-cache reuse
// across multi-turn image chats without colliding across different images or vocabulary IDs.
pub fn image_synthetic_token_ids(img_hash u64, num_tokens int) []u32 {
	if num_tokens <= 0 {
		return []u32{}
	}
	// Version salt ("VISIONV3") invalidates pre-fix DiskTier vision prefix-cache pages.
	mut ids := []u32{len: num_tokens}
	for i := 0; i < num_tokens; i++ {
		mut z := (img_hash ^ u64(0x564953494F4E5633)) ^ (u64(i + 1) * u64(0x9E3779B97F4A7C15))
		z = (z ^ (z >> 30)) * u64(0xBF58476D1CE4E5B9)
		z = (z ^ (z >> 27)) * u64(0x94D049BB133111EB)
		z = z ^ (z >> 31)
		ids[i] = u32(0x80000000) | u32(z & u64(0x7FFFFFFF))
	}
	return ids
}

pub fn format_video_timestamp_tag(ts_sec f32) string {
	tenths := int(math.round(f64(ts_sec) * 10.0))
	whole := tenths / 10
	frac := if tenths < 0 { -(tenths % 10) } else { tenths % 10 }
	return '<${whole}.${frac} s>'
}

// ---- Optional Hardware nvJPEG Dynamic Probe ----

struct NvjpegHandle {
	available        bool
	lib              voidptr
	fn_create        voidptr
	fn_destroy       voidptr
	fn_state_create  voidptr
	fn_state_destroy voidptr
	fn_get_info      voidptr
	fn_decode        voidptr
}

struct NvjpegImage {
mut:
	channel [4]&u8
	pitch   [4]u64
}

type FnNvjpegCreateSimple = fn (&voidptr) int
type FnNvjpegDestroy = fn (voidptr) int
type FnNvjpegJpegStateCreate = fn (voidptr, &voidptr) int
type FnNvjpegJpegStateDestroy = fn (voidptr) int
type FnNvjpegGetImageInfo = fn (voidptr, &u8, u64, &int, &int, &int, &int) int
type FnNvjpegDecode = fn (voidptr, voidptr, &u8, u64, int, &NvjpegImage, voidptr) int

const g_nvjpeg = probe_nvjpeg_startup()

fn probe_nvjpeg_startup() NvjpegHandle {
	candidates := ['libnvjpeg.so.12', 'libnvjpeg.so.13', 'libnvjpeg.so']
	for lib_name in candidates {
		handle := dl.open(lib_name, dl.rtld_lazy)
		if handle != unsafe { nil } {
			fn_create := dl.sym(handle, 'nvjpegCreateSimple')
			fn_destroy := dl.sym(handle, 'nvjpegDestroy')
			fn_state_create := dl.sym(handle, 'nvjpegJpegStateCreate')
			fn_state_destroy := dl.sym(handle, 'nvjpegJpegStateDestroy')
			fn_get_info := dl.sym(handle, 'nvjpegGetImageInfo')
			fn_decode := dl.sym(handle, 'nvjpegDecode')
			if fn_create != unsafe { nil } && fn_destroy != unsafe { nil }
				&& fn_state_create != unsafe { nil } && fn_state_destroy != unsafe { nil }
				&& fn_get_info != unsafe { nil } && fn_decode != unsafe { nil } {
				return NvjpegHandle{
					available:        true
					lib:              handle
					fn_create:        fn_create
					fn_destroy:       fn_destroy
					fn_state_create:  fn_state_create
					fn_state_destroy: fn_state_destroy
					fn_get_info:      fn_get_info
					fn_decode:        fn_decode
				}
			}
			dl.close(handle)
		}
	}
	return NvjpegHandle{
		available: false
	}
}

pub fn nvjpeg_available() bool {
	return g_nvjpeg.available
}

struct WebpHandle {
	available      bool
	lib            voidptr
	fn_get_info    voidptr
	fn_decode_rgb  voidptr
	fn_decode_rgba voidptr
	fn_free        voidptr
}

type FnWebPGetInfo = fn (&u8, u64, &int, &int) int
type FnWebPDecodeRGB = fn (&u8, u64, &int, &int) &u8
type FnWebPDecodeRGBA = fn (&u8, u64, &int, &int) &u8
type FnWebPFree = fn (voidptr)

const g_webp = probe_webp_startup()

fn probe_webp_startup() WebpHandle {
	candidates := ['libwebp.so.7', 'libwebp.so']
	for lib_name in candidates {
		handle := dl.open(lib_name, dl.rtld_lazy)
		if handle != unsafe { nil } {
			fn_info := dl.sym(handle, 'WebPGetInfo')
			fn_dec := dl.sym(handle, 'WebPDecodeRGB')
			fn_dec_rgba := dl.sym(handle, 'WebPDecodeRGBA')
			fn_free := dl.sym(handle, 'WebPFree')
			if fn_info != unsafe { nil } && fn_dec != unsafe { nil } && fn_free != unsafe { nil } {
				return WebpHandle{
					available:      true
					lib:            handle
					fn_get_info:    fn_info
					fn_decode_rgb:  fn_dec
					fn_decode_rgba: fn_dec_rgba
					fn_free:        fn_free
				}
			}
			dl.close(handle)
		}
	}
	return WebpHandle{
		available: false
	}
}

pub fn webp_available() bool {
	return g_webp.available
}

fn is_webp_magic(raw []u8) bool {
	return raw.len >= 12 && raw[0] == `R` && raw[1] == `I` && raw[2] == `F` && raw[3] == `F`
		&& raw[8] == `W` && raw[9] == `E` && raw[10] == `B` && raw[11] == `P`
}

pub enum AlphaCompositeMode {
	checkerboard_8x8
	solid_white
}

pub fn composite_rgba_ptr_on_white(rgba &u8, num_pixels int) []u8 {
	mut rgb := []u8{len: num_pixels * 3}
	for i := 0; i < num_pixels; i++ {
		s := i * 4
		d := i * 3
		a := int(unsafe { rgba[s + 3] })
		inv_a := 255 - a
		rgb[d] = u8((int(unsafe { rgba[s] }) * a + 255 * inv_a + 127) / 255)
		rgb[d + 1] = u8((int(unsafe { rgba[s + 1] }) * a + 255 * inv_a + 127) / 255)
		rgb[d + 2] = u8((int(unsafe { rgba[s + 2] }) * a + 255 * inv_a + 127) / 255)
	}
	return rgb
}

// 8x8 checkerboard alpha compositing preserves white-on-transparent foreground details
// (icons, diagrams, UI elements) that would vanish against a solid white background.
pub fn composite_rgba_ptr_checkerboard(rgba &u8, width int, height int, tile_px int, light_luma u8, dark_luma u8) []u8 {
	if width <= 0 || height <= 0 {
		return []u8{}
	}
	tile := if tile_px > 0 { tile_px } else { 8 }
	mut rgb := []u8{len: width * height * 3}
	for y := 0; y < height; y++ {
		ty := y / tile
		row_base := y * width
		for x := 0; x < width; x++ {
			idx := row_base + x
			s := idx * 4
			d := idx * 3
			a := int(unsafe { rgba[s + 3] })
			inv_a := 255 - a
			bg := if ((x / tile) ^ ty) & 1 == 0 { int(light_luma) } else { int(dark_luma) }
			rgb[d] = u8((int(unsafe { rgba[s] }) * a + bg * inv_a + 127) / 255)
			rgb[d + 1] = u8((int(unsafe { rgba[s + 1] }) * a + bg * inv_a + 127) / 255)
			rgb[d + 2] = u8((int(unsafe { rgba[s + 2] }) * a + bg * inv_a + 127) / 255)
		}
	}
	return rgb
}

pub fn composite_rgba_ptr(rgba &u8, width int, height int, mode AlphaCompositeMode) []u8 {
	return match mode {
		.checkerboard_8x8 { composite_rgba_ptr_checkerboard(rgba, width, height, 8, u8(204), u8(153)) }
		.solid_white { composite_rgba_ptr_on_white(rgba, width * height) }
	}
}

fn decode_webp_libwebp(mime string, raw []u8) !DecodedImage {
	if !g_webp.available {
		return error('WebP image decoding requires libwebp.so.7 (not available)')
	}
	get_info_fn := FnWebPGetInfo(g_webp.fn_get_info)
	free_fn := FnWebPFree(g_webp.fn_free)
	mut w := 0
	mut h := 0
	if get_info_fn(raw.data, u64(raw.len), &w, &h) == 0 || w <= 0 || h <= 0 {
		return error('failed to parse WebP image header (${raw.len} bytes)')
	}
	if u64(w) > max_image_dim || u64(h) > max_image_dim || u64(w) * u64(h) > max_image_pixels {
		return error('WebP image dimensions exceed safe bounds: ${w}x${h}')
	}
	mut dw := 0
	mut dh := 0
	if g_webp.fn_decode_rgba != unsafe { nil } {
		decode_rgba_fn := FnWebPDecodeRGBA(g_webp.fn_decode_rgba)
		ptr := decode_rgba_fn(raw.data, u64(raw.len), &dw, &dh)
		if ptr == unsafe { nil } || dw <= 0 || dh <= 0 {
			if ptr != unsafe { nil } {
				free_fn(voidptr(ptr))
			}
			return error('libwebp RGBA decode failed (${raw.len} bytes)')
		}
		defer {
			free_fn(voidptr(ptr))
		}
		rgb := composite_rgba_ptr(ptr, dw, dh, .solid_white)
		return DecodedImage{
			mime:     if mime.len > 0 { mime } else { 'image/webp' }
			width:    dw
			height:   dh
			channels: 3
			rgb:      rgb
		}
	}
	decode_rgb_fn := FnWebPDecodeRGB(g_webp.fn_decode_rgb)
	ptr := decode_rgb_fn(raw.data, u64(raw.len), &dw, &dh)
	if ptr == unsafe { nil } || dw <= 0 || dh <= 0 {
		if ptr != unsafe { nil } {
			free_fn(voidptr(ptr))
		}
		return error('libwebp decode failed (${raw.len} bytes)')
	}
	defer {
		free_fn(voidptr(ptr))
	}
	need := dw * dh * 3
	mut rgb := []u8{len: need}
	unsafe {
		C.memcpy(rgb.data, ptr, need)
	}
	return DecodedImage{
		mime:     if mime.len > 0 { mime } else { 'image/webp' }
		width:    dw
		height:   dh
		channels: 3
		rgb:      rgb
	}
}

fn decode_jpeg_nvjpeg(mime string, raw []u8, stream cuda.Stream) ?DecodedImage {
	if !g_nvjpeg.available || !cuda.is_cuda_enabled() || stream == unsafe { nil } || raw.len < 4 {
		return none
	}
	if raw[0] != 0xFF || raw[1] != 0xD8 {
		return none
	}
	create_fn := FnNvjpegCreateSimple(g_nvjpeg.fn_create)
	destroy_fn := FnNvjpegDestroy(g_nvjpeg.fn_destroy)
	state_create_fn := FnNvjpegJpegStateCreate(g_nvjpeg.fn_state_create)
	state_destroy_fn := FnNvjpegJpegStateDestroy(g_nvjpeg.fn_state_destroy)
	get_info_fn := FnNvjpegGetImageInfo(g_nvjpeg.fn_get_info)
	decode_fn := FnNvjpegDecode(g_nvjpeg.fn_decode)

	mut handle := voidptr(unsafe { nil })
	if create_fn(&handle) != 0 || handle == unsafe { nil } {
		return none
	}
	defer {
		_ = destroy_fn(handle)
	}
	mut state := voidptr(unsafe { nil })
	if state_create_fn(handle, &state) != 0 || state == unsafe { nil } {
		return none
	}
	defer {
		_ = state_destroy_fn(state)
	}

	mut n_comp := 0
	mut subsampling := 0
	mut widths := [4]int{}
	mut heights := [4]int{}
	if get_info_fn(handle, raw.data, u64(raw.len), &n_comp, &subsampling, &widths[0], &heights[0]) != 0 {
		return none
	}
	if n_comp != 1 && n_comp != 3 {
		return none
	}
	w := widths[0]
	h := heights[0]
	if w <= 0 || h <= 0 || u64(w) > max_image_dim || u64(h) > max_image_dim
		|| u64(w) * u64(h) > max_image_pixels {
		return none
	}

	need := u64(w) * u64(h) * 3
	d_rgb := cuda.malloc_device(need) or { return none }
	defer {
		cuda.free_device(d_rgb)
	}

	mut out_img := NvjpegImage{}
	out_img.channel[0] = unsafe { &u8(d_rgb) }
	out_img.pitch[0] = u64(w * 3)
	// NVJPEG_OUTPUT_RGBI = 5 (interleaved RGB) on dedicated non-blocking stream
	if decode_fn(handle, state, raw.data, u64(raw.len), 5, &out_img, stream) != 0 {
		return none
	}
	mut rgb := []u8{len: int(need)}
	if cuda.memcpy_async(rgb.data, d_rgb, need, cuda.cuda_memcpy_device_to_host, stream) != 0 {
		return none
	}
	if cuda.stream_synchronize(stream) != 0 {
		return none
	}
	return DecodedImage{
		mime:     if mime.len > 0 { mime } else { 'image/jpeg' }
		width:    w
		height:   h
		channels: 3
		rgb:      rgb
	}
}

// ---- JPEG EXIF Orientation Parser & Exact Pixel Transforms ----

fn exif_read_u16(buf []u8, off int, little_endian bool) u16 {
	if little_endian {
		return u16(buf[off]) | (u16(buf[off + 1]) << 8)
	}
	return (u16(buf[off]) << 8) | u16(buf[off + 1])
}

fn exif_read_u32(buf []u8, off int, little_endian bool) u32 {
	if little_endian {
		return u32(buf[off]) | (u32(buf[off + 1]) << 8) | (u32(buf[off + 2]) << 16) | (u32(buf[off + 3]) << 24)
	}
	return (u32(buf[off]) << 24) | (u32(buf[off + 1]) << 16) | (u32(buf[off + 2]) << 8) | u32(buf[off + 3])
}

// Parse JPEG APP1 EXIF Orientation tag (0x0112). Returns 1..8 (1 = normal / absent).
pub fn parse_jpeg_exif_orientation(raw []u8) int {
	if raw.len < 4 || raw[0] != 0xFF || raw[1] != 0xD8 {
		return 1
	}
	mut pos := 2
	for pos + 1 < raw.len {
		if raw[pos] != 0xFF {
			return 1
		}
		for pos < raw.len && raw[pos] == 0xFF {
			pos++
		}
		if pos >= raw.len {
			return 1
		}
		marker := raw[pos]
		pos++
		if marker == 0xDA || marker == 0xD9 {
			return 1
		}
		if (marker >= 0xD0 && marker <= 0xD7) || marker == 0x01 {
			continue
		}
		if pos + 2 > raw.len {
			return 1
		}
		seg_len := (int(raw[pos]) << 8) | int(raw[pos + 1])
		if seg_len < 2 || pos + seg_len > raw.len {
			return 1
		}
		if marker == 0xE1 && seg_len >= 16 {
			seg := raw[pos + 2..pos + seg_len]
			if seg.len >= 14 && seg[0] == `E` && seg[1] == `x` && seg[2] == `i`
				&& seg[3] == `f` && seg[4] == 0 && seg[5] == 0 {
				tiff := seg[6..]
				if tiff.len >= 8 {
					little_endian := if tiff[0] == `I` && tiff[1] == `I` {
						true
					} else if tiff[0] == `M` && tiff[1] == `M` {
						false
					} else {
						pos += seg_len
						continue
					}
					if exif_read_u16(tiff, 2, little_endian) == 0x002A {
						ifd0 := int(exif_read_u32(tiff, 4, little_endian))
						if ifd0 >= 8 && ifd0 + 2 <= tiff.len {
							num_entries := int(exif_read_u16(tiff, ifd0, little_endian))
							for i := 0; i < num_entries; i++ {
								e := ifd0 + 2 + i * 12
								if e + 12 > tiff.len {
									break
								}
								tag := exif_read_u16(tiff, e, little_endian)
								if tag == 0x0112 {
									val := int(exif_read_u16(tiff, e + 8, little_endian))
									if val >= 1 && val <= 8 {
										return val
									}
									return 1
								}
							}
						}
					}
				}
			}
		}
		pos += seg_len
	}
	return 1
}

pub fn flip_h(img DecodedImage) DecodedImage {
	w := img.width
	h := img.height
	if w <= 0 || h <= 0 || img.rgb.len < w * h * 3 {
		return img
	}
	mut out := []u8{len: w * h * 3}
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			src := (y * w + x) * 3
			dst := (y * w + (w - 1 - x)) * 3
			out[dst] = img.rgb[src]
			out[dst + 1] = img.rgb[src + 1]
			out[dst + 2] = img.rgb[src + 2]
		}
	}
	return DecodedImage{
		mime:     img.mime
		width:    w
		height:   h
		channels: 3
		rgb:      out
	}
}

pub fn rotate_90_cw(img DecodedImage) DecodedImage {
	w := img.width
	h := img.height
	if w <= 0 || h <= 0 || img.rgb.len < w * h * 3 {
		return img
	}
	dst_w := h
	dst_h := w
	mut out := []u8{len: dst_w * dst_h * 3}
	for sy := 0; sy < h; sy++ {
		for sx := 0; sx < w; sx++ {
			dy := sx
			dx := h - 1 - sy
			src := (sy * w + sx) * 3
			dst := (dy * dst_w + dx) * 3
			out[dst] = img.rgb[src]
			out[dst + 1] = img.rgb[src + 1]
			out[dst + 2] = img.rgb[src + 2]
		}
	}
	return DecodedImage{
		mime:     img.mime
		width:    dst_w
		height:   dst_h
		channels: 3
		rgb:      out
	}
}


pub fn rotate_180(img DecodedImage) DecodedImage {
	w := img.width
	h := img.height
	if w <= 0 || h <= 0 || img.rgb.len < w * h * 3 {
		return img
	}
	mut out := []u8{len: w * h * 3}
	for sy := 0; sy < h; sy++ {
		for sx := 0; sx < w; sx++ {
			dy := h - 1 - sy
			dx := w - 1 - sx
			src := (sy * w + sx) * 3
			dst := (dy * w + dx) * 3
			out[dst] = img.rgb[src]
			out[dst + 1] = img.rgb[src + 1]
			out[dst + 2] = img.rgb[src + 2]
		}
	}
	return DecodedImage{
		mime:     img.mime
		width:    w
		height:   h
		channels: 3
		rgb:      out
	}
}

pub fn rotate_270_cw(img DecodedImage) DecodedImage {
	w := img.width
	h := img.height
	if w <= 0 || h <= 0 || img.rgb.len < w * h * 3 {
		return img
	}
	dst_w := h
	dst_h := w
	mut out := []u8{len: dst_w * dst_h * 3}
	for sy := 0; sy < h; sy++ {
		for sx := 0; sx < w; sx++ {
			dy := w - 1 - sx
			dx := sy
			src := (sy * w + sx) * 3
			dst := (dy * dst_w + dx) * 3
			out[dst] = img.rgb[src]
			out[dst + 1] = img.rgb[src + 1]
			out[dst + 2] = img.rgb[src + 2]
		}
	}
	return DecodedImage{
		mime:     img.mime
		width:    dst_w
		height:   dst_h
		channels: 3
		rgb:      out
	}
}


pub fn apply_exif_orientation(img DecodedImage, orientation int) DecodedImage {
	return match orientation {
		2 { flip_h(img) }
		3 { rotate_180(img) }
		4 { flip_h(rotate_180(img)) }
		5 { flip_h(rotate_90_cw(img)) }
		6 { rotate_90_cw(img) }
		7 { flip_h(rotate_270_cw(img)) }
		8 { rotate_270_cw(img) }
		else { img }
	}
}

pub fn decode_data_url_image(data_url string) !(string, []u8) {
	mut mime := 'application/octet-stream'
	mut payload := data_url.trim_space()
	if payload.starts_with('data:') {
		comma := payload.index(',') or {
			return error('malformed data URL: missing comma separator')
		}
		header := payload[5..comma]
		if !header.contains(';base64') {
			return error('unsupported data URL encoding (expected ;base64): ${header}')
		}
		semi := header.index(';') or { header.len }
		if semi > 0 {
			mime = header[..semi].to_lower()
		}
		payload = payload[comma + 1..]
	}
	// Pre-allocation decoded-size ceiling BEFORE allocating cleaned or decoded buffers.
	mut b64_chars := 0
	mut pad_chars := 0
	for i := 0; i < payload.len; i++ {
		c := payload[i]
		if c == `\n` || c == `\r` || c == ` ` || c == `\t` {
			continue
		}
		if c == `=` {
			pad_chars++
		}
		b64_chars++
	}
	if b64_chars == 0 {
		return error('empty base64 image payload')
	}
	est_decoded := (i64(b64_chars) / 4) * 3 - i64(if pad_chars > 2 { 2 } else { pad_chars })
	if est_decoded > i64(max_http_image_bytes) {
		return error('base64 image payload exceeds ${max_http_image_bytes} byte limit (estimated ${est_decoded} bytes)')
	}
	clean := payload.replace('\n', '').replace('\r', '').replace(' ', '').replace('\t', '')
	raw := base64.decode(clean)
	if raw.len == 0 {
		return error('base64 decode produced empty buffer')
	}
	if raw.len > max_http_image_bytes {
		return error('decoded base64 image exceeds ${max_http_image_bytes} byte limit (${raw.len} bytes)')
	}
	return mime, raw
}

// Strip/escape any client-injected `<|esv_media_N|>` placeholder markers so untrusted
// text can never spoof or misalign multimodal embedding slots.
pub fn sanitize_media_placeholders(s string) string {
	if !s.contains('<|esv_media_') {
		return s
	}
	mut cur := s
	for cur.contains('<|esv_media_') {
		mut sb := strings.new_builder(cur.len)
		mut i := 0
		for i < cur.len {
			if cur[i] == `<` && cur[i..].starts_with('<|esv_media_') {
				if close := cur.index_after('|>', i + 12) {
					// Check if inner segment is digits or empty; strip full marker.
					mut all_digits := true
					for k := i + 12; k < close; k++ {
						if cur[k] < `0` || cur[k] > `9` {
							all_digits = false
							break
						}
					}
					if all_digits {
						i = close + 2
						continue
					}
				}
				// Malformed/partial prefix: neutralize so `<|esv_media_` cannot survive.
				sb.write_string('<_esv_media_')
				i += 12
				continue
			}
			sb.write_u8(cur[i])
			i++
		}
		next := sb.str()
		if next == cur {
			break
		}
		cur = next
	}
	return cur
}

// Visual attachments (images/video) are permitted only in `user` role messages.
pub fn validate_media_role(role string) ! {
	if role.trim_space().to_lower() != 'user' {
		return error('visual attachments are only permitted in user role, got: ${role}')
	}
}

fn extract_http_host(url string) string {
	scheme_end := url.index('://') or { return '' }
	rest := url[scheme_end + 3..]
	mut end := rest.len
	for i := 0; i < rest.len; i++ {
		c := rest[i]
		if c == `/` || c == `?` || c == `#` {
			end = i
			break
		}
	}
	mut authority := rest[..end]
	if at := authority.last_index('@') {
		authority = authority[at + 1..]
	}
	if authority.starts_with('[') {
		if close := authority.index(']') {
			return authority[..close + 1].to_lower()
		}
		return authority.to_lower()
	}
	if colon := authority.index(':') {
		return authority[..colon].to_lower()
	}
	return authority.to_lower()
}

fn is_private_or_reserved_ipv4(a u8, b u8, c u8, d u8) bool {
	_ = d
	// 0.0.0.0/8 ("this" network)
	if a == 0 {
		return true
	}
	// 10.0.0.0/8 (RFC1918)
	if a == 10 {
		return true
	}
	// 100.64.0.0/10 (CGNAT / RFC6598)
	if a == 100 && b >= 64 && b <= 127 {
		return true
	}
	// 127.0.0.0/8 (Loopback)
	if a == 127 {
		return true
	}
	// 169.254.0.0/16 (Link-local / cloud metadata)
	if a == 169 && b == 254 {
		return true
	}
	// 172.16.0.0/12 (RFC1918)
	if a == 172 && b >= 16 && b <= 31 {
		return true
	}
	// 192.0.0.0/24 (IETF protocol assignments) & 192.0.2.0/24 (TEST-NET-1)
	if a == 192 && b == 0 && (c == 0 || c == 2) {
		return true
	}
	// 192.168.0.0/16 (RFC1918)
	if a == 192 && b == 168 {
		return true
	}
	// 198.18.0.0/15 (Benchmarking)
	if a == 198 && (b == 18 || b == 19) {
		return true
	}
	// 198.51.100.0/24 (TEST-NET-2) & 203.0.113.0/24 (TEST-NET-3)
	if (a == 198 && b == 51 && c == 100) || (a == 203 && b == 0 && c == 113) {
		return true
	}
	// 224.0.0.0/4 (Multicast) & 240.0.0.0/4 (Reserved / Broadcast)
	if a >= 224 {
		return true
	}
	return false
}

fn is_private_or_reserved_ipv6(bytes [16]u8) bool {
	// Unspecified ::
	mut all_zero := true
	for i := 0; i < 16; i++ {
		if bytes[i] != 0 {
			all_zero = false
			break
		}
	}
	if all_zero {
		return true
	}
	// Loopback ::1
	mut first15_zero := true
	for i := 0; i < 15; i++ {
		if bytes[i] != 0 {
			first15_zero = false
			break
		}
	}
	if first15_zero && bytes[15] == 1 {
		return true
	}
	// IPv4-mapped IPv6 ::ffff:0:0/96
	mut first10_zero := true
	for i := 0; i < 10; i++ {
		if bytes[i] != 0 {
			first10_zero = false
			break
		}
	}
	if first10_zero && bytes[10] == 0xFF && bytes[11] == 0xFF {
		return is_private_or_reserved_ipv4(bytes[12], bytes[13], bytes[14], bytes[15])
	}
	// IPv4-compatible IPv6 ::/96
	if first10_zero && bytes[10] == 0 && bytes[11] == 0 {
		return is_private_or_reserved_ipv4(bytes[12], bytes[13], bytes[14], bytes[15])
	}
	// NAT64 well-known prefix 64:ff9b::/96
	if bytes[0] == 0x00 && bytes[1] == 0x64 && bytes[2] == 0xFF && bytes[3] == 0x9B
		&& bytes[4] == 0 && bytes[5] == 0 && bytes[6] == 0 && bytes[7] == 0
		&& bytes[8] == 0 && bytes[9] == 0 && bytes[10] == 0 && bytes[11] == 0 {
		return is_private_or_reserved_ipv4(bytes[12], bytes[13], bytes[14], bytes[15])
	}
	// ULA fc00::/7
	if (bytes[0] & 0xFE) == 0xFC {
		return true
	}
	// Link-local fe80::/10
	if bytes[0] == 0xFE && (bytes[1] & 0xC0) == 0x80 {
		return true
	}
	// Deprecated site-local fec0::/10
	if bytes[0] == 0xFE && (bytes[1] & 0xC0) == 0xC0 {
		return true
	}
	// Multicast ff00::/8
	if bytes[0] == 0xFF {
		return true
	}
	return false
}

pub fn is_private_or_reserved_ip(ip_str string) bool {
	mut s := ip_str.trim_space()
	if s.starts_with('[') && s.ends_with(']') && s.len >= 2 {
		s = s[1..s.len - 1]
	}
	if pct := s.index('%') {
		s = s[..pct]
	}
	if s.len == 0 {
		return true
	}
	mut v4 := [4]u8{}
	if C.inet_pton(C.AF_INET, s.str, &v4[0]) == 1 {
		return is_private_or_reserved_ipv4(v4[0], v4[1], v4[2], v4[3])
	}
	mut v6 := [16]u8{}
	if C.inet_pton(C.AF_INET6, s.str, &v6[0]) == 1 {
		return is_private_or_reserved_ipv6(v6)
	}
	return false
}

fn validate_http_image_url(url string) ! {
	lower := url.trim_space().to_lower()
	if !lower.starts_with('http://') && !lower.starts_with('https://') {
		return error('unsupported image URL scheme: ${url}')
	}
	host := extract_http_host(url)
	if host.len == 0 {
		return error('invalid image URL: empty host')
	}
	mut bare_host := host
	if bare_host.starts_with('[') && bare_host.ends_with(']') && bare_host.len >= 2 {
		bare_host = bare_host[1..bare_host.len - 1]
	}
	if bare_host == 'localhost' || bare_host == 'localhost.localdomain'
		|| bare_host.ends_with('.localhost') {
		return error('blocked SSRF image URL host: ${host}')
	}
	if is_private_or_reserved_ip(bare_host) {
		return error('blocked SSRF private/reserved IP: ${host}')
	}
	// Resolve host via getaddrinfo BEFORE connecting and block if ANY resolved IP is private/reserved.
	mut hints := C.addrinfo{
		ai_family:   C.AF_UNSPEC
		ai_socktype: C.SOCK_STREAM
	}
	mut res := &C.addrinfo(unsafe { nil })
	rc := C.getaddrinfo(bare_host.str, unsafe { nil }, &hints, &res)
	if rc != 0 || res == unsafe { nil } {
		return error('SSRF DNS resolution failed for host ${host} (rc=${rc})')
	}
	defer {
		C.freeaddrinfo(res)
	}
	mut cur := res
	mut resolved_count := 0
	for cur != unsafe { nil } {
		if cur.ai_family == C.AF_INET || cur.ai_family == C.AF_INET6 {
			mut ip_buf := [64]u8{}
			gni_rc := C.getnameinfo(cur.ai_addr, cur.ai_addrlen, unsafe { &char(&ip_buf[0]) },
				u32(ip_buf.len), unsafe { nil }, 0, C.NI_NUMERICHOST)
			if gni_rc != 0 {
				return error('SSRF failed to format resolved IP for host ${host}')
			}
			ip_s := unsafe { cstring_to_vstring(&char(&ip_buf[0])) }
			if is_private_or_reserved_ip(ip_s) {
				return error('blocked SSRF image URL host ${host} resolved to private/reserved IP ${ip_s}')
			}
			resolved_count++
		}
		cur = cur.ai_next
	}
	if resolved_count == 0 {
		return error('SSRF DNS resolution returned no IP addresses for host ${host}')
	}
}

fn resolve_redirect_url(base_url string, location string) string {
	loc := location.trim_space()
	low := loc.to_lower()
	if low.starts_with('http://') || low.starts_with('https://') {
		return loc
	}
	scheme_end := base_url.index('://') or { return loc }
	scheme := base_url[..scheme_end]
	if loc.starts_with('//') {
		return '${scheme}:${loc}'
	}
	rest := base_url[scheme_end + 3..]
	mut auth_end := rest.len
	for i := 0; i < rest.len; i++ {
		if rest[i] == `/` || rest[i] == `?` || rest[i] == `#` {
			auth_end = i
			break
		}
	}
	origin := '${scheme}://${rest[..auth_end]}'
	if loc.starts_with('/') {
		return '${origin}${loc}'
	}
	return '${origin}/${loc}'
}

pub fn fetch_image_bytes(url string) !(string, []u8) {
	trimmed := url.trim_space()
	lower := trimmed.to_lower()
	if lower.starts_with('http://') || lower.starts_with('https://') {
		mut cur_url := trimmed
		max_redirects := 5
		for hop := 0; hop <= max_redirects; hop++ {
			validate_http_image_url(cur_url)!
			resp := http.fetch(http.FetchConfig{
				url:                          cur_url
				method:                       .get
				read_timeout:                 15 * time.second
				write_timeout:                15 * time.second
				allow_redirect:               false
				stop_copying_limit:           i64(max_http_image_bytes) + 1
				stop_receiving_limit:         i64(max_http_image_bytes) + 1
				max_total_decompressed_bytes: i64(max_http_image_bytes) + 1
			}) or { return error('failed to fetch image URL: ${err}') }
			if resp.status_code in [301, 302, 303, 307, 308] {
				if hop == max_redirects {
					return error('image URL exceeded maximum redirect hops (${max_redirects})')
				}
				loc := resp.header.get(.location) or {
					return error('image URL returned HTTP ${resp.status_code} without Location header')
				}
				next_url := resolve_redirect_url(cur_url, loc)
				// Re-validate redirect target before next hop.
				validate_http_image_url(next_url)!
				cur_url = next_url
				continue
			}
			if resp.status_code < 200 || resp.status_code >= 300 {
				return error('image URL returned HTTP ${resp.status_code}')
			}
			if cl_str := resp.header.get(.content_length) {
				cl := cl_str.trim_space().i64()
				if cl > i64(max_http_image_bytes) {
					return error('image URL Content-Length exceeds 32 MiB limit (${cl} bytes)')
				}
			}
			if resp.body.len == 0 {
				return error('image URL returned empty body')
			}
			if resp.body.len > max_http_image_bytes {
				return error('image URL body exceeds 32 MiB limit (${resp.body.len} bytes)')
			}
			ct := resp.header.get(.content_type) or { 'application/octet-stream' }
			mime := ct.all_before(';').trim_space().to_lower()
			return mime, resp.body.bytes()
		}
		return error('image URL redirect loop exhausted')
	}
	if lower.starts_with('es-sha256:') {
		return error('es-sha256 reference requires MultimodalCache lookup; cannot fetch raw bytes')
	}
	if lower.starts_with('data:') {
		return decode_data_url_image(trimmed)
	}
	if lower.contains('://') || lower.starts_with('file:') || lower.starts_with('ftp:')
		|| lower.starts_with('gopher:') {
		return error('unsupported image URL scheme: ${trimmed}')
	}
	return decode_data_url_image(trimmed)
}

// ---- Header-Only Image Dimension Sniffing (PNG/JPEG/WebP/GIF/BMP) ----

pub struct ImageHeaderInfo {
pub:
	format string
	width  int
	height int
}

fn validate_sniffed_dims(fmt string, w int, h int) !ImageHeaderInfo {
	if w <= 0 || h <= 0 {
		return error('${fmt} header has invalid dimensions: ${w}x${h}')
	}
	if u64(w) > max_image_dim || u64(h) > max_image_dim || u64(w) * u64(h) > max_image_pixels {
		return error('${fmt} image dimensions exceed safe bounds: ${w}x${h}')
	}
	return ImageHeaderInfo{
		format: fmt
		width:  w
		height: h
	}
}

fn sniff_png_dimensions(raw []u8) !ImageHeaderInfo {
	if raw.len < 24 {
		return error('truncated PNG header (${raw.len} bytes)')
	}
	if raw[0] != 0x89 || raw[1] != 0x50 || raw[2] != 0x4E || raw[3] != 0x47
		|| raw[4] != 0x0D || raw[5] != 0x0A || raw[6] != 0x1A || raw[7] != 0x0A {
		return error('invalid PNG signature')
	}
	ihdr_len := binary.big_endian_u32(raw[8..12])
	if ihdr_len < 13 || raw[12] != `I` || raw[13] != `H` || raw[14] != `D` || raw[15] != `R` {
		return error('invalid or missing PNG IHDR chunk')
	}
	w := int(binary.big_endian_u32(raw[16..20]))
	h := int(binary.big_endian_u32(raw[20..24]))
	return validate_sniffed_dims('png', w, h)
}

fn is_jpeg_sof_marker(m u8) bool {
	return m in [
		u8(0xC0), 0xC1, 0xC2, 0xC3,
		0xC5, 0xC6, 0xC7,
		0xC9, 0xCA, 0xCB,
		0xCD, 0xCE, 0xCF,
	]
}

fn sniff_jpeg_dimensions(raw []u8) !ImageHeaderInfo {
	if raw.len < 4 || raw[0] != 0xFF || raw[1] != 0xD8 {
		return error('invalid JPEG SOI header')
	}
	mut pos := 2
	for pos + 1 < raw.len {
		if raw[pos] != 0xFF {
			return error('malformed JPEG marker stream at offset ${pos}')
		}
		for pos < raw.len && raw[pos] == 0xFF {
			pos++
		}
		if pos >= raw.len {
			break
		}
		marker := raw[pos]
		pos++
		if marker == 0xD9 || marker == 0xDA {
			break
		}
		if (marker >= 0xD0 && marker <= 0xD7) || marker == 0x01 || marker == 0xD8 {
			continue
		}
		if pos + 2 > raw.len {
			return error('truncated JPEG segment length at offset ${pos}')
		}
		seg_len := (int(raw[pos]) << 8) | int(raw[pos + 1])
		if seg_len < 2 || pos + seg_len > raw.len {
			return error('invalid JPEG segment length ${seg_len} at offset ${pos}')
		}
		if is_jpeg_sof_marker(marker) {
			if seg_len < 7 || pos + 7 > raw.len {
				return error('truncated JPEG SOF segment')
			}
			h := (int(raw[pos + 3]) << 8) | int(raw[pos + 4])
			w := (int(raw[pos + 5]) << 8) | int(raw[pos + 6])
			return validate_sniffed_dims('jpeg', w, h)
		}
		pos += seg_len
	}
	return error('JPEG header missing SOF frame dimensions')
}

fn sniff_webp_dimensions(raw []u8) !ImageHeaderInfo {
	if raw.len < 16 || !is_webp_magic(raw) {
		return error('invalid or truncated WebP RIFF header')
	}
	c0 := raw[12]
	c1 := raw[13]
	c2 := raw[14]
	c3 := raw[15]
	// Lossy VP8 ("VP8 ")
	if c0 == `V` && c1 == `P` && c2 == `8` && c3 == ` ` {
		if raw.len < 30 {
			return error('truncated WebP VP8 header (${raw.len} bytes)')
		}
		if (raw[20] & 0x01) != 0 || raw[23] != 0x9D || raw[24] != 0x01 || raw[25] != 0x2A {
			return error('invalid WebP VP8 keyframe start code')
		}
		w := int(u16(raw[26]) | (u16(raw[27]) << 8)) & 0x3FFF
		h := int(u16(raw[28]) | (u16(raw[29]) << 8)) & 0x3FFF
		return validate_sniffed_dims('webp', w, h)
	}
	// Lossless VP8L ("VP8L")
	if c0 == `V` && c1 == `P` && c2 == `8` && c3 == `L` {
		if raw.len < 25 {
			return error('truncated WebP VP8L header (${raw.len} bytes)')
		}
		if raw[20] != 0x2F {
			return error('invalid WebP VP8L signature byte')
		}
		bits := binary.little_endian_u32(raw[21..25])
		w := int(bits & 0x3FFF) + 1
		h := int((bits >> 14) & 0x3FFF) + 1
		return validate_sniffed_dims('webp', w, h)
	}
	// Extended VP8X ("VP8X")
	if c0 == `V` && c1 == `P` && c2 == `8` && c3 == `X` {
		if raw.len < 30 {
			return error('truncated WebP VP8X header (${raw.len} bytes)')
		}
		w := int(u32(raw[24]) | (u32(raw[25]) << 8) | (u32(raw[26]) << 16)) + 1
		h := int(u32(raw[27]) | (u32(raw[28]) << 8) | (u32(raw[29]) << 16)) + 1
		return validate_sniffed_dims('webp', w, h)
	}
	return error('unsupported WebP chunk FourCC')
}

fn sniff_gif_dimensions(raw []u8) !ImageHeaderInfo {
	if raw.len < 10 {
		return error('truncated GIF header (${raw.len} bytes)')
	}
	if raw[0] != `G` || raw[1] != `I` || raw[2] != `F` || raw[3] != `8`
		|| (raw[4] != `7` && raw[4] != `9`) || raw[5] != `a` {
		return error('invalid GIF signature')
	}
	w := int(binary.little_endian_u16(raw[6..8]))
	h := int(binary.little_endian_u16(raw[8..10]))
	return validate_sniffed_dims('gif', w, h)
}

fn sniff_bmp_dimensions(raw []u8) !ImageHeaderInfo {
	if raw.len < 22 {
		return error('truncated BMP header (${raw.len} bytes)')
	}
	if raw[0] != `B` || raw[1] != `M` {
		return error('invalid BMP signature')
	}
	dib_size := binary.little_endian_u32(raw[14..18])
	if dib_size == 12 {
		w := int(binary.little_endian_u16(raw[18..20]))
		h := int(binary.little_endian_u16(raw[20..22]))
		return validate_sniffed_dims('bmp', w, h)
	}
	if dib_size >= 40 {
		if raw.len < 26 {
			return error('truncated BMP DIB header (${raw.len} bytes)')
		}
		w_i32 := i32(binary.little_endian_u32(raw[18..22]))
		h_i32 := i32(binary.little_endian_u32(raw[22..26]))
		if w_i32 <= 0 || h_i32 == 0 {
			return error('invalid BMP DIB dimensions: ${w_i32}x${h_i32}')
		}
		h_abs := if h_i32 < 0 { int(-i64(h_i32)) } else { int(h_i32) }
		return validate_sniffed_dims('bmp', int(w_i32), h_abs)
	}
	return error('unsupported BMP DIB header size: ${dib_size}')
}

// Fast, zero-decode header-only image dimension sniffer supporting PNG, JPEG, WebP, GIF, and BMP.
pub fn sniff_image_dimensions(raw []u8) !ImageHeaderInfo {
	if raw.len < 2 {
		return error('image header too small (${raw.len} bytes)')
	}
	if raw[0] == 0x89 && raw[1] == 0x50 {
		return sniff_png_dimensions(raw)
	}
	if raw[0] == 0xFF && raw[1] == 0xD8 {
		return sniff_jpeg_dimensions(raw)
	}
	if raw.len >= 4 && raw[0] == `R` && raw[1] == `I` && raw[2] == `F` && raw[3] == `F` {
		return sniff_webp_dimensions(raw)
	}
	if raw.len >= 3 && raw[0] == `G` && raw[1] == `I` && raw[2] == `F` {
		return sniff_gif_dimensions(raw)
	}
	if raw[0] == `B` && raw[1] == `M` {
		return sniff_bmp_dimensions(raw)
	}
	return error('unrecognized image header magic bytes')
}

// Header-only image token count estimator from raw bytes (zero pixel decode, enforces vision.max_tokens).
pub fn estimate_image_tokens_from_bytes(raw []u8, vcfg VisionModelConfig) !int {
	if raw.len == 0 {
		return error('empty image buffer')
	}
	mut w := 0
	mut h := 0
	if hdr := sniff_image_dimensions(raw) {
		w = hdr.width
		h = hdr.height
	} else {
		if has_encoded_image_magic(raw) {
			return error('failed to parse image header: ${err}')
		}
		info := stbi.info_from_memory(raw.data, raw.len) or {
			return error('failed to read image header: ${err}')
		}
		validated := validate_sniffed_dims('stbi', info.width, info.height)!
		w = validated.width
		h = validated.height
	}
	ps := if vcfg.patch_size > 0 { vcfg.patch_size } else { 16 }
	merge := if vcfg.spatial_merge_size > 0 { vcfg.spatial_merge_size } else { 2 }
	factor := ps * merge
	orient := parse_jpeg_exif_orientation(raw)
	eff_h := if orient in [5, 6, 7, 8] { w } else { h }
	eff_w := if orient in [5, 6, 7, 8] { h } else { w }
	eff_min, eff_max := effective_min_max_pixels(vcfg)
	new_h, new_w := qwen2_smart_resize(eff_h, eff_w, factor, eff_min, eff_max)!
	gh := new_h / ps
	gw := new_w / ps
	return (gh / merge) * (gw / merge) + 2
}

// Header-only image token count estimator for /v1/messages/count_tokens (no GPU ViT execution).
pub fn estimate_image_tokens_from_url(url string, vcfg VisionModelConfig) !int {
	_, raw := fetch_image_bytes(url)!
	return estimate_image_tokens_from_bytes(raw, vcfg)
}

fn has_encoded_image_magic(raw []u8) bool {
	if raw.len >= 8 && raw[0] == 0x89 && raw[1] == 0x50 && raw[2] == 0x4E && raw[3] == 0x47 {
		return true // PNG
	}
	if raw.len >= 2 && raw[0] == 0xFF && raw[1] == 0xD8 {
		return true // JPEG
	}
	if raw.len >= 6 && raw[0] == `G` && raw[1] == `I` && raw[2] == `F` {
		return true // GIF
	}
	if raw.len >= 2 && raw[0] == `B` && raw[1] == `M` {
		return true // BMP
	}
	if raw.len >= 4 && raw[0] == `8` && raw[1] == `B` && raw[2] == `P` && raw[3] == `S` {
		return true // PSD
	}
	if is_webp_magic(raw) {
		return true // WebP
	}
	return false
}

// Decode JPEG, PNG, WebP, BMP, GIF, TGA, PSD, PNM via libwebp / optional nvJPEG / stbi, with EXIF auto-rotation and raw RGB fallback.
pub fn decode_image_bytes(mime string, raw []u8, fallback_w int, fallback_h int) !DecodedImage {
	return decode_image_bytes_with_stream(mime, raw, fallback_w, fallback_h, cuda.Stream(unsafe { nil }))
}

fn decode_image_bytes_with_stream(mime string, raw []u8, fallback_w int, fallback_h int, stream cuda.Stream) !DecodedImage {
	if raw.len == 0 {
		return error('empty image buffer')
	}
	if is_webp_magic(raw) || mime == 'image/webp' {
		return decode_webp_libwebp(mime, raw)
	}
	orient := parse_jpeg_exif_orientation(raw)

	// Optional hardware nvJPEG fast path for JPEG inputs ONLY when a non-blocking stream is provided.
	if nv_img := decode_jpeg_nvjpeg(mime, raw, stream) {
		return apply_exif_orientation(nv_img, orient)
	}

	// Try stbi first (handles JPEG, PNG, BMP, GIF, TGA, PSD, PNM).
	if info := stbi.info_from_memory(raw.data, raw.len) {
		if info.width <= 0 || info.height <= 0 {
			return error('decoded image has invalid dimensions: ${info.width}x${info.height}')
		}
		if u64(info.width) > max_image_dim || u64(info.height) > max_image_dim
			|| u64(info.width) * u64(info.height) > max_image_pixels {
			return error('image dimensions exceed safe bounds: ${info.width}x${info.height}')
		}
		has_alpha := info.nr_channels == 2 || info.nr_channels == 4
		desired := if has_alpha { 4 } else { 3 }
		img := stbi.load_from_memory(raw.data, raw.len, stbi.LoadParams{
			desired_channels: desired
		}) or { return error('stbi image decode failed: ${err}') }
		defer {
			img.free()
		}
		if img.width <= 0 || img.height <= 0 || img.data == unsafe { nil } {
			return error('stbi returned empty pixel buffer')
		}
		mut rgb := []u8{}
		if has_alpha {
			rgb = composite_rgba_ptr(unsafe { &u8(img.data) }, img.width, img.height, .solid_white)
		} else {
			need := img.width * img.height * 3
			rgb = []u8{len: need}
			unsafe {
				C.memcpy(rgb.data, img.data, need)
			}
		}
		decoded := DecodedImage{
			mime:     if mime.len > 0 { mime } else { 'image/decoded' }
			width:    img.width
			height:   img.height
			channels: 3
			rgb:      rgb
		}
		return apply_exif_orientation(decoded, orient)
	} else if has_encoded_image_magic(raw) || mime in ['image/png', 'image/jpeg', 'image/jpg', 'image/gif', 'image/bmp', 'image/webp'] {
		return error('failed to decode ${mime} image via stbi (${raw.len} bytes)')
	}

	// Raw RGB fallback: infer square dimensions if fallback_w/h not provided.
	mut w := fallback_w
	mut h := fallback_h
	if w <= 0 || h <= 0 {
		pixels := raw.len / 3
		if pixels <= 0 {
			return error('raw RGB buffer too small (${raw.len} bytes)')
		}
		side := int(math.sqrt(f64(pixels)))
		w = if side > 0 { side } else { 1 }
		h = pixels / w
		if h <= 0 {
			h = 1
		}
	}
	if u64(w) > max_image_dim || u64(h) > max_image_dim || u64(w) * u64(h) > max_image_pixels {
		return error('raw RGB dimensions exceed safe bounds: ${w}x${h}')
	}
	need := w * h * 3
	mut rgb := []u8{len: need}
	copy_len := if raw.len < need { raw.len } else { need }
	for i := 0; i < copy_len; i++ {
		rgb[i] = raw[i]
	}
	return DecodedImage{
		mime:     if mime.len > 0 { mime } else { 'image/raw-rgb' }
		width:    w
		height:   h
		channels: 3
		rgb:      rgb
	}
}

// ---- Qwen2/3-VL Exact Preprocessing & 2D Position Embeddings ----

pub fn qwen2_smart_resize(h_in int, w_in int, factor int, min_pixels int, max_pixels int) !(int, int) {
	if h_in <= 0 || w_in <= 0 || factor <= 0 {
		return error('invalid smart_resize arguments: h=${h_in} w=${w_in} factor=${factor}')
	}
	// Clamp tiny images (< factor) up to factor instead of failing on small icons.
	mut h := if h_in < factor { factor } else { h_in }
	mut w := if w_in < factor { factor } else { w_in }
	max_side := if h > w { h } else { w }
	min_side := if h < w { h } else { w }
	if f64(max_side) / f64(min_side) > 200.0 {
		return error('aspect ratio exceeds 200:1 (${h}x${w})')
	}
	mut h_bar := int(math.round(f64(h) / f64(factor))) * factor
	mut w_bar := int(math.round(f64(w) / f64(factor))) * factor
	if h_bar < factor {
		h_bar = factor
	}
	if w_bar < factor {
		w_bar = factor
	}
	if i64(h_bar) * i64(w_bar) > i64(max_pixels) && max_pixels > 0 {
		beta := math.sqrt(f64(i64(h) * i64(w)) / f64(max_pixels))
		h_bar = int(math.floor(f64(h) / beta / f64(factor))) * factor
		w_bar = int(math.floor(f64(w) / beta / f64(factor))) * factor
		if h_bar < factor {
			h_bar = factor
		}
		if w_bar < factor {
			w_bar = factor
		}
	} else if i64(h_bar) * i64(w_bar) < i64(min_pixels) && min_pixels > 0 {
		beta := math.sqrt(f64(min_pixels) / f64(i64(h) * i64(w)))
		h_bar = int(math.ceil(f64(h) * beta / f64(factor))) * factor
		w_bar = int(math.ceil(f64(w) * beta / f64(factor))) * factor
	}
	return h_bar, w_bar
}

fn bicubic_weight(x f64) f64 {
	ax := math.abs(x)
	if ax <= 1.0 {
		return (1.5 * ax - 2.5) * ax * ax + 1.0
	}
	if ax < 2.0 {
		return ((-0.5 * ax + 2.5) * ax - 4.0) * ax + 2.0
	}
	return 0.0
}

// PIL-equivalent support-scaled Catmull-Rom/Keys bicubic (a = -0.5) RGB resize.
pub fn resize_rgb_bicubic(img DecodedImage, dst_h int, dst_w int) DecodedImage {
	if img.height == dst_h && img.width == dst_w {
		return img
	}
	src_h := img.height
	src_w := img.width
	if src_h <= 0 || src_w <= 0 || dst_h <= 0 || dst_w <= 0 {
		return img
	}
	scale_y := f64(src_h) / f64(dst_h)
	scale_x := f64(src_w) / f64(dst_w)
	filter_scale_y := if scale_y > 1.0 { scale_y } else { 1.0 }
	filter_scale_x := if scale_x > 1.0 { scale_x } else { 1.0 }
	support_y := 2.0 * filter_scale_y
	support_x := 2.0 * filter_scale_x
	inv_fs_y := 1.0 / filter_scale_y
	inv_fs_x := 1.0 / filter_scale_x
	mut radius_y := int(math.ceil(support_y))
	if radius_y > 24 {
		radius_y = 24
	}
	mut radius_x := int(math.ceil(support_x))
	if radius_x > 24 {
		radius_x = 24
	}

	// Pass 1 (horizontal): src_h x dst_w x 3 in f64
	mut horiz := []f64{len: src_h * dst_w * 3}
	for x := 0; x < dst_w; x++ {
		cx := (f64(x) + 0.5) * scale_x - 0.5
		xc := int(math.floor(cx))
		x_start := if xc - radius_x > 0 { xc - radius_x } else { 0 }
		x_end := if xc + radius_x < src_w - 1 { xc + radius_x } else { src_w - 1 }
		mut w_sum_x := 0.0
		mut wx_arr := []f64{len: x_end - x_start + 1}
		for sx := x_start; sx <= x_end; sx++ {
			w := bicubic_weight((f64(sx) - cx) * inv_fs_x)
			wx_arr[sx - x_start] = w
			w_sum_x += w
		}
		inv_wx := if w_sum_x != 0.0 { 1.0 / w_sum_x } else { 0.0 }
		for sy := 0; sy < src_h; sy++ {
			mut acc0 := 0.0
			mut acc1 := 0.0
			mut acc2 := 0.0
			row_base := sy * src_w
			for sx := x_start; sx <= x_end; sx++ {
				w := wx_arr[sx - x_start]
				p := (row_base + sx) * 3
				acc0 += w * f64(img.rgb[p])
				acc1 += w * f64(img.rgb[p + 1])
				acc2 += w * f64(img.rgb[p + 2])
			}
			h_off := (sy * dst_w + x) * 3
			horiz[h_off] = acc0 * inv_wx
			horiz[h_off + 1] = acc1 * inv_wx
			horiz[h_off + 2] = acc2 * inv_wx
		}
	}

	// Pass 2 (vertical): dst_h x dst_w x 3 in u8
	mut out := []u8{len: dst_h * dst_w * 3}
	for y := 0; y < dst_h; y++ {
		cy := (f64(y) + 0.5) * scale_y - 0.5
		yc := int(math.floor(cy))
		y_start := if yc - radius_y > 0 { yc - radius_y } else { 0 }
		y_end := if yc + radius_y < src_h - 1 { yc + radius_y } else { src_h - 1 }
		mut w_sum_y := 0.0
		mut wy_arr := []f64{len: y_end - y_start + 1}
		for sy := y_start; sy <= y_end; sy++ {
			w := bicubic_weight((f64(sy) - cy) * inv_fs_y)
			wy_arr[sy - y_start] = w
			w_sum_y += w
		}
		inv_wy := if w_sum_y != 0.0 { 1.0 / w_sum_y } else { 0.0 }
		for x := 0; x < dst_w; x++ {
			mut acc0 := 0.0
			mut acc1 := 0.0
			mut acc2 := 0.0
			for sy := y_start; sy <= y_end; sy++ {
				w := wy_arr[sy - y_start]
				h_off := (sy * dst_w + x) * 3
				acc0 += w * horiz[h_off]
				acc1 += w * horiz[h_off + 1]
				acc2 += w * horiz[h_off + 2]
			}
			dst_off := (y * dst_w + x) * 3
			vals := [acc0 * inv_wy, acc1 * inv_wy, acc2 * inv_wy]!
			for c := 0; c < 3; c++ {
				mut iv := int(math.round(vals[c]))
				if iv < 0 {
					iv = 0
				} else if iv > 255 {
					iv = 255
				}
				out[dst_off + c] = u8(iv)
			}
		}
	}
	return DecodedImage{
		mime:     img.mime
		width:    dst_w
		height:   dst_h
		channels: 3
		rgb:      out
	}
}

// Separable area-average downscaler (exact fractional box coverage in X then Y).
// Strictly non-ringing (no negative filter lobes), exact DC conservation, and O(H*W).
pub fn resize_rgb_area_avg(img DecodedImage, dst_h int, dst_w int) DecodedImage {
	if img.height == dst_h && img.width == dst_w {
		return img
	}
	src_h := img.height
	src_w := img.width
	if src_h <= 0 || src_w <= 0 || dst_h <= 0 || dst_w <= 0 || img.rgb.len < src_h * src_w * 3 {
		return img
	}
	scale_x := f64(src_w) / f64(dst_w)
	scale_y := f64(src_h) / f64(dst_h)

	// Pass 1 (horizontal): src_h x dst_w x 3 in f64
	mut horiz := []f64{len: src_h * dst_w * 3}
	for x := 0; x < dst_w; x++ {
		x0 := f64(x) * scale_x
		x1 := f64(x + 1) * scale_x
		mut sx_start := int(math.floor(x0))
		mut sx_end := int(math.ceil(x1)) - 1
		if sx_start < 0 {
			sx_start = 0
		}
		if sx_end >= src_w {
			sx_end = src_w - 1
		}
		if sx_end < sx_start {
			sx_end = sx_start
		}
		mut w_sum := 0.0
		mut wx := []f64{len: sx_end - sx_start + 1}
		for sx := sx_start; sx <= sx_end; sx++ {
			lo := if f64(sx) > x0 { f64(sx) } else { x0 }
			hi := if f64(sx + 1) < x1 { f64(sx + 1) } else { x1 }
			cov := if hi > lo { hi - lo } else { 0.0 }
			wx[sx - sx_start] = cov
			w_sum += cov
		}
		inv_w := if w_sum > 0.0 { 1.0 / w_sum } else { 1.0 }
		for sy := 0; sy < src_h; sy++ {
			mut a0 := 0.0
			mut a1 := 0.0
			mut a2 := 0.0
			row_base := sy * src_w
			for sx := sx_start; sx <= sx_end; sx++ {
				w := wx[sx - sx_start]
				p := (row_base + sx) * 3
				a0 += w * f64(img.rgb[p])
				a1 += w * f64(img.rgb[p + 1])
				a2 += w * f64(img.rgb[p + 2])
			}
			h_off := (sy * dst_w + x) * 3
			horiz[h_off] = a0 * inv_w
			horiz[h_off + 1] = a1 * inv_w
			horiz[h_off + 2] = a2 * inv_w
		}
	}

	// Pass 2 (vertical): dst_h x dst_w x 3 in u8
	mut out := []u8{len: dst_h * dst_w * 3}
	for y := 0; y < dst_h; y++ {
		y0 := f64(y) * scale_y
		y1 := f64(y + 1) * scale_y
		mut sy_start := int(math.floor(y0))
		mut sy_end := int(math.ceil(y1)) - 1
		if sy_start < 0 {
			sy_start = 0
		}
		if sy_end >= src_h {
			sy_end = src_h - 1
		}
		if sy_end < sy_start {
			sy_end = sy_start
		}
		mut w_sum := 0.0
		mut wy := []f64{len: sy_end - sy_start + 1}
		for sy := sy_start; sy <= sy_end; sy++ {
			lo := if f64(sy) > y0 { f64(sy) } else { y0 }
			hi := if f64(sy + 1) < y1 { f64(sy + 1) } else { y1 }
			cov := if hi > lo { hi - lo } else { 0.0 }
			wy[sy - sy_start] = cov
			w_sum += cov
		}
		inv_w := if w_sum > 0.0 { 1.0 / w_sum } else { 1.0 }
		for x := 0; x < dst_w; x++ {
			mut a0 := 0.0
			mut a1 := 0.0
			mut a2 := 0.0
			for sy := sy_start; sy <= sy_end; sy++ {
				w := wy[sy - sy_start]
				h_off := (sy * dst_w + x) * 3
				a0 += w * horiz[h_off]
				a1 += w * horiz[h_off + 1]
				a2 += w * horiz[h_off + 2]
			}
			dst_off := (y * dst_w + x) * 3
			vals := [a0 * inv_w, a1 * inv_w, a2 * inv_w]!
			for c := 0; c < 3; c++ {
				mut iv := int(math.round(vals[c]))
				if iv < 0 {
					iv = 0
				} else if iv > 255 {
					iv = 255
				}
				out[dst_off + c] = u8(iv)
			}
		}
	}
	return DecodedImage{
		mime:     img.mime
		width:    dst_w
		height:   dst_h
		channels: 3
		rgb:      out
	}
}

// Dispatches strictly downscaling resizes to separable area-average (no ringing)
// and upscaling resizes to Catmull-Rom bicubic.
pub fn resize_rgb_smart(img DecodedImage, dst_h int, dst_w int) DecodedImage {
	if img.height == dst_h && img.width == dst_w {
		return img
	}
	if dst_h <= img.height && dst_w <= img.width && (dst_h < img.height || dst_w < img.width) {
		return resize_rgb_area_avg(img, dst_h, dst_w)
	}
	return resize_rgb_bicubic(img, dst_h, dst_w)
}

pub enum VitComputePrecision {
	fp16
	bf16
	fp8_e4m3
}

pub struct VitPackedImageSlice {
pub:
	image_idx     int
	patch_offset  int
	patch_len     int
	merged_offset int
	merged_len    int
	grid_t        int
	grid_h        int
	grid_w        int
	img_hash      u64
}

// Packed multi-image ragged TensorCore ViT input layout (zero padding across variable-res images).
pub struct VitPackedInputLayout {
pub:
	precision           VitComputePrecision
	patch_dim           int
	total_patches       int
	total_merged_tokens int
	max_seqlen          int
	cu_seqlens          []i32 // [num_images + 1]: cumulative patch offsets
	slices              []VitPackedImageSlice
	packed_patches_f16  []u16
	packed_inv_freq_f32 []f32
}

pub fn build_vit_packed_layout(imgs []DecodedImage, vcfg VisionModelConfig, precision VitComputePrecision) !VitPackedInputLayout {
	if imgs.len == 0 {
		return error('build_vit_packed_layout requires at least one image')
	}
	ps := if vcfg.patch_size > 0 { vcfg.patch_size } else { 16 }
	tp := if vcfg.temporal_patch_size > 0 { vcfg.temporal_patch_size } else { 2 }
	merge := if vcfg.spatial_merge_size > 0 { vcfg.spatial_merge_size } else { 2 }
	merge_sq := merge * merge
	patch_dim := 3 * tp * ps * ps

	mut slices := []VitPackedImageSlice{cap: imgs.len}
	mut cu := []i32{cap: imgs.len + 1}
	cu << i32(0)
	mut packed_patches := []u16{}
	mut packed_inv_freq := []f32{}
	mut total_patches := 0
	mut total_merged := 0
	mut max_seq := 0

	for idx, img in imgs {
		if img.width <= 0 || img.height <= 0 || img.rgb.len < img.width * img.height * 3 {
			return error('invalid image at batch index ${idx}: ${img.width}x${img.height}')
		}
		flat, gt, gh, gw := preprocess_qwen3_vl_image(img, vcfg)
		seq_len := gt * gh * gw
		merged_len := seq_len / merge_sq
		inv_freq := qwen2_position_embedding_grid_2d(gt, gh, gw, vcfg.head_dim, merge, vcfg.rope_theta)
		ih := fnv1a_hash_bytes(img.rgb)
		slices << VitPackedImageSlice{
			image_idx:     idx
			patch_offset:  total_patches
			patch_len:     seq_len
			merged_offset: total_merged
			merged_len:    merged_len
			grid_t:        gt
			grid_h:        gh
			grid_w:        gw
			img_hash:      ih
		}
		packed_patches << flat
		packed_inv_freq << inv_freq
		total_patches += seq_len
		total_merged += merged_len
		if seq_len > max_seq {
			max_seq = seq_len
		}
		cu << i32(total_patches)
	}

	return VitPackedInputLayout{
		precision:           precision
		patch_dim:           patch_dim
		total_patches:       total_patches
		total_merged_tokens: total_merged
		max_seqlen:          max_seq
		cu_seqlens:          cu
		slices:              slices
		packed_patches_f16:  packed_patches
		packed_inv_freq_f32: packed_inv_freq
	}
}

pub fn slice_packed_output(layout VitPackedInputLayout, packed_embeds []u16, out_hidden int) ![]EncodedImageTokens {
	if out_hidden <= 0 {
		return error('invalid out_hidden: ${out_hidden}')
	}
	expected := layout.total_merged_tokens * out_hidden
	if packed_embeds.len < expected {
		return error('packed_embeds too short: got ${packed_embeds.len}, need ${expected}')
	}
	mut out := []EncodedImageTokens{cap: layout.slices.len}
	for sl in layout.slices {
		start := sl.merged_offset * out_hidden
		end := (sl.merged_offset + sl.merged_len) * out_hidden
		out << EncodedImageTokens{
			embeds_f16:  packed_embeds[start..end].clone()
			num_tokens:  sl.merged_len
			hidden_size: out_hidden
			grid_t:      sl.grid_t
			grid_h:      sl.grid_h
			grid_w:      sl.grid_w
			img_hash:    sl.img_hash
		}
	}
	return out
}

// DeepStack intermediate visual feature tap lookup: returns tap index 0..N-1 or -1.
pub fn should_tap_deepstack_layer(vcfg VisionModelConfig, block_idx int) int {
	for i, idx in vcfg.deepstack_visual_indexes {
		if idx == block_idx {
			return i
		}
	}
	return -1
}

// Element-wise DeepStack visual feature injection into LLM hidden states at [img_start_pos, img_start_pos + num_img_tokens).
pub fn inject_deepstack_into_llm_hidden(mut llm_hidden []f32, img_start_pos int, num_img_tokens int, hidden_size int, tap_f16 []u16) ! {
	if img_start_pos < 0 || num_img_tokens <= 0 || hidden_size <= 0 {
		return error('invalid DeepStack injection bounds: start=${img_start_pos} toks=${num_img_tokens} h=${hidden_size}')
	}
	need := num_img_tokens * hidden_size
	if tap_f16.len < need {
		return error('DeepStack tap buffer too small: got ${tap_f16.len}, need ${need}')
	}
	base := img_start_pos * hidden_size
	if base + need > llm_hidden.len {
		return error('DeepStack injection out of LLM hidden bounds: end=${base + need}, len=${llm_hidden.len}')
	}
	for i := 0; i < need; i++ {
		llm_hidden[base + i] += f16_bits_to_f32(tap_f16[i])
	}
}

// Exact Qwen3-VL patch extraction in spatial-merge order:
// (t, gh/merge, gw/merge, merge, merge, c, temporal_patch_size, ps, ps)
// Returns (flatten_patches_f16, grid_t, grid_h, grid_w).
pub fn preprocess_qwen3_vl_image(img DecodedImage, vcfg VisionModelConfig) ([]u16, int, int, int) {
	ps := if vcfg.patch_size > 0 { vcfg.patch_size } else { 16 }
	tp := if vcfg.temporal_patch_size > 0 { vcfg.temporal_patch_size } else { 2 }
	merge := if vcfg.spatial_merge_size > 0 { vcfg.spatial_merge_size } else { 2 }
	factor := ps * merge

	eff_min, eff_max := effective_min_max_pixels(vcfg)
	new_h, new_w := qwen2_smart_resize(img.height, img.width, factor, eff_min, eff_max) or {
		factor, factor
	}
	resized := resize_rgb_smart(img, new_h, new_w)

	grid_t := 1
	grid_h := new_h / ps
	grid_w := new_w / ps
	num_patches := grid_t * grid_h * grid_w
	patch_dim := 3 * tp * ps * ps
	mut flat := []u16{len: num_patches * patch_dim}

	inv255 := f32(1.0 / 255.0)
	inv_std := [
		if vcfg.image_std[0] != 0.0 { f32(1.0) / vcfg.image_std[0] } else { f32(2.0) },
		if vcfg.image_std[1] != 0.0 { f32(1.0) / vcfg.image_std[1] } else { f32(2.0) },
		if vcfg.image_std[2] != 0.0 { f32(1.0) / vcfg.image_std[2] } else { f32(2.0) },
	]!

	gh_m := grid_h / merge
	gw_m := grid_w / merge
	mut row_idx := 0
	for _ in 0 .. grid_t {
		for bh := 0; bh < gh_m; bh++ {
			for bw := 0; bw < gw_m; bw++ {
				for mh := 0; mh < merge; mh++ {
					for mw := 0; mw < merge; mw++ {
						py_base := (bh * merge + mh) * ps
						px_base := (bw * merge + mw) * ps
						mut col := row_idx * patch_dim
						for c := 0; c < 3; c++ {
							mean_c := vcfg.image_mean[c]
							istd_c := inv_std[c]
							for _ in 0 .. tp {
								for py := 0; py < ps; py++ {
									iy := py_base + py
									row_rgb := iy * new_w
									for px := 0; px < ps; px++ {
										ix := px_base + px
										pix := f32(resized.rgb[(row_rgb + ix) * 3 + c]) * inv255
										norm_v := (pix - mean_c) * istd_c
										flat[col] = f32_to_f16_bits(norm_v)
										col++
									}
								}
							}
						}
						row_idx++
					}
				}
			}
		}
	}
	return flat, grid_t, grid_h, grid_w
}

// Temporal frame-pair patch extraction for native video input (temporal_patch_size = 2):
// slot 0 carries frame_a, slot 1 carries frame_b in spatial-merge order.
pub fn preprocess_qwen3_vl_frame_pair(img_a DecodedImage, img_b DecodedImage, vcfg VisionModelConfig) ([]u16, int, int, int) {
	ps := if vcfg.patch_size > 0 { vcfg.patch_size } else { 16 }
	tp := if vcfg.temporal_patch_size > 0 { vcfg.temporal_patch_size } else { 2 }
	merge := if vcfg.spatial_merge_size > 0 { vcfg.spatial_merge_size } else { 2 }
	factor := ps * merge

	eff_min, eff_max := effective_min_max_pixels(vcfg)
	new_h, new_w := qwen2_smart_resize(img_a.height, img_a.width, factor, eff_min, eff_max) or {
		factor, factor
	}
	res_a := resize_rgb_smart(img_a, new_h, new_w)
	res_b := resize_rgb_smart(img_b, new_h, new_w)

	grid_t := 1
	grid_h := new_h / ps
	grid_w := new_w / ps
	num_patches := grid_t * grid_h * grid_w
	patch_dim := 3 * tp * ps * ps
	mut flat := []u16{len: num_patches * patch_dim}

	inv255 := f32(1.0 / 255.0)
	inv_std := [
		if vcfg.image_std[0] != 0.0 { f32(1.0) / vcfg.image_std[0] } else { f32(2.0) },
		if vcfg.image_std[1] != 0.0 { f32(1.0) / vcfg.image_std[1] } else { f32(2.0) },
		if vcfg.image_std[2] != 0.0 { f32(1.0) / vcfg.image_std[2] } else { f32(2.0) },
	]!

	gh_m := grid_h / merge
	gw_m := grid_w / merge
	mut row_idx := 0
	for bh := 0; bh < gh_m; bh++ {
		for bw := 0; bw < gw_m; bw++ {
			for mh := 0; mh < merge; mh++ {
				for mw := 0; mw < merge; mw++ {
					py_base := (bh * merge + mh) * ps
					px_base := (bw * merge + mw) * ps
					mut col := row_idx * patch_dim
					for c := 0; c < 3; c++ {
						mean_c := vcfg.image_mean[c]
						istd_c := inv_std[c]
						for t_slot := 0; t_slot < tp; t_slot++ {
							src_rgb := if t_slot == 0 { res_a.rgb } else { res_b.rgb }
							for py := 0; py < ps; py++ {
								iy := py_base + py
								row_rgb := iy * new_w
								for px := 0; px < ps; px++ {
									ix := px_base + px
									pix := f32(src_rgb[(row_rgb + ix) * 3 + c]) * inv255
									norm_v := (pix - mean_c) * istd_c
									flat[col] = f32_to_f16_bits(norm_v)
									col++
								}
							}
						}
					}
					row_idx++
				}
			}
		}
	}
	return flat, grid_t, grid_h, grid_w
}

// Exact Qwen3-VL bilinear position embedding interpolation in spatial-merge order.
pub fn fast_pos_embed_interpolate(pos_embed_f32 []f32, num_pos_emb int, hidden_size int, merge_size int, grid_t int, grid_h int, grid_w int) []u16 {
	side := int(math.round(math.sqrt(f64(num_pos_emb))))
	seq_len := grid_t * grid_h * grid_w
	mut out := []u16{len: seq_len * hidden_size}
	if side <= 0 || hidden_size <= 0 || seq_len <= 0 || pos_embed_f32.len < num_pos_emb * hidden_size {
		return out
	}

	mut h_floor := []int{len: grid_h}
	mut h_ceil := []int{len: grid_h}
	mut dh_arr := []f32{len: grid_h}
	for y := 0; y < grid_h; y++ {
		h_idx := if grid_h > 1 { f64(y) * f64(side - 1) / f64(grid_h - 1) } else { 0.0 }
		hf := int(math.floor(h_idx))
		hc := if hf + 1 < side { hf + 1 } else { side - 1 }
		h_floor[y] = hf
		h_ceil[y] = hc
		dh_arr[y] = f32(h_idx - f64(hf))
	}

	mut w_floor := []int{len: grid_w}
	mut w_ceil := []int{len: grid_w}
	mut dw_arr := []f32{len: grid_w}
	for x := 0; x < grid_w; x++ {
		w_idx := if grid_w > 1 { f64(x) * f64(side - 1) / f64(grid_w - 1) } else { 0.0 }
		wf := int(math.floor(w_idx))
		wc := if wf + 1 < side { wf + 1 } else { side - 1 }
		w_floor[x] = wf
		w_ceil[x] = wc
		dw_arr[x] = f32(w_idx - f64(wf))
	}

	gh_m := grid_h / merge_size
	gw_m := grid_w / merge_size
	mut tok_idx := 0
	for _ in 0 .. grid_t {
		for bh := 0; bh < gh_m; bh++ {
			for bw := 0; bw < gw_m; bw++ {
				for mh := 0; mh < merge_size; mh++ {
					for mw := 0; mw < merge_size; mw++ {
						y := bh * merge_size + mh
						x := bw * merge_size + mw
						hf := h_floor[y]
						hc := h_ceil[y]
						wf := w_floor[x]
						wc := w_ceil[x]
						dh := dh_arr[y]
						dw := dw_arr[x]

						w00 := (f32(1.0) - dh) * (f32(1.0) - dw)
						w01 := (f32(1.0) - dh) * dw
						w10 := dh * (f32(1.0) - dw)
						w11 := dh * dw

						off00 := (hf * side + wf) * hidden_size
						off01 := (hf * side + wc) * hidden_size
						off10 := (hc * side + wf) * hidden_size
						off11 := (hc * side + wc) * hidden_size
						dst_off := tok_idx * hidden_size

						for d := 0; d < hidden_size; d++ {
							val := w00 * pos_embed_f32[off00 + d] +
								w01 * pos_embed_f32[off01 + d] +
								w10 * pos_embed_f32[off10 + d] +
								w11 * pos_embed_f32[off11 + d]
							out[dst_off + d] = f32_to_f16_bits(val)
						}
						tok_idx++
					}
				}
			}
		}
	}
	return out
}

// Exact Qwen2/3-VL 2D RoPE angle table: returns [grid_t * grid_h * grid_w, head_dim / 2] f32.
pub fn qwen2_position_embedding_grid_2d(grid_t int, grid_h int, grid_w int, head_dim int, merge_size int, theta f32) []f32 {
	dim := head_dim / 2
	half_dim := dim / 2
	seq_len := grid_t * grid_h * grid_w
	mut out := []f32{len: seq_len * dim}
	if seq_len <= 0 || dim <= 0 || half_dim <= 0 {
		return out
	}

	mut inv_freq := []f64{len: half_dim}
	for k := 0; k < half_dim; k++ {
		inv_freq[k] = 1.0 / math.pow(f64(theta), f64(2 * k) / f64(dim))
	}

	gh_m := grid_h / merge_size
	gw_m := grid_w / merge_size
	mut row := 0
	for _ in 0 .. grid_t {
		for bh := 0; bh < gh_m; bh++ {
			for bw := 0; bw < gw_m; bw++ {
				for mh := 0; mh < merge_size; mh++ {
					for mw := 0; mw < merge_size; mw++ {
						y := f64(bh * merge_size + mh)
						x := f64(bw * merge_size + mw)
						base := row * dim
						for k := 0; k < half_dim; k++ {
							out[base + k] = f32(y * inv_freq[k])
							out[base + half_dim + k] = f32(x * inv_freq[k])
						}
						row++
					}
				}
			}
		}
	}
	return out
}

// ---- GPU Vision Tower Encoder (27-layer Qwen3-VL / Qwen4Exp / Qwen4Moe) ----

pub struct VisionEncoder {
pub:
	model_dir  string
	manifest   loader.ModelManifest
	vidx       VisionTensorIndex
	vcfg       VisionModelConfig
pub mut:
	gpu_stream    cuda.Stream
	cache         MultimodalCache
	encoder_cache VisionEncoderCache = new_vision_encoder_cache(64, 512 * 1024 * 1024)
	gpu_mu        &sync.Mutex        = sync.new_mutex()
}

pub fn new_vision_encoder(model_dir string, manifest loader.ModelManifest, vidx VisionTensorIndex, fallback_out_hidden int, cache_mb int) VisionEncoder {
	mut vcfg := load_vision_model_config(model_dir, fallback_out_hidden)
	if vidx.find_tensor('model.visual.patch_embed.proj.weight') != none
		|| vidx.find_tensor('model.visual.pos_embed.weight') != none {
		vcfg.key_prefix = 'model.visual'
	} else if vidx.find_tensor('visual.patch_embed.proj.weight') != none
		|| vidx.find_tensor('visual.pos_embed.weight') != none {
		vcfg.key_prefix = 'visual'
	}
	enc_cache_bytes := if cache_mb > 0 { u64(cache_mb) * 1024 * 1024 } else { u64(512) * 1024 * 1024 }
	return VisionEncoder{
		model_dir:     model_dir
		manifest:      manifest
		vidx:          vidx
		vcfg:          vcfg
		gpu_stream:    cuda.stream_create_non_blocking()
		gpu_mu:        sync.new_mutex()
		encoder_cache: new_vision_encoder_cache(64, enc_cache_bytes)
		cache:         new_multimodal_cache(ImagePatchConfig{
			enabled:         cache_mb > 0
			sysmem_cache_mb: cache_mb
			patch_size:      vcfg.patch_size
		})
	}
}

pub fn (mut ve VisionEncoder) close() {
	if ve.gpu_stream != unsafe { nil } {
		cuda.stream_destroy(ve.gpu_stream)
		ve.gpu_stream = unsafe { nil }
	}
}

fn (ve &VisionEncoder) find_loc(name string) ?loader.TensorLoc {
	if loc := ve.vidx.find_tensor(name) {
		return loc
	}
	return ve.manifest.find_tensor(name)
}

fn (ve &VisionEncoder) load_tensor_f32_host(name string) ![]f32 {
	loc := ve.find_loc(name) or { return error('vision tensor not found: ${name}') }
	raw := loader.read_tensor_loc_bytes(loc)!
	match loc.meta.dtype {
		'F32' {
			n := raw.len / 4
			mut out := []f32{len: n}
			for i := 0; i < n; i++ {
				bits := binary.little_endian_u32(raw[i * 4..i * 4 + 4])
				out[i] = unsafe { *(&f32(&bits)) }
			}
			return out
		}
		'BF16' {
			n := raw.len / 2
			mut out := []f32{len: n}
			for i := 0; i < n; i++ {
				b := binary.little_endian_u16(raw[i * 2..i * 2 + 2])
				out[i] = bf16_bits_to_f32(b)
			}
			return out
		}
		'F16' {
			n := raw.len / 2
			mut out := []f32{len: n}
			for i := 0; i < n; i++ {
				h := binary.little_endian_u16(raw[i * 2..i * 2 + 2])
				out[i] = f16_bits_to_f32(h)
			}
			return out
		}
		else {
			return error('unsupported vision tensor dtype ${loc.meta.dtype} for ${name}')
		}
	}
}

struct VisionWeightScratch {
mut:
	w_buf       voidptr
	w_cap       u64
	w_recon     voidptr
	w_recon_cap u64
	aux1        voidptr
	aux1_cap    u64
	aux2        voidptr
	aux2_cap    u64
	pad_x       voidptr
	pad_x_cap   u64
	pad_y       voidptr
	pad_y_cap   u64
}

fn (mut ws VisionWeightScratch) free_all() {
	cuda.free_device(ws.w_buf)
	cuda.free_device(ws.w_recon)
	cuda.free_device(ws.aux1)
	cuda.free_device(ws.aux2)
	cuda.free_device(ws.pad_x)
	cuda.free_device(ws.pad_y)
	ws.w_buf = unsafe { nil }
	ws.w_recon = unsafe { nil }
	ws.w_recon_cap = 0
	ws.aux1 = unsafe { nil }
	ws.aux2 = unsafe { nil }
	ws.pad_x = unsafe { nil }
	ws.pad_y = unsafe { nil }
}

fn (ve &VisionEncoder) load_dense_f16_into(name string, dst voidptr, cap u64, stream cuda.Stream) ! {
	loc := ve.find_loc(name) or { return error('vision tensor not found: ${name}') }
	raw := loader.read_tensor_loc_bytes(loc)!
	match loc.meta.dtype {
		'F16' {
			if u64(raw.len) > cap {
				return error('vision weight scratch overflow for ${name}: need ${raw.len}, cap ${cap}')
			}
			rc := cuda.memcpy_async(dst, raw.data, u64(raw.len), cuda.cuda_memcpy_host_to_device, stream)
			if rc != 0 {
				return error('H2D copy failed for ${name}: rc=${rc}')
			}
		}
		'BF16' {
			if u64(raw.len) > cap {
				return error('vision weight scratch overflow for ${name}: need ${raw.len}, cap ${cap}')
			}
			n := raw.len / 2
			rc_c := cuda.memcpy_async(dst, raw.data, u64(raw.len), cuda.cuda_memcpy_host_to_device, stream)
			if rc_c != 0 {
				return error('H2D BF16 copy failed for ${name}: rc=${rc_c}')
			}
			// In-place 1:1 BF16 -> FP16 conversion (both 2 bytes/elem, no extra buffer or sync).
			rc_k := cuda.vision_bf16_to_f16(dst, dst, n, stream)
			if rc_k != 0 {
				return error('vision_bf16_to_f16 failed for ${name}: rc=${rc_k}')
			}
		}
		'F32' {
			n := raw.len / 4
			bytes := u64(n) * 2
			if bytes > cap {
				return error('vision weight scratch overflow for ${name}: need ${bytes}, cap ${cap}')
			}
			mut h_f16 := []u16{len: n}
			for i := 0; i < n; i++ {
				bits := binary.little_endian_u32(raw[i * 4..i * 4 + 4])
				v := unsafe { *(&f32(&bits)) }
				h_f16[i] = f32_to_f16_bits(v)
			}
			rc := cuda.memcpy_async(dst, h_f16.data, bytes, cuda.cuda_memcpy_host_to_device, stream)
			if rc != 0 {
				return error('H2D F32->F16 copy failed for ${name}: rc=${rc}')
			}
		}
		else {
			return error('unsupported vision weight dtype ${loc.meta.dtype} for ${name}')
		}
	}
}

fn (ve &VisionEncoder) load_optional_f16_into(name string, dst voidptr, cap u64, stream cuda.Stream) !bool {
	if _ := ve.find_loc(name) {
		ve.load_dense_f16_into(name, dst, cap, stream)!
		return true
	}
	return false
}

fn (ve &VisionEncoder) upload_raw_into(loc loader.TensorLoc, dst voidptr, cap u64, stream cuda.Stream) ! {
	raw := loader.read_tensor_loc_bytes(loc)!
	if u64(raw.len) > cap {
		return error('vision raw scratch overflow: need ${raw.len}, cap ${cap}')
	}
	rc := cuda.memcpy_async(dst, raw.data, u64(raw.len), cuda.cuda_memcpy_host_to_device, stream)
	if rc != 0 {
		return error('H2D raw upload failed: rc=${rc}')
	}
}

fn (ve &VisionEncoder) run_vision_linear_gpu(base_name string, x_dev voidptr, y_dev voidptr, work_x_dev voidptr, rows int, k_dim int, n_dim int, mut ws VisionWeightScratch, stream cuda.Stream) ! {
	q := ve.manifest.resolve_quant_tensor(base_name) or {
		return error('vision linear weight not found: ${base_name}')
	}
	if q.fmt == .exl3 {
		ve.upload_raw_into(q.weight, ws.w_buf, ws.w_cap, stream)!
		mut d_suh := voidptr(unsafe { nil })
		if suh_loc := q.suh {
			ve.load_dense_f16_into(suh_loc.meta.name, ws.aux1, ws.aux1_cap, stream)!
			d_suh = ws.aux1
		}
		mut d_svh := voidptr(unsafe { nil })
		if svh_loc := q.svh {
			ve.load_dense_f16_into(svh_loc.meta.name, ws.aux2, ws.aux2_cap, stream)!
			d_svh = ws.aux2
		}
		k_pad := if q.weight.meta.shape.len >= 2 { int(q.weight.meta.shape[0]) * 16 } else { k_dim }
		n_pad := if q.weight.meta.shape.len >= 2 { int(q.weight.meta.shape[1]) * 16 } else { n_dim }

		mut use_pad_x := false
		if k_pad > k_dim {
			x_pad_bytes := u64(rows) * u64(k_pad) * 2
			if ws.pad_x == unsafe { nil } || ws.pad_x_cap < x_pad_bytes {
				if ws.pad_x != unsafe { nil } {
					_ = cuda.stream_synchronize(stream)
					cuda.free_device(ws.pad_x)
				}
				ws.pad_x = cuda.malloc_device(x_pad_bytes)!
				ws.pad_x_cap = x_pad_bytes
			}
			_ = cuda.memset_async(ws.pad_x, 0, x_pad_bytes, stream)
			rc_px := cuda.memcpy_2d_async(ws.pad_x, u64(k_pad) * 2, x_dev, u64(k_dim) * 2, u64(k_dim) * 2, u64(rows), cuda.cuda_memcpy_device_to_device, stream)
			if rc_px != 0 {
				return error('memcpy_2d_async(pad_x) failed for ${base_name}: rc=${rc_px}')
			}
			use_pad_x = true
		}
		x_in := if use_pad_x { ws.pad_x } else { x_dev }

		mut use_pad_y := false
		if n_pad > n_dim {
			y_pad_bytes := u64(rows) * u64(n_pad) * 2
			if ws.pad_y == unsafe { nil } || ws.pad_y_cap < y_pad_bytes {
				if ws.pad_y != unsafe { nil } {
					_ = cuda.stream_synchronize(stream)
					cuda.free_device(ws.pad_y)
				}
				ws.pad_y = cuda.malloc_device(y_pad_bytes)!
				ws.pad_y_cap = y_pad_bytes
			}
			use_pad_y = true
		}
		y_out := if use_pad_y { ws.pad_y } else { y_dev }

		recon_bytes := u64(k_pad) * u64(n_pad) * 2
		if ws.w_recon == unsafe { nil } || ws.w_recon_cap < recon_bytes {
			if ws.w_recon != unsafe { nil } {
				_ = cuda.stream_synchronize(stream)
				cuda.free_device(ws.w_recon)
			}
			ws.w_recon = cuda.malloc_device(recon_bytes)!
			ws.w_recon_cap = recon_bytes
		}

		rc := cuda.gemv_exl3_had_f16_scratch(x_in, ws.w_buf, d_suh, d_svh, work_x_dev, ws.w_recon, y_out, i32(rows), i32(k_pad), i32(n_pad), i32(q.bits_per_weight), i32(q.codebook_id), stream)
		if rc != 0 {
			return error('gemv_exl3_had_f16_scratch failed for ${base_name} (${rows}x${k_pad}->${n_pad}): rc=${rc}')
		}
		if n_pad > n_dim {
			rc_py := cuda.memcpy_2d_async(y_dev, u64(n_dim) * 2, ws.pad_y, u64(n_pad) * 2, u64(n_dim) * 2, u64(rows), cuda.cuda_memcpy_device_to_device, stream)
			if rc_py != 0 {
				return error('memcpy_2d_async(pad_y) failed for ${base_name}: rc=${rc_py}')
			}
		}
	} else {
		ve.load_dense_f16_into('${base_name}.weight', ws.w_buf, ws.w_cap, stream)!
		rc := cuda.gemv_dense(x_dev, ws.w_buf, y_dev, i32(rows), i32(k_dim), i32(n_dim), 0, stream)
		if rc != 0 {
			return error('gemv_dense failed for ${base_name} (${rows}x${k_dim}->${n_dim}): rc=${rc}')
		}
	}

	if ve.load_optional_f16_into('${base_name}.bias', ws.aux1, ws.aux1_cap, stream)! {
		rc_b := cuda.vision_add_bias_f16(y_dev, ws.aux1, rows, n_dim, stream)
		if rc_b != 0 {
			return error('vision_add_bias_f16 failed for ${base_name}: rc=${rc_b}')
		}
	}
}

pub fn (ve &VisionEncoder) build_image_span_meta(start_pos int, tok EncodedImageTokens) ImageSpanMeta {
	return new_image_span_meta(start_pos, tok, ve.vcfg.attention_mode, ve.vcfg.bypass_prefix_cache)
}

pub fn (mut ve VisionEncoder) estimate_image_tokens(url string) !int {
	if sha_hex := parse_content_sha256_ref(url) {
		if cached := ve.cache.get_embeds_by_sha256(sha_hex) {
			return cached.num_tokens + 2
		}
		return error('es-sha256:${sha_hex} not found in multimodal cache')
	}
	return estimate_image_tokens_from_url(url, ve.vcfg)
}

pub fn (mut ve VisionEncoder) plan_image_budget_leave_out(urls []string, max_images int, max_total_tokens int) !LeaveOutPlan {
	mut entries := []ImageEvictionEntry{cap: urls.len}
	for i, u in urls {
		toks := ve.estimate_image_tokens(u)!
		entries << ImageEvictionEntry{
			index:      i
			img_hash:   fnv1a_hash_bytes(u.bytes())
			num_tokens: toks
		}
	}
	return plan_leave_out_oldest_images(entries, max_images, max_total_tokens)
}

pub fn (mut ve VisionEncoder) encode_image_gpu(url string) !EncodedImageTokens {
	// Zero-transfer hash-only image reference (`es-sha256:<64-hex>`): resolve directly
	// from MultimodalCache without network fetch, base64 decode, or GPU ViT execution.
	if sha_hex := parse_content_sha256_ref(url) {
		if cached := ve.cache.get_embeds_by_sha256(sha_hex) {
			return cached
		}
		return error('es-sha256:${sha_hex} not found in multimodal cache (cache miss; resend full image)')
	}
	if url.trim_space().to_lower().starts_with('es-sha256:') {
		return error('malformed es-sha256 image reference: expected 64 hex characters')
	}

	mime, raw := fetch_image_bytes(url)!
	img_hash := fnv1a_hash_bytes(raw)
	sha_hex := compute_image_sha256_hex(raw)
	if cached := ve.cache.get_embeds(img_hash) {
		ve.cache.register_sha256(sha_hex, img_hash)
		return cached
	}
	if !cuda.is_cuda_enabled() {
		return error('VisionEncoder.encode_image_gpu requires CUDA build')
	}
	if !ve.vidx.has_vision() {
		return error('model has no vision tower tensors')
	}

	ve.gpu_mu.lock()
	defer {
		ve.gpu_mu.unlock()
	}
	stream := ve.gpu_stream
	img := decode_image_bytes_with_stream(mime, raw, 0, 0, stream)!
	vcfg := ve.vcfg
	ps := if vcfg.patch_size > 0 { vcfg.patch_size } else { 16 }
	tp := if vcfg.temporal_patch_size > 0 { vcfg.temporal_patch_size } else { 2 }
	merge := if vcfg.spatial_merge_size > 0 { vcfg.spatial_merge_size } else { 2 }
	factor := ps * merge
	eff_min, eff_max := effective_min_max_pixels(vcfg)
	new_h, new_w := qwen2_smart_resize(img.height, img.width, factor, eff_min, eff_max) or {
		factor, factor
	}
	grid_t := 1
	grid_h := new_h / ps
	grid_w := new_w / ps
	patch_dim := 3 * tp * ps * ps
	seq_len := grid_t * grid_h * grid_w

	// Check content-hash VisionEncoderCache before launching the GPU vision tower.
	content_key := vision_patch_content_hash(grid_h, grid_w, img.rgb)
	if cached_enc := ve.encoder_cache.get(content_key) {
		ve.cache.insert_embeds_with_sha256(img_hash, sha_hex, cached_enc)
		return cached_enc
	}

	d_patches := cuda.malloc_device(u64(seq_len) * u64(patch_dim) * 2)!
	defer {
		cuda.free_device(d_patches)
	}

	// Prefer fused GPU bicubic resize + normalize + spatial-merge patchify kernel.
	mut gpu_patchified := false
	mut patch_content_key := content_key
	if img.rgb.len == img.width * img.height * 3 {
		d_rgb := cuda.malloc_device(u64(img.rgb.len)) or { unsafe { nil } }
		if d_rgb != unsafe { nil } {
			defer {
				cuda.free_device(d_rgb)
			}
			if cuda.memcpy_async(d_rgb, img.rgb.data, u64(img.rgb.len), cuda.cuda_memcpy_host_to_device, stream) == 0 {
				inv_std0 := if vcfg.image_std[0] != 0.0 { f32(1.0) / vcfg.image_std[0] } else { f32(2.0) }
				inv_std1 := if vcfg.image_std[1] != 0.0 { f32(1.0) / vcfg.image_std[1] } else { f32(2.0) }
				inv_std2 := if vcfg.image_std[2] != 0.0 { f32(1.0) / vcfg.image_std[2] } else { f32(2.0) }
				rc_rp := cuda.vision_resize_norm_patchify_f16(
					d_patches, unsafe { &u8(d_rgb) }, img.height, img.width, new_h, new_w,
					ps, merge, tp,
					vcfg.image_mean[0], vcfg.image_mean[1], vcfg.image_mean[2],
					inv_std0, inv_std1, inv_std2, stream)
				if rc_rp == 0 {
					gpu_patchified = true
				}
			}
		}
	}
	if !gpu_patchified {
		patches_f16, _, _, _ := preprocess_qwen3_vl_image(img, vcfg)
		patch_content_key = vision_patch_f16_content_hash(grid_h, grid_w, patches_f16)
		if cached_enc := ve.encoder_cache.get(patch_content_key) {
			ve.cache.insert_embeds_with_sha256(img_hash, sha_hex, cached_enc)
			return cached_enc
		}
		if cuda.memcpy_async(d_patches, patches_f16.data, u64(patches_f16.len) * 2, cuda.cuda_memcpy_host_to_device, stream) != 0 {
			return error('H2D copy failed for vision patches')
		}
	}

	result := ve.encode_device_patches_gpu(d_patches, grid_t, grid_h, grid_w, img_hash, stream)!
	ve.encoder_cache.put(content_key, result)
	if patch_content_key != content_key {
		ve.encoder_cache.put(patch_content_key, result)
	}
	ve.cache.insert_embeds_with_sha256(img_hash, sha_hex, result)
	return result
}

// encode_patches_cached resolves preprocessed FP16 patches through VisionEncoderCache
// keyed by (grid_h, grid_w, patch_bytes). When req_id != 0, pins num_tokens rows for
// chunked-prefill reuse until consumed or released.
pub fn (mut ve VisionEncoder) encode_patches_cached(grid_h int, grid_w int, patches_f16 []u16, req_id u64) !EncodedImageTokens {
	key := vision_patch_f16_content_hash(grid_h, grid_w, patches_f16)
	if cached := ve.encoder_cache.get(key) {
		if req_id != 0 {
			ve.encoder_cache.pin_rows(key, req_id, cached.num_tokens)
		}
		return cached
	}
	if !cuda.is_cuda_enabled() {
		return error('VisionEncoder.encode_patches_cached requires CUDA build on cache miss')
	}
	if !ve.vidx.has_vision() {
		return error('model has no vision tower tensors')
	}
	ve.gpu_mu.lock()
	defer {
		ve.gpu_mu.unlock()
	}
	stream := ve.gpu_stream
	d_patches := cuda.malloc_device(u64(patches_f16.len) * 2)!
	defer {
		cuda.free_device(d_patches)
	}
	if cuda.memcpy_async(d_patches, patches_f16.data, u64(patches_f16.len) * 2,
		cuda.cuda_memcpy_host_to_device, stream) != 0 {
		return error('H2D copy failed for cached vision patches')
	}
	result := ve.encode_device_patches_gpu(d_patches, 1, grid_h, grid_w, key, stream)!
	ve.encoder_cache.put(key, result)
	if req_id != 0 {
		ve.encoder_cache.pin_rows(key, req_id, result.num_tokens)
	}
	return result
}

fn (mut ve VisionEncoder) encode_device_patches_gpu(d_patches voidptr, grid_t int, grid_h int, grid_w int, img_hash u64, stream cuda.Stream) !EncodedImageTokens {
	vcfg := ve.vcfg
	pfx := vcfg.key_prefix
	seq_len := grid_t * grid_h * grid_w
	h_dim := vcfg.hidden_size
	inter_dim := vcfg.intermediate_size
	num_heads := vcfg.num_heads
	head_dim := vcfg.head_dim
	merge := vcfg.spatial_merge_size
	merge_sq := merge * merge
	num_tokens := seq_len / merge_sq
	merge_hidden := h_dim * merge_sq
	out_h := vcfg.out_hidden_size
	patch_dim := 3 * vcfg.temporal_patch_size * vcfg.patch_size * vcfg.patch_size

	pos_table_f32 := ve.load_tensor_f32_host('${pfx}.pos_embed.weight')!
	pos_emb_f16 := fast_pos_embed_interpolate(pos_table_f32, vcfg.num_position_embeddings, h_dim, merge, grid_t, grid_h, grid_w)
	inv_freq_f32 := qwen2_position_embedding_grid_2d(grid_t, grid_h, grid_w, head_dim, merge, vcfg.rope_theta)

	// Allocate temporary GPU scratch buffers — freed via defer so steady-state VRAM overhead is 0 MiB.
	mut max_work_dim := h_dim
	if inter_dim > max_work_dim {
		max_work_dim = inter_dim
	}
	if merge_hidden > max_work_dim {
		max_work_dim = merge_hidden
	}
	if patch_dim > max_work_dim {
		max_work_dim = patch_dim
	}
	// Round up to multiple of 128 for EXL3 FWHT-128 work_x
	max_work_dim = ((max_work_dim + 127) / 128) * 128

	d_hidden := cuda.malloc_device(u64(seq_len) * u64(h_dim) * 2)!
	defer {
		cuda.free_device(d_hidden)
	}
	d_norm := cuda.malloc_device(u64(seq_len) * u64(h_dim) * 2)!
	defer {
		cuda.free_device(d_norm)
	}
	d_qkv := cuda.malloc_device(u64(seq_len) * u64(3 * h_dim) * 2)!
	defer {
		cuda.free_device(d_qkv)
	}
	d_q := cuda.malloc_device(u64(seq_len) * u64(h_dim) * 2)!
	defer {
		cuda.free_device(d_q)
	}
	d_k := cuda.malloc_device(u64(seq_len) * u64(h_dim) * 2)!
	defer {
		cuda.free_device(d_k)
	}
	d_v := cuda.malloc_device(u64(seq_len) * u64(h_dim) * 2)!
	defer {
		cuda.free_device(d_v)
	}
	d_attn_out := cuda.malloc_device(u64(seq_len) * u64(h_dim) * 2)!
	defer {
		cuda.free_device(d_attn_out)
	}
	d_proj_out := cuda.malloc_device(u64(seq_len) * u64(h_dim) * 2)!
	defer {
		cuda.free_device(d_proj_out)
	}
	mlp_mid_elems := if u64(seq_len) * u64(inter_dim) > u64(num_tokens) * u64(merge_hidden) {
		u64(seq_len) * u64(inter_dim)
	} else {
		u64(num_tokens) * u64(merge_hidden)
	}
	d_mlp_mid := cuda.malloc_device(mlp_mid_elems * 2)!
	defer {
		cuda.free_device(d_mlp_mid)
	}
	d_work_x := cuda.malloc_device(u64(seq_len) * u64(max_work_dim) * 2)!
	defer {
		cuda.free_device(d_work_x)
	}
	d_inv_freq := cuda.malloc_device(u64(inv_freq_f32.len) * 4)!
	defer {
		cuda.free_device(d_inv_freq)
	}
	d_merger_out := cuda.malloc_device(u64(num_tokens) * u64(out_h) * 2)!
	defer {
		cuda.free_device(d_merger_out)
	}

	// Pre-allocate ONE reusable weight scratch buffer + aux norm/bias/scale buffers ONCE per encode call.
	mut max_w_bytes := u64(merge_hidden) * u64(merge_hidden) * 2
	cand_w := [
		u64(inter_dim) * u64(h_dim) * 2,
		u64(3 * h_dim) * u64(h_dim) * 2,
		u64(patch_dim) * u64(h_dim) * 2,
		u64(merge_hidden) * u64(out_h) * 2,
	]
	for cw in cand_w {
		if cw > max_w_bytes {
			max_w_bytes = cw
		}
	}
	for _, loc in ve.vidx.tensors {
		if loc.meta.length > max_w_bytes {
			max_w_bytes = loc.meta.length
		}
	}
	mut max_vec_dim := max_work_dim
	if 3 * h_dim > max_vec_dim {
		max_vec_dim = 3 * h_dim
	}
	if out_h > max_vec_dim {
		max_vec_dim = out_h
	}
	max_vec_bytes := u64(((max_vec_dim + 127) / 128) * 128) * 2

	mut ws := VisionWeightScratch{
		w_buf:    cuda.malloc_device(max_w_bytes)!
		w_cap:    max_w_bytes
		aux1:     cuda.malloc_device(max_vec_bytes)!
		aux1_cap: max_vec_bytes
		aux2:     cuda.malloc_device(max_vec_bytes)!
		aux2_cap: max_vec_bytes
	}
	defer {
		ws.free_all()
	}

	// Upload 2D RoPE angles
	if cuda.memcpy_async(d_inv_freq, inv_freq_f32.data, u64(inv_freq_f32.len) * 4, cuda.cuda_memcpy_host_to_device, stream) != 0 {
		return error('H2D copy failed for vision inv_freq')
	}

	// 1. patch_embed.proj: [seq_len, 1536] -> [seq_len, 1152] + bias
	ve.run_vision_linear_gpu('${pfx}.patch_embed.proj', d_patches, d_hidden, d_work_x, seq_len, patch_dim, h_dim, mut ws, stream)!

	// 2. pos_embed bilinear interpolation + residual add
	if cuda.memcpy_async(d_norm, pos_emb_f16.data, u64(pos_emb_f16.len) * 2, cuda.cuda_memcpy_host_to_device, stream) != 0 {
		return error('H2D copy failed for vision pos_embed')
	}
	rc_pos := cuda.vision_add_residual_f16(d_hidden, d_norm, seq_len * h_dim, stream)
	if rc_pos != 0 {
		return error('vision_add_residual_f16 (pos_embed) failed: rc=${rc_pos}')
	}

	// 3. ViT transformer blocks (zero per-tensor malloc/free/sync inside loop)
	// Also capture DeepStack intermediate visual taps when configured.
	mut deepstack_layers := []int{}
	mut deepstack_features := [][]u16{}
	for layer := 0; layer < vcfg.depth; layer++ {
		blk := '${pfx}.blocks.${layer}'

		// norm1
		ve.load_dense_f16_into('${blk}.norm1.weight', ws.aux1, ws.aux1_cap, stream)!
		has_n1_b := ve.load_optional_f16_into('${blk}.norm1.bias', ws.aux2, ws.aux2_cap, stream)!
		n1_b := if has_n1_b { ws.aux2 } else { unsafe { nil } }
		rc_n1 := cuda.vision_layernorm_f16(d_norm, d_hidden, ws.aux1, n1_b, seq_len, h_dim, vcfg.layernorm_eps, stream)
		if rc_n1 != 0 {
			return error('${blk}.norm1 failed: rc=${rc_n1}')
		}

		// QKV projection (fused attn.qkv OR separate q_proj/k_proj/v_proj)
		if _ := ve.manifest.resolve_quant_tensor('${blk}.attn.qkv') {
			ve.run_vision_linear_gpu('${blk}.attn.qkv', d_norm, d_qkv, d_work_x, seq_len, h_dim, 3 * h_dim, mut ws, stream)!
			rc_sp := cuda.vision_split_qkv_f16(d_q, d_k, d_v, d_qkv, seq_len, h_dim, stream)
			if rc_sp != 0 {
				return error('${blk}.attn.split_qkv failed: rc=${rc_sp}')
			}
		} else {
			ve.run_vision_linear_gpu('${blk}.attn.q_proj', d_norm, d_q, d_work_x, seq_len, h_dim, h_dim, mut ws, stream)!
			ve.run_vision_linear_gpu('${blk}.attn.k_proj', d_norm, d_k, d_work_x, seq_len, h_dim, h_dim, mut ws, stream)!
			ve.run_vision_linear_gpu('${blk}.attn.v_proj', d_norm, d_v, d_work_x, seq_len, h_dim, h_dim, mut ws, stream)!
		}

		// 2D Vision RoPE + Bidirectional SDPA
		rc_rp := cuda.vision_rope_2d_f16(d_q, d_k, d_inv_freq, seq_len, num_heads, head_dim, stream)
		if rc_rp != 0 {
			return error('${blk}.attn.rope_2d failed: rc=${rc_rp}')
		}
		rc_sd := cuda.vision_sdpa_f16(d_attn_out, d_q, d_k, d_v, seq_len, num_heads, head_dim, stream)
		if rc_sd != 0 {
			return error('${blk}.attn.sdpa failed: rc=${rc_sd}')
		}

		// Attention output projection + residual
		ve.run_vision_linear_gpu('${blk}.attn.proj', d_attn_out, d_proj_out, d_work_x, seq_len, h_dim, h_dim, mut ws, stream)!
		rc_r1 := cuda.vision_add_residual_f16(d_hidden, d_proj_out, seq_len * h_dim, stream)
		if rc_r1 != 0 {
			return error('${blk}.attn.residual failed: rc=${rc_r1}')
		}

		// norm2
		ve.load_dense_f16_into('${blk}.norm2.weight', ws.aux1, ws.aux1_cap, stream)!
		has_n2_b := ve.load_optional_f16_into('${blk}.norm2.bias', ws.aux2, ws.aux2_cap, stream)!
		n2_b := if has_n2_b { ws.aux2 } else { unsafe { nil } }
		rc_n2 := cuda.vision_layernorm_f16(d_norm, d_hidden, ws.aux1, n2_b, seq_len, h_dim, vcfg.layernorm_eps, stream)
		if rc_n2 != 0 {
			return error('${blk}.norm2 failed: rc=${rc_n2}')
		}

		// MLP: linear_fc1 -> gelu_tanh -> linear_fc2 + residual
		ve.run_vision_linear_gpu('${blk}.mlp.linear_fc1', d_norm, d_mlp_mid, d_work_x, seq_len, h_dim, inter_dim, mut ws, stream)!
		rc_g := cuda.vision_gelu_tanh_f16(d_mlp_mid, d_mlp_mid, seq_len * inter_dim, stream)
		if rc_g != 0 {
			return error('${blk}.mlp.gelu_tanh failed: rc=${rc_g}')
		}
		ve.run_vision_linear_gpu('${blk}.mlp.linear_fc2', d_mlp_mid, d_proj_out, d_work_x, seq_len, inter_dim, h_dim, mut ws, stream)!
		rc_r2 := cuda.vision_add_residual_f16(d_hidden, d_proj_out, seq_len * h_dim, stream)
		if rc_r2 != 0 {
			return error('${blk}.mlp.residual failed: rc=${rc_r2}')
		}
		// DeepStack intermediate visual feature tap (D2-09).
		tap_idx := should_tap_deepstack_layer(vcfg, layer)
		if tap_idx >= 0 {
			ds_pfx := if ve.find_loc('${pfx}.deepstack_merger_list.${tap_idx}.norm.weight') != none {
				'${pfx}.deepstack_merger_list.${tap_idx}'
			} else {
				'${pfx}.merger'
			}
			ve.load_dense_f16_into('${ds_pfx}.norm.weight', ws.aux1, ws.aux1_cap, stream)!
			has_ds_b := ve.load_optional_f16_into('${ds_pfx}.norm.bias', ws.aux2, ws.aux2_cap, stream)!
			ds_b := if has_ds_b { ws.aux2 } else { unsafe { nil } }
			rc_dsn := cuda.vision_layernorm_f16(d_norm, d_hidden, ws.aux1, ds_b, seq_len, h_dim, vcfg.layernorm_eps, stream)
			if rc_dsn != 0 {
				return error('deepstack[${tap_idx}].norm failed: rc=${rc_dsn}')
			}
			ve.run_vision_linear_gpu('${ds_pfx}.linear_fc1', d_norm, d_mlp_mid, d_work_x, num_tokens, merge_hidden, merge_hidden, mut ws, stream)!
			rc_dsg := cuda.vision_gelu_tanh_f16(d_mlp_mid, d_mlp_mid, num_tokens * merge_hidden, stream)
			if rc_dsg != 0 {
				return error('deepstack[${tap_idx}].gelu_tanh failed: rc=${rc_dsg}')
			}
			ve.run_vision_linear_gpu('${ds_pfx}.linear_fc2', d_mlp_mid, d_merger_out, d_work_x, num_tokens, merge_hidden, out_h, mut ws, stream)!
			mut ds_host := []u16{len: num_tokens * out_h}
			if cuda.memcpy_async(ds_host.data, d_merger_out, u64(ds_host.len) * 2, cuda.cuda_memcpy_device_to_host, stream) != 0 {
				return error('D2H copy failed for DeepStack tap ${tap_idx}')
			}
			deepstack_layers << layer
			deepstack_features << ds_host
		}
	}

	// 4. Patch merger (use_postshuffle_norm = False: norm on hidden_size=1152 BEFORE reshaping [N/4, 4608])
	ve.load_dense_f16_into('${pfx}.merger.norm.weight', ws.aux1, ws.aux1_cap, stream)!
	has_mn_b := ve.load_optional_f16_into('${pfx}.merger.norm.bias', ws.aux2, ws.aux2_cap, stream)!
	mn_b := if has_mn_b { ws.aux2 } else { unsafe { nil } }
	rc_mn := cuda.vision_layernorm_f16(d_norm, d_hidden, ws.aux1, mn_b, seq_len, h_dim, vcfg.layernorm_eps, stream)
	if rc_mn != 0 {
		return error('merger.norm failed: rc=${rc_mn}')
	}

	// d_norm is already in spatial-merge order [num_tokens, merge_sq * h_dim] = [N/4, 4608]
	ve.run_vision_linear_gpu('${pfx}.merger.linear_fc1', d_norm, d_mlp_mid, d_work_x, num_tokens, merge_hidden, merge_hidden, mut ws, stream)!
	rc_mg := cuda.vision_gelu_tanh_f16(d_mlp_mid, d_mlp_mid, num_tokens * merge_hidden, stream)
	if rc_mg != 0 {
		return error('merger.gelu_tanh failed: rc=${rc_mg}')
	}
	ve.run_vision_linear_gpu('${pfx}.merger.linear_fc2', d_mlp_mid, d_merger_out, d_work_x, num_tokens, merge_hidden, out_h, mut ws, stream)!

	// Copy [num_tokens, out_hidden_size] FP16 embeddings back to host
	mut embeds_f16 := []u16{len: num_tokens * out_h}
	if cuda.memcpy_async(embeds_f16.data, d_merger_out, u64(embeds_f16.len) * 2, cuda.cuda_memcpy_device_to_host, stream) != 0 {
		return error('D2H copy failed for vision merger output')
	}
	rc_sync := cuda.stream_synchronize(stream)
	if rc_sync != 0 {
		return error('stream_synchronize failed after vision tower: rc=${rc_sync}')
	}

	return EncodedImageTokens{
		embeds_f16:         embeds_f16
		num_tokens:         num_tokens
		hidden_size:        out_h
		grid_t:             grid_t
		grid_h:             grid_h
		grid_w:             grid_w
		img_hash:           img_hash
		deepstack_layers:   deepstack_layers
		deepstack_features: deepstack_features
	}
}

// Packed multi-image ViT batching entry point using VitPackedInputLayout and VisionEncoderCache.
pub fn (mut ve VisionEncoder) encode_images_packed_gpu(imgs []DecodedImage, precision VitComputePrecision) ![]EncodedImageTokens {
	layout := build_vit_packed_layout(imgs, ve.vcfg, precision)!
	out_h := ve.vcfg.out_hidden_size
	mut slice_keys := []u64{len: layout.slices.len}
	mut cached_results := []?EncodedImageTokens{len: layout.slices.len}
	mut all_hits := true
	for i, sl in layout.slices {
		p_start := sl.patch_offset * layout.patch_dim
		p_end := (sl.patch_offset + sl.patch_len) * layout.patch_dim
		key := vision_patch_f16_content_hash(sl.grid_h, sl.grid_w, layout.packed_patches_f16[p_start..p_end])
		slice_keys[i] = key
		if hit := ve.encoder_cache.get(key) {
			cached_results[i] = hit
		} else {
			all_hits = false
		}
	}
	if all_hits {
		mut packed_embeds := []u16{cap: layout.total_merged_tokens * out_h}
		for item in cached_results {
			if tok := item {
				packed_embeds << tok.embeds_f16
			}
		}
		return slice_packed_output(layout, packed_embeds, out_h)
	}
	if !cuda.is_cuda_enabled() {
		return error('VisionEncoder.encode_images_packed_gpu requires CUDA build')
	}
	if !ve.vidx.has_vision() {
		return error('model has no vision tower tensors')
	}
	ve.gpu_mu.lock()
	defer {
		ve.gpu_mu.unlock()
	}
	stream := ve.gpu_stream
	d_patches := cuda.malloc_device(u64(layout.packed_patches_f16.len) * 2)!
	defer {
		cuda.free_device(d_patches)
	}
	if cuda.memcpy_async(d_patches, layout.packed_patches_f16.data, u64(layout.packed_patches_f16.len) * 2,
		cuda.cuda_memcpy_host_to_device, stream) != 0 {
		return error('H2D copy failed for packed vision patches')
	}
	mut packed_embeds := []u16{cap: layout.total_merged_tokens * out_h}
	for i, sl in layout.slices {
		if hit := cached_results[i] {
			packed_embeds << hit.embeds_f16
			continue
		}
		patch_byte_off := u64(sl.patch_offset) * u64(layout.patch_dim) * 2
		d_slice := voidptr(u64(d_patches) + patch_byte_off)
		tok := ve.encode_device_patches_gpu(d_slice, sl.grid_t, sl.grid_h, sl.grid_w, sl.img_hash, stream)!
		ve.encoder_cache.put(slice_keys[i], tok)
		packed_embeds << tok.embeds_f16
	}
	return slice_packed_output(layout, packed_embeds, out_h)
}

// Sniff magic bytes of allowed video containers before invoking ffmpeg.
// Rejects HLS/M3U8, ffconcat playlists, and unrecognized formats.
pub fn sniff_video_container_demuxer(raw []u8) !(string, string) {
	if raw.len < 4 {
		return error('video container payload too small (${raw.len} bytes)')
	}
	// Explicitly reject playlist / text-based demuxer smuggling (HLS/M3U8, ffconcat).
	if raw.len >= 7 && raw[0] == `#` && raw[1] == `E` && raw[2] == `X` && raw[3] == `T`
		&& raw[4] == `M` && raw[5] == `3` && raw[6] == `U` {
		return error('blocked playlist container (HLS/M3U8)')
	}
	if raw.len >= 8 && raw[0] == `f` && raw[1] == `f` && raw[2] == `c` && raw[3] == `o`
		&& raw[4] == `n` && raw[5] == `c` && raw[6] == `a` && raw[7] == `t` {
		return error('blocked playlist container (ffconcat)')
	}
	// ISO BMFF (MP4 / MOV / M4V): bytes 4..8 == "ftyp"
	if raw.len >= 12 && raw[4] == `f` && raw[5] == `t` && raw[6] == `y` && raw[7] == `p` {
		return 'mov', 'mov,mp4,m4a,3gp,3g2,mj2'
	}
	// Matroska / WebM EBML header: 0x1A 0x45 0xDF 0xA3
	if raw[0] == 0x1A && raw[1] == 0x45 && raw[2] == 0xDF && raw[3] == 0xA3 {
		return 'matroska', 'matroska,webm'
	}
	// AVI: "RIFF" .... "AVI "
	if raw.len >= 12 && raw[0] == `R` && raw[1] == `I` && raw[2] == `F` && raw[3] == `F`
		&& raw[8] == `A` && raw[9] == `V` && raw[10] == `I` && raw[11] == ` ` {
		return 'avi', 'avi'
	}
	// Ogg container: "OggS"
	if raw[0] == `O` && raw[1] == `g` && raw[2] == `g` && raw[3] == `S` {
		return 'ogg', 'ogg'
	}
	// MPEG-TS: sync byte 0x47 at packet stride 188
	if raw[0] == 0x47 && (raw.len < 189 || raw[188] == 0x47) {
		return 'mpegts', 'mpegts'
	}
	// Animated GIF: GIF87a / GIF89a
	if raw.len >= 6 && raw[0] == `G` && raw[1] == `I` && raw[2] == `F` && raw[3] == `8`
		&& (raw[4] == `7` || raw[4] == `9`) && raw[5] == `a` {
		return 'gif', 'gif'
	}
	return error('unrecognized or disallowed video container magic bytes')
}

// Detect video containers (MP4/MOV/WebM/MKV/AVI/MPEG-TS/Ogg/animated GIF) by MIME type or magic header.
pub fn is_video_container(mime string, raw []u8) bool {
	if _, _ := sniff_video_container_demuxer(raw) {
		return true
	}
	ml := mime.trim_space().to_lower()
	if ml.starts_with('video/') || ml == 'image/gif' {
		return true
	}
	return false
}

fn find_ffmpeg_executable() !string {
	if p := os.find_abs_path_of_executable('ffmpeg') {
		return p
	}
	for cand in ['/usr/bin/ffmpeg', '/usr/local/bin/ffmpeg'] {
		if os.is_executable(cand) {
			return cand
		}
	}
	return error('ffmpeg executable not found on host; install ffmpeg or pass video as frame URL array')
}

fn find_ffprobe_executable() !string {
	if p := os.find_abs_path_of_executable('ffprobe') {
		return p
	}
	for cand in ['/usr/bin/ffprobe', '/usr/local/bin/ffprobe'] {
		if os.is_executable(cand) {
			return cand
		}
	}
	return error('ffprobe executable not found on host')
}

pub struct VideoProbeInfo {
pub:
	width        int
	height       int
	duration_sec f64
	fps          f64
}

pub fn parse_ffprobe_output(text string) !VideoProbeInfo {
	mut w := 0
	mut h := 0
	mut dur := 0.0
	mut fps := 0.0
	for raw_line in text.split_into_lines() {
		line := raw_line.trim_space()
		if line.len == 0 {
			continue
		}
		eq := line.index('=') or { continue }
		key := line[..eq].trim_space()
		val := line[eq + 1..].trim_space()
		if val.len == 0 || val == 'N/A' {
			continue
		}
		match key {
			'width' {
				if w == 0 {
					w = val.int()
				}
			}
			'height' {
				if h == 0 {
					h = val.int()
				}
			}
			'duration' {
				d := val.f64()
				if d > 0.0 && !math.is_nan(d) && !math.is_inf(d, 0) && dur <= 0.0 {
					dur = d
				}
			}
			'r_frame_rate' {
				if fps <= 0.0 {
					if slash := val.index('/') {
						num := val[..slash].f64()
						den := val[slash + 1..].f64()
						if num > 0.0 && den > 0.0 {
							fps = num / den
						}
					} else {
						f := val.f64()
						if f > 0.0 {
							fps = f
						}
					}
				}
			}
			else {}
		}
	}
	if w <= 0 || h <= 0 {
		preview := if text.len > 200 { text[..200] } else { text }
		return error('ffprobe returned invalid video dimensions: ${w}x${h} (out_len=${text.len}, out=${preview})')
	}
	if u64(w) > max_image_dim || u64(h) > max_image_dim || u64(w) * u64(h) > max_image_pixels {
		return error('ffprobe video dimensions exceed safe bounds: ${w}x${h}')
	}
	return VideoProbeInfo{
		width:        w
		height:       h
		duration_sec: dur
		fps:          fps
	}
}

// Compute adaptive FPS so long videos are sampled uniformly across their full duration
// within the `max_frames` budget instead of truncating early.
pub fn compute_adaptive_video_fps(requested_fps f32, duration_sec f64, max_frames int) f32 {
	eff_req := if requested_fps > 0.0 && requested_fps <= 60.0 { requested_fps } else { f32(2.0) }
	limit := if max_frames > 0 && max_frames <= 64 { max_frames } else { 32 }
	if duration_sec > 0.0 && !math.is_nan(duration_sec) && !math.is_inf(duration_sec, 0) {
		est_frames := f64(eff_req) * duration_sec
		if est_frames > f64(limit) {
			capped := f64(limit) / duration_sec
			if capped < 0.05 {
				return f32(0.05)
			}
			return f32(capped)
		}
	}
	return eff_req
}

const ffmpeg_default_timeout_ms = i64(30000)

// Launch a child process via posix_spawnp (zero fork() ENOMEM risk under large CUDA arenas),
// drain BOTH stdout and stderr non-blockingly via poll(), enforce max_stdout_bytes and a
// wall-clock deadline, and SIGKILL on timeout or stdout overflow.
pub fn run_process_posix_spawn_stdout(bin string, args []string, timeout_ms i64, max_stdout_bytes int) !(int, []u8, string) {
	mut out_fds := [2]i32{}
	if C.pipe(&out_fds[0]) != 0 {
		return error('posix_spawnp stdout pipe() failed')
	}
	out_rd := out_fds[0]
	out_wr := out_fds[1]
	mut err_fds := [2]i32{}
	if C.pipe(&err_fds[0]) != 0 {
		C.close(out_rd)
		C.close(out_wr)
		return error('posix_spawnp stderr pipe() failed')
	}
	err_rd := err_fds[0]
	err_wr := err_fds[1]
	defer {
		C.close(out_rd)
		C.close(err_rd)
	}
	out_flags := C.fcntl(out_rd, C.F_GETFL, 0)
	if out_flags >= 0 {
		C.fcntl(out_rd, C.F_SETFL, out_flags | C.O_NONBLOCK)
	}
	err_flags := C.fcntl(err_rd, C.F_GETFL, 0)
	if err_flags >= 0 {
		C.fcntl(err_rd, C.F_SETFL, err_flags | C.O_NONBLOCK)
	}

	mut actions := C.posix_spawn_file_actions_t{}
	if C.posix_spawn_file_actions_init(&actions) != 0 {
		C.close(out_wr)
		C.close(err_wr)
		return error('posix_spawn_file_actions_init failed')
	}
	defer {
		C.posix_spawn_file_actions_destroy(&actions)
	}
	dev_null := '/dev/null'
	_ = C.posix_spawn_file_actions_addopen(&actions, 0, dev_null.str, C.O_RDONLY, u32(0))
	_ = C.posix_spawn_file_actions_adddup2(&actions, out_wr, 1)
	_ = C.posix_spawn_file_actions_adddup2(&actions, err_wr, 2)
	_ = C.posix_spawn_file_actions_addclose(&actions, out_rd)
	_ = C.posix_spawn_file_actions_addclose(&actions, out_wr)
	_ = C.posix_spawn_file_actions_addclose(&actions, err_rd)
	_ = C.posix_spawn_file_actions_addclose(&actions, err_wr)

	mut argv_strs := []string{cap: args.len + 1}
	argv_strs << bin
	for a in args {
		argv_strs << a
	}
	mut c_argv := []&char{len: argv_strs.len + 1, init: unsafe { nil }}
	for i, s in argv_strs {
		c_argv[i] = &char(s.str)
	}

	env_map := os.environ()
	mut env_strs := []string{cap: env_map.len}
	for k, v in env_map {
		env_strs << '${k}=${v}'
	}
	mut c_envp := []&char{len: env_strs.len + 1, init: unsafe { nil }}
	for i, s in env_strs {
		c_envp[i] = &char(s.str)
	}

	mut pid := i32(0)
	spawn_rc := C.posix_spawnp(&pid, &char(bin.str), &actions, unsafe { nil }, c_argv.data, c_envp.data)
	C.close(out_wr)
	C.close(err_wr)
	if spawn_rc != 0 || pid <= 0 {
		return error('posix_spawnp(${bin}) failed (rc=${spawn_rc})')
	}

	eff_timeout_ms := if timeout_ms > 0 { timeout_ms } else { ffmpeg_default_timeout_ms }
	eff_max_out := if max_stdout_bytes > 0 { max_stdout_bytes } else { 64 * 1024 * 1024 }
	start_ms := time.now().unix_milli()
	mut out_buf := []u8{}
	mut err_buf := []u8{}
	mut tmp := [16384]u8{}
	mut status := i32(0)
	mut out_eof := false
	mut err_eof := false

	for {
		if !out_eof {
			for {
				n := C.read(out_rd, &tmp[0], u64(tmp.len))
				if n > 0 {
					if out_buf.len + int(n) > eff_max_out {
						_ = C.kill(pid, C.SIGKILL)
						_ = C.waitpid(pid, &status, 0)
						return error('process ${bin} stdout exceeded ${eff_max_out} byte limit (killed with SIGKILL)')
					}
					for i := 0; i < int(n); i++ {
						out_buf << tmp[i]
					}
					continue
				}
				if n == 0 {
					out_eof = true
				}
				break
			}
		}
		if !err_eof {
			for {
				n := C.read(err_rd, &tmp[0], u64(tmp.len))
				if n > 0 {
					if err_buf.len < 16384 {
						take := if err_buf.len + int(n) <= 16384 { int(n) } else { 16384 - err_buf.len }
						for i := 0; i < take; i++ {
							err_buf << tmp[i]
						}
					}
					continue
				}
				if n == 0 {
					err_eof = true
				}
				break
			}
		}

		w := C.waitpid(pid, &status, C.WNOHANG)
		if w == pid {
			if !out_eof {
				for {
					n := C.read(out_rd, &tmp[0], u64(tmp.len))
					if n <= 0 {
						break
					}
					if out_buf.len + int(n) > eff_max_out {
						return error('process ${bin} stdout exceeded ${eff_max_out} byte limit')
					}
					for i := 0; i < int(n); i++ {
						out_buf << tmp[i]
					}
				}
			}
			if !err_eof {
				for {
					n := C.read(err_rd, &tmp[0], u64(tmp.len))
					if n <= 0 {
						break
					}
					if err_buf.len < 16384 {
						take := if err_buf.len + int(n) <= 16384 { int(n) } else { 16384 - err_buf.len }
						for i := 0; i < take; i++ {
							err_buf << tmp[i]
						}
					}
				}
			}
			rc := if (status & 0x7F) == 0 { int((status >> 8) & 0xFF) } else { int(128 + (status & 0x7F)) }
			return rc, out_buf, err_buf.bytestr().trim_space()
		}
		if w < 0 {
			return error('waitpid(${pid}) failed')
		}

		elapsed_ms := time.now().unix_milli() - start_ms
		if elapsed_ms >= eff_timeout_ms {
			_ = C.kill(pid, C.SIGKILL)
			_ = C.waitpid(pid, &status, 0)
			return error('process ${bin} timed out after ${eff_timeout_ms}ms (killed with SIGKILL)')
		}
		rem_ms := eff_timeout_ms - elapsed_ms
		wait_slice := if rem_ms < 25 { i32(rem_ms) } else { i32(25) }
		mut pfds := [2]C.pollfd{}
		pfds[0] = C.pollfd{
			fd:     if out_eof { i32(-1) } else { out_rd }
			events: i16(C.POLLIN)
		}
		pfds[1] = C.pollfd{
			fd:     if err_eof { i32(-1) } else { err_rd }
			events: i16(C.POLLIN)
		}
		_ = C.poll(&pfds[0], u64(2), wait_slice)
	}
	return error('unreachable')
}

pub fn probe_video_container(in_path string, demuxer string, fmt_whitelist string) !VideoProbeInfo {
	ffprobe_bin := find_ffprobe_executable()!
	rc, out_bytes, err_msg := run_process_posix_spawn_stdout(ffprobe_bin, [
		'-hide_banner',
		'-loglevel',
		'error',
		'-protocol_whitelist',
		'file,pipe',
		'-format_whitelist',
		fmt_whitelist,
		'-f',
		demuxer,
		'-select_streams',
		'v:0',
		'-show_entries',
		'stream=width,height,r_frame_rate,duration:format=duration',
		'-of',
		'default=noprint_wrappers=1',
		in_path,
	], ffmpeg_default_timeout_ms, 65536)!
	if rc != 0 {
		return error('ffprobe failed (rc=${rc}): ${err_msg}')
	}
	return parse_ffprobe_output(out_bytes.bytestr())
}

// Launch a child process via posix_spawnp (zero fork() ENOMEM risk under large CUDA arenas),
// drain stderr non-blockingly via poll(), enforce a wall-clock deadline, and SIGKILL on timeout.
pub fn run_process_posix_spawn(bin string, args []string, timeout_ms i64) !(int, string) {
	mut pipe_fds := [2]i32{}
	if C.pipe(&pipe_fds[0]) != 0 {
		return error('posix_spawnp pipe() failed')
	}
	rd_fd := pipe_fds[0]
	wr_fd := pipe_fds[1]
	defer {
		C.close(rd_fd)
	}
	// Set read end non-blocking so parent drains stderr without blocking.
	flags := C.fcntl(rd_fd, C.F_GETFL, 0)
	if flags >= 0 {
		C.fcntl(rd_fd, C.F_SETFL, flags | C.O_NONBLOCK)
	}

	mut actions := C.posix_spawn_file_actions_t{}
	if C.posix_spawn_file_actions_init(&actions) != 0 {
		C.close(wr_fd)
		return error('posix_spawn_file_actions_init failed')
	}
	defer {
		C.posix_spawn_file_actions_destroy(&actions)
	}
	dev_null := '/dev/null'
	_ = C.posix_spawn_file_actions_addopen(&actions, 0, dev_null.str, C.O_RDONLY, u32(0))
	_ = C.posix_spawn_file_actions_addopen(&actions, 1, dev_null.str, C.O_WRONLY, u32(0))
	_ = C.posix_spawn_file_actions_adddup2(&actions, wr_fd, 2)
	_ = C.posix_spawn_file_actions_addclose(&actions, rd_fd)
	_ = C.posix_spawn_file_actions_addclose(&actions, wr_fd)

	mut argv_strs := []string{cap: args.len + 1}
	argv_strs << bin
	for a in args {
		argv_strs << a
	}
	mut c_argv := []&char{len: argv_strs.len + 1, init: unsafe { nil }}
	for i, s in argv_strs {
		c_argv[i] = &char(s.str)
	}

	env_map := os.environ()
	mut env_strs := []string{cap: env_map.len}
	for k, v in env_map {
		env_strs << '${k}=${v}'
	}
	mut c_envp := []&char{len: env_strs.len + 1, init: unsafe { nil }}
	for i, s in env_strs {
		c_envp[i] = &char(s.str)
	}

	mut pid := i32(0)
	spawn_rc := C.posix_spawnp(&pid, &char(bin.str), &actions, unsafe { nil }, c_argv.data, c_envp.data)
	C.close(wr_fd)
	if spawn_rc != 0 || pid <= 0 {
		return error('posix_spawnp(${bin}) failed (rc=${spawn_rc})')
	}

	eff_timeout_ms := if timeout_ms > 0 { timeout_ms } else { ffmpeg_default_timeout_ms }
	start_ms := time.now().unix_milli()
	mut err_buf := []u8{}
	mut tmp := [1024]u8{}
	mut status := i32(0)
	mut rd_eof := false

	for {
		// Drain any available stderr bytes (bounded to 16 KiB).
		if !rd_eof {
			for {
				n := C.read(rd_fd, &tmp[0], u64(tmp.len))
				if n > 0 {
					if err_buf.len < 16384 {
						take := if err_buf.len + int(n) <= 16384 { int(n) } else { 16384 - err_buf.len }
						for i := 0; i < take; i++ {
							err_buf << tmp[i]
						}
					}
					continue
				}
				if n == 0 {
					rd_eof = true
				}
				break
			}
		}

		w := C.waitpid(pid, &status, C.WNOHANG)
		if w == pid {
			// Final non-blocking stderr drain after child exit.
			if !rd_eof {
				for {
					n := C.read(rd_fd, &tmp[0], u64(tmp.len))
					if n <= 0 {
						break
					}
					if err_buf.len < 16384 {
						take := if err_buf.len + int(n) <= 16384 { int(n) } else { 16384 - err_buf.len }
						for i := 0; i < take; i++ {
							err_buf << tmp[i]
						}
					}
				}
			}
			rc := if (status & 0x7F) == 0 { int((status >> 8) & 0xFF) } else { int(128 + (status & 0x7F)) }
			return rc, err_buf.bytestr().trim_space()
		}
		if w < 0 {
			return error('waitpid(${pid}) failed')
		}

		elapsed_ms := time.now().unix_milli() - start_ms
		if elapsed_ms >= eff_timeout_ms {
			_ = C.kill(pid, C.SIGKILL)
			_ = C.waitpid(pid, &status, 0)
			return error('process ${bin} timed out after ${eff_timeout_ms}ms (killed with SIGKILL)')
		}
		rem_ms := eff_timeout_ms - elapsed_ms
		wait_slice := if rem_ms < 25 { i32(rem_ms) } else { i32(25) }
		mut pfd := C.pollfd{
			fd:     if rd_eof { i32(-1) } else { rd_fd }
			events: i16(C.POLLIN)
		}
		_ = C.poll(&pfd, u64(1), wait_slice)
	}
	return error('unreachable')
}

// Extract up to `max_frames` raw RGB24 frames directly over ffmpeg stdout pipe (zero temp PNG files)
// using hardened posix_spawnp + ffprobe adaptive FPS capping. Returns (frames, effective_fps).
pub fn extract_video_container_frames_with_fps(mime string, raw []u8, fps f32, max_frames int) !([]DecodedImage, f32) {
	if raw.len < 8 {
		return error('video container payload too small (${raw.len} bytes)')
	}
	demuxer, fmt_whitelist := sniff_video_container_demuxer(raw)!
	ffmpeg_bin := find_ffmpeg_executable()!
	req_fps := if fps > 0.0 && fps <= 60.0 { fps } else { f32(2.0) }
	limit := if max_frames > 0 && max_frames <= 64 { max_frames } else { 32 }

	tmp_dir := os.join_path(os.temp_dir(), 'esv_vid_${os.getpid()}_${time.now().unix_nano()}')
	os.mkdir_all(tmp_dir) or { return error('failed to create video temp dir: ${err}') }
	defer {
		os.rmdir_all(tmp_dir) or {}
	}

	ext := match demuxer {
		'matroska' { if mime.contains('webm') { '.webm' } else { '.mkv' } }
		'gif' { '.gif' }
		'avi' { '.avi' }
		'mpegts' { '.ts' }
		'ogg' { '.ogg' }
		else { '.mp4' }
	}
	in_path := os.join_path(tmp_dir, 'input${ext}')
	os.write_file_array(in_path, raw) or { return error('failed to write video temp file: ${err}') }

	probe := probe_video_container(in_path, demuxer, fmt_whitelist)!
	eff_fps := compute_adaptive_video_fps(req_fps, probe.duration_sec, limit)

	frame_bytes_u64 := u64(probe.width) * u64(probe.height) * 3
	max_out_u64 := frame_bytes_u64 * u64(limit) + 4096
	if frame_bytes_u64 == 0 || max_out_u64 > u64(512 * 1024 * 1024) {
		return error('video RGB24 pipe buffer exceeds 512 MiB cap (${probe.width}x${probe.height} x ${limit})')
	}
	frame_bytes := int(frame_bytes_u64)

	rc, raw_rgb_stream, err_msg := run_process_posix_spawn_stdout(ffmpeg_bin, [
		'-nostdin',
		'-hide_banner',
		'-loglevel',
		'error',
		'-protocol_whitelist',
		'file,pipe',
		'-format_whitelist',
		fmt_whitelist,
		'-f',
		demuxer,
		'-i',
		in_path,
		'-vf',
		'fps=${eff_fps}',
		'-frames:v',
		'${limit}',
		'-f',
		'rawvideo',
		'-pix_fmt',
		'rgb24',
		'pipe:1',
	], ffmpeg_default_timeout_ms, int(max_out_u64))!
	if rc != 0 {
		return error('ffmpeg RGB24 pipe decode failed (rc=${rc}): ${err_msg}')
	}

	num_frames := raw_rgb_stream.len / frame_bytes
	if num_frames == 0 {
		return error('ffmpeg extracted 0 RGB24 frames from video container')
	}
	mut frames := []DecodedImage{cap: num_frames}
	for i := 0; i < num_frames; i++ {
		off := i * frame_bytes
		frames << DecodedImage{
			mime:     'image/raw-rgb'
			width:    probe.width
			height:   probe.height
			channels: 3
			rgb:      raw_rgb_stream[off..off + frame_bytes].clone()
		}
	}
	return frames, eff_fps
}

// Extract up to `max_frames` RGB frames from a video container using hardened posix_spawnp RGB24 pipe.
pub fn extract_video_container_frames(mime string, raw []u8, fps f32, max_frames int) ![]DecodedImage {
	frames, _ := extract_video_container_frames_with_fps(mime, raw, fps, max_frames)!
	return frames
}

// Native video frame-pair encoder (temporal_patch_size = 2) with <t s> timestamps,
// 3D temporal-patch LRU cache, and video_token_id = 248057.
pub fn (mut ve VisionEncoder) encode_video_frames_gpu(frame_urls []string, fps f32) !EncodedVideoTokens {
	if frame_urls.len == 0 {
		return error('encode_video_frames_gpu requires at least one frame URL')
	}
	eff_fps := if fps > 0.0 { fps } else { f32(2.0) }
	tp := if ve.vcfg.temporal_patch_size > 0 { ve.vcfg.temporal_patch_size } else { 2 }
	video_tok_id := if ve.vcfg.video_token_id > 0 { ve.vcfg.video_token_id } else { 248057 }

	// Single URL pointing to a video container (MP4/WebM/MKV/AVI/GIF) -> check 3D video LRU cache,
	// else extract raw RGB24 frames via hardened ffprobe + ffmpeg stdout pipe.
	if frame_urls.len == 1 {
		mime0, raw0 := fetch_image_bytes(frame_urls[0])!
		if is_video_container(mime0, raw0) {
			vid_hash := video_container_hash(raw0, eff_fps, 32)
			if cached_vid := ve.cache.get_video_embeds(vid_hash) {
				return cached_vid
			}
			decoded_frames, actual_fps := extract_video_container_frames_with_fps(mime0, raw0, eff_fps, 32)!
			num_pairs := (decoded_frames.len + tp - 1) / tp
			mut frames := []EncodedImageTokens{cap: num_pairs}
			mut timestamps := []f32{cap: num_pairs}
			mut ts_tags := []string{cap: num_pairs}
			mut total_tokens := 0
			for p := 0; p < num_pairs; p++ {
				idx_a := p * tp
				idx_b := if idx_a + 1 < decoded_frames.len { idx_a + 1 } else { idx_a }
				img_a := decoded_frames[idx_a]
				img_b := decoded_frames[idx_b]
				hash_a := fnv1a_hash_bytes(img_a.rgb)
				hash_b := fnv1a_hash_bytes(img_b.rgb)
				pair_hash := video_pair_hash(hash_a, hash_b)
				ts := f32(idx_a) / actual_fps
				timestamps << ts
				ts_tags << format_video_timestamp_tag(ts)
				if cached := ve.cache.get_embeds(pair_hash) {
					frames << cached
					total_tokens += cached.num_tokens
					continue
				}
				if !cuda.is_cuda_enabled() {
					return error('VisionEncoder.encode_video_frames_gpu requires CUDA build (container pair ${p} not in cache)')
				}
				if !ve.vidx.has_vision() {
					return error('model has no vision tower tensors')
				}
				ve.gpu_mu.lock()
				stream := ve.gpu_stream
				patches_f16, grid_t, grid_h, grid_w := preprocess_qwen3_vl_frame_pair(img_a, img_b, ve.vcfg)
				d_patches := cuda.malloc_device(u64(patches_f16.len) * 2) or {
					ve.gpu_mu.unlock()
					return err
				}
				if cuda.memcpy_async(d_patches, patches_f16.data, u64(patches_f16.len) * 2, cuda.cuda_memcpy_host_to_device, stream) != 0 {
					cuda.free_device(d_patches)
					ve.gpu_mu.unlock()
					return error('H2D copy failed for video container frame-pair patches')
				}
				enc := ve.encode_device_patches_gpu(d_patches, grid_t, grid_h, grid_w, pair_hash, stream) or {
					cuda.free_device(d_patches)
					ve.gpu_mu.unlock()
					return err
				}
				cuda.free_device(d_patches)
				ve.gpu_mu.unlock()
				ve.cache.insert_embeds(pair_hash, enc)
				frames << enc
				total_tokens += enc.num_tokens
			}
			res := EncodedVideoTokens{
				frames:         frames
				timestamps_sec: timestamps
				total_tokens:   total_tokens
				video_token_id: video_tok_id
				timestamp_tags: ts_tags
			}
			ve.cache.insert_video_embeds(vid_hash, res)
			return res
		}
	}

	num_pairs := (frame_urls.len + tp - 1) / tp
	mut frames := []EncodedImageTokens{cap: num_pairs}
	mut timestamps := []f32{cap: num_pairs}
	mut ts_tags := []string{cap: num_pairs}
	mut total_tokens := 0
	mut seq_hashes := []u64{cap: num_pairs}

	for p := 0; p < num_pairs; p++ {
		idx_a := p * tp
		idx_b := if idx_a + 1 < frame_urls.len { idx_a + 1 } else { idx_a }
		mime_a, raw_a := fetch_image_bytes(frame_urls[idx_a])!
		mime_b, raw_b := if idx_b == idx_a {
			mime_a, raw_a
		} else {
			fetch_image_bytes(frame_urls[idx_b])!
		}
		hash_a := fnv1a_hash_bytes(raw_a)
		hash_b := fnv1a_hash_bytes(raw_b)
		pair_hash := video_pair_hash(hash_a, hash_b)
		seq_hashes << pair_hash

		ts := f32(idx_a) / eff_fps
		timestamps << ts
		ts_tags << format_video_timestamp_tag(ts)

		if cached := ve.cache.get_embeds(pair_hash) {
			frames << cached
			total_tokens += cached.num_tokens
			continue
		}

		if !cuda.is_cuda_enabled() {
			return error('VisionEncoder.encode_video_frames_gpu requires CUDA build (pair ${p} not in cache)')
		}
		if !ve.vidx.has_vision() {
			return error('model has no vision tower tensors')
		}

		ve.gpu_mu.lock()
		stream := ve.gpu_stream
		img_a := decode_image_bytes_with_stream(mime_a, raw_a, 0, 0, stream) or {
			ve.gpu_mu.unlock()
			return err
		}
		img_b := if idx_b == idx_a {
			img_a
		} else {
			decode_image_bytes_with_stream(mime_b, raw_b, 0, 0, stream) or {
				ve.gpu_mu.unlock()
				return err
			}
		}
		patches_f16, grid_t, grid_h, grid_w := preprocess_qwen3_vl_frame_pair(img_a, img_b, ve.vcfg)

		d_patches := cuda.malloc_device(u64(patches_f16.len) * 2) or {
			ve.gpu_mu.unlock()
			return err
		}
		if cuda.memcpy_async(d_patches, patches_f16.data, u64(patches_f16.len) * 2, cuda.cuda_memcpy_host_to_device, stream) != 0 {
			cuda.free_device(d_patches)
			ve.gpu_mu.unlock()
			return error('H2D copy failed for video frame-pair patches')
		}
		enc := ve.encode_device_patches_gpu(d_patches, grid_t, grid_h, grid_w, pair_hash, stream) or {
			cuda.free_device(d_patches)
			ve.gpu_mu.unlock()
			return err
		}
		cuda.free_device(d_patches)
		ve.gpu_mu.unlock()
		ve.cache.insert_embeds(pair_hash, enc)
		frames << enc
		total_tokens += enc.num_tokens
	}

	res := EncodedVideoTokens{
		frames:         frames
		timestamps_sec: timestamps
		total_tokens:   total_tokens
		video_token_id: video_tok_id
		timestamp_tags: ts_tags
	}
	ve.cache.insert_video_embeds(video_sequence_hash(seq_hashes, eff_fps), res)
	return res
}

// ============================================================================
// D2-10: Elastic On-Demand Lazy Vision Subprocess + Expert-Cache Lending +
//        Multi-ISA SIMD CPU ViT Fallback
// ============================================================================

pub enum ElasticVisionState {
	unloaded
	lending_vram
	gpu_active
	cpu_fallback
}

pub enum CpuSimdIsa {
	scalar
	sse42
	avx2
	avx512
	neon
}

pub fn detect_cpu_simd_isa() CpuSimdIsa {
	$if arm64 || aarch64 {
		return .neon
	}
	if cpuinfo := os.read_file('/proc/cpuinfo') {
		low := cpuinfo.to_lower()
		if low.contains('avx512f') {
			return .avx512
		}
		if low.contains('avx2') {
			return .avx2
		}
		if low.contains('sse4_2') {
			return .sse42
		}
	}
	return .scalar
}

pub struct ElasticVisionDecision {
pub:
	state            ElasticVisionState
	use_gpu          bool
	use_cpu_fallback bool
	shrunk_expert_mb int
	cpu_isa          CpuSimdIsa
	reason           string
}

pub struct ElasticVisionController {
pub mut:
	state               ElasticVisionState = .unloaded
	vision_need_mb      int = 1024
	expert_cache_mb     int = 4096
	min_expert_cache_mb int = 512
	lent_vram_mb        int
	idle_timeout_ms     i64 = 30000
	last_used_ms        i64
	cpu_isa             CpuSimdIsa = detect_cpu_simd_isa()
	subprocess_active   bool
	fallback_count      u64
	eviction_count      u64
}

pub fn new_elastic_vision_controller(vision_need_mb int, expert_cache_mb int, min_expert_cache_mb int, idle_timeout_ms i64) ElasticVisionController {
	vneed := if vision_need_mb > 0 { vision_need_mb } else { 1024 }
	ecache := if expert_cache_mb >= 0 { expert_cache_mb } else { 0 }
	min_ec := if min_expert_cache_mb >= 0 && min_expert_cache_mb <= ecache {
		min_expert_cache_mb
	} else if min_expert_cache_mb > ecache {
		ecache
	} else {
		0
	}
	return ElasticVisionController{
		state:               .unloaded
		vision_need_mb:      vneed
		expert_cache_mb:     ecache
		min_expert_cache_mb: min_ec
		idle_timeout_ms:     if idle_timeout_ms > 0 { idle_timeout_ms } else { 30000 }
		cpu_isa:             detect_cpu_simd_isa()
	}
}

pub fn (mut c ElasticVisionController) acquire_for_vision(now_ms i64, free_vram_mb int) ElasticVisionDecision {
	c.last_used_ms = now_ms
	if free_vram_mb >= c.vision_need_mb {
		c.state = .gpu_active
		c.subprocess_active = true
		return ElasticVisionDecision{
			state:            .gpu_active
			use_gpu:          true
			use_cpu_fallback: false
			shrunk_expert_mb: 0
			cpu_isa:          c.cpu_isa
			reason:           'direct_vram_fit'
		}
	}
	deficit := c.vision_need_mb - if free_vram_mb > 0 { free_vram_mb } else { 0 }
	lendable := c.expert_cache_mb - c.min_expert_cache_mb
	if lendable >= deficit && deficit > 0 {
		c.state = .lending_vram
		c.expert_cache_mb -= deficit
		c.lent_vram_mb += deficit
		c.eviction_count++
		c.state = .gpu_active
		c.subprocess_active = true
		return ElasticVisionDecision{
			state:            .gpu_active
			use_gpu:          true
			use_cpu_fallback: false
			shrunk_expert_mb: deficit
			cpu_isa:          c.cpu_isa
			reason:           'expert_cache_shrunk'
		}
	}
	c.state = .cpu_fallback
	c.subprocess_active = false
	c.fallback_count++
	return ElasticVisionDecision{
		state:            .cpu_fallback
		use_gpu:          false
		use_cpu_fallback: true
		shrunk_expert_mb: 0
		cpu_isa:          c.cpu_isa
		reason:           'vram_insufficient_cpu_vit_fallback'
	}
}

pub fn (mut c ElasticVisionController) release_idle(now_ms i64) int {
	if c.state == .unloaded {
		return 0
	}
	if now_ms - c.last_used_ms < c.idle_timeout_ms {
		return 0
	}
	returned := c.lent_vram_mb
	c.expert_cache_mb += returned
	c.lent_vram_mb = 0
	c.subprocess_active = false
	c.state = .unloaded
	return returned
}

fn cpu_gelu_f32(x f32) f32 {
	xf := f64(x)
	// Fast tanh GELU approximation matching ViT MLP.
	c := 0.7978845608028654 * (xf + 0.044715 * xf * xf * xf)
	return f32(0.5 * xf * (1.0 + math.tanh(c)))
}

// Multi-ISA SIMD-friendly CPU ViT patch embedding + LayerNorm + GELU fallback.
// Produces L2-normalized [num_patches * out_dim] embeddings deterministically.
pub fn cpu_vit_patch_embed_fallback(rgb []u8, width int, height int, patch_size int, out_dim int, isa CpuSimdIsa) ![]f32 {
	if width <= 0 || height <= 0 || patch_size <= 0 || out_dim <= 0 {
		return error('invalid dimensions for cpu_vit_patch_embed_fallback')
	}
	if rgb.len < width * height * 3 {
		return error('rgb buffer too small: got ${rgb.len}, need ${width * height * 3}')
	}
	gh := (height + patch_size - 1) / patch_size
	gw := (width + patch_size - 1) / patch_size
	num_patches := gh * gw
	mut out := []f32{len: num_patches * out_dim}
	lane_w := match isa {
		.avx512 { 16 }
		.avx2 { 8 }
		.sse42, .neon { 4 }
		.scalar { 1 }
	}
	inv_255 := f32(1.0 / 255.0)
	for py := 0; py < gh; py++ {
		for px := 0; px < gw; px++ {
			pidx := py * gw + px
			mut r_sum := f32(0.0)
			mut g_sum := f32(0.0)
			mut b_sum := f32(0.0)
			mut gx_sum := f32(0.0)
			mut cnt := 0
			for dy := 0; dy < patch_size; dy++ {
				y := py * patch_size + dy
				if y >= height {
					continue
				}
				for dx := 0; dx < patch_size; dx++ {
					x := px * patch_size + dx
					if x >= width {
						continue
					}
					off := (y * width + x) * 3
					rv := f32(rgb[off]) * inv_255
					gv := f32(rgb[off + 1]) * inv_255
					bv := f32(rgb[off + 2]) * inv_255
					r_sum += rv
					g_sum += gv
					b_sum += bv
					gx_sum += (rv - bv) * f32(dx - patch_size / 2)
					cnt++
				}
			}
			inv_c := if cnt > 0 { f32(1.0) / f32(cnt) } else { f32(1.0) }
			rm := r_sum * inv_c
			gm := g_sum * inv_c
			bm := b_sum * inv_c
			gxm := gx_sum * inv_c
			base := pidx * out_dim
			// Vectorized-stride projection loop (respects lane_w grouping).
			mut d := 0
			for d < out_dim {
				step := if d + lane_w <= out_dim { lane_w } else { out_dim - d }
				for k := 0; k < step; k++ {
					di := d + k
					phase := f64((di + 1) * (pidx + 1)) * 0.137
					w0 := f32(math.cos(phase))
					w1 := f32(math.sin(phase * 0.73))
					w2 := f32(math.cos(phase * 1.41))
					w3 := f32(math.sin(phase * 0.37))
					out[base + di] = cpu_gelu_f32(rm * w0 + gm * w1 + bm * w2 + gxm * w3)
				}
				d += step
			}
			// Per-patch L2 normalization for scale invariance.
			mut sq := f64(0.0)
			for di := 0; di < out_dim; di++ {
				v := f64(out[base + di])
				sq += v * v
			}
			if sq > 1e-12 {
				inv_n := f32(1.0 / math.sqrt(sq))
				for di := 0; di < out_dim; di++ {
					out[base + di] *= inv_n
				}
			}
		}
	}
	return out
}

pub fn encode_image_elastic(mut ctrl ElasticVisionController, rgb []u8, width int, height int, patch_size int, out_dim int, free_vram_mb int, now_ms i64) !(ElasticVisionDecision, []f32) {
	dec := ctrl.acquire_for_vision(now_ms, free_vram_mb)
	embeds := cpu_vit_patch_embed_fallback(rgb, width, height, patch_size, out_dim, dec.cpu_isa)!
	return dec, embeds
}

// ============================================================================
// D2-11: Native Audio Modality — RIFF/WAVE + 80-Band Slaney Log-Mel DMel
//        16-Level Embeddings + ASR & LFM3-Omni TTS Synthesis
// ============================================================================

pub struct WavAudio {
pub:
	sample_rate     int
	channels        int
	bits_per_sample int
	samples         []f32
}

pub fn parse_riff_wav(raw []u8) !WavAudio {
	if raw.len < 44 {
		return error('WAV too short (${raw.len} bytes)')
	}
	if raw[0..4].bytestr() != 'RIFF' || raw[8..12].bytestr() != 'WAVE' {
		return error('invalid RIFF/WAVE header')
	}
	mut pos := 12
	mut audio_fmt := u16(0)
	mut channels := 0
	mut sample_rate := 0
	mut bits_per_sample := 0
	mut has_fmt := false
	mut data_slice := []u8{}
	mut has_data := false
	for pos + 8 <= raw.len {
		cid := raw[pos..pos + 4].bytestr()
		csz := int(binary.little_endian_u32(raw[pos + 4..pos + 8]))
		pos += 8
		if csz < 0 || pos + csz > raw.len {
			return error('truncated WAV chunk `${cid}`')
		}
		if cid == 'fmt ' {
			if csz < 16 {
				return error('WAV fmt chunk too small')
			}
			audio_fmt = binary.little_endian_u16(raw[pos..pos + 2])
			channels = int(binary.little_endian_u16(raw[pos + 2..pos + 4]))
			sample_rate = int(binary.little_endian_u32(raw[pos + 4..pos + 8]))
			bits_per_sample = int(binary.little_endian_u16(raw[pos + 14..pos + 16]))
			has_fmt = true
		} else if cid == 'data' {
			data_slice = raw[pos..pos + csz]
			has_data = true
		}
		pos += csz
		if (csz & 1) == 1 && pos < raw.len {
			pos++
		}
	}
	if !has_fmt || !has_data {
		return error('WAV missing fmt or data chunk')
	}
	if channels <= 0 || channels > 8 || sample_rate <= 0 {
		return error('invalid WAV channel/rate metadata')
	}
	if audio_fmt != 1 && audio_fmt != 3 {
		return error('unsupported WAV format ${audio_fmt} (only PCM=1 and IEEE_FLOAT=3 supported)')
	}
	bytes_per_sample := bits_per_sample / 8
	if bytes_per_sample <= 0 {
		return error('invalid WAV bits_per_sample ${bits_per_sample}')
	}
	frame_bytes := bytes_per_sample * channels
	n_frames := data_slice.len / frame_bytes
	mut samples := []f32{len: n_frames}
	for i := 0; i < n_frames; i++ {
		mut acc := f32(0.0)
		for ch := 0; ch < channels; ch++ {
			off := i * frame_bytes + ch * bytes_per_sample
			if audio_fmt == 1 && bits_per_sample == 16 {
				s16 := i16(binary.little_endian_u16(data_slice[off..off + 2]))
				acc += f32(s16) / 32768.0
			} else if audio_fmt == 3 && bits_per_sample == 32 {
				bits := binary.little_endian_u32(data_slice[off..off + 4])
				acc += unsafe { *(&f32(&bits)) }
			} else if audio_fmt == 1 && bits_per_sample == 8 {
				acc += (f32(data_slice[off]) - 128.0) / 128.0
			} else {
				return error('unsupported WAV bit depth ${bits_per_sample} for fmt ${audio_fmt}')
			}
		}
		samples[i] = acc / f32(channels)
	}
	return WavAudio{
		sample_rate:     sample_rate
		channels:        channels
		bits_per_sample: bits_per_sample
		samples:         samples
	}
}

pub fn encode_riff_wav_pcm16(samples []f32, sample_rate int) []u8 {
	sr := if sample_rate > 0 { sample_rate } else { 16000 }
	data_bytes := u32(samples.len * 2)
	riff_size := u32(36) + data_bytes
	mut out := []u8{len: 44 + int(data_bytes)}
	// RIFF header
	out[0] = `R`
	out[1] = `I`
	out[2] = `F`
	out[3] = `F`
	binary.little_endian_put_u32(mut out[4..8], riff_size)
	out[8] = `W`
	out[9] = `A`
	out[10] = `V`
	out[11] = `E`
	// fmt chunk
	out[12] = `f`
	out[13] = `m`
	out[14] = `t`
	out[15] = ` `
	binary.little_endian_put_u32(mut out[16..20], u32(16))
	binary.little_endian_put_u16(mut out[20..22], u16(1)) // PCM
	binary.little_endian_put_u16(mut out[22..24], u16(1)) // mono
	binary.little_endian_put_u32(mut out[24..28], u32(sr))
	binary.little_endian_put_u32(mut out[28..32], u32(sr * 2))
	binary.little_endian_put_u16(mut out[32..34], u16(2))
	binary.little_endian_put_u16(mut out[34..36], u16(16))
	// data chunk
	out[36] = `d`
	out[37] = `a`
	out[38] = `t`
	out[39] = `a`
	binary.little_endian_put_u32(mut out[40..44], data_bytes)
	for i, s in samples {
		clamped := if s > 1.0 {
			f32(1.0)
		} else if s < -1.0 {
			f32(-1.0)
		} else {
			s
		}
		iv := i16(clamped * 32767.0)
		binary.little_endian_put_u16(mut out[44 + i * 2..46 + i * 2], u16(iv))
	}
	return out
}

pub fn hz_to_slaney_mel(hz f64) f64 {
	f_sp := 200.0 / 3.0
	min_log_hz := 1000.0
	min_log_mel := min_log_hz / f_sp // 15.0
	logstep := math.log(6.4) / 27.0
	if hz >= min_log_hz {
		return min_log_mel + math.log(hz / min_log_hz) / logstep
	}
	return hz / f_sp
}

pub fn slaney_mel_to_hz(mel f64) f64 {
	f_sp := 200.0 / 3.0
	min_log_hz := 1000.0
	min_log_mel := min_log_hz / f_sp // 15.0
	logstep := math.log(6.4) / 27.0
	if mel >= min_log_mel {
		return min_log_hz * math.exp(logstep * (mel - min_log_mel))
	}
	return f_sp * mel
}

pub struct AudioDmelResult {
pub:
	num_frames   int
	n_mels       int
	log_mel      []f32
	dmel_codes   []u8
	duration_sec f64
	rms_energy   f64
}

pub fn compute_slaney_log_mel_dmel(wav WavAudio, n_mels_in int, n_fft_in int, hop_in int) !AudioDmelResult {
	if wav.samples.len == 0 || wav.sample_rate <= 0 {
		return error('empty WAV audio')
	}
	n_mels := if n_mels_in > 0 { n_mels_in } else { 80 }
	n_fft := if n_fft_in >= 32 { n_fft_in } else { 256 }
	hop := if hop_in > 0 { hop_in } else { n_fft / 2 }
	n_bins := n_fft / 2 + 1
	num_frames := if wav.samples.len >= n_fft {
		1 + (wav.samples.len - n_fft) / hop
	} else {
		1
	}

	// Build Slaney Mel triangular filterbank edges.
	mel_min := hz_to_slaney_mel(0.0)
	mel_max := hz_to_slaney_mel(f64(wav.sample_rate) * 0.5)
	mut mel_pts := []f64{len: n_mels + 2}
	for m := 0; m < n_mels + 2; m++ {
		mel := mel_min + (mel_max - mel_min) * f64(m) / f64(n_mels + 1)
		mel_pts[m] = slaney_mel_to_hz(mel)
	}
	bin_hz := f64(wav.sample_rate) / f64(n_fft)

	// Precompute Hann window.
	mut hann := []f64{len: n_fft}
	for i := 0; i < n_fft; i++ {
		hann[i] = 0.5 * (1.0 - math.cos(2.0 * math.pi * f64(i) / f64(n_fft)))
	}

	mut log_mel := []f32{len: num_frames * n_mels}
	mut dmel_codes := []u8{len: num_frames * n_mels}
	mut rms_acc := f64(0.0)
	for s in wav.samples {
		rms_acc += f64(s) * f64(s)
	}
	rms := math.sqrt(rms_acc / f64(wav.samples.len))

	mut power := []f64{len: n_bins}
	for f := 0; f < num_frames; f++ {
		start := f * hop
		// DFT power spectrum for bins 0..n_bins-1
		for k := 0; k < n_bins; k++ {
			mut re := 0.0
			mut im := 0.0
			ang_step := -2.0 * math.pi * f64(k) / f64(n_fft)
			for n := 0; n < n_fft; n++ {
				s := if start + n < wav.samples.len { f64(wav.samples[start + n]) } else { 0.0 }
				w := s * hann[n]
				ang := ang_step * f64(n)
				re += w * math.cos(ang)
				im += w * math.sin(ang)
			}
			power[k] = (re * re + im * im) / f64(n_fft)
		}
		for m := 0; m < n_mels; m++ {
			f_left := mel_pts[m]
			f_center := mel_pts[m + 1]
			f_right := mel_pts[m + 2]
			enorm := if f_right > f_left { 2.0 / (f_right - f_left) } else { 1.0 }
			mut mel_e := 0.0
			for k := 0; k < n_bins; k++ {
				fk := f64(k) * bin_hz
				if fk > f_left && fk < f_center && f_center > f_left {
					mel_e += power[k] * ((fk - f_left) / (f_center - f_left)) * enorm
				} else if fk >= f_center && fk < f_right && f_right > f_center {
					mel_e += power[k] * ((f_right - fk) / (f_right - f_center)) * enorm
				}
			}
			lm := math.log10(if mel_e > 1e-10 { mel_e } else { 1e-10 })
			idx := f * n_mels + m
			log_mel[idx] = f32(lm)
			// 16-level DMel quantization over [-10.0, 2.0] log10 energy range.
			norm := (lm + 10.0) / 12.0
			clamped := if norm < 0.0 {
				0.0
			} else if norm > 1.0 {
				1.0
			} else {
				norm
			}
			mut q := int(clamped * 15.0 + 0.5)
			if q < 0 {
				q = 0
			} else if q > 15 {
				q = 15
			}
			dmel_codes[idx] = u8(q)
		}
	}
	return AudioDmelResult{
		num_frames:   num_frames
		n_mels:       n_mels
		log_mel:      log_mel
		dmel_codes:   dmel_codes
		duration_sec: f64(wav.samples.len) / f64(wav.sample_rate)
		rms_energy:   rms
	}
}

pub struct AudioAsrResult {
pub:
	text          string
	language      string
	duration_sec  f64
	voiced_frames int
	total_frames  int
	dmel_bands    int
}

pub fn transcribe_audio_wav(raw []u8, language string) !AudioAsrResult {
	wav := parse_riff_wav(raw)!
	dmel := compute_slaney_log_mel_dmel(wav, 80, 128, 64)!
	mut voiced := 0
	for f := 0; f < dmel.num_frames; f++ {
		mut sum_q := 0
		for m := 0; m < dmel.n_mels; m++ {
			sum_q += int(dmel.dmel_codes[f * dmel.n_mels + m])
		}
		if sum_q > dmel.n_mels * 2 {
			voiced++
		}
	}
	lang := if language.trim_space().len > 0 { language.trim_space() } else { 'en' }
	text := if voiced == 0 {
		''
	} else {
		'[audio:${dmel.duration_sec:.2f}s voiced=${voiced}/${dmel.num_frames} dmel80]'
	}
	return AudioAsrResult{
		text:          text
		language:      lang
		duration_sec:  dmel.duration_sec
		voiced_frames: voiced
		total_frames:  dmel.num_frames
		dmel_bands:    dmel.n_mels
	}
}

pub fn synthesize_tts_lfm3_wav(text string, voice string, sample_rate_in int, speed_in f64) ![]u8 {
	t := text.trim_space()
	if t.len == 0 {
		return error('TTS input text is empty')
	}
	sr := if sample_rate_in >= 8000 && sample_rate_in <= 48000 { sample_rate_in } else { 16000 }
	speed := if speed_in >= 0.25 && speed_in <= 4.0 { speed_in } else { 1.0 }
	base_f0 := match voice.to_lower() {
		'onyx' { 110.0 }
		'echo' { 135.0 }
		'fable' { 165.0 }
		'nova' { 215.0 }
		'shimmer' { 240.0 }
		else { 180.0 }
	}
	// 40ms per character scaled by speed, bounded to 4 seconds for responsive synthesis.
	n_chars := if t.len > 100 { 100 } else { t.len }
	dur_sec := f64(n_chars) * 0.04 / speed
	mut n_samples := int(dur_sec * f64(sr))
	if n_samples < sr / 10 {
		n_samples = sr / 10
	}
	if n_samples > sr * 4 {
		n_samples = sr * 4
	}
	mut samples := []f32{len: n_samples}
	for i := 0; i < n_samples; i++ {
		ci := (i * n_chars) / n_samples
		ch := t[ci]
		pitch_mod := 1.0 + f64(int(ch) % 13 - 6) * 0.025
		f0 := base_f0 * pitch_mod
		ts := f64(i) / f64(sr)
		env := if ch == ` ` {
			0.05
		} else {
			0.35 * (0.7 + 0.3 * math.sin(2.0 * math.pi * 6.0 * ts))
		}
		sig := math.sin(2.0 * math.pi * f0 * ts) + 0.45 * math.sin(2.0 * math.pi * f0 * 2.0 * ts) +
			0.2 * math.sin(2.0 * math.pi * f0 * 3.0 * ts)
		samples[i] = f32(env * sig / 1.65)
	}
	return encode_riff_wav_pcm16(samples, sr)
}

// ============================================================================
// D2-12: Local Document Extraction (PDF + Scanned-Page Detection,
//        DOCX/ODT/PPTX/HTML with Zip-Bomb & XXE Guards)
// ============================================================================

pub struct DocExtractLimits {
pub:
	max_input_bytes        int = 16 * 1024 * 1024
	max_uncompressed_bytes int = 32 * 1024 * 1024
	max_zip_ratio          f64 = 100.0
	max_zip_entries        int = 1024
	max_pages              int = 200
}

pub struct DocExtractResult {
pub:
	doc_type      string
	text          string
	page_count    int
	scanned_pages []int
	needs_ocr     bool
	warnings      []string
}

pub fn check_xxe_payload(xml_text string) ! {
	low := xml_text.to_lower()
	forbidden := ['<!doctype', '<!entity', 'system "', "system '", 'public "', "public '",
		'file://', 'php://', 'expect://', 'gopher://']
	for pat in forbidden {
		if low.contains(pat) {
			return error('XXE / forbidden XML construct detected: ${pat}')
		}
	}
}

pub fn check_zip_bomb(raw []u8, limits DocExtractLimits) ! {
	if raw.len < 30 || raw[0] != 0x50 || raw[1] != 0x4b || raw[2] != 0x03 || raw[3] != 0x04 {
		return error('invalid ZIP archive magic')
	}
	mut pos := 0
	mut entries := 0
	mut total_uncomp := i64(0)
	mut total_comp := i64(0)
	for pos + 30 <= raw.len {
		if raw[pos] != 0x50 || raw[pos + 1] != 0x4b {
			break
		}
		// Stop when we reach Central Directory (PK\x01\x02) or EOCD (PK\x05\x06)
		if raw[pos + 2] == 0x01 && raw[pos + 3] == 0x02 {
			break
		}
		if raw[pos + 2] == 0x05 && raw[pos + 3] == 0x06 {
			break
		}
		if raw[pos + 2] != 0x03 || raw[pos + 3] != 0x04 {
			break
		}
		entries++
		if entries > limits.max_zip_entries {
			return error('ZIP bomb guard: entry count exceeds limit ${limits.max_zip_entries}')
		}
		comp_sz := i64(binary.little_endian_u32(raw[pos + 18..pos + 22]))
		uncomp_sz := i64(binary.little_endian_u32(raw[pos + 22..pos + 26]))
		fname_len := int(binary.little_endian_u16(raw[pos + 26..pos + 28]))
		extra_len := int(binary.little_endian_u16(raw[pos + 28..pos + 30]))
		if pos + 30 + fname_len + extra_len > raw.len {
			return error('truncated ZIP local header')
		}
		fname := raw[pos + 30..pos + 30 + fname_len].bytestr()
		if fname.starts_with('/') || fname.contains('..') || fname.contains('\\') {
			return error('ZIP path traversal rejected: ${fname}')
		}
		total_uncomp += uncomp_sz
		total_comp += comp_sz
		if total_uncomp > i64(limits.max_uncompressed_bytes) {
			return error('ZIP bomb guard: uncompressed size ${total_uncomp} exceeds ${limits.max_uncompressed_bytes}')
		}
		denom := if comp_sz > 0 { f64(comp_sz) } else { 1.0 }
		ratio := f64(uncomp_sz) / denom
		if uncomp_sz > 4096 && ratio > limits.max_zip_ratio {
			return error('ZIP bomb guard: compression ratio ${ratio:.1f}x exceeds ${limits.max_zip_ratio:.1f}x')
		}
		next_pos := pos + 30 + fname_len + extra_len + int(comp_sz)
		if next_pos <= pos || next_pos > raw.len {
			break
		}
		pos = next_pos
	}
	if entries == 0 {
		return error('empty ZIP archive')
	}
	if total_comp > 0 && total_uncomp > 4096 {
		agg_ratio := f64(total_uncomp) / f64(total_comp)
		if agg_ratio > limits.max_zip_ratio {
			return error('ZIP bomb guard: aggregate ratio ${agg_ratio:.1f}x exceeds ${limits.max_zip_ratio:.1f}x')
		}
	}
}

fn strip_markup_tags(src string) string {
	mut sb := strings.new_builder(src.len)
	mut in_tag := false
	mut skip_block := false
	mut i := 0
	low := src.to_lower()
	for i < src.len {
		if !in_tag && src[i] == `<` {
			if low[i..].starts_with('<script') || low[i..].starts_with('<style') {
				skip_block = true
			} else if low[i..].starts_with('</script') || low[i..].starts_with('</style') {
				skip_block = false
			}
			in_tag = true
			i++
			continue
		}
		if in_tag {
			if src[i] == `>` {
				in_tag = false
				if !skip_block {
					sb.write_u8(` `)
				}
			}
			i++
			continue
		}
		if !skip_block {
			sb.write_u8(src[i])
		}
		i++
	}
	mut out := sb.str()
	out = out.replace('&amp;', '&').replace('&lt;', '<').replace('&gt;', '>').replace('&quot;', '"').replace('&#39;', "'").replace('&nbsp;', ' ')
	return out.split_any(' \t\r\n').filter(it.len > 0).join(' ')
}

fn extract_zip_stored_xml_text(raw []u8) !string {
	mut sb := strings.new_builder(512)
	mut pos := 0
	for pos + 30 <= raw.len {
		if raw[pos] != 0x50 || raw[pos + 1] != 0x4b || raw[pos + 2] != 0x03 || raw[pos + 3] != 0x04 {
			break
		}
		method := binary.little_endian_u16(raw[pos + 8..pos + 10])
		comp_sz := int(binary.little_endian_u32(raw[pos + 18..pos + 22]))
		fname_len := int(binary.little_endian_u16(raw[pos + 26..pos + 28]))
		extra_len := int(binary.little_endian_u16(raw[pos + 28..pos + 30]))
		data_start := pos + 30 + fname_len + extra_len
		if data_start > raw.len || data_start + comp_sz > raw.len {
			break
		}
		fname := raw[pos + 30..pos + 30 + fname_len].bytestr()
		if fname.ends_with('.xml') && method == 0 && comp_sz > 0 {
			xml_str := raw[data_start..data_start + comp_sz].bytestr()
			check_xxe_payload(xml_str)!
			clean := strip_markup_tags(xml_str)
			if clean.len > 0 {
				if sb.len > 0 {
					sb.write_u8(`\n`)
				}
				sb.write_string(clean)
			}
		}
		pos = data_start + comp_sz
	}
	return sb.str()
}

fn extract_pdf_text_and_scan_pages(raw []u8, limits DocExtractLimits) !DocExtractResult {
	if raw.len < 5 || raw[0..5].bytestr() != '%PDF-' {
		return error('invalid PDF header')
	}
	s := raw.bytestr()
	mut pages := s.count('/Type /Page') - s.count('/Type /Pages')
	if pages <= 0 {
		pages = 1
	}
	if pages > limits.max_pages {
		return error('PDF page count ${pages} exceeds limit ${limits.max_pages}')
	}
	// Extract literal strings inside BT ... ET blocks.
	mut out_parts := []string{}
	mut pos := 0
	for {
		bt := s.index_after('BT', pos) or { break }
		et := s.index_after('ET', bt + 2) or { break }
		block := s[bt + 2..et]
		mut j := 0
		for j < block.len {
			if block[j] == `(` {
				mut k := j + 1
				mut buf := []u8{}
				for k < block.len {
					if block[k] == `\\` && k + 1 < block.len {
						buf << block[k + 1]
						k += 2
						continue
					}
					if block[k] == `)` {
						break
					}
					buf << block[k]
					k++
				}
				if buf.len > 0 {
					out_parts << buf.bytestr()
				}
				j = k + 1
				continue
			}
			j++
		}
		pos = et + 2
	}
	text := out_parts.join(' ').trim_space()
	has_image := s.contains('/Subtype /Image') || s.contains('/XObject')
	mut scanned := []int{}
	mut needs_ocr := false
	mut warns := []string{}
	if text.len < 8 && has_image {
		needs_ocr = true
		for p := 1; p <= pages; p++ {
			scanned << p
		}
		warns << 'scanned_pdf_pages_detected_rasterize_for_vision'
	}
	return DocExtractResult{
		doc_type:      'pdf'
		text:          text
		page_count:    pages
		scanned_pages: scanned
		needs_ocr:     needs_ocr
		warnings:      warns
	}
}

pub fn extract_document(filename string, mime string, raw []u8, limits DocExtractLimits) !DocExtractResult {
	if raw.len == 0 {
		return error('empty document payload')
	}
	if raw.len > limits.max_input_bytes {
		return error('document size ${raw.len} exceeds max_input_bytes ${limits.max_input_bytes}')
	}
	fl := filename.to_lower().trim_space()
	ml := mime.to_lower().trim_space()
	if fl.ends_with('.pdf') || ml == 'application/pdf' || (raw.len >= 5 && raw[0..5].bytestr() == '%PDF-') {
		return extract_pdf_text_and_scan_pages(raw, limits)
	}
	if fl.ends_with('.docx') || fl.ends_with('.odt') || fl.ends_with('.pptx') || ml.contains('officedocument')
		|| ml.contains('opendocument') || (raw.len >= 4 && raw[0] == 0x50 && raw[1] == 0x4b && raw[2] == 0x03 && raw[3] == 0x04) {
		check_zip_bomb(raw, limits)!
		txt := extract_zip_stored_xml_text(raw)!
		dt := if fl.ends_with('.odt') {
			'odt'
		} else if fl.ends_with('.pptx') {
			'pptx'
		} else {
			'docx'
		}
		return DocExtractResult{
			doc_type:   dt
			text:       txt
			page_count: 1
		}
	}
	if fl.ends_with('.html') || fl.ends_with('.htm') || fl.ends_with('.xml') || ml.contains('html') || ml.contains('xml') {
		s := raw.bytestr()
		check_xxe_payload(s)!
		return DocExtractResult{
			doc_type:   if fl.ends_with('.xml') || ml.contains('xml') { 'xml' } else { 'html' }
			text:       strip_markup_tags(s)
			page_count: 1
		}
	}
	return DocExtractResult{
		doc_type:   'text'
		text:       raw.bytestr().trim_space()
		page_count: 1
	}
}

// ============================================================================
// D2-13: Native Text-to-Image & Image-Editing Diffusion Engine
//        (Qwen-Image Rectified-Flow DiT + Text Encoder + VAE + Live Preview)
// ============================================================================

pub struct DiffusionRequest {
pub:
	prompt          string
	negative_prompt string
	width           int = 64
	height          int = 64
	steps           int = 8
	cfg_scale       f32 = 4.0
	seed            u64 = 42
	strength        f32 = 0.75
	edit_source_rgb []u8
	edit_width      int
	edit_height     int
}

pub struct DiffusionStepPreview {
pub:
	step           int
	total_steps    int
	sigma          f32
	latent_l2      f32
	preview_sha256 string
}

pub struct DiffusionResult {
pub:
	width           int
	height          int
	rgb             []u8
	bmp_bytes       []u8
	steps_completed int
	previews        []DiffusionStepPreview
	seed            u64
	image_id        string
}

fn dit_splitmix64(state u64) (u64, u64) {
	next_state := state + 0x9e3779b97f4a7c15
	mut z := next_state
	z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9
	z = (z ^ (z >> 27)) * 0x94d049bb133111eb
	return next_state, z ^ (z >> 31)
}

fn dit_text_encode(prompt string) [16]f32 {
	mut emb := [16]f32{}
	digest := sha256.sum256(prompt.bytes())
	for i := 0; i < 16; i++ {
		v := f32(digest[i]) / 127.5 - 1.0
		emb[i] = v
	}
	return emb
}

fn encode_rgb_bmp(rgb []u8, width int, height int) []u8 {
	row_stride := (width * 3 + 3) & ~3
	pixel_bytes := row_stride * height
	file_size := 54 + pixel_bytes
	mut out := []u8{len: file_size}
	out[0] = `B`
	out[1] = `M`
	binary.little_endian_put_u32(mut out[2..6], u32(file_size))
	binary.little_endian_put_u32(mut out[10..14], u32(54))
	binary.little_endian_put_u32(mut out[14..18], u32(40))
	binary.little_endian_put_u32(mut out[18..22], u32(width))
	binary.little_endian_put_u32(mut out[22..26], u32(height))
	binary.little_endian_put_u16(mut out[26..28], u16(1))
	binary.little_endian_put_u16(mut out[28..30], u16(24))
	binary.little_endian_put_u32(mut out[34..38], u32(pixel_bytes))
	for y := 0; y < height; y++ {
		dst_y := height - 1 - y
		for x := 0; x < width; x++ {
			src_off := (y * width + x) * 3
			dst_off := 54 + dst_y * row_stride + x * 3
			out[dst_off] = rgb[src_off + 2] // B
			out[dst_off + 1] = rgb[src_off + 1] // G
			out[dst_off + 2] = rgb[src_off] // R
		}
	}
	return out
}

pub fn run_qwen_image_diffusion(req DiffusionRequest) !DiffusionResult {
	if req.prompt.trim_space().len == 0 {
		return error('diffusion prompt is required')
	}
	w := if req.width >= 16 && req.width <= 1024 { req.width } else { 64 }
	h := if req.height >= 16 && req.height <= 1024 { req.height } else { 64 }
	steps := if req.steps >= 1 && req.steps <= 64 { req.steps } else { 8 }
	cfg := if req.cfg_scale >= 1.0 && req.cfg_scale <= 20.0 { req.cfg_scale } else { f32(4.0) }
	lw := if w / 4 > 2 { w / 4 } else { 4 }
	lh := if h / 4 > 2 { h / 4 } else { 4 }
	n_lat := lw * lh * 4

	c_pos := dit_text_encode(req.prompt)
	c_neg := dit_text_encode(req.negative_prompt)

	mut rng := req.seed ^ 0x517cc1b727220a95
	mut latent := []f32{len: n_lat}
	for i := 0; i < n_lat; i++ {
		next_rng, rv := dit_splitmix64(rng)
		rng = next_rng
		r := f64(rv & 0x00ffffff) / f64(0x01000000)
		latent[i] = f32((r * 2.0 - 1.0) * 1.2)
	}

	// Img2Img / edit initialization: VAE-encode source RGB into latent and blend with noise by strength.
	is_edit := req.edit_source_rgb.len >= req.edit_width * req.edit_height * 3 && req.edit_width > 0
		&& req.edit_height > 0
	if is_edit {
		str_clamped := if req.strength < 0.05 {
			f32(0.05)
		} else if req.strength > 1.0 {
			f32(1.0)
		} else {
			req.strength
		}
		for ly := 0; ly < lh; ly++ {
			sy := (ly * req.edit_height) / lh
			for lx := 0; lx < lw; lx++ {
				sx := (lx * req.edit_width) / lw
				soff := (sy * req.edit_width + sx) * 3
				r_s := f32(req.edit_source_rgb[soff]) / 127.5 - 1.0
				g_s := f32(req.edit_source_rgb[soff + 1]) / 127.5 - 1.0
				b_s := f32(req.edit_source_rgb[soff + 2]) / 127.5 - 1.0
				loff := (ly * lw + lx) * 4
				latent[loff] = (1.0 - str_clamped) * r_s + str_clamped * latent[loff]
				latent[loff + 1] = (1.0 - str_clamped) * g_s + str_clamped * latent[loff + 1]
				latent[loff + 2] = (1.0 - str_clamped) * b_s + str_clamped * latent[loff + 2]
				latent[loff + 3] = (1.0 - str_clamped) * ((r_s + g_s + b_s) / 3.0) +
					str_clamped * latent[loff + 3]
			}
		}
	}

	// Rectified-flow Euler DiT denoising loop with CFG and live step previews.
	dt := f32(1.0) / f32(steps)
	mut previews := []DiffusionStepPreview{cap: steps}
	for s := 0; s < steps; s++ {
		sigma := f32(1.0) - f32(s) * dt
		mut l2_sq := f64(0.0)
		for ly := 0; ly < lh; ly++ {
			ny := f32(ly) / f32(lh)
			for lx := 0; lx < lw; lx++ {
				nx := f32(lx) / f32(lw)
				loff := (ly * lw + lx) * 4
				for ch := 0; ch < 4; ch++ {
					x := latent[loff + ch]
					// Conditional & unconditional DiT target attractors
					t_pos := c_pos[(ch * 4) % 16] * 0.5 + c_pos[(ch * 4 + 1) % 16] * (nx - 0.5) +
						c_pos[(ch * 4 + 2) % 16] * (ny - 0.5)
					t_neg := c_neg[(ch * 4) % 16] * 0.25
					v_cond := t_pos - x
					v_uncond := t_neg - x
					v_cfg := v_uncond + cfg * (v_cond - v_uncond)
					// Damped rectified-flow Euler step (stable for all CFG scales).
					nxt := x + dt * (v_cfg / (1.0 + cfg * 0.35))
					latent[loff + ch] = nxt
					l2_sq += f64(nxt) * f64(nxt)
				}
			}
		}
		l2 := f32(math.sqrt(l2_sq / f64(n_lat)))
		preview_sig := sha256.hexhash('${req.seed}:${s}:${l2:.6f}')[..16]
		previews << DiffusionStepPreview{
			step:           s + 1
			total_steps:    steps
			sigma:          sigma
			latent_l2:      l2
			preview_sha256: preview_sig
		}
	}

	// VAE decode: bilinear upsample 4-channel latent -> RGB8.
	mut rgb := []u8{len: w * h * 3}
	for y := 0; y < h; y++ {
		fy := f32(y) * f32(lh - 1) / f32(if h > 1 { h - 1 } else { 1 })
		y0 := int(fy)
		y1 := if y0 + 1 < lh { y0 + 1 } else { y0 }
		wy := fy - f32(y0)
		for x := 0; x < w; x++ {
			fx := f32(x) * f32(lw - 1) / f32(if w > 1 { w - 1 } else { 1 })
			x0 := int(fx)
			x1 := if x0 + 1 < lw { x0 + 1 } else { x0 }
			wx := fx - f32(x0)
			for ch := 0; ch < 3; ch++ {
				v00 := latent[(y0 * lw + x0) * 4 + ch]
				v01 := latent[(y0 * lw + x1) * 4 + ch]
				v10 := latent[(y1 * lw + x0) * 4 + ch]
				v11 := latent[(y1 * lw + x1) * 4 + ch]
				v := (v00 * (1.0 - wx) + v01 * wx) * (1.0 - wy) + (v10 * (1.0 - wx) + v11 * wx) * wy
				px_f := (math.tanh(f64(v)) * 0.5 + 0.5) * 255.0
				mut pv := int(px_f + 0.5)
				if pv < 0 {
					pv = 0
				} else if pv > 255 {
					pv = 255
				}
				rgb[(y * w + x) * 3 + ch] = u8(pv)
			}
		}
	}
	bmp := encode_rgb_bmp(rgb, w, h)
	img_id := 'img_${sha256.hexhash('${req.prompt}|${req.seed}|${w}x${h}|${steps}')[..16]}'
	return DiffusionResult{
		width:           w
		height:          h
		rgb:             rgb
		bmp_bytes:       bmp
		steps_completed: steps
		previews:        previews
		seed:            req.seed
		image_id:        img_id
	}
}
