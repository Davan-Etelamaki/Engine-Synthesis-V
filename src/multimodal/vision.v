module multimodal

import loader

pub struct ImagePatchConfig {
pub:
	enabled         bool = true
	sysmem_cache_mb int  = 2048
	patch_size      int  = 14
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
			if name.starts_with('visual.') || name.starts_with('vision_tower.') || name.starts_with('model.visual.') || name.starts_with('mm_projector.') {
				loc := loader.TensorLoc{
					shard_idx: si
					shard_path: s.path
					data_offset: s.data_offset
					meta: meta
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
		tensors: idx
		patch_embed_proj: patch_proj
		merger_proj: merger
		num_vision_blocks: if max_block >= 0 { max_block + 1 } else { 0 }
		total_vision_bytes: total_bytes
	}
}

pub fn (v &VisionTensorIndex) has_vision() bool {
	return v.tensors.len > 0
}

pub fn (v &VisionTensorIndex) find_tensor(name string) ?loader.TensorLoc {
	return v.tensors[name] or { return none }
}

pub struct MultimodalCache {
pub:
	cfg ImagePatchConfig
pub mut:
	cached_hashes map[u64]int
	cached_ptrs   map[u64]voidptr
	cached_bytes  map[u64]u64
	used_bytes    u64
}

pub fn new_multimodal_cache(cfg ImagePatchConfig) MultimodalCache {
	return MultimodalCache{
		cfg: cfg
		cached_hashes: map[u64]int{}
		cached_ptrs: map[u64]voidptr{}
		cached_bytes: map[u64]u64{}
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

pub fn (mut c MultimodalCache) insert_image(img_hash u64, num_tokens int, host_ptr voidptr, bytes u64) {
	if !c.cfg.enabled {
		return
	}
	limit := u64(c.cfg.sysmem_cache_mb) * 1024 * 1024
	if limit > 0 && c.used_bytes + bytes > limit {
		// Evict oldest hash entries until budget fits
		for k, b in c.cached_bytes {
			if c.used_bytes + bytes <= limit {
				break
			}
			c.cached_hashes.delete(k)
			c.cached_ptrs.delete(k)
			c.cached_bytes.delete(k)
			if c.used_bytes >= b {
				c.used_bytes -= b
			} else {
				c.used_bytes = 0
			}
		}
	}
	c.cached_hashes[img_hash] = num_tokens
	c.cached_ptrs[img_hash] = host_ptr
	c.cached_bytes[img_hash] = bytes
	c.used_bytes += bytes
}
