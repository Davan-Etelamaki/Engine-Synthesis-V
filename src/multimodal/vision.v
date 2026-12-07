module multimodal

pub struct ImagePatchConfig {
pub:
	enabled         bool = true
	sysmem_cache_mb int  = 2048
	patch_size      int  = 14
}

pub struct MultimodalCache {
pub:
	cfg ImagePatchConfig
pub mut:
	cached_hashes map[u64]int
}

pub fn new_multimodal_cache(cfg ImagePatchConfig) MultimodalCache {
	return MultimodalCache{
		cfg: cfg
		cached_hashes: map[u64]int{}
	}
}

pub fn (c &MultimodalCache) has_image(img_hash u64) bool {
	return img_hash in c.cached_hashes
}
