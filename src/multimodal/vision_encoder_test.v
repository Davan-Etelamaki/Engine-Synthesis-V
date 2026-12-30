// Scope: VisionWeightScratch pointer/capacity reset invariants on free/reallocation.
// Targets: VisionWeightScratch.free_all and pad_x/pad_y/w_recon nil+zero-cap invariants.
// Invariants: Freeing scratch buffers always clears both device pointer and capacity to nil/0.
module multimodal

import contracts

fn test_vision_weight_scratch_free_all_clears_pad_and_recon_state() {
	mut ws := VisionWeightScratch{}
	ws.pad_x_cap = 4096
	ws.pad_y_cap = 8192
	ws.w_recon_cap = 16384
	ws.free_all()
	assert ws.pad_x == unsafe { nil } && ws.pad_x_cap == 0
	assert ws.pad_y == unsafe { nil } && ws.pad_y_cap == 0
	assert ws.w_recon == unsafe { nil } && ws.w_recon_cap == 0
}

fn test_vision_encoder_set_device_weights_skips_nil_and_unknown() {
	vidx := VisionTensorIndex{
		tensors: {
			'vision.keep': contracts.VisionTensorLoc{}
			'vision.nil':  contracts.VisionTensorLoc{}
		}
	}
	mut ve := new_vision_encoder('', contracts.EmptyVisionTensorSource{}, vidx, 0, 0)
	defer {
		ve.close()
	}
	mut dummy := u64(0x1234)
	keep_ptr := voidptr(&dummy)
	ve.set_device_weights({
		'vision.keep':    keep_ptr
		'vision.nil':     unsafe { nil }
		'vision.unknown': keep_ptr
	})
	assert ve.device_ptrs.len == 1
	assert 'vision.keep' in ve.device_ptrs
	assert (ve.device_ptrs['vision.keep'] or { unsafe { nil } }) == keep_ptr
	assert 'vision.nil' !in ve.device_ptrs
	assert 'vision.unknown' !in ve.device_ptrs
}

fn test_vision_encoder_split_cache_budget_and_evict_for_pressure() {
	// Disabled (cache_mb == 0): both encoder_cache and cache have 0 byte budget.
	mut ve0 := new_vision_encoder('', contracts.EmptyVisionTensorSource{}, VisionTensorIndex{}, 0, 0)
	defer {
		ve0.close()
	}
	assert ve0.encoder_cache.max_bytes == 0
	assert !ve0.cache.cfg.enabled
	assert ve0.cache.cfg.sysmem_cache_mb == 0
	assert ve0.cache.cache_limit_unlocked() == 0

	// Odd 1 MiB budget must not overflow MultimodalCache back to 512 MiB default.
	mut ve1 := new_vision_encoder('', contracts.EmptyVisionTensorSource{}, VisionTensorIndex{}, 0, 1)
	defer {
		ve1.close()
	}
	assert ve1.encoder_cache.max_bytes == u64(1024 * 1024)
	assert !ve1.cache.cfg.enabled
	assert ve1.cache.cache_limit_unlocked() == 0

	// 16 MiB budget splits evenly into 8 MiB + 8 MiB (<= 16 MiB total).
	mut ve := new_vision_encoder('', contracts.EmptyVisionTensorSource{}, VisionTensorIndex{}, 0, 16)
	defer {
		ve.close()
	}
	assert ve.encoder_cache.max_bytes == u64(8 * 1024 * 1024)
	assert ve.cache.cfg.enabled
	assert ve.cache.cfg.sysmem_cache_mb == 8
	assert ve.encoder_cache.max_bytes + ve.cache.cache_limit_unlocked() <= u64(16 * 1024 * 1024)

	tok_pinned := EncodedImageTokens{
		embeds_f16:  []u16{len: 8, init: 1}
		num_tokens:  2
		hidden_size: 4
		img_hash:    u64(101)
	}
	tok_free := EncodedImageTokens{
		embeds_f16:  []u16{len: 8, init: 2}
		num_tokens:  2
		hidden_size: 4
		img_hash:    u64(202)
	}
	assert ve.encoder_cache.put('k_pinned', tok_pinned)
	assert ve.encoder_cache.put('k_free', tok_free)
	assert ve.encoder_cache.pin_rows_for_image(u64(101), u64(1), 2)
	assert ve.cache.insert_embeds(u64(101), tok_pinned)
	assert ve.cache.insert_embeds(u64(202), tok_free)
	assert ve.cache.insert_owned_image('raw_free', 2, []u8{len: 16, init: 7})

	evicted := ve.evict_caches_for_pressure()
	assert evicted == 3 // k_free + embed 202 + raw_free
	assert ve.encoder_cache.len() == 1
	assert ve.encoder_cache.get('k_pinned') != none
	assert ve.encoder_cache.get('k_free') == none
	assert ve.cache.get_embeds(u64(101)) != none
	assert ve.cache.get_embeds(u64(202)) == none
	assert ve.cache.get_image_tokens('raw_free') == none

	// Pinned raw entries (both u64:<h> and register_raw_key_hash SHA keys) and pinned video
	// entries containing a pinned frame img_hash must survive pressure eviction.
	assert ve.cache.insert_owned_image(u64(101), 2, []u8{len: 16, init: 3})
	assert ve.cache.insert_owned_image('sha_pinned_101', 2, []u8{len: 16, init: 4})
	ve.cache.register_raw_key_hash('sha_pinned_101', u64(101))
	assert ve.cache.insert_owned_image('sha_free_202', 2, []u8{len: 16, init: 5})
	ve.cache.register_raw_key_hash('sha_free_202', u64(202))
	assert ve.cache.insert_video_embeds(u64(5001), EncodedVideoTokens{
		frames:       [tok_pinned]
		total_tokens: 2
	})
	assert ve.cache.insert_video_embeds(u64(5002), EncodedVideoTokens{
		frames:       [tok_free]
		total_tokens: 2
	})
	evicted2 := ve.evict_caches_for_pressure()
	assert evicted2 == 2 // sha_free_202 + video 5002
	assert ve.cache.get_image_tokens(u64(101)) != none
	assert ve.cache.get_image_tokens('sha_pinned_101') != none
	assert ve.cache.get_image_tokens('sha_free_202') == none
	assert ve.cache.get_video_embeds(u64(5001)) != none
	assert ve.cache.get_video_embeds(u64(5002)) == none
}

fn test_pos_embed_host_cache_byte_cap_and_owned_copy() {
	mut c := PosEmbedHostCache{}
	mut src := [f32(1.0), 2.0, 3.0, 4.0] // 16 bytes
	_ = c.put_entry('k1', src, 4, 32)
	src[0] = 999.0
	mut hit1 := c.get_entry_clone('k1') or {
		assert false, 'expected k1 hit'
		return
	}
	assert hit1[0] == 1.0
	hit1[1] = 888.0
	hit1_again := c.get_entry_clone('k1') or {
		assert false, 'expected k1 second hit'
		return
	}
	assert hit1_again[1] == 2.0
	assert c.total_bytes == 16
	_ = c.put_entry('k2', [f32(5.0), 6.0, 7.0, 8.0], 4, 32)
	assert c.total_bytes == 32
	// Inserting 16 bytes when max_bytes == 32 must evict oldest entry k1.
	_ = c.put_entry('k3', [f32(9.0), 10.0, 11.0, 12.0], 4, 32)
	assert c.total_bytes == 32
	assert c.get_entry_clone('k1') == none
	assert c.get_entry_clone('k2') != none
	assert c.get_entry_clone('k3') != none
}

fn test_multimodal_cache_raw_pin_prevents_eviction_until_release() {
	mut c := new_multimodal_cache(ImagePatchConfig{ enabled: true, sysmem_cache_mb: 1 })
	raw_a := []u8{len: 600 * 1024, init: u8(0x41)}
	raw_b := []u8{len: 600 * 1024, init: u8(0x42)}
	assert c.insert_owned_image('raw:pinned', 4, raw_a)
	p := c.get_image_ptr('raw:pinned') or {
		assert false, 'expected raw:pinned ptr'
		return
	}
	assert p != unsafe { nil }
	assert (c.raw_pin_counts['s:10:raw:pinned'] or { 0 }) == 1
	// Eviction for pressure and capacity must keep the pinned entry alive.
	assert c.evict_unpinned_entries(map[u64]bool{}) == 0
	assert !c.insert_owned_image('raw:other', 4, raw_b)
	assert c.get_image_tokens('raw:pinned') != none
	// Releasing drops the pin count and allows eviction/replacement cleanly.
	c.release_image_ptr('raw:pinned')
	assert (c.raw_pin_counts['s:10:raw:pinned'] or { 0 }) == 0
	assert c.evict_unpinned_entries(map[u64]bool{}) == 1
	assert c.get_image_tokens('raw:pinned') == none

	// insert_owned_image must refuse to overwrite an external insert_image key, and
	// insert_image must refuse a mismatched pointer for an existing owned key.
	mut ext_marker := u64(0xbeef)
	ext_ptr := voidptr(&ext_marker)
	assert c.insert_image('raw:ext', 3, ext_ptr, 64)
	assert !c.insert_owned_image('raw:ext', 5, []u8{len: 64, init: u8(9)})
	assert 's:7:raw:ext' !in c.owned_image_bytes
	assert (c.get_image_ptr('raw:ext') or { unsafe { nil } }) == ext_ptr
	assert (c.get_image_tokens('raw:ext') or { -1 }) == 3

	assert c.insert_owned_image('raw:owned', 4, []u8{len: 64, init: u8(7)})
	assert !c.insert_image('raw:owned', 9, ext_ptr, 64)
	assert (c.get_image_tokens('raw:owned') or { -1 }) == 4
}
