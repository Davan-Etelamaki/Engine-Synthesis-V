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
}
