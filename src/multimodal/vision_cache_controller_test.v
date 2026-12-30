// Scope: Unit tests for vision cache config hashing and elastic vision controller initialization.
// Targets: vision_cache_config_hash, new_elastic_vision_controller.
// Invariants: SHA-256 config digest is deterministic, 64-hex, normalizes -0.0 == +0.0, and changes on every field; controller clamps negative/inverted budgets.
// Roofline: O(1) constant-time hash and struct construction.
module multimodal

fn test_vision_cache_config_hash_sensitivity_and_zero_norm() {
	base := VisionModelConfig{
		patch_size:          16
		temporal_patch_size: 2
		spatial_merge_size:  2
		is_pixtral:          false
		image_mean:          [f32(0.5), f32(0.5), f32(0.5)]!
		image_std:           [f32(0.5), f32(0.5), f32(0.5)]!
	}
	h0 := vision_cache_config_hash(base)
	assert h0.len == 64 && h0 != ''
	assert vision_cache_config_hash(base) == h0

	mut diff_patch := base
	diff_patch.patch_size = 14
	assert vision_cache_config_hash(diff_patch) != h0

	mut diff_tp := base
	diff_tp.temporal_patch_size = 1
	assert vision_cache_config_hash(diff_tp) != h0

	mut diff_merge := base
	diff_merge.spatial_merge_size = 4
	assert vision_cache_config_hash(diff_merge) != h0

	mut diff_pixtral := base
	diff_pixtral.is_pixtral = true
	assert vision_cache_config_hash(diff_pixtral) != h0

	mut diff_mean := base
	diff_mean.image_mean[0] = f32(0.485)
	assert vision_cache_config_hash(diff_mean) != h0

	mut diff_std := base
	diff_std.image_std[2] = f32(0.225)
	assert vision_cache_config_hash(diff_std) != h0

	// -0.0 must normalize to the same hash as +0.0.
	mut pos_zero := base
	pos_zero.image_mean[1] = f32(0.0)
	mut neg_zero := base
	neg_zero.image_mean[1] = f32(-0.0)
	assert vision_cache_config_hash(pos_zero) == vision_cache_config_hash(neg_zero)
}

fn test_new_elastic_vision_controller_clamping() {
	c := new_elastic_vision_controller(2048, 8192, 1024, 15000)
	assert c.state == .unloaded
	assert c.vision_need_mb == 2048
	assert c.expert_cache_mb == 8192
	assert c.min_expert_cache_mb == 1024
	assert c.idle_timeout_ms == 15000

	// Non-positive vision_need_mb/idle_timeout_ms use defaults; negative budgets clamp to 0.
	c_def := new_elastic_vision_controller(0, -100, -50, 0)
	assert c_def.vision_need_mb == 1024
	assert c_def.expert_cache_mb == 0
	assert c_def.min_expert_cache_mb == 0
	assert c_def.idle_timeout_ms == 30000

	// min_expert_cache_mb > expert_cache_mb clamps down to expert_cache_mb.
	c_inv := new_elastic_vision_controller(512, 2048, 4096, 5000)
	assert c_inv.expert_cache_mb == 2048
	assert c_inv.min_expert_cache_mb == 2048
}

fn test_preprocess_qwen3_vl_frame_pair_strict_validation_and_modes() {
	mut vcfg := VisionModelConfig{
		patch_size:          4
		temporal_patch_size: 2
		spatial_merge_size:  2
		min_pixels:          64
		max_pixels:          256
		image_mean:          [f32(0.5), f32(0.5), f32(0.5)]!
		image_std:           [f32(0.5), f32(0.5), f32(0.5)]!
	}
	img_a := DecodedImage{
		width:  8
		height: 8
		rgb:    []u8{len: 8 * 8 * 3, init: u8(0)}
	}
	img_b := DecodedImage{
		width:  8
		height: 8
		rgb:    []u8{len: 8 * 8 * 3, init: u8(255)}
	}

	// Validation errors fail fast.
	mut bad_ps := vcfg
	bad_ps.patch_size = 0
	if _, _, _, _ := preprocess_qwen3_vl_frame_pair_strict(img_a, img_b, bad_ps) {
		assert false, 'expected error for patch_size=0'
	}
	mut bad_merge := vcfg
	bad_merge.spatial_merge_size = 0
	if _, _, _, _ := preprocess_qwen3_vl_frame_pair_strict(img_a, img_b, bad_merge) {
		assert false, 'expected error for spatial_merge_size=0'
	}
	mut bad_std := vcfg
	bad_std.image_std = [f32(0.5), f32(0.0), f32(0.5)]!
	if _, _, _, _ := preprocess_qwen3_vl_frame_pair_strict(img_a, img_b, bad_std) {
		assert false, 'expected error for zero image_std'
	}

	// temporal_patch_size=2 packs A and B into grid_t=1 with distinct t_slot values.
	flat2, gt2, gh2, gw2 := preprocess_qwen3_vl_frame_pair_strict(img_a, img_b, vcfg) or { panic(err) }
	assert gt2 == 1 && gh2 == 2 && gw2 == 2
	patch_dim2 := 3 * 2 * 4 * 4
	assert flat2.len == gt2 * gh2 * gw2 * patch_dim2
	// First pixel of channel 0, t_slot=0 (0.0 -> -1.0) differs from t_slot=1 (1.0 -> +1.0).
	assert flat2[0] != flat2[4 * 4]

	// temporal_patch_size=1 emits grid_t=2 for distinct frames and grid_t=1 for identical frames.
	mut tp1 := vcfg
	tp1.temporal_patch_size = 1
	flat_d, gt_d, gh_d, gw_d := preprocess_qwen3_vl_frame_pair_strict(img_a, img_b, tp1) or { panic(err) }
	assert gt_d == 2 && gh_d == 2 && gw_d == 2
	assert flat_d.len == 2 * 2 * 2 * (3 * 1 * 4 * 4)

	flat_s, gt_s, _, _ := preprocess_qwen3_vl_frame_pair_strict(img_a, img_a, tp1) or { panic(err) }
	assert gt_s == 1
	assert flat_s.len == 2 * 2 * (3 * 1 * 4 * 4)
}

fn cache_alias_tok(img_hash u64) EncodedImageTokens {
	return EncodedImageTokens{
		embeds_f16:  [u16(0x3c00), 0x3c00]
		num_tokens:  2
		hidden_size: 2
		grid_t:      1
		grid_h:      1
		grid_w:      1
		img_hash:    img_hash
	}
}

fn test_vision_encoder_cache_alias_churn_pin_consume_lifecycle() {
	mut c := new_vision_encoder_cache(4, 4 * 1024 * 1024)
	base_tok := cache_alias_tok(u64(0xabc))
	// Same image inserted under content key + patch-content alias.
	assert c.put('u64:1', base_tok)
	assert c.put('u64:2', base_tok)
	assert c.img_hash_to_keys[u64(0xabc)].len == 2
	assert c.pin_rows_for_image(u64(0xabc), 42, 2)
	assert c.is_image_pinned(u64(0xabc))
	rem := c.consume_rows_for_image(u64(0xabc), 42, 1)!
	assert rem == 1
	assert c.pinned_rows('u64:1') == 1
	assert c.pinned_rows('u64:2') == 1
	// Churning other images must not evict pinned aliases or lose the reverse index.
	for i in 0 .. 8 {
		ot := cache_alias_tok(u64(0x1000) + u64(i))
		key := 'u64:${100 + i}'
		assert c.put(key, ot)
	}
	assert c.is_image_pinned(u64(0xabc))
	assert c.img_hash_to_keys[u64(0xabc)].len == 2
	rem2 := c.consume_rows_for_image(u64(0xabc), 42, 1)!
	assert rem2 == 0
	c.release_request(42)
	assert !c.is_image_pinned(u64(0xabc))
	// After unpinning, churn evicts all aliases and clears the reverse index atomically.
	final_tok := cache_alias_tok(u64(0xdead))
	for i in 0 .. 8 {
		ot := cache_alias_tok(u64(0x2000) + u64(i))
		assert c.put('u64:${300 + i}', ot)
	}
	assert c.put('u64:400', final_tok)
	assert u64(0xabc) !in c.img_hash_to_keys
	assert c.entries.len <= c.max_entries
}

fn test_multimodal_cache_used_bytes_matches_all_entries_and_eviction() {
	mut c := new_multimodal_cache(ImagePatchConfig{ enabled: true, sysmem_cache_mb: 1 })
	raw_a := []u8{len: 300 * 1024, init: u8(7)}
	raw_b := []u8{len: 900 * 1024, init: u8(9)}
	assert c.insert_owned_image(u64(1), 10, raw_a)
	emb := cache_alias_tok(u64(0x101))
	assert c.insert_embeds(u64(0x101), emb)
	vid := EncodedVideoTokens{ frames: [emb], total_tokens: 2 }
	assert c.insert_video_embeds(u64(0x202), vid)
	mut expected := u64(0)
	for _, b in c.cached_bytes {
		expected += b
	}
	for _, b in c.embed_bytes {
		expected += b
	}
	for _, b in c.video_bytes {
		expected += b
	}
	assert c.used_bytes == expected
	// Evicting every raw/embed/video LRU entry must keep accounting exact.
	assert c.insert_owned_image(u64(2), 20, raw_b)
	expected = 0
	for _, b in c.cached_bytes {
		expected += b
	}
	for _, b in c.embed_bytes {
		expected += b
	}
	for _, b in c.video_bytes {
		expected += b
	}
	assert c.used_bytes == expected
	assert c.used_bytes <= 1024 * 1024
}

fn test_vision_encoder_cache_put_replacement_over_cap_single_accounting() {
	mut c := new_vision_encoder_cache(4, 60)
	tok1 := EncodedImageTokens{ embeds_f16: []u16{len: 16, init: 1}, num_tokens: 2, hidden_size: 2, grid_t: 1, grid_h: 1, grid_w: 1, img_hash: u64(1) }
	tok2 := EncodedImageTokens{ embeds_f16: []u16{len: 12, init: 2}, num_tokens: 2, hidden_size: 2, grid_t: 1, grid_h: 1, grid_w: 1, img_hash: u64(2) }
	assert c.put('a', tok1) // 32 bytes
	assert c.put('b', tok2) // 24 bytes, used=56
	tok1_big := EncodedImageTokens{ embeds_f16: []u16{len: 20, init: 3}, num_tokens: 2, hidden_size: 2, grid_t: 1, grid_h: 1, grid_w: 1, img_hash: u64(3) }
	assert c.put('a', tok1_big) // 40 bytes replaces old a; 24+40 > 60 so b is evicted, used=40
	assert c.used_bytes == 40
	mut got_a := false
	if _ := c.get('a') {
		got_a = true
	}
	mut got_b := true
	if _ := c.get('b') {
		got_b = false
	}
	assert got_a && got_b
	too_big := EncodedImageTokens{ embeds_f16: []u16{len: 40, init: 4}, num_tokens: 2, hidden_size: 2, grid_t: 1, grid_h: 1, grid_w: 1, img_hash: u64(4) }
	assert !c.put('a', too_big) // 80 > max 60: must fail without corrupting accounting
	assert c.used_bytes == 40
	old := c.get('a') or { panic('old entry must survive failed over-cap replacement') }
	assert old.embeds_f16[0] == 3
}

fn test_vision_encoder_cache_alias_and_eviction_residency() {
	mut c := new_vision_encoder_cache(2, 4 * 1024 * 1024)
	tok := cache_alias_tok(u64(0x111))
	// Two distinct content keys sharing an old pixel identity: alias registration on one
	// key must never retarget the other key.
	assert c.put('a', tok)
	assert c.put('b', tok)
	assert c.register_image_alias(u64(0x222), 'a')
	assert c.img_hash_to_keys[u64(0x111)].len == 2
	assert c.img_hash_to_keys[u64(0x222)].len == 1
	// Independent requests pinning sibling aliases of the same pixel identity work.
	assert c.pin_rows_for_image(u64(0x111), u64(7), 2)
	assert c.pin_rows_for_image(u64(0x222), u64(8), 2)
	assert c.pinned_rows('a') == 4 && c.pinned_rows('b') == 2
	// Partial consume through a direct alias makes the alias set disagree; the alias
	// consume must fail before mutating anything.
	c.mu.lock()
	partial_rem := c.consume_rows_locked(vision_cache_key_string('a'), u64(7), 1)
	c.mu.unlock()
	assert partial_rem == 1
	assert c.pinned_rows('a') == 3 && c.pinned_rows('b') == 2
	mut rejected := false
	mut dummy := 0
	dummy = c.consume_rows_for_image(u64(0x111), u64(7), 1) or {
		rejected = true
		0
	}
	assert rejected && dummy == 0
	assert c.pinned_rows('a') == 3 && c.pinned_rows('b') == 2
	c.release_request(u64(7))
	c.release_request(u64(8))
	assert c.pinned_rows('a') == 0 && c.pinned_rows('b') == 0
	// Encoder eviction while MultimodalCache still serves the embed: dedicated residency
	// restoration makes the embed pinnable again.
	mut c2 := new_vision_encoder_cache(1, 4 * 1024 * 1024)
	rt := cache_alias_tok(u64(0x333))
	assert c2.put('res', rt)
	assert c2.put('other', cache_alias_tok(u64(0x444)))
	mut evicted := true
	if _ := c2.get('res') {
		evicted = false
	}
	assert evicted
	assert c2.ensure_image_tokens_resident(rt)
	assert c2.pin_rows_for_image(u64(0x333), u64(55), 2)
	assert c2.consume_rows_for_image(u64(0x333), u64(55), 2)! == 0
}

fn test_vision_cache_disabled_and_typed_key_no_collision() {
	mut disabled := new_multimodal_cache(ImagePatchConfig{ enabled: false, sysmem_cache_mb: 0 })
	assert disabled.insert_owned_image(u64(1), 4, [u8(1), 2, 3])
	assert disabled.get_image_tokens(u64(1)) == none
	assert disabled.insert_embeds(u64(9), cache_alias_tok(u64(9)))
	assert disabled.get_embeds(u64(9)) == none
	mut c := new_multimodal_cache(ImagePatchConfig{ enabled: true, sysmem_cache_mb: 1 })
	// String "u64:1" and u64(1) must be distinct typed keys after length-tagged encoding.
	assert c.insert_image(u64(1), 11, unsafe { nil }, 4)
	assert c.insert_image('u64:1', 22, unsafe { nil }, 4)
	assert (c.get_image_tokens(u64(1)) or { -1 }) == 11
	assert (c.get_image_tokens('u64:1') or { -1 }) == 22
}

fn test_vision_cache_alias_after_pin_inherits_pins_transactionally() {
	mut c := new_vision_encoder_cache(4, 4 * 1024 * 1024)
	ta := cache_alias_tok(u64(0xAAA))
	tb := cache_alias_tok(u64(0xBBB))
	assert c.put('ta', ta)
	assert c.put('tb', tb)
	assert c.pin_rows_for_image(u64(0xAAA), u64(91), 3)
	// Registering a new alias for an already-pinned pixel identity must inherit the
	// active pin state so consume_rows_for_image stays transactional and consistent.
	assert c.register_image_alias(u64(0xAAA), 'tb')
	assert c.pinned_rows('ta') == 3 && c.pinned_rows('tb') == 3
	assert c.is_image_pinned(u64(0xAAA))
	assert c.consume_rows_for_image(u64(0xAAA), u64(91), 1)! == 2
	assert c.pinned_rows('ta') == 2 && c.pinned_rows('tb') == 2
	c.release_request(u64(91))
	assert c.pinned_rows('ta') == 0 && c.pinned_rows('tb') == 0
}

fn vision_cache_key_decode(stored string) !VisionCacheKey {
	if stored.starts_with('u64:') {
		if stored.len == 4 {
			return error('malformed vision cache key: missing u64 value')
		}
		mut v := u64(0)
		for i := 4; i < stored.len; i++ {
			ch := stored[i]
			if ch < `0` || ch > `9` {
				return error('malformed vision cache key: invalid u64 digit')
			}
			v = v * 10 + u64(ch - `0`)
		}
		return VisionCacheKey(v)
	}
	if stored.starts_with('s:') {
		mut colon := -1
		for i := 2; i < stored.len; i++ {
			if stored[i] == `:` {
				colon = i
				break
			}
		}
		if colon <= 2 {
			return error('malformed vision cache key: missing string length')
		}
		mut n := 0
		for i := 2; i < colon; i++ {
			ch := stored[i]
			if ch < `0` || ch > `9` {
				return error('malformed vision cache key: invalid string length digit')
			}
			n = n * 10 + int(ch - `0`)
		}
		start := colon + 1
		if start + n != stored.len {
			return error('malformed vision cache key: string length mismatch')
		}
		return VisionCacheKey(stored[start..])
	}
	return error('malformed vision cache key: unknown key encoding')
}

fn test_vision_cache_key_decode_handles_empty_and_rejects_malformed() {
	empty := vision_cache_key_decode('s:0:') or { panic(err) }
	assert vision_cache_key_string(empty) == 's:0:'
	u64_key := vision_cache_key_decode('u64:42') or { panic(err) }
	assert vision_cache_key_string(u64_key) == 'u64:42'
	str_key := vision_cache_key_decode('s:5:u64:1') or { panic(err) }
	assert vision_cache_key_string(str_key) == 's:5:u64:1'
	bad := ['', 'u64:', 'u64:x', 'u64:-1', 's:', 's::', 's:x:abc', 's:3:ab', 'garbage']
	for key in bad {
		mut rejected := false
		_ := vision_cache_key_decode(key) or {
			rejected = true
			VisionCacheKey(u64(0))
		}
		assert rejected, 'malformed key must be rejected: ${key}'
	}
}

fn test_vision_image_content_digest_and_key_are_config_bound() {
	base := VisionModelConfig{
		patch_size:          16
		temporal_patch_size: 2
		spatial_merge_size:  2
		head_dim:            64
		num_heads:           4
		min_pixels:          256
		max_pixels:          4096
		rope_theta:          10000.0
		is_pixtral:          false
		image_mean:          [f32(0.5), f32(0.5), f32(0.5)]!
		image_std:           [f32(0.5), f32(0.5), f32(0.5)]!
	}
	raw_a := [u8(1), u8(2), u8(3)]
	raw_b := [u8(1), u8(2), u8(4)]
	digest_a := vision_image_content_digest('model-a', 'fp16', raw_a, base)
	assert digest_a == vision_image_content_digest('model-a', 'fp16', raw_a, base)
	assert digest_a != vision_image_content_digest('model-a', 'fp16', raw_b, base)
	assert digest_a != vision_image_content_digest('model-b', 'fp16', raw_a, base)

	// Non-circular check: run BOTH independent preprocessing pipelines (single-image
	// preprocess_qwen3_vl_image vs packed build_vit_packed_layout) on real RGB pixels.
	mut rgb := []u8{len: 32 * 32 * 3}
	for i := 0; i < rgb.len; i++ {
		rgb[i] = u8((i * 19 + 7) & 0xff)
	}
	img := DecodedImage{
		width:  32
		height: 32
		rgb:    rgb
	}
	single_patches, _, s_gh, s_gw := preprocess_qwen3_vl_image(img, base) or { panic(err.msg()) }
	packed := build_vit_packed_layout([img], base, .fp16) or { panic(err.msg()) }
	assert packed.slices.len == 1
	sl := packed.slices[0]
	assert s_gh == sl.grid_h && s_gw == sl.grid_w
	p_start := sl.patch_offset * packed.patch_dim
	p_end := (sl.patch_offset + sl.patch_len) * packed.patch_dim
	packed_slice := packed.packed_patches_f16[p_start..p_end]
	assert single_patches == packed_slice

	single_id := vision_cache_identity_digest('model-a', 'fp16', base)
	packed_id := vision_cache_identity_digest('model-a', 'fp16', base)
	single_key := vision_image_content_key(single_id, s_gh, s_gw, single_patches, base)
	packed_key := vision_image_content_key(packed_id, sl.grid_h, sl.grid_w, packed_slice, base)
	assert single_key == packed_key
	assert single_key.len == 64

	mut ec := new_vision_encoder_cache(8, 1024 * 1024)
	tok := EncodedImageTokens{
		embeds_f16:  [u16(0x3c00), u16(0x4000)]
		num_tokens:  1
		hidden_size: 2
		grid_t:      1
		grid_h:      s_gh
		grid_w:      s_gw
		img_hash:    42
	}
	assert ec.put(packed_key, tok)
	hit := ec.get(single_key) or { panic('expected single-image lookup to hit packed entry') }
	assert hit.img_hash == 42

	// Distinct configs must produce distinct keys.
	mut ov_cfg := base
	ov_cfg.max_pixels = base.max_pixels + 4096
	ov_id := vision_cache_identity_digest('model-a', 'fp16', ov_cfg)
	assert vision_image_content_key(ov_id, s_gh, s_gw, single_patches, ov_cfg) != single_key

	// Primary default AND override embed keys must derive from SHA-256 (never 64-bit FNV-1a).
	k_def_a, reg_def_a := vision_embed_cache_key_for_vcfg(raw_a, base, base.max_pixels)
	k_raw_a, reg_a := vision_embed_cache_key_for_vcfg(raw_a, ov_cfg, base.max_pixels)
	k_raw_b, reg_b := vision_embed_cache_key_for_vcfg(raw_b, ov_cfg, base.max_pixels)
	assert reg_def_a && !reg_a && !reg_b
	assert k_def_a != fnv1a_hash_bytes(raw_a)
	assert k_def_a != k_raw_a
	assert k_raw_a != 0 && k_raw_b != 0
	assert k_raw_a != k_raw_b

	// Per-call max_pixels override must cache raw bytes under ov_cfg, never ve.vcfg.
	mut ve := VisionEncoder{
		model_dir: 'model-a'
		vcfg:      base
		cache:     new_multimodal_cache(ImagePatchConfig{})
	}
	tok_ov := EncodedImageTokens{
		num_tokens: 64
	}
	tok_def := EncodedImageTokens{
		num_tokens: 16
	}
	ve.cache_raw_image(raw_a, tok_ov, ov_cfg) or { panic(err.msg()) }
	ve.cache_raw_image(raw_a, tok_def, base) or { panic(err.msg()) }
	ov_raw_key := vision_image_content_digest('model-a', 'fp16', raw_a, ov_cfg)
	def_raw_key := vision_image_content_digest('model-a', 'fp16', raw_a, base)
	assert ov_raw_key != def_raw_key
	assert (ve.cache.get_image_tokens(ov_raw_key) or { -1 }) == 64
	assert (ve.cache.get_image_tokens(def_raw_key) or { -1 }) == 16
}

fn test_vision_encoder_cache_pin_for_image_atomic_with_alias_registration() {
	// Regression: the single-alias fast path used to drop gate_mu before pinning, so a
	// concurrent register_image_alias could land in the gap and leave the new alias
	// unpinned while pin_rows_for_image still returned true.
	for round in 0 .. 120 {
		target := u64(0xA000) + u64(round)
		alias_hash := u64(0xB000) + u64(round)
		base_key := 'base_${round}'
		cand_key := 'cand_${round}'
		mut c_store := new_vision_encoder_cache(8, 4 * 1024 * 1024)
		mut c := &c_store
		assert c.put(base_key, cache_alias_tok(target))
		assert c.put(cand_key, cache_alias_tok(alias_hash))
		req_id := u64(9000 + round)
		start := chan bool{cap: 2}
		pin_ch := chan bool{cap: 1}
		mut c_pin := &c_store
		mut c_alias := &c_store
		t_pin := spawn fn [mut c_pin, target, req_id, start, pin_ch] () {
			_ := <-start
			ok := c_pin.pin_rows_for_image(target, req_id, 3)
			pin_ch <- ok
		}()
		t_alias := spawn fn [mut c_alias, target, cand_key, start] () {
			_ := <-start
			assert c_alias.register_image_alias(target, cand_key)
		}()
		start <- true
		start <- true
		pin_ok := <-pin_ch
		t_pin.wait()
		t_alias.wait()
		assert pin_ok, 'pin_rows_for_image must succeed while an alias registers (round ${round})'
		keys := c.img_hash_to_keys[target] or {
			assert false, 'alias set missing for round ${round}'
			return
		}
		assert keys.len == 2, 'alias set must contain both keys (round ${round})'
		for k in keys {
			decoded := vision_cache_key_decode(k) or { panic(err.msg()) }
			assert c.pinned_rows(decoded) == 3, 'every alias must be pinned atomically (round ${round}, key ${k})'
		}
		c.release_request(req_id)
		for k in keys {
			decoded := vision_cache_key_decode(k) or { panic(err.msg()) }
			assert c.pinned_rows(decoded) == 0, 'release must clear every alias pin (round ${round}, key ${k})'
		}
	}
}

fn test_vision_encoder_cache_release_request_atomic_with_alias_registration() {
	// Regression: release_request used to snapshot keys, drop both locks, then consume
	// per key; a concurrent register_image_alias could inherit the remaining pins onto a
	// brand-new alias after the snapshot and keep that alias pinned forever.
	for round in 0 .. 80 {
		target := u64(0xC000) + u64(round)
		alias_hash := u64(0xD000) + u64(round)
		base_key := 'rbase_${round}'
		cand_key := 'rcand_${round}'
		mut c_store := new_vision_encoder_cache(128, 4 * 1024 * 1024)
		mut c := &c_store
		assert c.put(base_key, cache_alias_tok(target))
		assert c.put(cand_key, cache_alias_tok(alias_hash))
		// Populate unrelated entries so release's key scan under the gate holds the lock
		// while the alias-registration thread contends for it.
		for k in 0 .. 48 {
			assert c.put('fill_${round}_${k}', cache_alias_tok(u64(0xF000) + u64(round * 64 + k)))
		}
		req_id := u64(12000 + round)
		assert c.pin_rows_for_image(target, req_id, 4)
		start := chan bool{cap: 2}
		mut c_rel := &c_store
		mut c_alias := &c_store
		t_rel := spawn fn [mut c_rel, req_id, start] () {
			_ := <-start
			c_rel.release_request(req_id)
		}()
		t_alias := spawn fn [mut c_alias, target, cand_key, start] () {
			_ := <-start
			assert c_alias.register_image_alias(target, cand_key)
		}()
		start <- true
		start <- true
		t_rel.wait()
		t_alias.wait()
		keys := c.img_hash_to_keys[target] or {
			assert false, 'alias set missing after release race (round ${round})'
			return
		}
		for k in keys {
			decoded := vision_cache_key_decode(k) or { panic(err.msg()) }
			assert c.pinned_rows(decoded) == 0, 'no alias may retain a released pin (round ${round}, key ${k})'
			entry := c.entries[k] or { continue }
			assert req_id !in entry.remaining_rows, 'released req must have no remaining pin entry (round ${round})'
			assert entry.total_pinned_rows == 0, 'pinned row total must be zero after release (round ${round})'
		}
	}

	// Deterministic alias-added-after-pin path: release must clear the inherited pin too.
	mut c2 := new_vision_encoder_cache(4, 4 * 1024 * 1024)
	assert c2.put('base', cache_alias_tok(u64(0xE001)))
	assert c2.put('alias', cache_alias_tok(u64(0xE002)))
	assert c2.pin_rows_for_image(u64(0xE001), 77, 2)
	assert c2.register_image_alias(u64(0xE001), 'alias')
	assert c2.pinned_rows('base') == 2 && c2.pinned_rows('alias') == 2
	c2.release_request(77)
	assert c2.pinned_rows('base') == 0 && c2.pinned_rows('alias') == 0
	assert !c2.is_image_pinned(u64(0xE001))
}

fn test_multimodal_cache_raw_registration_best_effort_preserves_embeds() {
	// Raw-image registration is auxiliary: capacity failure must fail the raw insert
	// without evicting embedding/sha entries, and raw eviction must only reclaim raw slots.
	mut c := new_multimodal_cache(ImagePatchConfig{ enabled: true, sysmem_cache_mb: 1 })
	sha := '0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef'
	emb := EncodedImageTokens{
		embeds_f16:  []u16{len: 300000, init: u16(0x3c00)} // 600 KB
		num_tokens:  4
		hidden_size: 4
		grid_t:      1
		grid_h:      2
		grid_w:      2
		img_hash:    u64(0x5151)
	}
	assert c.insert_embeds_with_sha256(u64(0x5151), sha, emb)
	assert c.get_embeds_by_sha256(sha) != none

	too_big := []u8{len: 2 * 1024 * 1024, init: 3}
	assert !c.insert_owned_image('raw:too_big', 4, too_big)
	assert c.get_embeds(u64(0x5151)) != none
	assert c.get_embeds_by_sha256(sha) != none

	small_raw := []u8{len: 300 * 1024, init: 1}
	assert c.insert_owned_image('raw:small', 4, small_raw)
	assert (c.get_image_tokens('raw:small') or { -1 }) == 4
	// 600 KB embed + 900 KB raw exceeds the 1 MiB limit; only the small raw entry may
	// be evicted and the new raw insert must fail without touching the embedding.
	big_raw := []u8{len: 900 * 1024, init: 2}
	assert !c.insert_owned_image('raw:big', 4, big_raw)
	assert c.get_image_tokens('raw:big') == none
	assert c.get_image_tokens('raw:small') == none
	assert c.get_embeds_by_sha256(sha) != none
	// Reuse: a small raw entry fits alongside nothing-ish and remains retrievable.
	reuse_raw := []u8{len: 100 * 1024, init: 4}
	assert c.insert_owned_image('raw:reuse', 7, reuse_raw)
	assert (c.get_image_tokens('raw:reuse') or { -1 }) == 7
	assert c.get_image_ptr('raw:reuse') != none
	c.release_image_ptr('raw:reuse')
	assert c.get_embeds_by_sha256(sha) != none
}

fn test_multimodal_cache_zero_mb_uses_safe_default_lru_cap() {
	mut c := new_multimodal_cache(ImagePatchConfig{ enabled: true, sysmem_cache_mb: 0 })
	assert c.cache_limit_unlocked() == default_multimodal_cache_bytes
	// Entries larger than the 512 MiB default cap must be rejected (never unbounded).
	assert !c.insert_image('raw:huge', 4, unsafe { nil }, default_multimodal_cache_bytes + 1)
	assert c.used_bytes == 0
	// Inserting 600 x 1 MiB raw metadata entries must trigger LRU eviction and stay <= 512 MiB.
	one_mb := u64(1024 * 1024)
	for i in 0 .. 600 {
		assert c.insert_image('raw:k_${i}', 4, unsafe { nil }, one_mb)
		assert c.used_bytes <= default_multimodal_cache_bytes
	}
	assert c.used_bytes == default_multimodal_cache_bytes
	assert c.get_image_tokens('raw:k_0') == none
	assert (c.get_image_tokens('raw:k_599') or { -1 }) == 4

	mut enc := new_vision_encoder_cache(64, 0)
	assert enc.max_bytes == default_multimodal_cache_bytes
}

fn test_vision_encoder_cache_full_pinned_cap_and_zero_row_purge() {
	mut enc := new_vision_encoder_cache(1, 1024 * 1024)
	tok1 := EncodedImageTokens{
		embeds_f16:  []u16{len: 16, init: u16(0x3c00)}
		num_tokens:  4
		hidden_size: 4
		grid_t:      1
		grid_h:      2
		grid_w:      2
		img_hash:    u64(0x1001)
	}
	tok2 := EncodedImageTokens{
		...tok1
		img_hash: u64(0x1002)
	}
	// Fill max_entries (1) and pin it so eviction cannot make room; inserting a 2nd key must fail.
	assert enc.put(u64(0x1001), tok1)
	assert enc.pin_rows_for_image(u64(0x1001), u64(77), 4)
	assert !enc.put(u64(0x1002), tok2)
	assert enc.entries.len == 1

	// Inject a stale remaining_rows[req_id] = 0 entry and verify release_request purges it.
	k1 := vision_cache_key_string(u64(0x1001))
	mut e1 := enc.entries[k1] or { panic('missing cached entry') }
	e1.remaining_rows[u64(99)] = 0
	enc.entries[k1] = e1
	enc.release_request(u64(99))
	e1_after := enc.entries[k1] or { panic('entry unexpectedly evicted') }
	assert u64(99) !in e1_after.remaining_rows
	enc.release_request(u64(77))

	// Re-inserting an identical owned image must succeed; conflicting bytes of same len must fail.
	mut mc := new_multimodal_cache(ImagePatchConfig{ enabled: true, sysmem_cache_mb: 1 })
	assert mc.insert_owned_image('raw:dup', 4, [u8(1), 2, 3])
	assert mc.insert_owned_image('raw:dup', 4, [u8(1), 2, 3])
	assert !mc.insert_owned_image('raw:dup', 4, [u8(1), 9, 3])
}
