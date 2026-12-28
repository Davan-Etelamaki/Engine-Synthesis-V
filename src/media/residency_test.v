// Unit tests for VramResidencyManager and MediaPipelineRegistry.
// Verifies shared-component reuse on base-model swap, LRU eviction ordering for LoRAs
// and ControlNets, leased-component eviction refusal, zero byte drift across 100 swaps,
// staged vs resident mode selection, mtime-validated dir refresh, and registry CRUD.
module media

import os

struct TestEventLog {
mut:
	loaded  []string
	evicted []string
}

fn test_shared_component_reuse_on_swap() {
	mut mgr := new_residency_manager(u64(1000), u64(200), u64(300))
	mut log := &TestEventLog{}
	on_load := fn [mut log] (s ComponentSpec) ! {
		log.loaded << '${s.role.str()}:${s.id}'
	}
	on_evict := fn [mut log] (id string, role ComponentRole, _ u64) {
		log.evicted << '${role.str()}:${id}'
	}

	te := ComponentSpec{
		id:          'te_shared'
		role:        .text_encoder
		fingerprint: 'fp_te_v1'
		size_bytes:  200
		shared:      true
	}
	vae := ComponentSpec{
		id:          'vae_shared'
		role:        .vae
		fingerprint: 'fp_vae_v1'
		size_bytes:  100
		shared:      true
	}
	bb_a := ComponentSpec{
		id:          'backbone_a'
		role:        .backbone
		fingerprint: 'fp_bb_a'
		size_bytes:  400
		shared:      false
	}

	leases_a := mgr.swap_model([te, vae, bb_a], on_load, on_evict) or {
		assert false, 'initial swap failed: ${err}'
		return
	}
	assert leases_a.len == 3
	assert log.loaded == ['text_encoder:te_shared', 'vae:vae_shared', 'backbone:backbone_a']
	assert log.evicted.len == 0
	assert mgr.stats().resident_bytes == u64(700)

	for l in leases_a {
		mgr.release(l) or {
			assert false, 'release failed: ${err}'
			return
		}
	}

	// Swap to model B sharing the exact same text_encoder and VAE fingerprints.
	te_b := ComponentSpec{
		id:          'te_alias_b'
		role:        .text_encoder
		fingerprint: 'fp_te_v1'
		size_bytes:  200
		shared:      true
	}
	vae_b := ComponentSpec{
		id:          'vae_alias_b'
		role:        .vae
		fingerprint: 'fp_vae_v1'
		size_bytes:  100
		shared:      true
	}
	bb_b := ComponentSpec{
		id:          'backbone_b'
		role:        .backbone
		fingerprint: 'fp_bb_b'
		size_bytes:  450
		shared:      false
	}

	leases_b := mgr.swap_model([te_b, vae_b, bb_b], on_load, on_evict) or {
		assert false, 'second swap failed: ${err}'
		return
	}
	assert leases_b.len == 3
	// Only backbone_b loaded; te and vae reused without reloading.
	assert log.loaded == ['text_encoder:te_shared', 'vae:vae_shared', 'backbone:backbone_a',
		'backbone:backbone_b']
	assert log.evicted == ['backbone:backbone_a']
	st := mgr.stats()
	assert st.resident_bytes == u64(750)
	assert st.reuse_count == u64(2)
	assert st.load_count == u64(4)
	assert st.evict_count == u64(1)
	for l in leases_b {
		mgr.release(l) or {
			assert false, 'release b failed: ${err}'
			return
		}
	}
}

fn test_lru_eviction_lora_and_controlnet() {
	mut mgr := new_residency_manager(u64(1000), u64(200), u64(200))
	mut log := &TestEventLog{}
	noop_load := fn (_ ComponentSpec) ! {}
	on_evict := fn [mut log] (id string, role ComponentRole, _ u64) {
		log.evicted << '${role.str()}:${id}'
	}

	l1 := mgr.acquire(ComponentSpec{
		id:          'lora1'
		role:        .lora
		fingerprint: 'l1'
		size_bytes:  100
		shared:      true
	}, noop_load, on_evict) or { panic(err) }
	l2 := mgr.acquire(ComponentSpec{
		id:          'lora2'
		role:        .lora
		fingerprint: 'l2'
		size_bytes:  100
		shared:      true
	}, noop_load, on_evict) or { panic(err) }
	// Release l1 first, then touch l2 last so l1 is LRU.
	mgr.release(l1) or { panic(err) }
	mgr.release(l2) or { panic(err) }

	l3 := mgr.acquire(ComponentSpec{
		id:          'lora3'
		role:        .lora
		fingerprint: 'l3'
		size_bytes:  100
		shared:      true
	}, noop_load, on_evict) or { panic(err) }
	assert log.evicted == ['lora:lora1']
	mgr.release(l3) or { panic(err) }

	// ControlNet LRU ordering with its own 200-byte cache cap.
	c1 := mgr.acquire(ComponentSpec{
		id:          'cn1'
		role:        .controlnet
		fingerprint: 'c1'
		size_bytes:  100
		shared:      true
	}, noop_load, on_evict) or { panic(err) }
	c2 := mgr.acquire(ComponentSpec{
		id:          'cn2'
		role:        .controlnet
		fingerprint: 'c2'
		size_bytes:  100
		shared:      true
	}, noop_load, on_evict) or { panic(err) }
	mgr.release(c2) or { panic(err) }
	mgr.release(c1) or { panic(err) } // c1 is now MRU, c2 is LRU.

	c3 := mgr.acquire(ComponentSpec{
		id:          'cn3'
		role:        .controlnet
		fingerprint: 'c3'
		size_bytes:  100
		shared:      true
	}, noop_load, on_evict) or { panic(err) }
	assert log.evicted == ['lora:lora1', 'controlnet:cn2']
	mgr.release(c3) or { panic(err) }
	assert mgr.stats().lora_resident_bytes == u64(200)
	assert mgr.stats().controlnet_resident_bytes == u64(200)
	assert mgr.stats().resident_bytes == u64(400)
}

fn test_refuse_evict_leased_component() {
	mut mgr := new_residency_manager(u64(500), u64(0), u64(0))
	mut log := &TestEventLog{}
	noop_load := fn (_ ComponentSpec) ! {}
	on_evict := fn [mut log] (id string, role ComponentRole, _ u64) {
		log.evicted << '${role.str()}:${id}'
	}

	lease := mgr.acquire(ComponentSpec{
		id:          'busy_bb'
		role:        .backbone
		fingerprint: 'busy'
		size_bytes:  400
	}, noop_load, on_evict) or { panic(err) }

	// Attempting to load 200 bytes when 400/500 is leased must fail cleanly.
	if _ := mgr.acquire(ComponentSpec{
		id:          'new_bb'
		role:        .backbone
		fingerprint: 'new'
		size_bytes:  200
	}, noop_load, on_evict) {
		assert false, 'expected eviction refusal for leased component'
	}
	assert log.evicted.len == 0
	assert mgr.stats().resident_bytes == u64(400)
	assert mgr.stats().leased_components == 1

	// Releasing enables subsequent eviction & load.
	mgr.release(lease) or { panic(err) }
	new_lease := mgr.acquire(ComponentSpec{
		id:          'new_bb'
		role:        .backbone
		fingerprint: 'new'
		size_bytes:  200
	}, noop_load, on_evict) or { panic(err) }
	assert log.evicted == ['backbone:busy_bb']
	assert mgr.stats().resident_bytes == u64(200)
	mgr.release(new_lease) or { panic(err) }
}

fn test_zero_byte_drift_100_swaps() {
	mut mgr := new_residency_manager(u64(1024), u64(256), u64(256))
	noop_load := fn (_ ComponentSpec) ! {}
	noop_evict := fn (_ string, _ ComponentRole, _ u64) {}

	for i := 0; i < 100; i++ {
		bb_sz := u64(300 + (i % 7) * 25)
		te_fp := if i % 3 == 0 { 'te_a' } else { 'te_b' }
		specs := [
			ComponentSpec{
				id:          'te_${te_fp}'
				role:        .text_encoder
				fingerprint: te_fp
				size_bytes:  150
				shared:      true
			},
			ComponentSpec{
				id:          'vae_common'
				role:        .vae
				fingerprint: 'vae_0'
				size_bytes:  100
				shared:      true
			},
			ComponentSpec{
				id:          'bb_${i}'
				role:        .backbone
				fingerprint: 'bb_${i}'
				size_bytes:  bb_sz
				shared:      false
			},
		]
		leases := mgr.swap_model(specs, noop_load, noop_evict) or {
			assert false, 'swap ${i} failed: ${err}'
			return
		}
		for l in leases {
			mgr.release(l) or {
				assert false, 'release ${i} failed: ${err}'
				return
			}
		}
		st := mgr.stats()
		assert st.leased_components == 0
		assert st.resident_bytes <= u64(1024)
		// Exact drift check: resident_bytes must equal sum of active component sizes.
		mut sum := u64(0)
		for _, e in mgr.entries {
			sum += e.size_bytes
		}
		assert st.resident_bytes == sum
	}
	assert mgr.stats().active_components >= 3
}

fn test_select_mode_resident_vs_staged() {
	mut mgr := new_residency_manager(u64(16 * 1024), u64(2048), u64(2048))
	assert mgr.select_mode(u64(8 * 1024)) == .resident
	assert mgr.select_mode(u64(16 * 1024)) == .resident
	assert mgr.select_mode(u64(16 * 1024 + 1)) == .staged
}

fn test_hot_dir_refresh() {
	base := os.join_path(os.temp_dir(), 'esv_media_residency_test_${os.getpid()}')
	models_dir := os.join_path(base, 'models')
	lora_dir := os.join_path(base, 'loras')
	emb_dir := os.join_path(base, 'embeddings')
	cn_dir := os.join_path(base, 'controlnet')
	missing_dir := os.join_path(base, 'nonexistent')
	os.mkdir_all(models_dir) or { panic(err) }
	os.mkdir_all(lora_dir) or { panic(err) }
	os.mkdir_all(emb_dir) or { panic(err) }
	os.mkdir_all(cn_dir) or { panic(err) }
	defer {
		os.rmdir_all(base) or {}
	}

	// Missing directory is gracefully ignored.
	mut mgr := new_residency_manager(u64(4096), u64(512), u64(512))
	mgr.configure_dirs(missing_dir, lora_dir, emb_dir, cn_dir)
	assert (mgr.refresh() or { panic(err) }) == 0

	// Populate assets and refresh.
	mgr.configure_dirs(models_dir, lora_dir, emb_dir, cn_dir)
	model_sub := os.join_path(models_dir, 'alpha_model')
	os.mkdir_all(model_sub) or { panic(err) }
	os.write_file(os.join_path(model_sub, 'config.json'), '{}') or { panic(err) }
	os.write_file(os.join_path(lora_dir, 'style_a.safetensors'), '0123456789') or { panic(err) }
	os.write_file(os.join_path(emb_dir, 'tok_a.safetensors'), 'abcd') or { panic(err) }
	os.write_file(os.join_path(cn_dir, 'edge_a.safetensors'), 'xyz') or { panic(err) }
	// Non-safetensors loose file must be ignored.
	os.write_file(os.join_path(lora_dir, 'notes.txt'), 'ignore me') or { panic(err) }

	added := mgr.refresh() or { panic(err) }
	assert added == 4
	assert mgr.list_assets(.backbone).len == 1
	assert mgr.list_assets(.lora).len == 1
	assert mgr.list_assets(.lora)[0].size_bytes == u64(10)
	assert mgr.list_assets(.embedding).len == 1
	assert mgr.list_assets(.controlnet).len == 1

	// Second refresh with no changes reports 0 updates.
	assert (mgr.refresh() or { panic(err) }) == 0

	// Modify LoRA size and verify change detection.
	os.write_file(os.join_path(lora_dir, 'style_a.safetensors'), '0123456789abcdef') or {
		panic(err)
	}
	assert (mgr.refresh() or { panic(err) }) == 1
	assert mgr.list_assets(.lora)[0].size_bytes == u64(16)
}

fn test_media_pipeline_registry() {
	mut reg := new_pipeline_registry()
	reg.register(MediaPipelineInfo{
		id:                  'img-main'
		kind:                .image
		arch:                'qwen_image_21'
		supports_rgba:       true
		supports_edit:       true
		supports_controlnet: true
	}) or { panic(err) }
	reg.register(MediaPipelineInfo{
		id:   'audio-main'
		kind: .audio
		arch: 'omni_audio'
	}) or { panic(err) }

	assert reg.list().len == 2
	assert reg.list_by_kind(.image).len == 1
	assert reg.list_by_kind(.image)[0].id == 'img-main'
	assert reg.list_by_kind(.audio).len == 1
	assert reg.list_by_kind(.audio)[0].id == 'audio-main'
	img_info := reg.get('img-main') or {
		assert false, 'missing img-main'
		return
	}
	assert img_info.supports_rgba
	assert reg.unregister('audio-main')
	assert !reg.unregister('audio-main')
	assert reg.list().len == 1
}

fn test_evict_all_idle_clears_shared_and_keeps_leased() {
	mut mgr := new_residency_manager(u64(2000), u64(500), u64(500))
	mut log := &TestEventLog{}
	noop_load := fn (_ ComponentSpec) ! {}
	on_evict := fn [mut log] (id string, role ComponentRole, _ u64) {
		log.evicted << '${role.str()}:${id}'
	}

	l_te := mgr.acquire(ComponentSpec{
		id:          'te_shared'
		role:        .text_encoder
		fingerprint: 'fp_te'
		size_bytes:  300
		shared:      true
	}, noop_load, on_evict) or { panic(err) }
	l_vae := mgr.acquire(ComponentSpec{
		id:          'vae_shared'
		role:        .vae
		fingerprint: 'fp_vae'
		size_bytes:  200
		shared:      true
	}, noop_load, on_evict) or { panic(err) }
	l_bb := mgr.acquire(ComponentSpec{
		id:          'bb_active'
		role:        .backbone
		fingerprint: 'fp_bb'
		size_bytes:  500
		shared:      false
	}, noop_load, on_evict) or { panic(err) }

	// Release shared TE and non-shared backbone, keep VAE leased.
	mgr.release(l_te) or { panic(err) }
	mgr.release(l_bb) or { panic(err) }
	assert mgr.stats().resident_bytes == u64(1000)

	evicted_first := mgr.evict_all_idle(on_evict)
	assert evicted_first == 2
	assert log.evicted == ['backbone:bb_active', 'text_encoder:te_shared']
	st_mid := mgr.stats()
	assert st_mid.resident_bytes == u64(200)
	assert st_mid.active_components == 1
	assert st_mid.leased_components == 1
	assert st_mid.evict_count == u64(2)

	// Releasing the last leased shared component enables full eviction to 0 bytes.
	mgr.release(l_vae) or { panic(err) }
	evicted_second := mgr.evict_all_idle(on_evict)
	assert evicted_second == 1
	assert log.evicted == ['backbone:bb_active', 'text_encoder:te_shared', 'vae:vae_shared']
	st_end := mgr.stats()
	assert st_end.resident_bytes == u64(0)
	assert st_end.active_components == 0
	assert st_end.leased_components == 0
	assert st_end.evict_count == u64(3)
}

fn test_refresh_excludes_support_subdirs_from_backbone() {
	base := os.join_path(os.temp_dir(), 'esv_media_residency_exclude_test_${os.getpid()}')
	models_dir := os.join_path(base, 'models')
	lora_dir := os.join_path(models_dir, 'loras')
	emb_dir := os.join_path(models_dir, 'embeddings')
	controlnets_dir := os.join_path(models_dir, 'controlnets')
	custom_cn_dir := os.join_path(models_dir, 'my_custom_cn')
	te_dir := os.join_path(models_dir, 'text_encoders')
	tok_dir := os.join_path(models_dir, 'tokenizer')
	vae_dir := os.join_path(models_dir, 'vae')
	upper_te_dir := os.join_path(models_dir, 'Text_Encoder')
	preprocessors_dir := os.join_path(models_dir, 'preprocessors')
	preprocessor_dir := os.join_path(models_dir, 'preprocessor')
	valid_dir_model := os.join_path(models_dir, 'valid_bundle_model')
	for d in [lora_dir, emb_dir, controlnets_dir, custom_cn_dir, te_dir, tok_dir, vae_dir,
		upper_te_dir, preprocessors_dir, preprocessor_dir, valid_dir_model] {
		os.mkdir_all(d) or { panic(err) }
	}
	defer {
		os.rmdir_all(base) or {}
	}

	// Populate every support subdir with files that would otherwise trigger subdir discovery.
	os.write_file(os.join_path(lora_dir, 'style_lora.safetensors'), 'lora-weights') or { panic(err) }
	os.write_file(os.join_path(emb_dir, 'embed_tok.safetensors'), 'emb-weights') or { panic(err) }
	os.write_file(os.join_path(controlnets_dir, 'default_cn.safetensors'), 'cn-weights') or {
		panic(err)
	}
	os.write_file(os.join_path(controlnets_dir, 'config.json'), '{}') or { panic(err) }
	os.write_file(os.join_path(custom_cn_dir, 'custom_cn.safetensors'), 'custom-cn') or {
		panic(err)
	}
	os.write_file(os.join_path(custom_cn_dir, 'config.json'), '{}') or { panic(err) }
	os.write_file(os.join_path(te_dir, 'te.safetensors'), 'te-weights') or { panic(err) }
	os.write_file(os.join_path(te_dir, 'config.json'), '{}') or { panic(err) }
	os.write_file(os.join_path(upper_te_dir, 'config.json'), '{}') or { panic(err) }
	os.write_file(os.join_path(tok_dir, 'tokenizer.json'), '{}') or { panic(err) }
	os.write_file(os.join_path(tok_dir, 'config.json'), '{}') or { panic(err) }
	os.write_file(os.join_path(vae_dir, 'vae.safetensors'), 'vae-weights') or { panic(err) }
	os.write_file(os.join_path(vae_dir, 'config.json'), '{}') or { panic(err) }
	os.write_file(os.join_path(preprocessors_dir, 'depth.safetensors'), 'depth-weights') or {
		panic(err)
	}
	os.write_file(os.join_path(preprocessors_dir, 'config.json'), '{}') or { panic(err) }
	os.write_file(os.join_path(preprocessor_dir, 'config.json'), '{}') or { panic(err) }
	// One real backbone model file and one valid nested model dir directly in models_dir.
	os.write_file(os.join_path(models_dir, 'real_model.safetensors'), 'real-backbone') or {
		panic(err)
	}
	os.write_file(os.join_path(valid_dir_model, 'model_index.json'), '{}') or { panic(err) }
	os.write_file(os.join_path(valid_dir_model, 'diffusion_pytorch_model.safetensors'), 'bundle-w') or {
		panic(err)
	}

	mut mgr := new_residency_manager(u64(4096), u64(512), u64(512))
	mgr.configure_dirs(models_dir, lora_dir, emb_dir, custom_cn_dir)
	changed := mgr.refresh() or { panic(err) }
	assert changed == 5

	backbones := mgr.list_assets(.backbone)
	assert backbones.len == 2
	assert backbones[0].name == 'real_model.safetensors'
	assert backbones[1].name == 'valid_bundle_model'
	assert !backbones.any(it.name == 'preprocessors' || it.name == 'preprocessor')

	loras := mgr.list_assets(.lora)
	assert loras.len == 1
	assert loras[0].name == 'style_lora.safetensors'

	embeddings := mgr.list_assets(.embedding)
	assert embeddings.len == 1
	assert embeddings[0].name == 'embed_tok.safetensors'

	controlnets := mgr.list_assets(.controlnet)
	assert controlnets.len == 1
	assert controlnets[0].name == 'custom_cn.safetensors'
}

fn test_refresh_discovers_symlinked_files_and_dirs_while_excluding_controlnets() {
	base := os.join_path(os.temp_dir(), 'esv_media_residency_symlink_test_${os.getpid()}')
	models_dir := os.join_path(base, 'models')
	ext_dir := os.join_path(base, 'external')
	ext_model_dir := os.join_path(ext_dir, 'linked_bundle')
	cn_dir := os.join_path(models_dir, 'controlnets')
	for d in [models_dir, ext_model_dir, cn_dir] {
		os.mkdir_all(d) or { panic(err) }
	}
	defer {
		os.rmdir_all(base) or {}
	}
	ext_file := os.join_path(ext_dir, 'linked_ckpt.safetensors')
	os.write_file(ext_file, 'weights-file') or { panic(err) }
	os.write_file(os.join_path(ext_model_dir, 'model_index.json'), '{}') or { panic(err) }
	os.write_file(os.join_path(ext_model_dir, 'diffusion_pytorch_model.safetensors'), 'bundle-w') or {
		panic(err)
	}
	os.write_file(os.join_path(cn_dir, 'cn_only.safetensors'), 'cn-w') or { panic(err) }
	os.write_file(os.join_path(cn_dir, 'config.json'), '{}') or { panic(err) }

	os.symlink(ext_file, os.join_path(models_dir, 'sym_model.safetensors')) or { panic(err) }
	os.symlink(ext_model_dir, os.join_path(models_dir, 'sym_model_dir')) or { panic(err) }

	// Fail-closed by default: escaping symlinks outside models_dir are rejected when allowed_model_roots is empty.
	configure_allowed_model_roots('')
	assert allowed_model_roots().len == 0
	mut mgr := new_residency_manager(u64(4096), u64(512), u64(512))
	mgr.configure_dirs(models_dir, '', '', cn_dir)
	_ = mgr.refresh() or { panic(err) }
	assert mgr.list_assets(.backbone).len == 0
	if _ := resolve_confined_safetensors_path(models_dir, 'sym_model.safetensors') {
		assert false, 'escaping symlink must be rejected when allowed_model_roots is empty'
	}

	// Explicit --allowed-model-roots permits operator-approved symlink target root.
	configure_allowed_model_roots(ext_dir)
	defer {
		configure_allowed_model_roots('')
	}
	roots := allowed_model_roots()
	assert roots.len == 1
	assert roots[0] == os.real_path(ext_dir)
	nested_dir := os.join_path(models_dir, 'nested_flux', 'transformer')
	os.mkdir_all(nested_dir) or { panic(err) }
	os.write_file(os.join_path(nested_dir, 'model.safetensors'), 'flux-w') or { panic(err) }

	changed := mgr.refresh() or { panic(err) }
	// cn_only.safetensors was already seen in the first refresh; 3 backbones are newly discovered.
	assert changed == 3

	backbones := mgr.list_assets(.backbone)
	assert backbones.len == 3
	assert backbones[0].name == 'nested_flux'
	assert backbones[0].size_bytes == u64('flux-w'.len)
	assert backbones[1].name == 'sym_model.safetensors'
	assert backbones[1].size_bytes == u64('weights-file'.len)
	assert backbones[2].name == 'sym_model_dir'
	assert backbones[2].size_bytes > u64(0)

	resolved := resolve_confined_safetensors_path(models_dir, 'sym_model.safetensors') or {
		panic('expected allowed-root symlink to resolve: ${err}')
	}
	assert resolved.ends_with('linked_ckpt.safetensors')
	for bad in ['/etc/passwd', '../escape.safetensors', 'a\\b.safetensors', 'a.bin', ''] {
		if _ := resolve_confined_safetensors_path(models_dir, bad) {
			assert false, 'expected rejection for ${bad}'
		}
	}

	cns := mgr.list_assets(.controlnet)
	assert cns.len == 1
	assert cns[0].name == 'cn_only.safetensors'

	// Direct path_is_inside_allowed_roots checks (in-root, allowed-root symlink, escape, empty).
	assert path_is_inside_allowed_roots(models_dir, os.join_path(nested_dir, 'model.safetensors'))
	assert path_is_inside_allowed_roots(models_dir, os.join_path(models_dir, 'sym_model.safetensors'))
	assert !path_is_inside_allowed_roots(models_dir, '/etc/hosts')
	assert !path_is_inside_allowed_roots('', os.join_path(nested_dir, 'model.safetensors'))
	assert !path_is_inside_allowed_roots(models_dir, os.join_path(models_dir, 'missing.safetensors'))
}

fn test_flux1_prefix_stripping_and_nested_dir_discovery() {
	assert strip_flux1_model_prefix('transformer/double_blocks.0.weight') == 'double_blocks.0.weight'
	assert strip_flux1_model_prefix('unet/input_blocks.0.0.weight') == 'input_blocks.0.0.weight'
	assert strip_flux1_model_prefix('model.diffusion_model.double_blocks.0.weight') == 'double_blocks.0.weight'
	assert strip_flux1_model_prefix('diffusion_model.single_blocks.0.linear1.weight') == 'single_blocks.0.linear1.weight'
	assert strip_flux1_model_prefix('transformer/model.diffusion_model.single_blocks.0.linear1.weight') == 'single_blocks.0.linear1.weight'
	assert strip_flux1_model_prefix('unet/diffusion_model.out.0.weight') == 'out.0.weight'
	assert strip_flux1_model_prefix('  transformer/diffusion_model.img_in.weight  ') == 'img_in.weight'
	assert strip_flux1_model_prefix('transformer/') == ''
	assert strip_flux1_model_prefix('unet/') == ''
	assert strip_flux1_model_prefix('model.diffusion_model.') == ''
	assert strip_flux1_model_prefix('diffusion_model.') == ''
	assert strip_flux1_model_prefix('transformer_blocks.0.weight') == 'transformer_blocks.0.weight'
	assert strip_flux1_model_prefix('diffusion_models/x.weight') == 'diffusion_models/x.weight'
	assert strip_flux1_model_prefix('text_encoder/model.weight') == 'text_encoder/model.weight'
	assert strip_flux1_model_prefix('vae/diffusion_pytorch_model.safetensors') == 'vae/diffusion_pytorch_model.safetensors'
	assert strip_flux1_model_prefix('') == ''

	base := os.join_path(os.temp_dir(), 'esv_media_flux1_nested_test_${os.getpid()}')
	models_dir := os.join_path(base, 'models')
	flux_root := os.join_path(models_dir, 'RealFlux_1.0b_Dev-EXL3-5bit')
	flux_5bit_tr := os.join_path(flux_root, '5bit', 'transformer')
	flux_unet_root := os.join_path(models_dir, 'sharded_flux.flux1')
	flux_unet_dir := os.join_path(flux_unet_root, 'unet')
	empty_dir := os.join_path(models_dir, 'empty_flux.flux1', '5bit', 'transformer')
	for d in [flux_5bit_tr, flux_unet_dir, empty_dir] {
		os.mkdir_all(d) or { panic(err) }
	}
	defer {
		os.rmdir_all(base) or {}
	}
	shard1 := 'flux-shard-1'
	shard2 := 'flux-shard-22'
	unet_w := 'unet-shard'
	os.write_file(os.join_path(flux_5bit_tr, 'diffusion_model.00001.safetensors'), shard1) or {
		panic(err)
	}
	os.write_file(os.join_path(flux_5bit_tr, 'model.diffusion_model.00002.safetensors'), shard2) or {
		panic(err)
	}
	os.write_file(os.join_path(flux_unet_dir, 'model.safetensors'), unet_w) or { panic(err) }

	mut mgr := new_residency_manager(u64(8192), u64(512), u64(512))
	mgr.configure_dirs(models_dir, '', '', '')
	changed := mgr.refresh() or { panic(err) }
	assert changed == 2

	backbones := mgr.list_assets(.backbone)
	assert backbones.len == 2
	assert backbones[0].name == 'RealFlux_1.0b_Dev-EXL3-5bit'
	assert backbones[0].size_bytes == u64(shard1.len + shard2.len)
	assert backbones[1].name == 'sharded_flux.flux1'
	assert backbones[1].size_bytes == u64(unet_w.len)
}

fn test_default_role_cache_budgets_accept_large_controlnet_and_fail_closed() {
	assert default_lora_cache_mb == 4096
	assert default_controlnet_cache_mb == 8192
	assert default_lora_cache_bytes == u64(4096) * 1024 * 1024
	assert default_controlnet_cache_bytes == u64(8192) * 1024 * 1024

	mut mgr := new_residency_manager(u64(0), default_lora_cache_bytes, default_controlnet_cache_bytes)
	mut log := &TestEventLog{}
	noop_load := fn (_ ComponentSpec) ! {}
	on_evict := fn [mut log] (id string, role ComponentRole, _ u64) {
		log.evicted << '${role.str()}:${id}'
	}

	// Real 2.57 GiB (2,755,341,352 B) and 4 GiB ControlNets fit concurrently within the 8 GiB default budget.
	cn_union_sz := u64(2_755_341_352)
	cn_4g_sz := u64(4) * 1024 * 1024 * 1024
	c1 := mgr.acquire(ComponentSpec{
		id:          'cn_union_2_57g'
		role:        .controlnet
		fingerprint: 'cn_union_2_57g'
		size_bytes:  cn_union_sz
		shared:      true
	}, noop_load, on_evict) or { panic('expected 2.57 GiB ControlNet to fit default budget: ${err}') }
	mgr.release(c1) or { panic(err) }

	c2 := mgr.acquire(ComponentSpec{
		id:          'cn_4g_a'
		role:        .controlnet
		fingerprint: 'cn_4g_a'
		size_bytes:  cn_4g_sz
		shared:      true
	}, noop_load, on_evict) or { panic('expected 4 GiB ControlNet to fit alongside 2.57 GiB: ${err}') }
	mgr.release(c2) or { panic(err) }
	assert log.evicted.len == 0
	assert mgr.stats().controlnet_resident_bytes == cn_union_sz + cn_4g_sz

	// Loading another 4 GiB ControlNet triggers LRU eviction of the oldest ControlNet (cn_union_2_57g).
	c3 := mgr.acquire(ComponentSpec{
		id:          'cn_4g_b'
		role:        .controlnet
		fingerprint: 'cn_4g_b'
		size_bytes:  cn_4g_sz
		shared:      true
	}, noop_load, on_evict) or { panic('expected LRU eviction to make room for second 4 GiB ControlNet: ${err}') }
	mgr.release(c3) or { panic(err) }
	assert log.evicted == ['controlnet:cn_union_2_57g']
	assert mgr.stats().controlnet_resident_bytes == cn_4g_sz * 2

	// Genuinely oversized ControlNet (> 8 GiB) still fails closed.
	mut cn_oversized := false
	if _ := mgr.acquire(ComponentSpec{
		id:          'cn_too_big'
		role:        .controlnet
		fingerprint: 'cn_too_big'
		size_bytes:  default_controlnet_cache_bytes + 1
		shared:      true
	}, noop_load, on_evict)
	{
		assert false, 'ControlNet exceeding 8 GiB role cache budget must fail closed'
	} else {
		cn_oversized = true
		assert err.msg().contains('exceeds role cache budget')
	}
	assert cn_oversized

	// Non-adapter roles (e.g. 6.3 GiB text_encoder, 8.1 GiB backbone) have no artificial role cap.
	te_sz := u64(6_764_573_491)
	te_lease := mgr.acquire(ComponentSpec{
		id:          'te_8b_exl3'
		role:        .text_encoder
		fingerprint: 'te_8b_exl3'
		size_bytes:  te_sz
		shared:      true
	}, noop_load, on_evict) or { panic('expected 6.3 GiB text_encoder to be accepted: ${err}') }
	mgr.release(te_lease) or { panic(err) }

	// Double-release on an already-released lease must fail closed.
	mut double_rel_failed := false
	mgr.release(te_lease) or {
		double_rel_failed = true
		assert err.msg().contains('double release')
	}
	assert double_rel_failed, 'double release must fail closed'

	// Releasing an unknown component lease must fail closed.
	mut unknown_rel_failed := false
	mgr.release(ComponentLease{
		id:    'never_acquired_component'
		role:  .controlnet
		epoch: 1
	}) or {
		unknown_rel_failed = true
		assert err.msg().contains('unknown component lease')
	}
	assert unknown_rel_failed, 'unknown component lease release must fail closed'
}

fn test_open_confined_safetensors_dirfd_rejects_escapes_and_non_regular() {
	base := os.join_path(os.temp_dir(), 'esv_l12_confined_${os.getpid()}')
	os.rmdir_all(base) or {}
	root := os.join_path(base, 'root')
	outside := os.join_path(base, 'outside')
	nested := os.join_path(root, 'sub')
	os.mkdir_all(nested) or { panic(err) }
	os.mkdir_all(outside) or { panic(err) }
	defer {
		os.rmdir_all(base) or {}
	}

	ok_file := os.join_path(nested, 'ok.safetensors')
	os.write_file(ok_file, 'safetensors-data') or { panic(err) }
	out_file := os.join_path(outside, 'secret.safetensors')
	os.write_file(out_file, 'outside-secret') or { panic(err) }
	sym_leaf := os.join_path(root, 'escape_leaf.safetensors')
	os.symlink(out_file, sym_leaf) or { panic(err) }
	sym_dir := os.join_path(root, 'escape_dir')
	os.symlink(outside, sym_dir) or { panic(err) }

	// Valid nested regular file succeeds.
	fd, resolved := open_confined_safetensors(root, 'sub/ok.safetensors') or { panic(err) }
	assert fd >= 0
	assert resolved.ends_with('/sub/ok.safetensors')
	assert C.close(fd) == 0

	// Reject .., leading /, backslash, wrong extension, symlink leaf, and symlink dir.
	bad_inputs := [
		'../outside/secret.safetensors',
		'/etc/passwd.safetensors',
		'sub\\ok.safetensors',
		'sub/ok.bin',
		'escape_leaf.safetensors',
		'escape_dir/secret.safetensors',
		'sub/./ok.safetensors',
		'sub//ok.safetensors',
	]
	for bad in bad_inputs {
		mut failed := false
		if bad_fd, _ := open_confined_safetensors(root, bad) {
			_ = C.close(bad_fd)
		} else {
			failed = true
		}
		assert failed, 'expected open_confined_safetensors to reject "${bad}"'
	}

	// Symlinked base_dir must remain accepted via resolve_confined_safetensors_path
	// while still rejecting symlinked rel_name entries.
	sym_base := os.join_path(base, 'sym_root')
	os.symlink(root, sym_base) or { panic(err) }
	resolved_sym_base := resolve_confined_safetensors_path(sym_base, 'sub/ok.safetensors') or {
		panic('expected symlinked base_dir to resolve cleanly: ${err}')
	}
	assert resolved_sym_base.ends_with('/sub/ok.safetensors')

	// fd-pinned handle remains bound to the original inode even after path replacement.
	mut handle := resolve_confined_safetensors_pinned(sym_base, 'sub/ok.safetensors') or {
		panic('expected resolve_confined_safetensors_pinned to succeed: ${err}')
	}
	assert handle.fd >= 0
	assert handle.path.ends_with('/sub/ok.safetensors')
	handle.verify_identity() or { panic('verify_identity failed on live handle: ${err}') }
	repl_file := os.join_path(nested, 'ok_new.safetensors')
	os.write_file(repl_file, 'replaced-bytes') or { panic(err) }
	os.mv(repl_file, ok_file) or { panic(err) }
	// Pinned fd still matches its original (dev, ino) despite path replacement.
	handle.verify_identity() or { panic('verify_identity must hold on unlinked pinned inode: ${err}') }
	handle.close() or { panic('handle close failed: ${err}') }
	// Second close is idempotent; verify_identity fails closed once closed.
	handle.close() or { panic('second handle close must be idempotent: ${err}') }
	mut closed_err := false
	handle.verify_identity() or { closed_err = true }
	assert closed_err
}
