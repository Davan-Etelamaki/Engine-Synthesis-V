// Deterministic Simulation Tester (DST) for DiffusionEngine and VramResidencyManager.
// Drives interleaved load_model (shared/unshared/missing/invalid-arch/bad-singlefile),
// adapter pin/unpin leases, evict_all_idle, evict_gpu_cache_lru, and unload_model across
// 6 fixed SplitMix64 seeds x 120 steps, asserting byte/lease/rollback invariants every step.
module integration

import media
import os
import diffusion.engine
import diffusion.gpu_weights

struct SplitMix64 {
mut:
	state u64
}

fn (mut rng SplitMix64) next_u64() u64 {
	rng.state += u64(0x9e3779b97f4a7c15)
	mut z := rng.state
	z = (z ^ (z >> 30)) * u64(0xbf58476d1ce4e5b9)
	z = (z ^ (z >> 27)) * u64(0x94d049bb133111eb)
	return z ^ (z >> 31)
}

fn (mut rng SplitMix64) next_int(n int) int {
	if n <= 0 {
		return 0
	}
	return int(rng.next_u64() % u64(n))
}

struct DstPinnedAdapter {
	lease media.ComponentLease
	role  media.ComponentRole
	size  u64
}

struct DstFixture {
	root           string
	models_dir     string
	shared_te_dir  string
	lora_dir       string
	embeddings_dir string
	controlnet_dir string
}

fn dst_write_text_file(path string, content string) {
	parent := os.dir(path)
	os.mkdir_all(parent) or { panic(err) }
	os.write_file(path, content) or { panic(err) }
}

fn dst_write_dummy_bytes(path string, size int) {
	parent := os.dir(path)
	os.mkdir_all(parent) or { panic(err) }
	// Write a minimal valid safetensors file (8-byte LE header len + JSON header + payload bytes).
	mut payload_len := if size >= 4 { size } else { 4 }
	payload_len = (payload_len / 4) * 4
	n_elems := payload_len / 4
	hdr_json := '{"w":{"dtype":"F32","shape":[${n_elems}],"data_offsets":[0,${payload_len}]}}'
	hdr_bytes := hdr_json.bytes()
	mut buf := []u8{len: 8 + hdr_bytes.len + payload_len}
	hdr_len := u64(hdr_bytes.len)
	for i in 0 .. 8 {
		buf[i] = u8((hdr_len >> (i * 8)) & 0xFF)
	}
	copy(mut buf[8..8 + hdr_bytes.len], hdr_bytes)
	os.write_file_array(path, buf) or { panic(err) }
}

fn dst_make_fixture(seed u64) DstFixture {
	root := os.join_path(os.temp_dir(), 'esv_diff_dst_${os.getpid()}_${seed}')
	os.rmdir_all(root) or {}
	models_dir := os.join_path(root, 'models')
	shared_te_dir := os.join_path(root, 'shared_te')
	lora_dir := os.join_path(root, 'loras')
	embeddings_dir := os.join_path(root, 'embeddings')
	controlnet_dir := os.join_path(root, 'controlnets')
	for d in [models_dir, shared_te_dir, lora_dir, embeddings_dir, controlnet_dir] {
		os.mkdir_all(d) or { panic(err) }
	}

	// Shared text encoder weights used by models configured with shared_te_dir.
	dst_write_dummy_bytes(os.join_path(shared_te_dir, 'te.safetensors'), 2048)

	// q21_a and q21_b share both shared_te and identical VAE payloads.
	dst_write_text_file(os.join_path(models_dir, 'q21_a', 'model_index.json'), '{"_class_name":"QwenImage21Pipeline","in_channels":64}')
	dst_write_dummy_bytes(os.join_path(models_dir, 'q21_a', 'backbone.safetensors'), 8192)
	dst_write_dummy_bytes(os.join_path(models_dir, 'q21_a', 'vae', 'diffusion_pytorch_model.safetensors'),
		1024)

	dst_write_text_file(os.join_path(models_dir, 'q21_b', 'model_index.json'), '{"_class_name":"QwenImage21Pipeline","in_channels":64}')
	dst_write_dummy_bytes(os.join_path(models_dir, 'q21_b', 'backbone.safetensors'), 9216)
	dst_write_dummy_bytes(os.join_path(models_dir, 'q21_b', 'vae', 'diffusion_pytorch_model.safetensors'),
		1024)

	// sdxl_a uses a distinct arch and distinct VAE size.
	dst_write_text_file(os.join_path(models_dir, 'sdxl_a', 'model_index.json'), '{"_class_name":"StableDiffusionXLPipeline","in_channels":4,"cross_attention_dim":2048}')
	dst_write_dummy_bytes(os.join_path(models_dir, 'sdxl_a', 'backbone.safetensors'), 7168)
	dst_write_dummy_bytes(os.join_path(models_dir, 'sdxl_a', 'vae', 'diffusion_pytorch_model.safetensors'),
		1536)

	// sd15_a uses a third arch and distinct VAE size.
	dst_write_text_file(os.join_path(models_dir, 'sd15_a', 'model_index.json'), '{"_class_name":"StableDiffusionPipeline","in_channels":4,"cross_attention_dim":768}')
	dst_write_dummy_bytes(os.join_path(models_dir, 'sd15_a', 'backbone.safetensors'), 5120)
	dst_write_dummy_bytes(os.join_path(models_dir, 'sd15_a', 'vae', 'diffusion_pytorch_model.safetensors'),
		768)

	// Invalid architecture directory with unrecognizable JSON.
	dst_write_text_file(os.join_path(models_dir, 'bad_arch', 'config.json'), '{"unknown_key":"mystery"}')
	dst_write_dummy_bytes(os.join_path(models_dir, 'bad_arch', 'weights.safetensors'), 4096)

	// Malformed single-file safetensors checkpoint.
	dst_write_text_file(os.join_path(models_dir, 'bad_sf.safetensors'), 'not_a_valid_safetensors_header')

	// Adapter files on disk for discovery and touch_controlnet.
	dst_write_dummy_bytes(os.join_path(lora_dir, 'lora_a.safetensors'), 1024)
	dst_write_dummy_bytes(os.join_path(lora_dir, 'lora_b.safetensors'), 1536)
	dst_write_dummy_bytes(os.join_path(lora_dir, 'lora_c.safetensors'), 512)
	dst_write_dummy_bytes(os.join_path(controlnet_dir, 'cn_canny.safetensors'), 1280)
	dst_write_dummy_bytes(os.join_path(controlnet_dir, 'cn_depth.safetensors'), 1792)
	dst_write_dummy_bytes(os.join_path(controlnet_dir, 'cn_pose.safetensors'), 768)

	return DstFixture{
		root:           root
		models_dir:     models_dir
		shared_te_dir:  shared_te_dir
		lora_dir:       lora_dir
		embeddings_dir: embeddings_dir
		controlnet_dir: controlnet_dir
	}
}

fn dst_cleanup_fixture(fx &DstFixture) {
	os.rmdir_all(fx.root) or {}
}

fn dst_fail(seed u64, step int, op string, msg string) {
	assert false, '[seed=${seed} step=${step} op=${op}] ${msg}'
}

fn dst_pinned_bytes(pins []DstPinnedAdapter) (u64, u64, map[string]int) {
	mut lora_b := u64(0)
	mut cn_b := u64(0)
	mut keys := map[string]int{}
	for p in pins {
		k := '${p.role.str()}:${p.lease.id}'
		prev := keys[k] or { 0 }
		if prev == 0 {
			if p.role == .lora {
				lora_b += p.size
			} else if p.role == .controlnet {
				cn_b += p.size
			}
		}
		keys[k] = prev + 1
	}
	return lora_b, cn_b, keys
}

fn dst_check_invariants(e &engine.DiffusionEngine, pins []DstPinnedAdapter, gpu_pinned_lora map[string]bool, gpu_pinned_cn map[string]bool, seed u64, step int, op string) bool {
	st := e.residency.stats()
	pin_lora_b, pin_cn_b, pin_keys := dst_pinned_bytes(pins)

	// No underflow / role sum cannot exceed total resident_bytes.
	if st.lora_resident_bytes > st.resident_bytes {
		dst_fail(seed, step, op, 'lora_resident_bytes (${st.lora_resident_bytes}) > resident_bytes (${st.resident_bytes})')
	}
	if st.controlnet_resident_bytes > st.resident_bytes {
		dst_fail(seed, step, op, 'controlnet_resident_bytes (${st.controlnet_resident_bytes}) > resident_bytes (${st.resident_bytes})')
	}
	if st.lora_resident_bytes > max_u64 - st.controlnet_resident_bytes {
		dst_fail(seed, step, op, 'lora + controlnet resident_bytes overflow')
	}
	if st.lora_resident_bytes + st.controlnet_resident_bytes > st.resident_bytes {
		dst_fail(seed, step, op, 'lora (${st.lora_resident_bytes}) + controlnet (${st.controlnet_resident_bytes}) > resident_bytes (${st.resident_bytes})')
	}

	// Pinned adapters must remain resident and accounted for in byte totals.
	if st.lora_resident_bytes < pin_lora_b {
		dst_fail(seed, step, op, 'lora_resident_bytes (${st.lora_resident_bytes}) < pinned (${pin_lora_b})')
	}
	if st.controlnet_resident_bytes < pin_cn_b {
		dst_fail(seed, step, op, 'controlnet_resident_bytes (${st.controlnet_resident_bytes}) < pinned (${pin_cn_b})')
	}

	// Budget bounds must hold when configured.
	if st.budget_bytes > 0 && st.resident_bytes > st.budget_bytes {
		dst_fail(seed, step, op, 'resident_bytes (${st.resident_bytes}) exceeds budget_bytes (${st.budget_bytes})')
	}
	if st.lora_cache_bytes > 0 && st.lora_resident_bytes > st.lora_cache_bytes {
		dst_fail(seed, step, op, 'lora_resident_bytes (${st.lora_resident_bytes}) exceeds lora_cache_bytes (${st.lora_cache_bytes})')
	}
	if st.controlnet_cache_bytes > 0 && st.controlnet_resident_bytes > st.controlnet_cache_bytes {
		dst_fail(seed, step, op, 'controlnet_resident_bytes (${st.controlnet_resident_bytes}) exceeds controlnet_cache_bytes (${st.controlnet_cache_bytes})')
	}

	// Active model state and lease consistency.
	if e.has_active_model {
		if e.active_model.len == 0 {
			dst_fail(seed, step, op, 'has_active_model=true but active_model is empty')
		}
		if e.active_leases.len == 0 {
			dst_fail(seed, step, op, 'has_active_model=true (${e.active_model}) but active_leases is empty')
		}
	} else {
		if e.active_model.len != 0 {
			dst_fail(seed, step, op, 'has_active_model=false but active_model=${e.active_model}')
		}
		if e.active_leases.len != 0 {
			dst_fail(seed, step, op, 'has_active_model=false but active_leases.len=${e.active_leases.len}')
		}
	}

	// Leased component count must stay bounded by unique live lease handles.
	total_handles := e.active_leases.len + pins.len
	if st.leased_components > total_handles {
		dst_fail(seed, step, op, 'leased_components (${st.leased_components}) > total lease handles (${total_handles})')
	}
	if total_handles == 0 && st.leased_components != 0 {
		dst_fail(seed, step, op, 'leased_components (${st.leased_components}) != 0 with zero lease handles')
	}
	if total_handles > 0 && st.leased_components == 0 {
		dst_fail(seed, step, op, 'leased_components == 0 with ${total_handles} live lease handles')
	}
	if st.leased_components > st.active_components {
		dst_fail(seed, step, op, 'leased_components (${st.leased_components}) > active_components (${st.active_components})')
	}
	if st.active_components == 0 && st.resident_bytes != 0 {
		dst_fail(seed, step, op, 'active_components == 0 but resident_bytes=${st.resident_bytes}')
	}
	if pin_keys.len > 0 && st.active_components == 0 {
		dst_fail(seed, step, op, 'pinned adapters exist (${pin_keys.len}) but active_components == 0')
	}

	// Synthetic GPU adapter caches must stay aligned with their LRU metadata maps.
	if e.gpu_lora_cache.len != e.lora_lru.len {
		// Allow touch_controlnet/touch_lora metadata without GPU cache entry,
		// but every GPU cache key must have an LRU entry and pinned keys must survive.
		for k, _ in e.gpu_lora_cache {
			if k !in e.lora_lru {
				dst_fail(seed, step, op, 'gpu_lora_cache key ${k} missing from lora_lru')
			}
		}
	}
	for k, is_pin in gpu_pinned_lora {
		if is_pin && k !in e.gpu_lora_cache {
			dst_fail(seed, step, op, 'pinned gpu_lora_cache key ${k} was evicted')
		}
	}
	for k, _ in e.gpu_controlnet_cache {
		if k !in e.controlnet_lru {
			dst_fail(seed, step, op, 'gpu_controlnet_cache key ${k} missing from controlnet_lru')
		}
	}
	for k, is_pin in gpu_pinned_cn {
		if is_pin && k !in e.gpu_controlnet_cache {
			dst_fail(seed, step, op, 'pinned gpu_controlnet_cache key ${k} was evicted')
		}
	}
	return true
}

fn dst_assert_fully_drained(e &engine.DiffusionEngine, seed u64, step int, op string) bool {
	st := e.residency.stats()
	if e.has_active_model {
		dst_fail(seed, step, op, 'expected !has_active_model after unload+drain, got active=${e.active_model}')
	}
	if e.active_model.len != 0 {
		dst_fail(seed, step, op, 'expected empty active_model after unload+drain, got ${e.active_model}')
	}
	if e.active_leases.len != 0 {
		dst_fail(seed, step, op, 'expected active_leases.len == 0 after unload+drain, got ${e.active_leases.len}')
	}
	if st.resident_bytes != 0 {
		dst_fail(seed, step, op, 'expected resident_bytes == 0 after unload+drain, got ${st.resident_bytes}')
	}
	if st.lora_resident_bytes != 0 {
		dst_fail(seed, step, op, 'expected lora_resident_bytes == 0 after unload+drain, got ${st.lora_resident_bytes}')
	}
	if st.controlnet_resident_bytes != 0 {
		dst_fail(seed, step, op, 'expected controlnet_resident_bytes == 0 after unload+drain, got ${st.controlnet_resident_bytes}')
	}
	if st.leased_components != 0 {
		dst_fail(seed, step, op, 'expected leased_components == 0 after unload+drain, got ${st.leased_components}')
	}
	if st.active_components != 0 {
		dst_fail(seed, step, op, 'expected active_components == 0 after unload+drain, got ${st.active_components}')
	}
	return true
}

fn dst_drain_all_pins(mut e engine.DiffusionEngine, mut pins []DstPinnedAdapter, mut gpu_pinned_lora map[string]bool, mut gpu_pinned_cn map[string]bool, seed u64, step int) {
	for p in pins {
		e.residency.release(p.lease) or {
			dst_fail(seed, step, 'drain_pin', 'failed to release pinned lease ${p.lease.id}: ${err}')
		}
	}
	pins.clear()
	gpu_pinned_lora.clear()
	gpu_pinned_cn.clear()
	on_evict := fn [mut e] (id string, role media.ComponentRole, sz u64) {
		_ = sz
		e.evict_cached_adapter_by_id(id, role)
	}
	_ = e.residency.evict_all_idle(on_evict)
}

fn dst_leases_equal(a []media.ComponentLease, b []media.ComponentLease) bool {
	if a.len != b.len {
		return false
	}
	for i := 0; i < a.len; i++ {
		if a[i].id != b[i].id || a[i].role != b[i].role || a[i].epoch != b[i].epoch {
			return false
		}
	}
	return true
}

fn test_diffusion_engine_and_residency_dst_6_seeds_120_steps() {
	seeds := [
		u64(0x51a7f10000000001),
		u64(0x51a7f10000000002),
		u64(0x51a7f10000000003),
		u64(0x51a7f10000000004),
		u64(0x51a7f10000000005),
		u64(0x51a7f10000000006),
	]
	// Valid models sharing/unsharing TE+VAE plus missing, empty, invalid-arch, and corrupt single-file targets.
	model_pool := [
		'q21_a',
		'q21_b',
		'sdxl_a',
		'sd15_a',
		'does_not_exist',
		'bad_arch',
		'bad_sf',
		'',
	]
	lora_names := ['lora_a', 'lora_b', 'lora_c']
	lora_sizes := [u64(1024), u64(1536), u64(512)]
	cn_names := ['cn_canny', 'cn_depth', 'cn_pose']
	cn_sizes := [u64(1280), u64(1792), u64(768)]

	mut total_steps := 0
	mut total_invariant_checks := 0
	mut total_drain_checks := 0

	for seed_idx, seed in seeds {
		mut rng := SplitMix64{
			state: seed
		}
		fx := dst_make_fixture(seed)
		defer {
			dst_cleanup_fixture(&fx)
		}
		// Alternate between tight budgets (forces LRU eviction) and generous budgets.
		vram_budget := if seed_idx % 2 == 0 { u64(24576) } else { u64(65536) }
		lora_budget := if seed_idx % 2 == 0 { u64(3072) } else { u64(8192) }
		cn_budget := if seed_idx % 2 == 0 { u64(3584) } else { u64(8192) }

		mut e := engine.new_diffusion_engine(engine.DiffusionEngineConfig{
			models_dir:             fx.models_dir
			text_encoder_dir:       fx.shared_te_dir
			lora_dir:               fx.lora_dir
			embeddings_dir:         fx.embeddings_dir
			controlnet_dir:         fx.controlnet_dir
			vram_budget_bytes:      vram_budget
			lora_cache_bytes:       lora_budget
			controlnet_cache_bytes: cn_budget
		})
		_ = e.refresh_assets() or {
			// refresh_assets returns normally with report.errors for bad_arch/bad_sf; fail only on fatal error.
			dst_fail(seed, -1, 'refresh_assets', '${err}')
			return
		}

		mut pins := []DstPinnedAdapter{}
		mut gpu_pinned_lora := map[string]bool{}
		mut gpu_pinned_cn := map[string]bool{}
		mut gpu_seq := u64(1)

		for step := 0; step < 120; step++ {
			pick := rng.next_int(100)
			if pick < 32 {
				target := model_pool[rng.next_int(model_pool.len)]
				op := 'load_model(${target})'
				prev_model := e.active_model
				prev_has := e.has_active_model
				prev_arch := e.active_arch
				prev_leases := e.active_leases.clone()

				if status := e.load_model(target) {
					if !e.has_active_model || e.active_model != target || !status.loaded {
						dst_fail(seed, step, op, 'succeeded but active state mismatch: has=${e.has_active_model} active=${e.active_model} loaded=${status.loaded}')
					}
					if target in ['does_not_exist', 'bad_arch', 'bad_sf', ''] {
						dst_fail(seed, step, op, 'invalid target unexpectedly loaded')
					}
				} else {
					// Failed load_model must never corrupt active_model / has_active_model / active_leases.
					if e.has_active_model != prev_has {
						dst_fail(seed, step, op, 'failed load corrupted has_active_model: prev=${prev_has} now=${e.has_active_model}')
					}
					if e.active_model != prev_model {
						dst_fail(seed, step, op, 'failed load corrupted active_model: prev=${prev_model} now=${e.active_model}')
					}
					if prev_has && e.active_arch != prev_arch {
						dst_fail(seed, step, op, 'failed load corrupted active_arch: prev=${prev_arch} now=${e.active_arch}')
					}
					if !dst_leases_equal(e.active_leases, prev_leases) {
						dst_fail(seed, step, op, 'failed load corrupted active_leases: prev=${prev_leases.len} now=${e.active_leases.len}')
					}
				}
				assert dst_check_invariants(&e, pins, gpu_pinned_lora, gpu_pinned_cn, seed, step, op)
				total_invariant_checks++
			} else if pick < 52 {
				is_lora := rng.next_int(2) == 0
				idx := rng.next_int(lora_names.len)
				role := if is_lora {
					media.ComponentRole.lora
				} else {
					media.ComponentRole.controlnet
				}
				name := if is_lora { lora_names[idx] } else { cn_names[idx] }
				sz := if is_lora { lora_sizes[idx] } else { cn_sizes[idx] }
				op := 'pin(${role.str()}:${name})'

				// Skip duplicate id if already pinned so we also exercise distinct sizes;
				// occasionally allow same-fingerprint re-pin to test shared ref_count > 1.
				spec := media.ComponentSpec{
					id:          name
					role:        role
					fingerprint: '${role.str()}:${name}:${sz}'
					size_bytes:  sz
					path:        ''
					shared:      true
				}
				on_load := fn (s media.ComponentSpec) ! {
					_ = s
				}
				on_evict := fn [mut e] (id string, r media.ComponentRole, s u64) {
					_ = s
					e.evict_cached_adapter_by_id(id, r)
				}
				mut acquired := false
				if lease := e.residency.acquire(spec, on_load, on_evict) {
					pins << DstPinnedAdapter{
						lease: lease
						role:  role
						size:  sz
					}
					acquired = true
				}
				// Also populate synthetic GPU adapter cache entry (zero device ptrs) to fuzz LRU eviction.
				gpu_seq++
				if is_lora {
					if name !in e.gpu_lora_cache {
						e.gpu_lora_cache[name] = &gpu_weights.GpuModelWeights{
							total_vram_bytes: sz
						}
					}
					e.lora_lru[name] = engine.CachedAssetMeta{
						size_bytes: sz
						seq:        gpu_seq
					}
					if acquired && rng.next_int(2) == 0 {
						gpu_pinned_lora[name] = true
					}
				} else {
					if name !in e.gpu_controlnet_cache {
						e.gpu_controlnet_cache[name] = &gpu_weights.GpuModelWeights{
							total_vram_bytes: sz
						}
					}
					e.controlnet_lru[name] = engine.CachedAssetMeta{
						size_bytes: sz
						seq:        gpu_seq
					}
					if acquired && rng.next_int(2) == 0 {
						gpu_pinned_cn[name] = true
					}
				}
				assert dst_check_invariants(&e, pins, gpu_pinned_lora, gpu_pinned_cn, seed, step, op)
				total_invariant_checks++
			} else if pick < 68 {
				op := 'unpin'
				if pins.len > 0 {
					idx := rng.next_int(pins.len)
					p := pins[idx]
					e.residency.release(p.lease) or {
						dst_fail(seed, step, op, 'release failed for ${p.lease.id}: ${err}')
					}
					pins.delete(idx)
					if p.role == .lora {
						still_pinned := pins.any(it.role == .lora && it.lease.id == p.lease.id)
						if !still_pinned {
							gpu_pinned_lora.delete(p.lease.id)
						}
					} else if p.role == .controlnet {
						still_pinned := pins.any(it.role == .controlnet && it.lease.id == p.lease.id)
						if !still_pinned {
							gpu_pinned_cn.delete(p.lease.id)
						}
					}
				}
				assert dst_check_invariants(&e, pins, gpu_pinned_lora, gpu_pinned_cn, seed, step, op)
				total_invariant_checks++
			} else if pick < 80 {
				op := 'evict_all_idle'
				on_evict := fn [mut e] (id string, r media.ComponentRole, s u64) {
					_ = s
					e.evict_cached_adapter_by_id(id, r)
				}
				_ = e.residency.evict_all_idle(on_evict)
				// After evicting all idle entries, role bytes must equal exact pinned bytes.
				st := e.residency.stats()
				pin_lora_b, pin_cn_b, _ := dst_pinned_bytes(pins)
				if st.lora_resident_bytes != pin_lora_b {
					dst_fail(seed, step, op, 'lora_resident_bytes (${st.lora_resident_bytes}) != pinned (${pin_lora_b}) after evict_all_idle')
				}
				if st.controlnet_resident_bytes != pin_cn_b {
					dst_fail(seed, step, op, 'controlnet_resident_bytes (${st.controlnet_resident_bytes}) != pinned (${pin_cn_b}) after evict_all_idle')
				}
				assert dst_check_invariants(&e, pins, gpu_pinned_lora, gpu_pinned_cn, seed, step, op)
				total_invariant_checks++
			} else if pick < 90 {
				op := 'evict_gpu_cache_lru'
				engine.evict_gpu_cache_lru(mut e.gpu_lora_cache, mut e.lora_lru, lora_budget,
					gpu_pinned_lora, unsafe { nil })
				engine.evict_gpu_cache_lru(mut e.gpu_controlnet_cache, mut e.controlnet_lru, cn_budget,
					gpu_pinned_cn, unsafe { nil })
				// Verify every pinned key survived LRU eviction.
				assert dst_check_invariants(&e, pins, gpu_pinned_lora, gpu_pinned_cn, seed, step, op)
				total_invariant_checks++
			} else {
				op := 'unload_model'
				was_active := e.has_active_model
				res_err := if _ := e.unload_model('') { '' } else { err.msg() }
				if was_active && res_err.len > 0 {
					dst_fail(seed, step, op, 'unload_model failed while active: ${res_err}')
				}
				if !was_active && res_err.len == 0 {
					dst_fail(seed, step, op, 'unload_model unexpectedly succeeded when idle')
				}
				// unload_model always calls free_all_gpu_resources, clearing GPU adapter caches;
				// residency pins remain live and must still be protected by VramResidencyManager.
				gpu_pinned_lora.clear()
				gpu_pinned_cn.clear()
				assert dst_check_invariants(&e, pins, gpu_pinned_lora, gpu_pinned_cn, seed, step, op)
				total_invariant_checks++
				// Periodically drain pins after unload and assert exact zero residency.
				if step % 2 == 0 || pins.len == 0 {
					dst_drain_all_pins(mut e, mut pins, mut gpu_pinned_lora, mut gpu_pinned_cn,
						seed, step)
					assert dst_assert_fully_drained(&e, seed, step, op)
					total_drain_checks++
				}
			}
			total_steps++
		}

		// End-of-seed teardown invariant: unload + drain pins must hit exact zeros.
		if e.has_active_model {
			e.unload_model('') or {
				dst_fail(seed, 120, 'final_unload', 'unload_model failed: ${err}')
			}
		}
		dst_drain_all_pins(mut e, mut pins, mut gpu_pinned_lora, mut gpu_pinned_cn, seed, 120)
		assert dst_assert_fully_drained(&e, seed, 120, 'final_drain')
		total_drain_checks++
	}
	assert total_steps == seeds.len * 120
	assert total_invariant_checks == total_steps
	assert total_drain_checks >= seeds.len
}
