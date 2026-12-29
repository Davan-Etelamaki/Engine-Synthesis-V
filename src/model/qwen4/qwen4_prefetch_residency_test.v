module qwen4

// Scope: inter-layer KV prefetch residency accounting and controller launch.
// Targets: kv_resident_pages_for_layer, kv_page_byte_layout, begin_oproj_prefetch.
// Invariants: resident set is derived from live KV plane geometry (never copied
// from the request list); non-resident next blocks launch a prefetch plan and
// advance prefetches_launched; fully resident blocks skip via hysteresis.

import kv.alloc
import loader.manifest
import model.qwen4.infra
import model.qwen4.runtime as q4rt

fn pref_test_model(kv_layers int, k_cap u64, ks_cap u64) Qwen4ExpModel {
	man := manifest.ModelManifest{
		cfg: manifest.ModelConfig{
			num_key_value_heads: 1
			head_dim:            16
		}
	}
	ls := [
		infra.LayerSpec{
			idx:     0
			kind:    .qsa_full_attention
			has_qsa: true
		},
		infra.LayerSpec{
			idx:     1
			kind:    .qsa_full_attention
			has_qsa: true
		},
	]
	kvb := infra.KvRuntimeBuffers{
		k_nvfp4:          voidptr(4096)
		k_scales_e4m3:    voidptr(8192)
		k_mean_fp16:      voidptr(12288)
		v_nvfp4:          voidptr(16384)
		v_scales_e4m3:    voidptr(20480)
		kv_num_layers:    kv_layers
		layer_k_stride:   k_cap * 2048
		layer_ks_stride:  ks_cap * 256
		layer_km_stride:  ks_cap * 32
		layer_v_stride:   k_cap * 2048
		layer_vs_stride:  ks_cap * 256
	}
	return Qwen4ExpModel{
		manifest: man
		layers:   ls
		kv_bufs:  kvb
		arenas:   &q4rt.Qwen4Arenas{
			manifest: man
			layers:   ls
			kv_bufs:  kvb
		}
	}
}

fn test_prefetch_resident_set_is_distinct_from_request_and_launches() {
	mut m := pref_test_model(2, 4, 4)
	// Default page_size=256, kv_heads=1, head_dim=16 -> k=2048, ks=256, km=32, v=2048, vs=256.
	n_layers, k_b, ks_b, km_b, v_b, vs_b, total := m.kv_page_byte_layout()
	assert n_layers == 2
	assert k_b == 2048 && ks_b == 256 && km_b == 32 && v_b == 2048 && vs_b == 256
	assert total == u64(2) * (2048 + 256 + 32 + 2048 + 256)

	req := [0, 1, 2, 3, 4, -1]
	resident := m.kv_resident_pages_for_layer(0, req)
	assert resident == [0, 1, 2, 3]
	// Layer index outside the KV plane set has no resident pages.
	assert m.kv_resident_pages_for_layer(2, req).len == 0
	// Missing device KV plane => nothing resident (fails closed, never rubber-stamped).
	mut broken := pref_test_model(2, 4, 4)
	broken.kv_bufs.k_nvfp4 = unsafe { nil }
	broken.sync_to_arenas()
	assert broken.kv_resident_pages_for_layer(0, req).len == 0

	mut ctrl := alloc.new_inter_layer_prefetch_controller(alloc.InterLayerPrefetchConfig{})
	// [4] is in the requested block table but outside the 4-page KV plane capacity.
	plan := ctrl.begin_oproj_prefetch(0, 4, [0, 4], [0])
	assert plan.should_prefetch
	assert plan.blocks_to_fetch == [4]
	assert plan.block_overlap_ratio == 0.5
	assert ctrl.prefetches_launched == 1
	// All requested blocks genuinely resident => hysteresis skip, no launch.
	plan2 := ctrl.begin_oproj_prefetch(1, 4, [0, 1], [0, 1])
	assert !plan2.should_prefetch
	assert plan2.skip_reason == 'high_resident_overlap'
	assert ctrl.prefetches_launched == 1
	// Unknown layer index also yields no resident pages => launches (fail-closed path).
	empty_res := m.kv_resident_pages_for_layer(9, [2])
	assert empty_res.len == 0
	plan3 := ctrl.begin_oproj_prefetch(2, 4, [2], empty_res)
	assert plan3.should_prefetch
	assert plan3.blocks_to_fetch == [2]
	assert ctrl.prefetches_launched == 2
}

fn test_prefetch_decision_fails_closed_on_nonresident_production_path() {
	mut m := pref_test_model(2, 4, 4)
	m.arenas.prefetch_ctrl = alloc.new_inter_layer_prefetch_controller(alloc.InterLayerPrefetchConfig{})
	// Resident block table (page 0 is inside the 4-page KV planes): skip, no launch.
	m.check_inter_layer_prefetch(0, 0, [i32(0)])!
	assert m.arenas.prefetch_ctrl.prefetches_launched == 0
	// 2D multibatch block table padded with -1 sentinels and duplicate shared-prefix pages:
	// unused -1 entries must be ignored so resident pages [0, 1] pass without false alarm.
	m.check_inter_layer_prefetch(0, 0, [i32(0), -1, -1, -1, 0, 1, -1])!
	assert m.arenas.prefetch_ctrl.prefetches_launched == 0
	// All-sentinel block table has no valid pages to prefetch.
	m.check_inter_layer_prefetch(0, 0, [i32(-1), -1, -1])!
	assert m.arenas.prefetch_ctrl.prefetches_launched == 0
	// Non-resident page after -1 padding must still be discovered and fail closed.
	if _ := m.check_inter_layer_prefetch(0, 0, [i32(0), -1, -1, -1, 9, -1]) {
		assert false, 'non-resident page after -1 padding must fail closed'
	} else {
		assert err.msg().contains('no host-paged KV tier attached')
		assert err.msg().contains('non-resident KV blocks')
	}
	assert m.arenas.prefetch_ctrl.prefetches_launched == 1
	// Non-resident block table (page 9 outside KV plane capacity): fail closed through
	// the exact production decision path and record the launch plan.
	if _ := m.check_inter_layer_prefetch(0, 0, [i32(9)]) {
		assert false, 'non-resident next block must fail closed'
	} else {
		assert err.msg().contains('no host-paged KV tier attached')
		assert err.msg().contains('non-resident KV blocks')
	}
	assert m.arenas.prefetch_ctrl.prefetches_launched == 2
}
