// Verifies transactional preservation of model config and arena pointers when
// reallocate_kv_gdn_arenas rejects invalid dimensions or lacks VRAM headroom.
// Ensures no partial commit of max_batch_size, max_seq_len, total_kv_tokens,
// kv_bufs, gdn_bufs, or device_arena state occurs on error paths.
module qwen4

import config
import loader.manifest
import loader.runtime
import model.nemochonk
import model.qwen4.infra
import model.qwen4.runtime as q4rt

fn test_reallocate_kv_gdn_arenas_preserves_state_on_failure() {
	mut m := Qwen4ExpModel{
		arenas:       &q4rt.Qwen4Arenas{}
		manifest:     manifest.ModelManifest{
			cfg: manifest.ModelConfig{
				num_key_value_heads: 2
				head_dim:            64
				num_hidden_layers:   4
				model_type:          'qwen3'
			}
		}
		cfg:          config.RuntimeConfig{
			max_batch_size:  2
			max_seq_len:     512
			total_kv_tokens: 1024
			page_size:       256
			graph_buckets:   [1, 2]
		}
		device_arena: runtime.DeviceArena{
			dry_run:      true
			dynamic_size: 1024
			plan:         runtime.ArenaAllocator{
				total_budget: 2048
				cursor:       1536
			}
		}
		kv_bufs:      infra.KvRuntimeBuffers{
			k_nvfp4: unsafe { voidptr(u64(0x1111)) }
		}
		gdn_bufs:     infra.GdnRuntimeBuffers{
			base_conv_state: unsafe { voidptr(u64(0x2222)) }
		}
	}

	// 1. Invalid capacity arguments must fail with invalid capacity without mutating live state.
	mut err_invalid_batch := ''
	m.reallocate_kv_gdn_arenas(0, 1024, 2048) or { err_invalid_batch = err.msg() }
	assert err_invalid_batch.contains('invalid capacity'), 'expected invalid capacity error for max_batch_size=0, got: ${err_invalid_batch}'
	mut err_invalid_seq := ''
	m.reallocate_kv_gdn_arenas(2, 0, 2048) or { err_invalid_seq = err.msg() }
	assert err_invalid_seq.contains('invalid capacity'), 'expected invalid capacity error for max_seq_len=0, got: ${err_invalid_seq}'
	assert m.cfg.max_batch_size == 2
	assert m.cfg.max_seq_len == 512
	assert m.cfg.total_kv_tokens == 1024
	assert voidptr(m.kv_bufs.k_nvfp4) == unsafe { voidptr(u64(0x1111)) }
	assert voidptr(m.gdn_bufs.base_conv_state) == unsafe { voidptr(u64(0x2222)) }
	assert m.device_arena.dynamic_size == 1024

	// 2. Insufficient headroom must fail without mutating live config or buffers.
	mut err_msg := ''
	m.reallocate_kv_gdn_arenas(4, 2048, 8192) or { err_msg = err.msg() }
	assert err_msg.contains('insufficient VRAM headroom'), 'unexpected error: ${err_msg}'
	assert m.cfg.max_batch_size == 2
	assert m.cfg.max_seq_len == 512
	assert m.cfg.total_kv_tokens == 1024
	assert voidptr(m.kv_bufs.k_nvfp4) == unsafe { voidptr(u64(0x1111)) }
	assert voidptr(m.gdn_bufs.base_conv_state) == unsafe { voidptr(u64(0x2222)) }
	assert m.device_arena.dynamic_size == 1024
}

fn make_nc_test_qwen4_model(max_batch int, resolved_batch int, budget_gib u64, initial_slots int) &Qwen4ExpModel {
	mut nc_eng := &nemochonk.NemoChonkEngine{
		device_arena: &runtime.DeviceArena{
			dry_run: true
		}
		nc:           nemochonk.NemoChonkRuntimeState{
			gdp: nemochonk.NcGdpState{
				max_slots: initial_slots
			}
		}
	}
	mut m := &Qwen4ExpModel{
		arenas:      &q4rt.Qwen4Arenas{
			arena: runtime.ArenaAllocator{
				total_budget:       budget_gib * 1024 * 1024 * 1024
				resolved_max_batch: resolved_batch
			}
		}
		active_arch: infra.ArchFamilyDescriptor{
			family: .nemochonk
		}
		cfg:         config.RuntimeConfig{
			max_batch_size: max_batch
			max_seq_len:    4096
		}
		arena:       runtime.ArenaAllocator{
			total_budget:       budget_gib * 1024 * 1024 * 1024
			resolved_max_batch: resolved_batch
		}
		nc_engine:   nc_eng
	}
	m.arenas.nc_hooks = infra.NcArenaHooks{
		max_slots:         fn [nc_eng] () int { return nc_eng.max_slots() }
		set_max_slots:     fn [mut nc_eng] (n int) { nc_eng.set_max_slots(n) }
		dsa_kv_cap:        fn [nc_eng] () int { return nc_eng.dsa_kv_cap() }
		dsa_kv_lens:       fn [nc_eng] () []int { return nc_eng.dsa_kv_lens() }
		set_dsa_kv_cap:    fn [mut nc_eng] (c int) { nc_eng.set_dsa_kv_cap(c) }
		invalidate_graphs: fn [mut nc_eng] () { nc_eng.invalidate_main_graphs() }
	}
	m.arenas.nc_resize_slots_cb = fn [mut nc_eng] (n int) ! { nc_eng.resize_nemochonk_slots(n)! }
	return m
}

fn test_nemochonk_auto_slots_syncs_nc_max_slots_with_resolved_batch() {
	// 1. Canonical slot-capacity resolution: explicit nc.max_slots wins;
	//    otherwise cfg.max_batch_size wins; fallback 16 only when both <= 0.
	assert nemochonk.resolve_nemochonk_max_slots(0, 98) == 98
	assert nemochonk.resolve_nemochonk_max_slots(0, 0) == 16
	assert nemochonk.resolve_nemochonk_max_slots(4, 98) == 4

	// 2. Dynamic auto-slots expansion (e.g. 6 -> 98) during init_device_arenas
	//    must synchronize m.nc.max_slots == m.cfg.max_batch_size == 98 so slot
	//    IDs >= 16 are never rejected as out of range 0..15.
	mut m := make_nc_test_qwen4_model(6, 98, 64, 0)
	m.init_device_arenas(false) or { panic('init_device_arenas(nemochonk) failed: ${err}') }
	assert m.cfg.max_batch_size == 98
	assert m.nc_engine.nc.gdp.max_slots == 98
	assert m.cfg.max_batch_size <= m.nc_engine.nc.gdp.max_slots

	// 3. If nc.max_slots was previously initialized smaller (e.g. 16),
	//    init_device_arenas expands all per-slot host arrays to match 98.
	mut m_grow := make_nc_test_qwen4_model(6, 98, 64, 16)
	m_grow.init_device_arenas(false) or { panic('init_device_arenas(nemochonk grow) failed: ${err}') }
	assert m_grow.cfg.max_batch_size == 98
	assert m_grow.nc_engine.nc.gdp.max_slots == 98
	assert m_grow.nc_engine.nc.dsa.dsa_kv_lens.len == 98
	assert m_grow.nc_engine.nc.dsa.dsa_k_cache.len == 98

	// 4. Budget-clamped resolved_max_batch (4 < 6) clamps both cfg and nc.max_slots.
	mut m_clamp := make_nc_test_qwen4_model(6, 4, 16, 0)
	m_clamp.init_device_arenas(false) or { panic('init_device_arenas(nemochonk clamp) failed: ${err}') }
	assert m_clamp.cfg.max_batch_size == 4
	assert m_clamp.nc_engine.nc.gdp.max_slots == 4
}

fn test_init_device_arenas_kv_pool_nvfp4_region_match_exact() {
	// Place a distinct named region before kv_pool_nvfp4 so region-name matching
	// must select kv_pool_nvfp4 (131072 B) rather than the first unrelated region (4096 B).
	mut m := Qwen4ExpModel{
		arenas:   &q4rt.Qwen4Arenas{
			manifest: manifest.ModelManifest{
				cfg: manifest.ModelConfig{
					num_key_value_heads: 2
					head_dim:            64
					num_hidden_layers:   4
					model_type:          'qwen3'
				}
			}
			arena:    runtime.ArenaAllocator{
				total_budget: 262144
				cursor:       135168
				regions:      [
					runtime.ArenaRegion{
						name:   'other_scratch'
						offset: 0
						size:   4096
					},
					runtime.ArenaRegion{
						name:   'kv_pool_nvfp4'
						offset: 4096
						size:   131072
					},
				]
			}
		}
		manifest: manifest.ModelManifest{
			cfg: manifest.ModelConfig{
				num_key_value_heads: 2
				head_dim:            64
				num_hidden_layers:   4
				model_type:          'qwen3'
			}
		}
		cfg:      config.RuntimeConfig{
			max_batch_size: 2
			max_seq_len:    512
			page_size:      256
		}
		arena:    runtime.ArenaAllocator{
			total_budget: 262144
			cursor:       135168
			regions:      [
				runtime.ArenaRegion{
					name:   'other_scratch'
					offset: 0
					size:   4096
				},
				runtime.ArenaRegion{
					name:   'kv_pool_nvfp4'
					offset: 4096
					size:   131072
				},
			]
		}
	}
	m.init_device_arenas(true) or { panic('init_device_arenas(true) failed: ${err}') }
	expected_k_part := ((u64(131072) * 38) / 100) & ~u64(255)
	expected_layer_k_stride := (expected_k_part / u64(4)) & ~u64(255)
	assert m.kv_bufs.kv_num_layers == 4
	assert m.kv_bufs.layer_k_stride == expected_layer_k_stride
	assert m.kv_bufs.layer_k_stride > 10000
}

fn test_nemochonk_reallocate_kv_gdn_arenas_isolation_and_bounds() {
	mut nc_eng := &nemochonk.NemoChonkEngine{
		nc: nemochonk.NemoChonkRuntimeState{
			weights: nemochonk.NcWeightsState{ loaded: true }
			dsa:     nemochonk.NcDsaState{ dsa_kv_cap: 4096 }
			graphs:  nemochonk.NcGraphsState{
				decode_graph_captured: map[int]bool{}
				verify_graph_captured: map[int]bool{}
			}
		}
	}
	mut nc_arenas := &q4rt.Qwen4Arenas{
		manifest: manifest.ModelManifest{
			cfg: manifest.ModelConfig{
				arch:                    'mistral5'
				model_type:              'nemochonk'
				max_position_embeddings: 1048576
			}
		}
		nc_hooks: infra.NcArenaHooks{
			dsa_kv_cap:        fn [nc_eng] () int {
				return nc_eng.dsa_kv_cap()
			}
			set_dsa_kv_cap:    fn [mut nc_eng] (cap int) {
				nc_eng.set_dsa_kv_cap(cap)
			}
			dsa_kv_lens:       fn [nc_eng] () []int {
				return nc_eng.dsa_kv_lens()
			}
			invalidate_graphs: fn [mut nc_eng] () {
				nc_eng.invalidate_main_graphs()
			}
		}
	}
	mut mdl := Qwen4ExpModel{
		arenas:      nc_arenas
		manifest:    manifest.ModelManifest{
			cfg: manifest.ModelConfig{
				arch:                    'mistral5'
				model_type:              'nemochonk'
				max_position_embeddings: 1048576
			}
		}
		cfg:         config.RuntimeConfig{
			max_batch_size: 1
			max_seq_len:    4096
		}
		active_arch: infra.ArchFamilyDescriptor{
			family: .nemochonk
		}
		nc_engine:   nc_eng
	}
	mdl.nc_engine.nc.graphs.decode_graph_captured[1] = true
	mdl.nc_engine.nc.graphs.verify_graph_captured[4] = true

	// 3. reallocate_kv_gdn_arenas(6, 393216, 2359296) succeeds without allocating Qwen4's 42.21 GiB arena.
	mdl.reallocate_kv_gdn_arenas(6, 393216, 2359296) or { panic(err) }
	assert mdl.cfg.max_batch_size == 6
	assert mdl.cfg.max_seq_len == 393216
	assert mdl.cfg.total_kv_tokens == 2359296
	assert mdl.nc_engine.nc.dsa.dsa_kv_cap == 393216
	assert mdl.device_arena.region_ptr('gdn_base_and_stage') == none, 'nemochonk must not allocate Qwen4 gdn arena'
	assert mdl.device_arena.region_ptr('kv_pool_nvfp4') == none, 'nemochonk must not allocate Qwen4 kv arena'
	assert mdl.device_arena.region_ptr('sealkv_fp16_sink_tail') == none, 'nemochonk must not allocate Qwen4 sealkv arena'
	assert mdl.nc_engine.nc.graphs.decode_graph_captured.len == 0, 'reallocate must invalidate captured decode graphs'
	assert mdl.nc_engine.nc.graphs.verify_graph_captured.len == 0, 'reallocate must invalidate captured verify graphs'

	// 4. Max position clamp check.
	mdl.reallocate_kv_gdn_arenas(6, 2000000, 0) or { panic(err) }
	assert mdl.nc_engine.nc.dsa.dsa_kv_cap == 1048576

	// 5. Invalid arg error path.
	mut invalid_failed := false
	mdl.reallocate_kv_gdn_arenas(0, 4096, 0) or { invalid_failed = true }
	assert invalid_failed, 'reallocate_kv_gdn_arenas must reject max_batch <= 0'
}
