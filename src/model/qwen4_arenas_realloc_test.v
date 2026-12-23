// Verifies transactional preservation of model config and arena pointers when
// reallocate_kv_gdn_arenas rejects invalid dimensions or lacks VRAM headroom.
// Ensures no partial commit of max_batch_size, max_seq_len, total_kv_tokens,
// kv_bufs, gdn_bufs, or device_arena state occurs on error paths.
module model

import config
import loader

fn test_reallocate_kv_gdn_arenas_preserves_state_on_failure() {
	mut m := Qwen4ExpModel{
		manifest:     loader.ModelManifest{
			cfg: loader.ModelConfig{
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
		device_arena: loader.DeviceArena{
			dry_run:      true
			dynamic_size: 1024
			plan:         loader.ArenaAllocator{
				total_budget: 2048
				cursor:       1536
			}
		}
		kv_bufs:      KvRuntimeBuffers{
			k_nvfp4: unsafe { voidptr(u64(0x1111)) }
		}
		gdn_bufs:     GdnRuntimeBuffers{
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

fn test_nemochonk_auto_slots_syncs_nc_max_slots_with_resolved_batch() {
	// 1. Canonical slot-capacity resolution: explicit nc.max_slots wins;
	//    otherwise cfg.max_batch_size wins; fallback 16 only when both <= 0.
	assert resolve_nemochonk_max_slots(0, 98) == 98
	assert resolve_nemochonk_max_slots(0, 0) == 16
	assert resolve_nemochonk_max_slots(4, 98) == 4

	// 2. Dynamic auto-slots expansion (e.g. 6 -> 98) during init_device_arenas
	//    must synchronize m.nc.max_slots == m.cfg.max_batch_size == 98 so slot
	//    IDs >= 16 are never rejected as out of range 0..15.
	mut m := Qwen4ExpModel{
		active_arch: ArchFamilyDescriptor{
			family: .nemochonk
		}
		cfg:         config.RuntimeConfig{
			max_batch_size: 6
			max_seq_len:    4096
		}
		arena:       loader.ArenaAllocator{
			total_budget:       u64(64) * 1024 * 1024 * 1024
			resolved_max_batch: 98
		}
	}
	m.init_device_arenas(false) or { panic('init_device_arenas(nemochonk) failed: ${err}') }
	assert m.cfg.max_batch_size == 98
	assert m.nc.max_slots == 98
	assert m.cfg.max_batch_size <= m.nc.max_slots

	// 3. If nc.max_slots was previously initialized smaller (e.g. 16),
	//    init_device_arenas expands all per-slot host arrays to match 98.
	mut m_grow := Qwen4ExpModel{
		active_arch: ArchFamilyDescriptor{
			family: .nemochonk
		}
		cfg:         config.RuntimeConfig{
			max_batch_size: 6
			max_seq_len:    4096
		}
		arena:       loader.ArenaAllocator{
			total_budget:       u64(64) * 1024 * 1024 * 1024
			resolved_max_batch: 98
		}
		nc:          NemoChonkRuntimeState{
			max_slots: 16
		}
	}
	m_grow.init_device_arenas(false) or { panic('init_device_arenas(nemochonk grow) failed: ${err}') }
	assert m_grow.cfg.max_batch_size == 98
	assert m_grow.nc.max_slots == 98
	assert m_grow.nc.dsa_kv_lens.len == 98
	assert m_grow.nc.dsa_k_cache.len == 98

	// 4. Budget-clamped resolved_max_batch (4 < 6) clamps both cfg and nc.max_slots.
	mut m_clamp := Qwen4ExpModel{
		active_arch: ArchFamilyDescriptor{
			family: .nemochonk
		}
		cfg:         config.RuntimeConfig{
			max_batch_size: 6
			max_seq_len:    4096
		}
		arena:       loader.ArenaAllocator{
			total_budget:       u64(16) * 1024 * 1024 * 1024
			resolved_max_batch: 4
		}
	}
	m_clamp.init_device_arenas(false) or { panic('init_device_arenas(nemochonk clamp) failed: ${err}') }
	assert m_clamp.cfg.max_batch_size == 4
	assert m_clamp.nc.max_slots == 4
}

fn test_init_device_arenas_kv_pool_nvfp4_region_match_exact() {
	// Place a distinct named region before kv_pool_nvfp4 so region-name matching
	// must select kv_pool_nvfp4 (131072 B) rather than the first unrelated region (4096 B).
	mut m := Qwen4ExpModel{
		manifest: loader.ModelManifest{
			cfg: loader.ModelConfig{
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
		arena:    loader.ArenaAllocator{
			total_budget: 262144
			cursor:       135168
			regions:      [
				loader.ArenaRegion{
					name:   'other_scratch'
					offset: 0
					size:   4096
				},
				loader.ArenaRegion{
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
