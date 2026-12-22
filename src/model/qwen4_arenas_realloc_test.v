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

	// 1. Invalid capacity arguments must fail without mutating live config or buffers.
	mut failed_invalid := false
	m.reallocate_kv_gdn_arenas(0, 1024, 2048) or { failed_invalid = true }
	assert failed_invalid, 'expected error for max_batch_size=0'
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
