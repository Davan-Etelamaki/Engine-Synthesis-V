// Unit tests for NemoChonk scratch arena slot resolution and persistent buffer guards.
// Covers resolve_nemochonk_max_slots boundary cases (0 vs positive) and ensure_nc_scratch
// pointer-presence allocation guards without requiring live CUDA device memory.
module nemochonk

import config
import loader.manifest
import loader.runtime
import model.qwen4.infra

fn test_resolve_nemochonk_max_slots_boundaries() {
	assert resolve_nemochonk_max_slots(0, 0) == 16
	assert resolve_nemochonk_max_slots(-1, 0) == 16
	assert resolve_nemochonk_max_slots(0, -4) == 16
	assert resolve_nemochonk_max_slots(0, 1) == 1
	assert resolve_nemochonk_max_slots(0, 64) == 64
	assert resolve_nemochonk_max_slots(1, 64) == 1
	assert resolve_nemochonk_max_slots(8, 64) == 8
}

fn make_prepopulated_nc_model() NemoChonkEngine {
	return NemoChonkEngine{
		active_arch:  infra.ArchFamilyDescriptor{
			family: .nemochonk
		}
		manifest:     manifest.ModelManifest{
			cfg: manifest.ModelConfig{
				hidden_size: 256
				vocab_size:  1024
			}
		}
		cfg:          config.RuntimeConfig{
			max_batch_size: 2
			max_seq_len:    512
		}
		device_arena: &runtime.DeviceArena{
			dry_run: true
		}
		nc:           NemoChonkRuntimeState{
			gdp:     NcGdpState{
				max_slots: 2
			}
			slots:   NcSlotsState{
				verify_hidden_staging_f16: unsafe { voidptr(u64(0x1015)) }
			}
			scratch: NcScratchState{
				scratch_rows_cap: 4
				wide_res_state:   unsafe { voidptr(u64(0x1001)) }
				moe_scalar_w_buf: unsafe { &f32(voidptr(u64(0x1002))) }
				logits_f16_buf:   unsafe { voidptr(u64(0x1003)) }
				logits_f32_buf:   unsafe { &f32(voidptr(u64(0x1004))) }
				mtp_e_buf:        unsafe { voidptr(u64(0x1010)) }
				mtp_h_buf:        unsafe { voidptr(u64(0x1011)) }
				mtp_cat_buf:      unsafe { voidptr(u64(0x1012)) }
				mtp_proj_buf:     unsafe { voidptr(u64(0x1013)) }
				last_hidden_f16:  unsafe { voidptr(u64(0x1014)) }
			}
			io:      NcIoState{
				d_pos:             unsafe { &i32(voidptr(u64(0x1005))) }
				d_slot_ids:        unsafe { &i32(voidptr(u64(0x1006))) }
				d_positions:       unsafe { &i32(voidptr(u64(0x1007))) }
				h_pinned_meta:     unsafe { &i32(voidptr(u64(0x1008))) }
				h_pinned_out:      unsafe { &i32(voidptr(u64(0x1009))) }
				h_pinned_mtp_toks: unsafe { &i32(voidptr(u64(0x100a))) }
				d_mtp_out_ids:     unsafe { &i32(voidptr(u64(0x100b))) }
				h_pinned_mtp_meta: unsafe { &i32(voidptr(u64(0x100c))) }
				h_pinned_mtp_out:  unsafe { &i32(voidptr(u64(0x100d))) }
			}
			feat:    NcFeatureState{
				d_mtp_sl_vals: unsafe { &f32(voidptr(u64(0x100e))) }
				d_mtp_sl_ids:  unsafe { &i32(voidptr(u64(0x100f))) }
			}
		}
	}
}

fn test_ensure_nc_scratch_d_positions_nil_guard() {
	// 1. All persistent buffers populated and scratch_rows_cap >= rows: fast-path returns ok.
	mut m_ok := make_prepopulated_nc_model()
	m_ok.ensure_nc_scratch(1) or { panic('expected pre-populated ensure_nc_scratch to succeed: ${err}') }
	assert m_ok.nc.dsa.dsa_kv_lens.len == 2
	assert voidptr(m_ok.nc.io.d_positions) == unsafe { voidptr(u64(0x1007)) }

	// 2. When d_positions is nil on host without CUDA, ensure_nc_scratch must attempt allocation and fail.
	mut m_nil := make_prepopulated_nc_model()
	m_nil.nc.io.d_positions = unsafe { nil }
	mut failed := false
	m_nil.ensure_nc_scratch(1) or { failed = true }
	assert failed, 'expected ensure_nc_scratch to attempt device allocation when d_positions is nil'
}

fn test_resize_nemochonk_slots_bidirectional_grow_and_shrink_respects_live_slots() {
	mut m := make_prepopulated_nc_model()
	m.resize_nemochonk_slots(12) or { panic('grow 2 -> 12 failed: ${err}') }
	assert m.nc.gdp.max_slots == 12
	assert m.nc.dsa.dsa_kv_lens.len == 12
	assert m.nc.dsa.dsa_k_cache.len == 12

	// Mark slot 5 as live (holding KV tokens); shrinking to 3 must stop at 6.
	m.nc.dsa.dsa_kv_lens[5] = 42
	m.resize_nemochonk_slots(3) or { panic('shrink 12 -> 3 with live slot 5 failed: ${err}') }
	assert m.nc.gdp.max_slots == 6
	assert m.nc.dsa.dsa_kv_lens.len == 6
	assert m.nc.dsa.dsa_kv_lens[5] == 42

	// Once slot 5 is cleared, shrinking to 4 succeeds cleanly via both resize_nemochonk_slots and shrink_nemochonk_slots.
	m.nc.dsa.dsa_kv_lens[5] = 0
	m.resize_nemochonk_slots(4) or { panic('shrink 6 -> 4 failed: ${err}') }
	assert m.nc.gdp.max_slots == 4
	assert m.nc.dsa.dsa_kv_lens.len == 4
	assert m.nc.dsa.dsa_k_cache.len == 4
	assert m.cfg.max_batch_size == 4

	// Direct shrink_nemochonk_slots and clamp_nemochonk_boot_slots coverage.
	shrunk := m.shrink_nemochonk_slots(2) or { panic('shrink_nemochonk_slots 4 -> 2 failed: ${err}') }
	assert shrunk == 2
	assert m.nc.gdp.max_slots == 2
	m.resize_nemochonk_slots(10) or { panic('grow 2 -> 10 failed: ${err}') }
	m.cfg.max_batch_size = 10
	clamped := m.clamp_nemochonk_boot_slots(6) or { panic('clamp_nemochonk_boot_slots 10 -> 6 failed: ${err}') }
	assert clamped == 6
	assert m.nc.gdp.max_slots == 6
	assert m.cfg.max_batch_size == 6
}
