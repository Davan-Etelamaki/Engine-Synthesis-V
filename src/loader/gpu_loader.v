module loader

import cuda
import encoding.binary
import math
import os

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#flag -I @VMODROOT/src/loader
#include <scm_rights_helper.h>

fn C.es_is_fuse_fs(path &char) int

pub fn is_fuse_filesystem(path string) bool {
	if path.len == 0 {
		return false
	}
	return C.es_is_fuse_fs(path.str) != 0
}

const preload_chunk_bytes = u64(16 * 1024 * 1024)
const preload_slab_pad = u64(64 * 1024)
const preload_max_hole_bytes = u64(1024 * 1024)
const preload_max_workers = 6

fn C.mmap(addr voidptr, length u64, prot int, flags int, fd int, offset i64) voidptr
fn C.munmap(addr voidptr, length u64) int

pub const arena_align = u64(2 * 1024 * 1024)
pub const staging_ring_bytes = u64(64 * 1024 * 1024)

pub struct ArenaRegion {
pub:
	name   string
	offset u64
	size   u64
}

pub struct ArenaAllocator {
pub:
	total_budget u64
pub mut:
	cursor             u64
	regions            []ArenaRegion
	resolved_max_batch int
}

pub fn align_up(v u64, align u64) u64 {
	if align == 0 {
		return v
	}
	if (align & (align - 1)) == 0 {
		mask := align - 1
		if v > (~u64(0)) - mask {
			return ~u64(0)
		}
		return (v + mask) & ~mask
	}
	rem := v % align
	if rem == 0 {
		return v
	}
	add := align - rem
	if v > (~u64(0)) - add {
		return ~u64(0)
	}
	return v + add
}

pub fn new_arena_allocator(budget_bytes u64) ArenaAllocator {
	return ArenaAllocator{
		total_budget: budget_bytes
		regions:      []ArenaRegion{}
	}
}

pub const max_arena_regions = 1024

pub fn (mut a ArenaAllocator) reserve(name string, bytes u64) !ArenaRegion {
	if a.regions.len >= max_arena_regions {
		return error('arena region limit exceeded reserving ${name}: ${a.regions.len} >= ${max_arena_regions}')
	}
	off := align_up(a.cursor, arena_align)
	end := off + bytes
	if a.total_budget > 0 && end > a.total_budget {
		return error('arena OOM reserving ${name} (${bytes} B): ${end} > ${a.total_budget}')
	}
	reg := ArenaRegion{
		name:   name
		offset: off
		size:   bytes
	}
	a.cursor = end
	a.regions << reg
	return reg
}

// default_vram_reserve_gib computes the proportional default VRAM reserve:
// max(1.5 GiB, total_vram_gib / 32.0) when explicit_reserve_gib <= 0, honoring
// any explicit positive --vram-reserve-gib override.
pub fn default_vram_reserve_gib(explicit_reserve_gib f64, total_vram_gib f64) f64 {
	if explicit_reserve_gib > 0.0 {
		return explicit_reserve_gib
	}
	prop := total_vram_gib / 32.0
	return if prop > 1.5 { prop } else { 1.5 }
}

pub fn plan_model_arenas(manifest ModelManifest, max_batch int, max_seq int, kv_bytes_per_tok u64, card_gib f64, total_kv_tokens i64, vram_reserve_gib f64) !ArenaAllocator {
	return plan_model_arenas_with_opts(manifest, max_batch, max_seq, kv_bytes_per_tok, card_gib, total_kv_tokens, vram_reserve_gib, true, true)
}

pub fn plan_model_arenas_with_opts(manifest ModelManifest, max_batch int, max_seq int, kv_bytes_per_tok u64, card_gib f64, total_kv_tokens i64, vram_reserve_gib f64, gdn_state_f16 bool, hc_int8 bool) !ArenaAllocator {
	// Legacy entry point: callers that do not pass the runtime knob fall back to the
	// historical env toggle for compatibility. Production callers must use
	// plan_model_arenas_with_knobs so cfg.gdn_state_int8 is the single source of truth.
	env_i8 := os.getenv('EXL3_GDN_STATE_INT8').to_lower()
	gdn_state_int8 := env_i8 == '1' || env_i8 == 'true'
	return plan_model_arenas_with_knobs(manifest, max_batch, max_seq, kv_bytes_per_tok, card_gib, total_kv_tokens,
		vram_reserve_gib, gdn_state_f16, hc_int8, gdn_state_int8)
}

pub fn plan_model_arenas_with_knobs(manifest ModelManifest, max_batch int, max_seq int, kv_bytes_per_tok u64, card_gib f64, total_kv_tokens i64, vram_reserve_gib f64, gdn_state_f16 bool, hc_int8 bool, gdn_state_int8 bool) !ArenaAllocator {
	// Exclude streamed NVMe PLE table from GPU weight arena, sort non-PLE shards
	// strictly alphabetically to match plan_parallel_shard_preload, deduplicate
	// tensors via manifest.tensor_index (so exl3_* overlays override base
	// regardless of shard order), and detect HC weights.
	mut gpu_weights := u64(0)
	mut has_hc_weights := false
	mut gguf_or_espack_shards := 0
	mut tensor_sizes := map[string]u64{}
	mut shard_order := []int{cap: manifest.shards.len}
	for si, s in manifest.shards {
		cfmt := detect_container_format(s.path)
		if cfmt == .gguf || cfmt == .espack {
			gguf_or_espack_shards++
		}
		if s.path != manifest.ple_path {
			shard_order << si
		}
	}
	shard_order.sort_with_compare(fn [manifest] (a &int, b &int) int {
		pa := manifest.shards[*a].path
		pb := manifest.shards[*b].path
		if pa < pb {
			return -1
		}
		if pa > pb {
			return 1
		}
		return 0
	})
	for si in shard_order {
		s := manifest.shards[si]
		for name, tm in s.tensors {
			if tm.length == 0 {
				continue
			}
			if manifest.tensor_index.len > 0 {
				if loc := manifest.tensor_index[name] {
					if loc.shard_idx != si {
						continue
					}
				}
			}
			if name in tensor_sizes {
				continue
			}
			tensor_sizes[name] = align_up(tm.length, 256)
			if !has_hc_weights && name.contains('hyper_connection.input_mix_weight_down') {
				has_hc_weights = true
			}
		}
	}
	for _, sz in tensor_sizes {
		gpu_weights += sz
	}
	if gguf_or_espack_shards > 0 {
		gpu_weights += u64(gguf_or_espack_shards) * 4096
	}
	if gpu_weights > 0 {
		gpu_weights += 4 * 1024 * 1024
	}
	// Reserve VRAM headroom for late device allocations outside the main arena:
	// hc_int8_slab (allocated during load_weights) plus CUDA/cuBLAS kernel workspace.
	mut hc_int8_headroom := u64(0)
	if has_hc_weights && hc_int8 {
		hidden_dim := if manifest.cfg.hidden_size > 0 { manifest.cfg.hidden_size } else { 2048 }
		hc_mult := if manifest.cfg.hc_count > 0 { manifest.cfg.hc_count } else { 4 }
		hc_lowrank := if manifest.cfg.hc_lowrank > 0 { manifest.cfg.hc_lowrank } else { 320 }
		k_hc := u64(hc_mult) * u64(hidden_dim)
		num_groups := (k_hc + 127) / 128
		down_i8_sz := align_up(u64(hc_lowrank) * k_hc, 256)
		down_sc_sz := align_up(u64(hc_lowrank) * num_groups * 2, 256)
		up_i8_sz := align_up(k_hc * u64(hc_lowrank), 256)
		up_sc_sz := align_up(k_hc * 2, 256)
		inj_i8_sz := align_up(u64(hc_mult) * k_hc, 256)
		inj_sc_sz := align_up(u64(hc_mult) * num_groups * 2, 256)
		i4_extra_sz := if hidden_dim == 2560 && hc_mult == 4 && hc_lowrank == 320 {
			align_up(u64(hc_lowrank) * (k_hc / 2), 256) + align_up(u64(hc_lowrank) * 8 * 2, 256) +
				align_up(k_hc * u64(hc_lowrank) / 2, 256) + align_up(k_hc * 2, 256)
		} else {
			u64(0)
		}
		full_blk_sz := down_i8_sz + down_sc_sz + up_i8_sz + up_sc_sz + inj_i8_sz + inj_sc_sz + i4_extra_sz
		collapse_sz := down_i8_sz + down_sc_sz + up_i8_sz + up_sc_sz
		n_hc_layers := u64(if manifest.cfg.num_hidden_layers > 0 {
			manifest.cfg.num_hidden_layers
		} else {
			0
		})
		n_mtp := u64(if manifest.cfg.mtp_num_hidden_layers > 0 {
			manifest.cfg.mtp_num_hidden_layers
		} else {
			0
		})
		hc_int8_headroom = (n_hc_layers + n_mtp) * 2 * full_blk_sz + (n_mtp + 1) * collapse_sz
	}
	reserve_gib := default_vram_reserve_gib(vram_reserve_gib, card_gib)
	base_kernel_headroom := u64(1280) * 1024 * 1024
	reserve_bytes := u64(reserve_gib * f64(u64(1) << 30))
	kernel_workspace_headroom := if reserve_bytes > base_kernel_headroom {
		reserve_bytes
	} else {
		base_kernel_headroom
	}
	budget := u64(card_gib * f64(u64(1) << 30))
	reserved_headroom := hc_int8_headroom + kernel_workspace_headroom
	if budget <= reserved_headroom {
		return error('VRAM budget (${budget} B) does not exceed required reserved headroom (${reserved_headroom} B)')
	}
	effective_budget := budget - reserved_headroom
	kv_h := if manifest.cfg.num_key_value_heads > 0 { manifest.cfg.num_key_value_heads } else { 1 }
	hd := if manifest.cfg.head_dim > 0 { manifest.cfg.head_dim } else { 128 }
	// Per-layer FP16 open tails: each paged-KV layer needs its own slot planes.
	kv_layers := manifest.cfg.kv_layer_count()
	is_nemochonk := manifest.cfg.is_nemochonk()
	sealkv_per_slot := if is_nemochonk {
		u64(0)
	} else {
		u64(3) * 256 * u64(kv_h) * u64(hd) * 4 * u64(kv_layers)
	}
	has_gdn := !is_nemochonk && (manifest.cfg.linear_num_value_heads > 0 || manifest.cfg.model_type !in [
		'qwen3',
		'qwen2',
		'llama',
	])
	mut gdn_base_per_slot := u64(0)
	mut gdn_stage_per_slot := u64(0)
	mut gdn_i8_base_per_slot := u64(0)
	mut gdn_i8_stage_per_slot := u64(0)
	mut deltalog_per_slot := u64(0)
	mut nc_gdp_per_slot := u64(0)
	mut nc_dsa_cap := u64(0)
	mut nc_dsa_init_per_slot := u64(0)
	mut eff_kv_bpt := kv_bytes_per_tok
	if is_nemochonk {
		mut n_gdp := 0
		mut n_dsa := 0
		for sp in manifest.cfg.layer_specs {
			if sp.has_gdp {
				n_gdp++
			}
			if sp.has_dsa {
				n_dsa++
			}
		}
		gdp_hv := u64(if manifest.cfg.gdp_n_v_heads > 0 { manifest.cfg.gdp_n_v_heads } else { 32 })
		gdp_dk := u64(if manifest.cfg.gdp_qk_head_dim > 0 {
			manifest.cfg.gdp_qk_head_dim
		} else {
			128
		})
		gdp_dv := u64(if manifest.cfg.gdp_v_head_dim > 0 { manifest.cfg.gdp_v_head_dim } else { 64 })
		n_hh := u64(if manifest.cfg.gdp_num_householder > 0 {
			manifest.cfg.gdp_num_householder
		} else {
			3
		})
		gdp_k := u64(if manifest.cfg.gdp_conv_kernel_size > 0 {
			manifest.cfg.gdp_conv_kernel_size
		} else {
			4
		})
		dsa_hd := u64(if manifest.cfg.dsa_head_dim > 0 { manifest.cfg.dsa_head_dim } else { 128 })
		conv_q_bytes := gdp_hv * gdp_dk * gdp_k * 2
		conv_k_bytes := gdp_hv * n_hh * gdp_dk * gdp_k * 2
		conv_v_bytes := gdp_hv * n_hh * gdp_dv * gdp_k * 2
		ssm_bytes := gdp_hv * gdp_dk * gdp_dv * 4
		nc_gdp_per_slot = u64(n_gdp) * (conv_q_bytes + conv_k_bytes + conv_v_bytes + ssm_bytes)
		eff_kv_bpt = u64(n_dsa) * (u64(kv_h) * u64(hd) * 2 + dsa_hd) * 2
		nc_dsa_cap = if max_seq > 0 && max_seq < 16384 { u64(max_seq) } else { u64(16384) }
		nc_dsa_init_per_slot = nc_dsa_cap * eff_kv_bpt
	}
	if has_gdn {
		n_gdn := u64(manifest.cfg.gdn_layer_count())
		cs, ss_f32 := manifest.cfg.gdn_state_strides()
		ss := if gdn_state_f16 { ss_f32 / 2 } else { ss_f32 }
		gdn_base_per_slot = n_gdn * (cs + ss)
		gdn_stage_per_slot = n_gdn * (cs + ss)
		// Account for late per-slot allocations outside the main arena only when
		// enabled; speculative stage + deltalog planes are capped to speculative
		// slots (min(slots, 8)) rather than every swarm slot.
		env_dl := os.getenv('EXL3_GDN_DELTALOG_WINDOW')
		deltalog_win := if env_dl.len > 0 { env_dl.int() } else { 16 }
		vh := u64(if manifest.cfg.linear_num_value_heads > 0 {
			manifest.cfg.linear_num_value_heads
		} else {
			48
		})
		kh := u64(if manifest.cfg.linear_num_key_heads > 0 {
			manifest.cfg.linear_num_key_heads
		} else {
			16
		})
		dk := u64(if manifest.cfg.linear_key_head_dim > 0 {
			manifest.cfg.linear_key_head_dim
		} else {
			128
		})
		dv := u64(if manifest.cfg.linear_value_head_dim > 0 {
			manifest.cfg.linear_value_head_dim
		} else {
			128
		})
		if gdn_state_int8 {
			gdn_i8_base_per_slot = n_gdn * (vh * dk * dv * 2)
			gdn_i8_stage_per_slot = n_gdn * (vh * dk * dv)
		}
		if deltalog_win > 0 {
			deltalog_per_slot = n_gdn * u64(deltalog_win) * (cs + kh * dk * 2 + vh * dv * 2 + vh * 4)
		}
	}
	spec_slot_cap := u64(8)
	spec_extra_per_slot := gdn_i8_stage_per_slot + deltalog_per_slot
	swarm_slot_bytes := sealkv_per_slot + gdn_base_per_slot + gdn_stage_per_slot + gdn_i8_base_per_slot + nc_gdp_per_slot + nc_dsa_init_per_slot
	bytes_per_slot := sealkv_per_slot + gdn_base_per_slot + gdn_stage_per_slot + nc_gdp_per_slot + nc_dsa_init_per_slot
	mut moe_ptr_bytes := u64(0)
	if manifest.cfg.num_experts > 0 {
		n_moe_layers := manifest.cfg.num_hidden_layers + manifest.cfg.mtp_num_hidden_layers + 1
		n_exp_slots := u64(manifest.cfg.num_experts + 1)
		moe_ptr_bytes = u64(n_moe_layers) * (9 * align_up(n_exp_slots * 8, 256) + 3 * align_up(n_exp_slots, 256)) + 1024 * 1024
	}
	act_bytes := if card_gib >= 48.0 {
		u64(2560) * 1024 * 1024
	} else {
		u64(1024) * 1024 * 1024
	}

	mut eff_max_batch := if max_batch > 0 { max_batch } else { 1 }
	mut kv_toks := if total_kv_tokens > 0 {
		u64(total_kv_tokens)
	} else {
		u64(eff_max_batch) * u64(max_seq)
	}
	mut sealkv_bytes := u64(eff_max_batch) * sealkv_per_slot
	mut gdn_stage_slots := if u64(eff_max_batch) < spec_slot_cap {
		u64(eff_max_batch)
	} else {
		spec_slot_cap
	}
	mut gdn_bytes := u64(eff_max_batch) * (gdn_base_per_slot + gdn_stage_per_slot)

	// Dynamic slot auto-expansion: decouple concurrent slots from the default
	// KV pool budget so spare VRAM above vram_reserve_gib expands per-slot state
	// dynamically for all models with no hardcoded cap, keeping kv_toks intact.
	if bytes_per_slot > 0 && ((eff_max_batch <= 6 && card_gib >= 48.0)
		|| (eff_max_batch <= 8 && card_gib >= 20.0 && card_gib < 48.0 && total_kv_tokens > 0)) {
		// NemoChonk owns its DSA KV pool per slot (nc_dsa_init_per_slot inside swarm_slot_bytes),
		// so do NOT double-count kv_toks * eff_kv_bpt in base_fixed.
		kv_pool_fixed := if is_nemochonk {
			u64(0)
		} else {
			align_up(kv_toks * eff_kv_bpt, arena_align)
		}
		base_fixed := align_up(gpu_weights, arena_align) + kv_pool_fixed +
			align_up(moe_ptr_bytes, arena_align) + align_up(act_bytes, arena_align) + 2 * arena_align
		safety_reserve := u64(1024) * 1024 * 1024
		if effective_budget > base_fixed + safety_reserve {
			avail_for_slots := effective_budget - base_fixed - safety_reserve
			max_spec_bytes := spec_slot_cap * spec_extra_per_slot
			mut auto_slots := 0
			if avail_for_slots > max_spec_bytes && swarm_slot_bytes > 0 {
				auto_slots = int((avail_for_slots - max_spec_bytes) / swarm_slot_bytes)
			} else if swarm_slot_bytes + spec_extra_per_slot > 0 {
				auto_slots = int(avail_for_slots / (swarm_slot_bytes + spec_extra_per_slot))
			}
			if auto_slots > eff_max_batch {
				orig_batch := eff_max_batch
				eff_max_batch = auto_slots
				sealkv_bytes = u64(eff_max_batch) * sealkv_per_slot
				gdn_stage_slots = if u64(eff_max_batch) < spec_slot_cap {
					u64(eff_max_batch)
				} else {
					spec_slot_cap
				}
				gdn_bytes = u64(eff_max_batch) * (gdn_base_per_slot + gdn_stage_per_slot)
				total_slot_bytes := u64(eff_max_batch) * swarm_slot_bytes + gdn_stage_slots * spec_extra_per_slot
				if is_nemochonk {
					println('[loader] dynamic auto-slots (nemochonk): expanded max_batch ${orig_batch} -> ${eff_max_batch} (${total_slot_bytes / (1024 * 1024)} MiB incl. GDP+DSA state, reserve=${reserve_gib:.1f} GiB, dsa_init_cap=${nc_dsa_cap} tok/slot)')
				} else {
					println('[loader] dynamic auto-slots: expanded max_batch ${orig_batch} -> ${eff_max_batch} (${total_slot_bytes / (1024 * 1024)} MiB incl. late state, reserve=${reserve_gib:.1f} GiB, keeping full kv_pool=${kv_toks} tok)')
				}
			}
		}
	}

	nc_slot_bytes := if is_nemochonk {
		u64(eff_max_batch) * (nc_gdp_per_slot + nc_dsa_init_per_slot)
	} else {
		u64(0)
	}
	fixed_need := align_up(gpu_weights, arena_align) + align_up(sealkv_bytes, arena_align) +
		align_up(gdn_bytes, arena_align) + align_up(nc_slot_bytes, arena_align) +
		align_up(moe_ptr_bytes, arena_align) + align_up(act_bytes, arena_align) + arena_align

	if is_nemochonk {
		nc_total_kv := u64(eff_max_batch) * nc_dsa_cap
		if fixed_need > effective_budget {
			nc_base_fixed := fixed_need - align_up(nc_slot_bytes, arena_align)
			avail_nc := if effective_budget > nc_base_fixed {
				effective_budget - nc_base_fixed
			} else {
				u64(0)
			}
			per_slot_nc := nc_gdp_per_slot + nc_dsa_init_per_slot
			fit_slots := if per_slot_nc > 0 { int(avail_nc / per_slot_nc) } else { eff_max_batch }
			eprintln('[loader] WARNING: nemochonk budget exceeded: fixed_need=${fixed_need / (1024 * 1024)} MiB > effective_budget=${effective_budget / (1024 * 1024)} MiB (slots=${eff_max_batch}, gdp+dsa=${nc_slot_bytes / (1024 * 1024)} MiB, fit_slots=${fit_slots})')
			if fit_slots < 1 {
				return error('nemochonk VRAM budget exhausted: need ${fixed_need / (1024 * 1024)} MiB (weights+act+1 slot GDP+DSA) > effective_budget ${effective_budget / (1024 * 1024)} MiB')
			}
			eff_max_batch = fit_slots
			nc_clamped_kv := u64(eff_max_batch) * nc_dsa_cap
			if total_kv_tokens > 0 && nc_clamped_kv < u64(total_kv_tokens) {
				eprintln('[loader] WARNING: nemochonk KV capacity clamped below requested total_kv_tokens=${total_kv_tokens}: allocated ${nc_clamped_kv} tok (${eff_max_batch} slots x ${nc_dsa_cap} dsa_init_cap)')
			}
		} else if total_kv_tokens > 0 && nc_total_kv < u64(total_kv_tokens) {
			eprintln('[loader] WARNING: nemochonk initial DSA KV capacity (${nc_total_kv} tok = ${eff_max_batch} slots x ${nc_dsa_cap} tok/slot) is below requested total_kv_tokens=${total_kv_tokens}')
		}
	} else if effective_budget > fixed_need && kv_bytes_per_tok > 0 {
		avail_kv_bytes := effective_budget - fixed_need
		if kv_toks * kv_bytes_per_tok > avail_kv_bytes {
			mut clamped := (avail_kv_bytes / kv_bytes_per_tok) & ~u64(255)
			if clamped < 256 {
				clamped = 256
			}
			if total_kv_tokens > 0 && clamped < u64(total_kv_tokens) {
				eprintln('[loader] WARNING: kv_pool_nvfp4 clamped below requested total_kv_tokens=${total_kv_tokens} -> ${clamped} tokens (${(clamped * kv_bytes_per_tok) / (1024 * 1024)} MiB) for ${card_gib:.1f} GiB VRAM')
			} else {
				println('[loader] auto-clamped kv_pool_nvfp4 to ${clamped} tokens (${(clamped * kv_bytes_per_tok) / (1024 * 1024)} MiB) for ${card_gib:.1f} GiB VRAM')
			}
			kv_toks = clamped
		}
	}

	mut a := new_arena_allocator(effective_budget)
	a.resolved_max_batch = eff_max_batch
	a.reserve('weights', gpu_weights)!
	if !is_nemochonk {
		a.reserve('kv_pool_nvfp4', kv_toks * kv_bytes_per_tok)!
		a.reserve('sealkv_fp16_sink_tail', sealkv_bytes)!
		if has_gdn {
			a.reserve('gdn_base_and_stage', gdn_bytes)!
		}
	}
	if manifest.cfg.num_experts > 0 {
		a.reserve('moe_ptr_tables', moe_ptr_bytes)!
	}
	// Activation scratch, hyper-connection streams, MoE scratch, and GDN
	// gate/f32 param tail bands: 2560 MiB on >=48 GiB cards (>=10,752 rows),
	// 1024 MiB on <48 GiB cards (>=4,096 rows). Carved in qwen4_arenas.v.
	a.reserve('act_scratch_and_graph_desc', act_bytes)!
	return a
}

pub struct ElasticKvConfig {
pub:
	enabled           bool = true
	reserve_headroom  u64  = 512 * 1024 * 1024
	max_dynamic_bytes u64
}

pub struct DeviceArena {
pub:
	plan    ArenaAllocator
	dry_run bool
pub mut:
	base_ptr           voidptr
	dynamic_base_ptr   voidptr
	region_ptrs        map[string]voidptr
	allocated          bool
	dynamic_allocated  bool
	dynamic_size       u64
	dynamic_kv_off     u64
	dynamic_sk_off     u64
	dynamic_gdn_off    u64
	dynamic_has_gdn    bool
	ext_weights_va     u64
	ext_weights_size   u64
	ext_weights_handle u64
	weights_warm       bool
}

fn is_dynamic_region(name string) bool {
	return name in ['kv_pool_nvfp4', 'sealkv_fp16_sink_tail', 'gdn_base_and_stage']
}

pub fn allocate_device_arena(plan ArenaAllocator, dry_run bool) !DeviceArena {
	mut reg_ptrs := map[string]voidptr{}
	if dry_run || !cuda.is_cuda_enabled() || plan.cursor == 0 {
		for r in plan.regions {
			reg_ptrs[r.name] = unsafe { voidptr(r.offset) }
		}
		return DeviceArena{
			plan:              plan
			dry_run:           true
			base_ptr:          unsafe { nil }
			dynamic_base_ptr:  unsafe { nil }
			region_ptrs:       reg_ptrs
			allocated:         false
			dynamic_allocated: false
		}
	}
	// Boot-time capacity assert (registry 1.4): total arena plan vs the
	// measured card must fail loud with named regions — previously oversized
	// plans died at a bare `cudaMalloc rc=2` with no diagnostic.
	free_b, total_b := cuda.mem_info_bytes() or { 0, 0 }
	if total_b > 0 && plan.cursor > total_b {
		mut big := plan.regions[0]
		for r in plan.regions {
			if r.size > big.size {
				big = r
			}
		}
		return error("boot capacity assert: arena plan ${plan.cursor} B exceeds device total ${total_b} B (free ${free_b} B); largest named region '${big.name}' ${big.size} B")
	}
	mut static_cur := u64(0)
	mut dyn_cur := u64(0)
	mut static_offs := map[string]u64{}
	mut dyn_offs := map[string]u64{}
	for r in plan.regions {
		if is_dynamic_region(r.name) {
			off := align_up(dyn_cur, arena_align)
			dyn_offs[r.name] = off
			dyn_cur = off + r.size
		} else {
			off := align_up(static_cur, arena_align)
			static_offs[r.name] = off
			static_cur = off + r.size
		}
	}
	base := if static_cur > 0 { cuda.malloc_device(static_cur)! } else { unsafe { nil } }
	dyn_base := if dyn_cur > 0 {
		cuda.malloc_device(dyn_cur) or {
			if base != unsafe { nil } {
				cuda.free_device(base)
			}
			return err
		}
	} else {
		unsafe { nil }
	}
	for name, off in static_offs {
		reg_ptrs[name] = unsafe { voidptr(u64(base) + off) }
	}
	for name, off in dyn_offs {
		reg_ptrs[name] = unsafe { voidptr(u64(dyn_base) + off) }
	}
	return DeviceArena{
		plan:              plan
		dry_run:           false
		base_ptr:          base
		dynamic_base_ptr:  dyn_base
		region_ptrs:       reg_ptrs
		allocated:         base != unsafe { nil }
		dynamic_allocated: dyn_base != unsafe { nil }
		dynamic_size:      dyn_cur
		dynamic_kv_off:    dyn_offs['kv_pool_nvfp4'] or { u64(0) }
		dynamic_sk_off:    dyn_offs['sealkv_fp16_sink_tail'] or { u64(0) }
		dynamic_gdn_off:   dyn_offs['gdn_base_and_stage'] or { u64(0) }
		dynamic_has_gdn:   'gdn_base_and_stage' in dyn_offs
	}
}

pub fn allocate_device_arena_with_external_weights(plan ArenaAllocator, ext_va u64, ext_size u64, ext_handle u64, dry_run bool) !DeviceArena {
	if ext_va == 0 {
		return allocate_device_arena(plan, dry_run)
	}
	mut reg_ptrs := map[string]voidptr{}
	if dry_run || !cuda.is_cuda_enabled() || plan.cursor == 0 {
		for r in plan.regions {
			if r.name == 'weights' {
				reg_ptrs[r.name] = unsafe { voidptr(ext_va) }
			} else {
				reg_ptrs[r.name] = unsafe { voidptr(r.offset) }
			}
		}
		return DeviceArena{
			plan:               plan
			dry_run:            true
			base_ptr:           unsafe { nil }
			dynamic_base_ptr:   unsafe { nil }
			region_ptrs:        reg_ptrs
			allocated:          false
			dynamic_allocated:  false
			ext_weights_va:     ext_va
			ext_weights_size:   ext_size
			ext_weights_handle: ext_handle
			weights_warm:       true
		}
	}
	mut static_cur := u64(0)
	mut dyn_cur := u64(0)
	mut static_offs := map[string]u64{}
	mut dyn_offs := map[string]u64{}
	for r in plan.regions {
		if r.name == 'weights' {
			continue
		}
		if is_dynamic_region(r.name) {
			off := align_up(dyn_cur, arena_align)
			dyn_offs[r.name] = off
			dyn_cur = off + r.size
		} else {
			off := align_up(static_cur, arena_align)
			static_offs[r.name] = off
			static_cur = off + r.size
		}
	}
	base := if static_cur > 0 { cuda.malloc_device(static_cur)! } else { unsafe { nil } }
	dyn_base := if dyn_cur > 0 {
		cuda.malloc_device(dyn_cur) or {
			if base != unsafe { nil } {
				cuda.free_device(base)
			}
			return err
		}
	} else {
		unsafe { nil }
	}
	reg_ptrs['weights'] = unsafe { voidptr(ext_va) }
	for name, off in static_offs {
		reg_ptrs[name] = unsafe { voidptr(u64(base) + off) }
	}
	for name, off in dyn_offs {
		reg_ptrs[name] = unsafe { voidptr(u64(dyn_base) + off) }
	}
	return DeviceArena{
		plan:               plan
		dry_run:            false
		base_ptr:           base
		dynamic_base_ptr:   dyn_base
		region_ptrs:        reg_ptrs
		allocated:          base != unsafe { nil }
		dynamic_allocated:  dyn_base != unsafe { nil }
		dynamic_size:       dyn_cur
		dynamic_kv_off:     dyn_offs['kv_pool_nvfp4'] or { u64(0) }
		dynamic_sk_off:     dyn_offs['sealkv_fp16_sink_tail'] or { u64(0) }
		dynamic_gdn_off:    dyn_offs['gdn_base_and_stage'] or { u64(0) }
		dynamic_has_gdn:    'gdn_base_and_stage' in dyn_offs
		ext_weights_va:     ext_va
		ext_weights_size:   ext_size
		ext_weights_handle: ext_handle
		weights_warm:       true
	}
}

pub fn (mut a DeviceArena) reallocate_dynamic(kv_bytes u64, sealkv_bytes u64, gdn_bytes u64) ! {
	mut cur := u64(0)
	kv_off := align_up(cur, arena_align)
	cur = kv_off + kv_bytes
	sk_off := align_up(cur, arena_align)
	cur = sk_off + sealkv_bytes
	gdn_off := align_up(cur, arena_align)
	cur = gdn_off + gdn_bytes

	if a.dry_run || !cuda.is_cuda_enabled() || cur == 0 {
		if a.dynamic_allocated && a.dynamic_base_ptr != unsafe { nil } {
			cuda.free_device(a.dynamic_base_ptr)
			a.dynamic_base_ptr = unsafe { nil }
			a.dynamic_allocated = false
			a.dynamic_size = 0
		}
		a.region_ptrs['kv_pool_nvfp4'] = unsafe { voidptr(kv_off) }
		a.region_ptrs['sealkv_fp16_sink_tail'] = unsafe { voidptr(sk_off) }
		a.dynamic_kv_off = kv_off
		a.dynamic_sk_off = sk_off
		a.dynamic_gdn_off = gdn_off
		a.dynamic_has_gdn = gdn_bytes > 0
		if gdn_bytes > 0 {
			a.region_ptrs['gdn_base_and_stage'] = unsafe { voidptr(gdn_off) }
		} else {
			a.region_ptrs['gdn_base_and_stage'] = unsafe { nil }
		}
		return
	}
	prev_size := a.dynamic_size
	mut new_base := cuda.malloc_device(cur) or {
		return error('reallocate_dynamic(${cur} B) failed (${err}) — preserving live ${prev_size} B dynamic arena')
	}
	if a.dynamic_allocated && a.dynamic_base_ptr != unsafe { nil } {
		cuda.free_device(a.dynamic_base_ptr)
	}
	a.dynamic_base_ptr = new_base
	a.dynamic_allocated = true
	a.dynamic_size = cur
	a.dynamic_kv_off = kv_off
	a.dynamic_sk_off = sk_off
	a.dynamic_gdn_off = gdn_off
	a.dynamic_has_gdn = gdn_bytes > 0
	a.region_ptrs['kv_pool_nvfp4'] = unsafe { voidptr(u64(new_base) + kv_off) }
	a.region_ptrs['sealkv_fp16_sink_tail'] = unsafe { voidptr(u64(new_base) + sk_off) }
	if gdn_bytes > 0 {
		a.region_ptrs['gdn_base_and_stage'] = unsafe { voidptr(u64(new_base) + gdn_off) }
	} else {
		a.region_ptrs['gdn_base_and_stage'] = unsafe { nil }
	}
}

pub fn (a &DeviceArena) can_grow_dynamic_arena(additional_bytes u64) bool {
	if additional_bytes == 0 {
		return true
	}
	need := align_up(additional_bytes, arena_align)
	if a.dry_run || !cuda.is_cuda_enabled() {
		if a.plan.total_budget == 0 {
			return true
		}
		return a.plan.cursor + need <= a.plan.total_budget
	}
	free_b, _ := cuda.mem_info_bytes() or {
		eprintln('[loader] WARN: DeviceArena.can_grow_dynamic_arena mem_info_bytes: ${err}')
		return false
	}
	return free_b >= need
}

pub fn (a &DeviceArena) region_ptr(name string) ?voidptr {
	return a.region_ptrs[name] or { return none }
}

pub fn (mut a DeviceArena) free() {
	if a.dynamic_allocated && a.dynamic_base_ptr != unsafe { nil } {
		cuda.free_device(a.dynamic_base_ptr)
		a.dynamic_base_ptr = unsafe { nil }
		a.dynamic_allocated = false
	}
	if a.allocated && a.base_ptr != unsafe { nil } {
		cuda.free_device(a.base_ptr)
		a.base_ptr = unsafe { nil }
		a.allocated = false
	}
	if a.ext_weights_va != 0 && !a.dry_run && cuda.is_cuda_enabled() {
		rc_unmap := cuda.vmm_unmap_chunk(a.ext_weights_va, a.ext_weights_size)
		if rc_unmap != 0 {
			eprintln('[loader] DeviceArena.free: vmm_unmap_chunk rc=${rc_unmap}')
		}
		rc_rel := cuda.vmm_release_physical(a.ext_weights_handle)
		if rc_rel != 0 {
			eprintln('[loader] DeviceArena.free: vmm_release_physical rc=${rc_rel}')
		}
		rc_va := cuda.vmm_free_va(a.ext_weights_va, a.ext_weights_size)
		if rc_va != 0 {
			eprintln('[loader] DeviceArena.free: vmm_free_va rc=${rc_va}')
		}
	}
	a.dynamic_size = 0
	a.ext_weights_va = 0
	a.ext_weights_size = 0
	a.ext_weights_handle = 0
	a.weights_warm = false
	a.region_ptrs.clear()
	a.plan.regions.clear()
}

pub struct LoadedWeightTensor {
pub:
	name      string
	fmt       QuantFormat
	shape     []i64
	bytes     u64
	dev_ptr   voidptr
	scale_ptr voidptr
	suh_ptr   voidptr
	svh_ptr   voidptr
	bits      int = 16
	codebook  int
	global_sc f32 = 1.0
}

pub struct LayerWeightMap {
pub:
	layer_idx          int
	input_norm         ?QuantTensorDesc
	post_norm          ?QuantTensorDesc
	q_proj             ?QuantTensorDesc
	k_proj             ?QuantTensorDesc
	v_proj             ?QuantTensorDesc
	o_proj             ?QuantTensorDesc
	q_norm             ?QuantTensorDesc
	k_norm             ?QuantTensorDesc
	idx_q_proj         ?QuantTensorDesc
	idx_k_proj         ?QuantTensorDesc
	idx_qk_proj        ?QuantTensorDesc
	idx_q_norm         ?QuantTensorDesc
	idx_k_norm         ?QuantTensorDesc
	gdn_qkvz           ?QuantTensorDesc
	gdn_qkv            ?QuantTensorDesc
	gdn_z              ?QuantTensorDesc
	gdn_a              ?QuantTensorDesc
	gdn_b              ?QuantTensorDesc
	gdn_conv_w         ?QuantTensorDesc
	gdn_conv_b         ?QuantTensorDesc
	gdn_dt_bias        ?QuantTensorDesc
	gdn_a_log          ?QuantTensorDesc
	gdn_norm           ?QuantTensorDesc
	gdn_out            ?QuantTensorDesc
	moe_gate           ?QuantTensorDesc
	moe_experts        ?QuantTensorDesc
	shared_gate        ?QuantTensorDesc
	shared_up          ?QuantTensorDesc
	shared_down        ?QuantTensorDesc
	shared_expert_gate ?QuantTensorDesc
	hc_proj_h          ?QuantTensorDesc
	hc_upx_h           ?QuantTensorDesc
	hc_w_h             ?QuantTensorDesc
	attn_hc_norm       ?QuantTensorDesc
	attn_hc_down       ?QuantTensorDesc
	attn_hc_up         ?QuantTensorDesc
	attn_hc_inject     ?QuantTensorDesc
	mlp_hc_norm        ?QuantTensorDesc
	mlp_hc_down        ?QuantTensorDesc
	mlp_hc_up          ?QuantTensorDesc
	mlp_hc_inject      ?QuantTensorDesc
	ple_key_proj       ?QuantTensorDesc
	ple_value_proj     ?QuantTensorDesc
	ple_norm_key       ?QuantTensorDesc
	ple_norm_query     ?QuantTensorDesc
	ple_norm_conv      ?QuantTensorDesc
	ple_conv1d         ?QuantTensorDesc
}

pub struct ShardLoader {
pub:
	manifest ModelManifest
	index    map[string]TensorLoc
	dry_run  bool
pub mut:
	weight_cursor   u64
	weight_base     voidptr
	weight_limit    u64
	ptr_cursor      u64
	ptr_base        voidptr
	ptr_limit       u64
	device_ptrs     map[string]voidptr
	open_files      map[string]os.File
	mmap_ptrs       map[string]voidptr
	mmap_sizes      map[string]u64
	staging_ptr     voidptr
	staging_cap     u64
	staging_off     u64
	last_dma_stream cuda.Stream
	loaded_bytes    u64
	loaded_count    int
	q4bin_manifest  ?Q4BinManifest
	q4bin_error     string
	weight_keeper   WeightKeeperRegistry
}

pub fn new_shard_loader(manifest ModelManifest, arena &DeviceArena, dry_run bool) ShardLoader {
	mut limit := u64(0)
	mut ptr_lim := u64(0)
	for r in arena.plan.regions {
		if r.name == 'weights' {
			limit = r.size
		} else if r.name == 'moe_ptr_tables' {
			ptr_lim = r.size
		}
	}
	mut q4_opt := ?Q4BinManifest(none)
	mut q4_err := ''
	if manifest.dir.len > 0 {
		q4_path := os.join_path(manifest.dir, 'model.q4bin')
		if os.exists(q4_path) {
			m := open_q4bin_image(q4_path) or {
				q4_err = 'corrupt or unreadable q4bin image ${q4_path}: ${err}'
				eprintln('[loader] ERROR: ${q4_err}')
				Q4BinManifest{}
			}
			if m.path.len > 0 {
				q4_opt = m
			}
		}
	}
	return ShardLoader{
		manifest:       manifest
		index:          map[string]TensorLoc{}
		dry_run:        dry_run || arena.dry_run
		weight_base:    arena.region_ptr('weights') or { unsafe { nil } }
		weight_limit:   limit
		ptr_base:       arena.region_ptr('moe_ptr_tables') or { unsafe { nil } }
		ptr_limit:      ptr_lim
		device_ptrs:    map[string]voidptr{}
		open_files:     map[string]os.File{}
		mmap_ptrs:      map[string]voidptr{}
		mmap_sizes:     map[string]u64{}
		q4bin_manifest: q4_opt
		q4bin_error:    q4_err
		weight_keeper:  new_weight_keeper_registry()
	}
}

pub fn (mut l ShardLoader) flush_staging(sp &cuda.StreamPair) ! {
	if l.staging_off == 0 {
		return
	}
	if !l.dry_run && cuda.is_cuda_enabled() {
		rc := cuda.stream_synchronize(sp.dma)
		if rc != 0 {
			return error('cuda stream_synchronize(dma) failed: rc=${rc}')
		}
	}
	l.staging_off = 0
}

pub fn (mut l ShardLoader) cleanup() {
	if l.staging_off > 0 && !l.dry_run && cuda.is_cuda_enabled() {
		cuda.stream_synchronize(l.last_dma_stream)
		l.staging_off = 0
	}
	if l.staging_ptr != unsafe { nil } {
		cuda.free_host_pinned(l.staging_ptr)
		l.staging_ptr = unsafe { nil }
		l.staging_cap = 0
	}
	for path, ptr in l.mmap_ptrs {
		if ptr != unsafe { nil } {
			sz := l.mmap_sizes[path] or { u64(0) }
			if sz > 0 {
				C.munmap(ptr, sz)
			}
		}
	}
	l.mmap_ptrs.clear()
	l.mmap_sizes.clear()
	for _, mut f in l.open_files {
		f.close()
	}
	l.open_files.clear()
	l.device_ptrs.clear()
}

fn bf16_bits_to_f16_bits(b u16) u16 {
	f32_bits := u32(b) << 16
	sign := (f32_bits >> 16) & 0x8000
	exp := int((f32_bits >> 23) & 0xFF)
	mant := f32_bits & 0x7FFFFF
	if exp == 255 {
		if mant != 0 {
			return u16(sign | 0x7E00 | (mant >> 13))
		}
		return u16(sign | 0x7C00)
	}
	mut e := exp - 112
	if e >= 31 {
		return u16(sign | 0x7C00)
	}
	if e <= 0 {
		if e < -10 {
			return u16(sign)
		}
		m_full := mant | 0x800000
		shift := u32(14 - e)
		mut m := m_full >> shift
		round_bit := (m_full >> (shift - 1)) & 1
		sticky := if (m_full & ((u32(1) << (shift - 1)) - 1)) != 0 { u32(1) } else { u32(0) }
		if round_bit != 0 && (sticky != 0 || (m & 1) != 0) {
			m++
		}
		return u16(sign | m)
	}
	mut h_mant := mant >> 13
	round_bit := (mant >> 12) & 1
	sticky := if (mant & 0xFFF) != 0 { u32(1) } else { u32(0) }
	if round_bit != 0 && (sticky != 0 || (h_mant & 1) != 0) {
		h_mant++
		if h_mant >= 1024 {
			h_mant = 0
			e++
			if e >= 31 {
				return u16(sign | 0x7C00)
			}
		}
	}
	return u16(sign | (u32(e) << 10) | h_mant)
}

fn (mut l ShardLoader) ensure_shard_mapped(path string) ?voidptr {
	if path in l.mmap_ptrs {
		ptr := l.mmap_ptrs[path] or { unsafe { nil } }
		if ptr == unsafe { nil } {
			return none
		}
		return ptr
	}
	if path !in l.open_files {
		l.open_files[path] = os.open(path) or {
			l.mmap_ptrs[path] = unsafe { nil }
			return none
		}
	}
	f := l.open_files[path]
	mut st := C.stat{}
	if C.fstat(f.fd, &st) != 0 || st.st_size <= 0 {
		l.mmap_ptrs[path] = unsafe { nil }
		return none
	}
	fsize := u64(st.st_size)
	ptr := C.mmap(unsafe { nil }, fsize, C.PROT_READ, C.MAP_PRIVATE, f.fd, 0)
	if ptr == unsafe { nil } || ptr == unsafe { voidptr(~u64(0)) } {
		l.mmap_ptrs[path] = unsafe { nil }
		return none
	}
	l.mmap_ptrs[path] = ptr
	l.mmap_sizes[path] = fsize
	return ptr
}

fn (mut l ShardLoader) read_loc_bytes_cached(loc TensorLoc) ![]u8 {
	if loc.meta.dtype == fitq_decoded_dtype {
		return error('read_loc_bytes_cached: ${loc.meta.name} is FITQ_DECODED; decode through the FITQ core or preloaded device pointer (raw payload read refused)')
	}
	if loc.meta.length == 0 {
		return []u8{}
	}
	if q4m := l.q4bin_manifest {
		if loc.meta.name in q4m.entries {
			q4_raw := read_q4bin_tensor_o_direct(q4m, loc.meta.name)!
			if u64(q4_raw.len) != loc.meta.length {
				return error('q4bin length mismatch for ${loc.meta.name}: got ${q4_raw.len}, expected ${loc.meta.length}')
			}
			return q4_raw
		}
	}
	if loc.shard_path !in l.open_files {
		l.open_files[loc.shard_path] = os.open(loc.shard_path)!
	}
	mut f := l.open_files[loc.shard_path]
	if loc.meta.length > u64(0x7fffffff) {
		return error('tensor ${loc.meta.name} exceeds max supported read size: ${loc.meta.length}')
	}
	if loc.data_offset > (~u64(0)) - loc.meta.offset {
		return error('tensor ${loc.meta.name} offset overflow: ${loc.data_offset} + ${loc.meta.offset}')
	}
	chunk_max := u64(256) * 1024 * 1024
	if loc.meta.length <= chunk_max {
		buf := f.read_bytes_at(int(loc.meta.length), loc.data_offset + loc.meta.offset)
		if u64(buf.len) < loc.meta.length {
			return error('short read on ${loc.shard_path} for ${loc.meta.name}: ${buf.len}/${loc.meta.length}')
		}
		return buf
	}
	mut out := []u8{cap: int(loc.meta.length)}
	mut rem := loc.meta.length
	mut off := loc.data_offset + loc.meta.offset
	for rem > 0 {
		take := if rem > chunk_max { chunk_max } else { rem }
		part := f.read_bytes_at(int(take), off)
		if u64(part.len) < take {
			return error('short read on ${loc.shard_path} for ${loc.meta.name}: ${u64(out.len) + u64(part.len)}/${loc.meta.length}')
		}
		out << part
		off += take
		rem -= take
	}
	return out
}

fn (mut l ShardLoader) alloc_staging_slice(bytes u64, sp &cuda.StreamPair) !voidptr {
	need := align_up(bytes, 256)
	if l.staging_off > 0 && l.last_dma_stream != sp.dma && !l.dry_run && cuda.is_cuda_enabled() {
		rc := cuda.stream_synchronize(l.last_dma_stream)
		if rc != 0 {
			return error('cuda stream_synchronize(last_dma_stream) failed: rc=${rc}')
		}
		l.staging_off = 0
	}
	mut new_ptr := voidptr(unsafe { nil })
	mut committed := false
	defer {
		if !committed && new_ptr != unsafe { nil } {
			cuda.free_host_pinned(new_ptr)
		}
	}
	if l.staging_ptr == unsafe { nil } {
		alloc_sz := if need > staging_ring_bytes {
			align_up(need, 4096)
		} else {
			staging_ring_bytes
		}
		new_ptr = cuda.malloc_host_pinned(alloc_sz)!
		l.staging_ptr = new_ptr
		l.staging_cap = alloc_sz
		l.staging_off = 0
		committed = true
	} else if need > l.staging_cap {
		l.flush_staging(sp)!
		alloc_sz := align_up(need, 4096)
		new_ptr = cuda.malloc_host_pinned(alloc_sz)!
		old_ptr := l.staging_ptr
		l.staging_ptr = new_ptr
		l.staging_cap = alloc_sz
		l.staging_off = 0
		committed = true
		cuda.free_host_pinned(old_ptr)
	} else if l.staging_off + need > l.staging_cap {
		l.flush_staging(sp)!
	}
	slice_ptr := unsafe { voidptr(u64(l.staging_ptr) + l.staging_off) }
	l.staging_off += need
	l.last_dma_stream = sp.dma
	return slice_ptr
}

pub fn (mut l ShardLoader) stage_loc_to_device(loc TensorLoc, sp &cuda.StreamPair) !voidptr {
	if existing := l.device_ptrs[loc.meta.name] {
		return existing
	}
	if loc.meta.dtype == fitq_decoded_dtype {
		return error('stage_loc_to_device: ${loc.meta.name} is FITQ_DECODED but no preloaded device pointer exists; FITQ preload must bind it before staging')
	}
	aligned := align_up(loc.meta.length, 256)
	if l.weight_limit > 0 && l.weight_cursor + aligned > l.weight_limit {
		return error('weights arena exhausted loading ${loc.meta.name}')
	}
	dst := unsafe { voidptr(u64(l.weight_base) + l.weight_cursor) }
	if !l.dry_run && cuda.is_cuda_enabled() && loc.meta.length > 0 {
		host_pinned := l.alloc_staging_slice(loc.meta.length, sp)!
		if base_ptr := l.ensure_shard_mapped(loc.shard_path) {
			mapped_sz := l.mmap_sizes[loc.shard_path] or { u64(0) }
			if loc.data_offset > mapped_sz || loc.meta.offset > mapped_sz - loc.data_offset {
				return error('mmap offset overflow/bounds exceeded on ${loc.shard_path} for ${loc.meta.name}: off=${loc.data_offset}+${loc.meta.offset} > ${mapped_sz}')
			}
			file_off := loc.data_offset + loc.meta.offset
			if loc.meta.length > mapped_sz - file_off {
				return error('mmap bounds exceeded on ${loc.shard_path} for ${loc.meta.name}: off=${file_off} len=${loc.meta.length} > ${mapped_sz}')
			}
			src_ptr := unsafe { voidptr(u64(base_ptr) + file_off) }
			if loc.meta.dtype == 'BF16' && !is_native_bf16_vision_tensor(loc.meta.name) {
				n_elem := loc.meta.length / 2
				src_u16 := unsafe { &u16(src_ptr) }
				mut dst_u16 := unsafe { &u16(host_pinned) }
				for i := u64(0); i < n_elem; i++ {
					unsafe {
						dst_u16[i] = bf16_bits_to_f16_bits(src_u16[i])
					}
				}
			} else {
				unsafe { C.memcpy(host_pinned, src_ptr, loc.meta.length) }
			}
		} else {
			raw := l.read_loc_bytes_cached(loc)!
			if loc.meta.dtype == 'BF16' && !is_native_bf16_vision_tensor(loc.meta.name) {
				n_elem := raw.len / 2
				mut dst_u16 := unsafe { &u16(host_pinned) }
				for i := 0; i < n_elem; i++ {
					b := binary.little_endian_u16(raw[i * 2..i * 2 + 2])
					unsafe {
						dst_u16[i] = bf16_bits_to_f16_bits(b)
					}
				}
			} else {
				unsafe { C.memcpy(host_pinned, raw.data, loc.meta.length) }
			}
		}
		rc := cuda.memcpy_async(dst, host_pinned, loc.meta.length, cuda.cuda_memcpy_host_to_device, sp.dma)
		if rc != 0 {
			return error('cuda.memcpy_async failed for ${loc.meta.name}: rc=${rc}')
		}
	}
	l.weight_cursor += aligned
	l.loaded_bytes += loc.meta.length
	l.loaded_count++
	l.device_ptrs[loc.meta.name] = dst
	return dst
}

pub fn (mut l ShardLoader) alloc_ptr_table(ptrs []voidptr, sp &cuda.StreamPair) !&voidptr {
	bytes := u64(ptrs.len) * 8
	aligned := align_up(bytes, 256)
	if l.ptr_base == unsafe { nil } || (l.ptr_limit > 0 && l.ptr_cursor + aligned > l.ptr_limit) {
		return error('moe_ptr_tables arena exhausted')
	}
	dst := unsafe { &voidptr(u64(l.ptr_base) + l.ptr_cursor) }
	if !l.dry_run && cuda.is_cuda_enabled() && bytes > 0 {
		host_pinned := l.alloc_staging_slice(bytes, sp)!
		unsafe { C.memcpy(host_pinned, ptrs.data, bytes) }
		rc := cuda.memcpy_async(voidptr(dst), host_pinned, bytes, cuda.cuda_memcpy_host_to_device, sp.dma)
		if rc != 0 {
			return error('cuda.memcpy_async failed for moe_ptr_table: rc=${rc}')
		}
	}
	l.ptr_cursor += aligned
	return dst
}

pub fn (mut l ShardLoader) alloc_u8_table(vals []u8, sp &cuda.StreamPair) !&u8 {
	bytes := u64(vals.len)
	aligned := align_up(bytes, 256)
	if l.ptr_base == unsafe { nil } || (l.ptr_limit > 0 && l.ptr_cursor + aligned > l.ptr_limit) {
		return error('moe_ptr_tables arena exhausted')
	}
	dst := unsafe { &u8(u64(l.ptr_base) + l.ptr_cursor) }
	if !l.dry_run && cuda.is_cuda_enabled() && bytes > 0 {
		host_pinned := l.alloc_staging_slice(bytes, sp)!
		unsafe { C.memcpy(host_pinned, vals.data, bytes) }
		rc := cuda.memcpy_async(voidptr(dst), host_pinned, bytes, cuda.cuda_memcpy_host_to_device, sp.dma)
		if rc != 0 {
			return error('cuda.memcpy_async failed for moe_u8_table: rc=${rc}')
		}
	}
	l.ptr_cursor += aligned
	return dst
}

pub fn (mut l ShardLoader) load_host_f16_tensor(base_name string) ![]u16 {
	if fitq_manifest_is_fitq(&l.manifest) {
		f := l.manifest.fitq_open()!
		plan := fitq_decode_plan(&f, base_name)!
		info := fitq_tensor(&f, plan.record) or {
			return error('FITQ host f16 tensor record ${plan.record} missing from parser map')
		}
		mut bits := fitq_decode_tensor_f16_bits(&f, plan.record)!
		if plan.split && plan.num_rows > 0 && info.shape.len == 2 {
			row_len := int(info.shape[1])
			start := plan.first_row * row_len
			count := plan.num_rows * row_len
			if start < 0 || count <= 0 || start + count > bits.len {
				return error('FITQ host f16 split ${base_name}: row range [${plan.first_row}, ${plan.first_row + plan.num_rows}) exceeds decoded rows')
			}
			bits = bits[start..start + count].clone()
		}
		return bits
	}
	qdesc := l.manifest.resolve_quant_tensor(base_name) or {
		return error('host f16 tensor not found: ${base_name}')
	}
	if qdesc.weight.meta.dtype != 'F16' && qdesc.weight.meta.dtype != 'BF16' {
		return error('load_host_f16_tensor: unsupported dtype ${qdesc.weight.meta.dtype} for ${base_name} (expected F16/BF16)')
	}
	raw := l.read_loc_bytes_cached(qdesc.weight)!
	if raw.len % 2 != 0 {
		return error('load_host_f16_tensor: odd byte count (${raw.len}) for ${base_name}')
	}
	n_elem := raw.len / 2
	mut out := []u16{len: n_elem}
	is_bf16 := qdesc.weight.meta.dtype == 'BF16'
	for i := 0; i < n_elem; i++ {
		v := binary.little_endian_u16(raw[i * 2..i * 2 + 2])
		out[i] = if is_bf16 { bf16_bits_to_f16_bits(v) } else { v }
	}
	return out
}

fn f16_bits_to_f32(h u16) f32 {
	// Exact host-side half->float; mirrors f16_u16_to_f32 in model/qwen4_exp.v
	// (loader cannot import model). Handles zeros, subnormals, inf/nan.
	sign := (u32(h) & 0x8000) << 16
	exp := (u32(h) >> 10) & 0x1F
	mant := u32(h) & 0x3FF
	mut bits := u32(0)
	if exp == 0 {
		if mant == 0 {
			bits = sign
		} else {
			mut mm := mant
			mut ee := u32(127 - 14)
			for (mm & 0x400) == 0 {
				mm <<= 1
				ee--
			}
			mm &= 0x3FF
			bits = sign | (ee << 23) | (mm << 13)
		}
	} else if exp == 31 {
		bits = sign | 0x7F800000 | (mant << 13)
	} else {
		bits = sign | ((exp + 112) << 23) | (mant << 13)
	}
	return math.f32_from_bits(bits)
}

// load_widened_f32 reads a small host tensor and returns exact f32 values.
// GDN ABI v2 takes `const float*` for A_log/dt_bias; those ship BF16 in this
// checkpoint and the generic 2-byte staging path converts BF16->f16 bits
// (stage_loc_to_device), so feeding the staged device pointer to an f32 read
// is garbage. BF16->f32 via bits<<16 is lossless; F16->f32 is exact.
pub fn (mut l ShardLoader) load_widened_f32(base_name string) ![]f32 {
	if fitq_manifest_is_fitq(&l.manifest) {
		f := l.manifest.fitq_open()!
		plan := fitq_decode_plan(&f, base_name)!
		info := fitq_tensor(&f, plan.record) or {
			return error('FITQ widened f32 record ${plan.record} missing from parser map')
		}
		mut vals := fitq_decode_tensor_f32(&f, plan.record)!
		if plan.split && plan.num_rows > 0 && info.shape.len == 2 {
			row_len := int(info.shape[1])
			start := plan.first_row * row_len
			count := plan.num_rows * row_len
			if start < 0 || count <= 0 || start + count > vals.len {
				return error('FITQ widened f32 split ${base_name}: row range [${plan.first_row}, ${plan.first_row + plan.num_rows}) exceeds decoded rows')
			}
			vals = vals[start..start + count].clone()
		}
		return vals
	}
	qdesc := l.manifest.resolve_quant_tensor(base_name) or {
		return error('widened f32 tensor not found: ${base_name}')
	}
	if qdesc.weight.meta.dtype == 'F32' {
		raw := l.read_loc_bytes_cached(qdesc.weight)!
		if raw.len % 4 != 0 {
			return error('load_widened_f32: misaligned F32 byte count (${raw.len}) for ${base_name}')
		}
		n_elem := raw.len / 4
		mut out := []f32{len: n_elem}
		for i := 0; i < n_elem; i++ {
			out[i] = math.f32_from_bits(binary.little_endian_u32(raw[i * 4..i * 4 + 4]))
		}
		return out
	}
	if qdesc.weight.meta.dtype != 'BF16' && qdesc.weight.meta.dtype != 'F16' {
		return error('load_widened_f32: unsupported dtype ${qdesc.weight.meta.dtype} for ${base_name} (expected F32/BF16/F16)')
	}
	raw := l.read_loc_bytes_cached(qdesc.weight)!
	if raw.len % 2 != 0 {
		return error('load_widened_f32: odd byte count (${raw.len}) for ${base_name}')
	}
	n_elem := raw.len / 2
	is_bf16 := qdesc.weight.meta.dtype == 'BF16'
	mut out := []f32{len: n_elem}
	for i := 0; i < n_elem; i++ {
		v := binary.little_endian_u16(raw[i * 2..i * 2 + 2])
		out[i] = if is_bf16 { math.f32_from_bits(u32(v) << 16) } else { f16_bits_to_f32(v) }
	}
	return out
}

pub fn (mut l ShardLoader) load_quant_tensor(base_name string, sp &cuda.StreamPair) !LoadedWeightTensor {
	qdesc := l.manifest.resolve_quant_tensor_meta(base_name) or {
		return error('quantized or fp16 tensor not found: ${base_name}')
	}
	if qdesc.fmt == .fp32 {
		return error('load_quant_tensor: unsupported F32 tensor ${base_name}; use load_widened_f32 instead of staging as raw fp16')
	}
	mut g_scale := qdesc.global_scale
	if qdesc.fmt == .nvfp4 {
		gs_loc := qdesc.global_scale_loc or {
			return error('NVFP4 tensor ${base_name} missing required weight_global_scale')
		}
		raw := l.read_loc_bytes_cached(gs_loc)!
		if raw.len < 4 {
			return error('NVFP4 tensor ${base_name} weight_global_scale truncated: ${raw.len}/4 bytes')
		}
		bits := binary.little_endian_u32(raw[..4])
		g_scale = *unsafe { &f32(&bits) }
		if math.is_nan(f64(g_scale)) || math.is_inf(f64(g_scale), 0) || g_scale <= f32(0.0) {
			return error('NVFP4 tensor ${base_name} has invalid weight_global_scale: ${g_scale}')
		}
	}
	if qdesc.fmt == .fp8_e4m3 && qdesc.scales != none && !has_fp8_block_scale_128(qdesc) {
		return error('FP8 tensor ${base_name} has scales without 128x128 block-scale geometry (got ${qdesc.block_scale_rows}x${qdesc.block_scale_cols})')
	}
	w_ptr := l.stage_loc_to_device(qdesc.weight, sp)!
	mut sc_ptr := unsafe { nil }
	if sc := qdesc.scales {
		sc_ptr = l.stage_loc_to_device(sc, sp)!
	}
	mut suh_ptr := unsafe { nil }
	if su := qdesc.suh {
		suh_ptr = l.stage_loc_to_device(su, sp)!
	}
	mut svh_ptr := unsafe { nil }
	if sv := qdesc.svh {
		svh_ptr = l.stage_loc_to_device(sv, sp)!
	}
	return LoadedWeightTensor{
		name:      base_name
		fmt:       qdesc.fmt
		shape:     qdesc.weight.meta.shape
		bytes:     qdesc.weight.meta.length
		dev_ptr:   w_ptr
		scale_ptr: sc_ptr
		suh_ptr:   suh_ptr
		svh_ptr:   svh_ptr
		bits:      qdesc.bits_per_weight
		codebook:  qdesc.codebook_id
		global_sc: g_scale
	}
}
