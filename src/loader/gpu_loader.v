module loader

import cuda
import encoding.binary
import math
import os
import time

#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#include "@VMODROOT/src/loader/scm_rights_helper.h"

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
const preload_fadv_sequential = 2
const preload_fadv_dontneed = 4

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
	return (v + align - 1) & ~(align - 1)
}

pub fn new_arena_allocator(budget_bytes u64) ArenaAllocator {
	return ArenaAllocator{
		total_budget: budget_bytes
		regions: []ArenaRegion{}
	}
}

pub fn (mut a ArenaAllocator) reserve(name string, bytes u64) !ArenaRegion {
	off := align_up(a.cursor, arena_align)
	end := off + bytes
	if a.total_budget > 0 && end > a.total_budget {
		return error('arena OOM reserving ${name} (${bytes} B): ${end} > ${a.total_budget}')
	}
	reg := ArenaRegion{
		name: name
		offset: off
		size: bytes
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
	// Exclude streamed NVMe PLE table from GPU weight arena and detect HC weights
	mut gpu_weights := u64(0)
	mut has_hc_weights := false
	mut gguf_or_espack_shards := 0
	for s in manifest.shards {
		cfmt := detect_container_format(s.path)
		if cfmt == .gguf || cfmt == .espack {
			gguf_or_espack_shards++
		}
		if s.path != manifest.ple_path {
			mut shard_sum := u64(0)
			for name, tm in s.tensors {
				shard_sum += align_up(tm.length, 256)
				if !has_hc_weights && name.contains('hyper_connection.input_mix_weight_down') {
					has_hc_weights = true
				}
			}
			gpu_weights += shard_sum
		}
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
		full_blk_sz := down_i8_sz + down_sc_sz + up_i8_sz + up_sc_sz + inj_i8_sz + inj_sc_sz
		collapse_sz := down_i8_sz + down_sc_sz + up_i8_sz + up_sc_sz
		n_hc_layers := u64(if manifest.cfg.num_hidden_layers > 0 { manifest.cfg.num_hidden_layers } else { 0 })
		n_mtp := u64(if manifest.cfg.mtp_num_hidden_layers > 0 { manifest.cfg.mtp_num_hidden_layers } else { 0 })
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
	effective_budget := if budget > reserved_headroom { budget - reserved_headroom } else { budget }
	kv_h := if manifest.cfg.num_key_value_heads > 0 { manifest.cfg.num_key_value_heads } else { 1 }
	hd := if manifest.cfg.head_dim > 0 { manifest.cfg.head_dim } else { 128 }
	// Per-layer FP16 open tails: each paged-KV layer needs its own slot planes.
	kv_layers := manifest.cfg.kv_layer_count()
	sealkv_per_slot := u64(2) * 256 * u64(kv_h) * u64(hd) * 4 * u64(kv_layers)
	has_gdn := manifest.cfg.linear_num_value_heads > 0 || manifest.cfg.model_type !in ['qwen3', 'qwen2', 'llama']
	mut gdn_per_slot := u64(0)
	mut late_per_slot := u64(0)
	if has_gdn {
		n_gdn := u64(manifest.cfg.gdn_layer_count())
		cs, ss_f32 := manifest.cfg.gdn_state_strides()
		ss := if gdn_state_f16 { ss_f32 / 2 } else { ss_f32 }
		gdn_per_slot = n_gdn * (cs + ss) * 2
		// Account for late per-slot allocations outside the main arena
		// (ensure_gdn_i8_buffers: base+stage i8 + err_i4 + scales; ensure_deltalog_buffers: window=16).
		vh := u64(if manifest.cfg.linear_num_value_heads > 0 { manifest.cfg.linear_num_value_heads } else { 48 })
		kh := u64(if manifest.cfg.linear_num_key_heads > 0 { manifest.cfg.linear_num_key_heads } else { 16 })
		dk := u64(if manifest.cfg.linear_key_head_dim > 0 { manifest.cfg.linear_key_head_dim } else { 128 })
		dv := u64(if manifest.cfg.linear_value_head_dim > 0 { manifest.cfg.linear_value_head_dim } else { 128 })
		gdn_i8_ef_per_slot := n_gdn * (vh * dk * dv * 3)
		deltalog_per_slot := n_gdn * 16 * (cs + kh * dk * 2 + vh * dv * 2 + vh * 4)
		late_per_slot = gdn_i8_ef_per_slot + deltalog_per_slot
	}
	bytes_per_slot := sealkv_per_slot + gdn_per_slot
	auto_slot_bytes := bytes_per_slot + late_per_slot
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
	mut kv_toks := if total_kv_tokens > 0 { u64(total_kv_tokens) } else { u64(eff_max_batch) * u64(max_seq) }
	mut sealkv_bytes := u64(eff_max_batch) * sealkv_per_slot
	mut gdn_bytes := u64(eff_max_batch) * gdn_per_slot

	// Dynamic slot auto-expansion: decouple concurrent slots from the default
	// KV pool budget so spare VRAM above vram_reserve_gib expands GDN/SealKV
	// slots completely dynamically with no hardcoded cap, keeping kv_toks intact.
	if bytes_per_slot > 0 && ((eff_max_batch <= 6 && card_gib >= 48.0)
		|| (eff_max_batch <= 8 && card_gib >= 20.0 && card_gib < 48.0 && total_kv_tokens > 0)) {
		base_fixed := align_up(gpu_weights, arena_align) + align_up(kv_toks * kv_bytes_per_tok, arena_align)
			+ align_up(moe_ptr_bytes, arena_align) + align_up(act_bytes, arena_align) + 2 * arena_align
		safety_reserve := u64(512) * 1024 * 1024
		if effective_budget > base_fixed + safety_reserve {
			avail_for_slots := effective_budget - base_fixed - safety_reserve
			auto_slots := int(avail_for_slots / auto_slot_bytes)
			if auto_slots > eff_max_batch {
				orig_batch := eff_max_batch
				eff_max_batch = auto_slots
				sealkv_bytes = u64(eff_max_batch) * sealkv_per_slot
				gdn_bytes = u64(eff_max_batch) * gdn_per_slot
				println('[loader] dynamic auto-slots: expanded max_batch ${orig_batch} -> ${eff_max_batch} (${(u64(eff_max_batch) * auto_slot_bytes) / (1024 * 1024)} MiB incl. late state, reserve=${reserve_gib:.1f} GiB, keeping full kv_pool=${kv_toks} tok)')
			}
		}
	}

	fixed_need := align_up(gpu_weights, arena_align) + align_up(sealkv_bytes, arena_align)
		+ align_up(gdn_bytes, arena_align) + align_up(moe_ptr_bytes, arena_align)
		+ align_up(act_bytes, arena_align) + arena_align

	if effective_budget > fixed_need && kv_bytes_per_tok > 0 {
		avail_kv_bytes := effective_budget - fixed_need
		if kv_toks * kv_bytes_per_tok > avail_kv_bytes {
			mut clamped := (avail_kv_bytes / kv_bytes_per_tok) & ~u64(255)
			if clamped < 256 {
				clamped = 256
			}
			kv_toks = clamped
			println('[loader] auto-clamped kv_pool_nvfp4 to ${kv_toks} tokens (${(kv_toks * kv_bytes_per_tok) / (1024 * 1024)} MiB) for ${card_gib:.1f} GiB VRAM')
		}
	}

	mut a := new_arena_allocator(effective_budget)
	a.resolved_max_batch = eff_max_batch
	a.reserve('weights', gpu_weights)!
	a.reserve('kv_pool_nvfp4', kv_toks * kv_bytes_per_tok)!
	a.reserve('sealkv_fp16_sink_tail', sealkv_bytes)!
	if has_gdn {
		a.reserve('gdn_base_and_stage', gdn_bytes)!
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
			plan: plan
			dry_run: true
			base_ptr: unsafe { nil }
			dynamic_base_ptr: unsafe { nil }
			region_ptrs: reg_ptrs
			allocated: false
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
		plan: plan
		dry_run: false
		base_ptr: base
		dynamic_base_ptr: dyn_base
		region_ptrs: reg_ptrs
		allocated: base != unsafe { nil }
		dynamic_allocated: dyn_base != unsafe { nil }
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
		}
		a.region_ptrs['kv_pool_nvfp4'] = unsafe { voidptr(kv_off) }
		a.region_ptrs['sealkv_fp16_sink_tail'] = unsafe { voidptr(sk_off) }
		if gdn_bytes > 0 {
			a.region_ptrs['gdn_base_and_stage'] = unsafe { voidptr(gdn_off) }
		} else {
			a.region_ptrs['gdn_base_and_stage'] = unsafe { nil }
		}
		return
	}
	mut new_base := unsafe { nil }
	if a.can_grow_dynamic_arena(cur) {
		new_base = cuda.malloc_device(cur) or { unsafe { nil } }
	}
	if new_base != unsafe { nil } {
		if a.dynamic_allocated && a.dynamic_base_ptr != unsafe { nil } {
			cuda.free_device(a.dynamic_base_ptr)
		}
	} else {
		if a.dynamic_allocated && a.dynamic_base_ptr != unsafe { nil } {
			cuda.free_device(a.dynamic_base_ptr)
			a.dynamic_base_ptr = unsafe { nil }
			a.dynamic_allocated = false
		}
		a.region_ptrs['kv_pool_nvfp4'] = unsafe { nil }
		a.region_ptrs['sealkv_fp16_sink_tail'] = unsafe { nil }
		a.region_ptrs['gdn_base_and_stage'] = unsafe { nil }
		new_base = cuda.malloc_device(cur)!
	}
	a.dynamic_base_ptr = new_base
	a.dynamic_allocated = true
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
	free_b, _ := cuda.mem_info_bytes() or { return false }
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
		_ = cuda.vmm_unmap_chunk(a.ext_weights_va, a.ext_weights_size)
		_ = cuda.vmm_release_physical(a.ext_weights_handle)
		_ = cuda.vmm_free_va(a.ext_weights_va, a.ext_weights_size)
	}
	a.ext_weights_va = 0
	a.ext_weights_size = 0
	a.ext_weights_handle = 0
	a.weights_warm = false
}

pub struct LoadedWeightTensor {
pub:
	name       string
	fmt        QuantFormat
	shape      []i64
	bytes      u64
	dev_ptr    voidptr
	scale_ptr  voidptr
	suh_ptr    voidptr
	svh_ptr    voidptr
	bits       int = 16
	codebook   int
	global_sc  f32 = 1.0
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
	weight_cursor u64
	weight_base   voidptr
	weight_limit  u64
	ptr_cursor    u64
	ptr_base      voidptr
	ptr_limit     u64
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
	if manifest.dir.len > 0 {
		q4_path := os.join_path(manifest.dir, 'model.q4bin')
		if os.exists(q4_path) {
			if m := open_q4bin_image(q4_path) {
				q4_opt = m
			}
		}
	}
	return ShardLoader{
		manifest: manifest
		index: map[string]TensorLoc{}
		dry_run: dry_run || arena.dry_run
		weight_base: arena.region_ptr('weights') or { unsafe { nil } }
		weight_limit: limit
		ptr_base: arena.region_ptr('moe_ptr_tables') or { unsafe { nil } }
		ptr_limit: ptr_lim
		device_ptrs: map[string]voidptr{}
		open_files:  map[string]os.File{}
		mmap_ptrs:   map[string]voidptr{}
		mmap_sizes:  map[string]u64{}
		q4bin_manifest: q4_opt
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
		m := (mant | 0x800000) >> u32(14 - e)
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
	fsize := os.file_size(path)
	if fsize == 0 {
		l.mmap_ptrs[path] = unsafe { nil }
		return none
	}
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
	if loc.meta.length == 0 {
		return []u8{}
	}
	if q4m := l.q4bin_manifest {
		if loc.meta.name in q4m.entries {
			if q4_raw := read_q4bin_tensor_o_direct(q4m, loc.meta.name) {
				if u64(q4_raw.len) == loc.meta.length {
					return q4_raw
				}
			}
		}
	}
	if loc.shard_path !in l.open_files {
		l.open_files[loc.shard_path] = os.open(loc.shard_path)!
	}
	mut f := l.open_files[loc.shard_path]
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
	if l.staging_ptr == unsafe { nil } {
		alloc_sz := if need > staging_ring_bytes { align_up(need, 4096) } else { staging_ring_bytes }
		l.staging_ptr = cuda.malloc_host_pinned(alloc_sz)!
		l.staging_cap = alloc_sz
		l.staging_off = 0
	} else if need > l.staging_cap {
		l.flush_staging(sp)!
		cuda.free_host_pinned(l.staging_ptr)
		l.staging_ptr = unsafe { nil }
		l.staging_cap = 0
		alloc_sz := align_up(need, 4096)
		l.staging_ptr = cuda.malloc_host_pinned(alloc_sz)!
		l.staging_cap = alloc_sz
		l.staging_off = 0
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
	aligned := align_up(loc.meta.length, 256)
	if l.weight_limit > 0 && l.weight_cursor + aligned > l.weight_limit {
		return error('weights arena exhausted loading ${loc.meta.name}')
	}
	dst := unsafe { voidptr(u64(l.weight_base) + l.weight_cursor) }
	if !l.dry_run && cuda.is_cuda_enabled() && loc.meta.length > 0 {
		host_pinned := l.alloc_staging_slice(loc.meta.length, sp)!
		if base_ptr := l.ensure_shard_mapped(loc.shard_path) {
			file_off := loc.data_offset + loc.meta.offset
			mapped_sz := l.mmap_sizes[loc.shard_path] or { u64(0) }
			if file_off + loc.meta.length > mapped_sz {
				return error('mmap bounds exceeded on ${loc.shard_path} for ${loc.meta.name}: ${file_off + loc.meta.length} > ${mapped_sz}')
			}
			src_ptr := unsafe { voidptr(u64(base_ptr) + file_off) }
			if loc.meta.dtype == 'BF16' {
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
			if loc.meta.dtype == 'BF16' {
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
	qdesc := l.manifest.resolve_quant_tensor(base_name) or {
		return error('host f16 tensor not found: ${base_name}')
	}
	raw := l.read_loc_bytes_cached(qdesc.weight)!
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
	qdesc := l.manifest.resolve_quant_tensor(base_name) or {
		return error('widened f32 tensor not found: ${base_name}')
	}
	if qdesc.weight.meta.dtype != 'BF16' && qdesc.weight.meta.dtype != 'F16' {
		return error('load_widened_f32: unsupported dtype ${qdesc.weight.meta.dtype} for ${base_name} (expected BF16/F16)')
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
	mut g_scale := qdesc.global_scale
	if qdesc.fmt == .nvfp4 {
		if gs_loc := qdesc.global_scale_loc {
			if raw := l.read_loc_bytes_cached(gs_loc) {
				if raw.len >= 4 {
					bits := binary.little_endian_u32(raw[..4])
					g_scale = *unsafe { &f32(&bits) }
				}
			}
		}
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
		name: base_name
		fmt: qdesc.fmt
		shape: qdesc.weight.meta.shape
		bytes: qdesc.weight.meta.length
		dev_ptr: w_ptr
		scale_ptr: sc_ptr
		suh_ptr: suh_ptr
		svh_ptr: svh_ptr
		bits: qdesc.bits_per_weight
		codebook: qdesc.codebook_id
		global_sc: g_scale
	}
}

fn (m &ModelManifest) resolve_first_quant(bases []string) ?QuantTensorDesc {
	for b in bases {
		if q := m.resolve_quant_tensor(b) {
			return q
		}
	}
	return none
}

pub struct MoePrefetchEntry {
pub:
	layer_idx   int
	expert_id   int
	byte_offset u64
	size        u64
pub mut:
	ready bool
}

pub struct MoePrefetchQueue {
pub mut:
	entries        []MoePrefetchEntry
	enqueued_count u64
	drained_count  u64
	bytes_staged   u64
}

pub fn new_moe_prefetch_queue(cap int) MoePrefetchQueue {
	c := if cap > 0 { cap } else { 64 }
	return MoePrefetchQueue{
		entries: []MoePrefetchEntry{cap: c}
	}
}

pub fn (mut q MoePrefetchQueue) enqueue(layer_idx int, expert_id int, byte_offset u64, size u64) {
	q.entries << MoePrefetchEntry{
		layer_idx:   layer_idx
		expert_id:   expert_id
		byte_offset: byte_offset
		size:        size
		ready:       true
	}
	q.enqueued_count++
	q.bytes_staged += size
}

pub fn (mut q MoePrefetchQueue) drain_ready() int {
	mut drained := 0
	mut remaining := []MoePrefetchEntry{}
	for e in q.entries {
		if e.ready {
			drained++
		} else {
			remaining << e
		}
	}
	q.entries = remaining
	q.drained_count += u64(drained)
	return drained
}

pub fn (q &MoePrefetchQueue) stats() (u64, u64) {
	return q.enqueued_count, q.bytes_staged
}

// ---- Parallel Cold-Boot Shard Preloader & Deterministic Warm Layout ----

pub struct PreloadTensorSlice {
pub:
	name        string
	file_off    u64
	length      u64
	rel_dst_off u64
	is_bf16     bool
}

pub struct PreloadChunk {
pub:
	shard_path string
	file_start u64
	file_len   u64
	gpu_dst    voidptr
	gpu_len    u64
	slices     []PreloadTensorSlice
}

pub struct PreloadPlan {
pub:
	chunks        []PreloadChunk
	tensor_ptrs   map[string]voidptr
	total_bytes   u64
	total_aligned u64
	tensor_count  int
}

struct PreloadSortItem {
	name     string
	file_off u64
	length   u64
	is_bf16  bool
}

struct PreloadDoneMsg {
	slab_idx  int
	chunk_idx int
	err_msg   string
}

fn is_embed_tokens_tensor(name string) bool {
	return name.starts_with('model.embed_tokens.')
		|| name.starts_with('model.language_model.embed_tokens.')
		|| name == 'model.embed_tokens'
		|| name == 'model.language_model.embed_tokens'
}

pub fn plan_parallel_shard_preload(manifest ModelManifest, weight_base voidptr, weight_limit u64, skip_embed_tokens bool, max_chunk_bytes u64) !PreloadPlan {
	eff_chunk_cap := if max_chunk_bytes >= 4096 {
		max_chunk_bytes & ~u64(1)
	} else {
		preload_chunk_bytes
	}
	mut chunks := []PreloadChunk{}
	mut tensor_ptrs := map[string]voidptr{}
	mut cursor := u64(0)
	mut total_bytes := u64(0)
	mut tensor_count := 0

	// Sort non-PLE shards deterministically by path so daemon & client compute identical layouts.
	mut shard_idxs := []int{cap: manifest.shards.len}
	for si, s in manifest.shards {
		if s.path != manifest.ple_path {
			shard_idxs << si
		}
	}
	shard_idxs.sort_with_compare(fn [manifest] (a &int, b &int) int {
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

	for si in shard_idxs {
		s := manifest.shards[si]
		mut items := []PreloadSortItem{cap: s.tensors.len}
		for name, tm in s.tensors {
			if tm.length == 0 {
				continue
			}
			if skip_embed_tokens && is_embed_tokens_tensor(name) {
				continue
			}
			if name in tensor_ptrs {
				continue
			}
			items << PreloadSortItem{
				name:     name
				file_off: s.data_offset + tm.offset
				length:   tm.length
				is_bf16:  tm.dtype == 'BF16'
			}
		}
		if items.len == 0 {
			continue
		}
		items.sort_with_compare(fn (a &PreloadSortItem, b &PreloadSortItem) int {
			if a.file_off < b.file_off {
				return -1
			}
			if a.file_off > b.file_off {
				return 1
			}
			if a.name < b.name {
				return -1
			}
			if a.name > b.name {
				return 1
			}
			return 0
		})

		mut cur_slices := []PreloadTensorSlice{}
		mut cur_file_start := u64(0)
		mut cur_file_end := u64(0)
		mut cur_gpu_start := u64(0)
		mut cur_gpu_len := u64(0)

		for it in items {
			aligned := align_up(it.length, 256)
			if weight_limit > 0 && cursor + aligned > weight_limit {
				return error('weights arena exhausted planning ${it.name}: ${cursor + aligned} > ${weight_limit}')
			}
			dst_off := cursor
			tensor_ptrs[it.name] = unsafe { voidptr(u64(weight_base) + dst_off) }
			cursor += aligned
			total_bytes += it.length
			tensor_count++

			if it.length > eff_chunk_cap {
				if cur_slices.len > 0 {
					chunks << PreloadChunk{
						shard_path: s.path
						file_start: cur_file_start
						file_len:   cur_file_end - cur_file_start
						gpu_dst:    unsafe { voidptr(u64(weight_base) + cur_gpu_start) }
						gpu_len:    cur_gpu_len
						slices:     cur_slices.clone()
					}
					cur_slices.clear()
					cur_file_start = 0
					cur_file_end = 0
					cur_gpu_start = 0
					cur_gpu_len = 0
				}
				mut sub_off := u64(0)
				for sub_off < it.length {
					rem := it.length - sub_off
					take := if rem > eff_chunk_cap { eff_chunk_cap } else { rem }
					chunks << PreloadChunk{
						shard_path: s.path
						file_start: it.file_off + sub_off
						file_len:   take
						gpu_dst:    unsafe { voidptr(u64(weight_base) + dst_off + sub_off) }
						gpu_len:    take
						slices:     [
							PreloadTensorSlice{
								name:        it.name
								file_off:    it.file_off + sub_off
								length:      take
								rel_dst_off: 0
								is_bf16:     it.is_bf16
							},
						]
					}
					sub_off += take
				}
				continue
			}

			if cur_slices.len > 0 {
				new_file_end := if it.file_off + it.length > cur_file_end {
					it.file_off + it.length
				} else {
					cur_file_end
				}
				new_file_span := new_file_end - cur_file_start
				new_gpu_span := (dst_off + it.length) - cur_gpu_start
				file_gap := if it.file_off > cur_file_end {
					it.file_off - cur_file_end
				} else {
					u64(0)
				}
				if new_file_span > eff_chunk_cap || new_gpu_span > eff_chunk_cap
					|| file_gap > preload_max_hole_bytes {
					chunks << PreloadChunk{
						shard_path: s.path
						file_start: cur_file_start
						file_len:   cur_file_end - cur_file_start
						gpu_dst:    unsafe { voidptr(u64(weight_base) + cur_gpu_start) }
						gpu_len:    cur_gpu_len
						slices:     cur_slices.clone()
					}
					cur_slices.clear()
					cur_file_start = 0
					cur_file_end = 0
					cur_gpu_start = 0
					cur_gpu_len = 0
				}
			}
			if cur_slices.len == 0 {
				cur_file_start = it.file_off
				cur_file_end = it.file_off + it.length
				cur_gpu_start = dst_off
				cur_gpu_len = it.length
			} else {
				if it.file_off + it.length > cur_file_end {
					cur_file_end = it.file_off + it.length
				}
				cur_gpu_len = (dst_off + it.length) - cur_gpu_start
			}
			cur_slices << PreloadTensorSlice{
				name:        it.name
				file_off:    it.file_off
				length:      it.length
				rel_dst_off: dst_off - cur_gpu_start
				is_bf16:     it.is_bf16
			}
		}
		if cur_slices.len > 0 {
			chunks << PreloadChunk{
				shard_path: s.path
				file_start: cur_file_start
				file_len:   cur_file_end - cur_file_start
				gpu_dst:    unsafe { voidptr(u64(weight_base) + cur_gpu_start) }
				gpu_len:    cur_gpu_len
				slices:     cur_slices.clone()
			}
		}
	}

	return PreloadPlan{
		chunks:        chunks
		tensor_ptrs:   tensor_ptrs
		total_bytes:   total_bytes
		total_aligned: cursor
		tensor_count:  tensor_count
	}
}

pub fn pack_preload_chunk(raw_buf &u8, chunk PreloadChunk, dst_buf &u8) {
	for sl in chunk.slices {
		if sl.length == 0 {
			continue
		}
		src_off := sl.file_off - chunk.file_start
		src_ptr := unsafe { voidptr(u64(raw_buf) + src_off) }
		dst_ptr := unsafe { voidptr(u64(dst_buf) + sl.rel_dst_off) }
		if sl.is_bf16 {
			n_elem := sl.length / 2
			src_u16 := unsafe { &u16(src_ptr) }
			mut dst_u16 := unsafe { &u16(dst_ptr) }
			for i := u64(0); i < n_elem; i++ {
				unsafe {
					dst_u16[i] = bf16_bits_to_f16_bits(src_u16[i])
				}
			}
		} else {
			unsafe { C.memcpy(dst_ptr, src_ptr, sl.length) }
		}
	}
}

fn pread_exact(fd int, buf voidptr, count u64, offset u64) ! {
	mut got := u64(0)
	for got < count {
		n := C.pread(fd, unsafe { voidptr(u64(buf) + got) }, count - got, i64(offset + got))
		if n <= 0 {
			return error('short pread at off=${offset + got}: got=${got}/${count} rc=${n}')
		}
		got += u64(n)
	}
}

pub fn (mut l ShardLoader) populate_warm_device_ptrs(skip_embed_tokens bool) !int {
	rem_limit := if l.weight_limit > l.weight_cursor {
		l.weight_limit - l.weight_cursor
	} else {
		u64(0)
	}
	base := unsafe { voidptr(u64(l.weight_base) + l.weight_cursor) }
	plan := plan_parallel_shard_preload(l.manifest, base, rem_limit, skip_embed_tokens, preload_chunk_bytes)!
	for name, ptr in plan.tensor_ptrs {
		l.device_ptrs[name] = ptr
	}
	l.weight_cursor += plan.total_aligned
	l.loaded_bytes += plan.total_bytes
	l.loaded_count += plan.tensor_count
	return plan.tensor_count
}

pub fn (mut l ShardLoader) preload_shards_parallel(sp &cuda.StreamPair, skip_embed_tokens bool) !int {
	if l.dry_run || !cuda.is_cuda_enabled() || l.weight_base == unsafe { nil } {
		return 0
	}
	t0 := time.sys_mono_now()
	rem_limit := if l.weight_limit > l.weight_cursor {
		l.weight_limit - l.weight_cursor
	} else {
		u64(0)
	}
	base := unsafe { voidptr(u64(l.weight_base) + l.weight_cursor) }
	plan := plan_parallel_shard_preload(l.manifest, base, rem_limit, skip_embed_tokens, preload_chunk_bytes)!
	if plan.chunks.len == 0 {
		return 0
	}

	is_fuse := is_fuse_filesystem(plan.chunks[0].shard_path)
	max_w := if is_fuse { 1 } else { preload_max_workers }
	num_workers := if plan.chunks.len < max_w {
		plan.chunks.len
	} else {
		max_w
	}
	num_slabs := num_workers * 2
	slab_bytes := preload_chunk_bytes + preload_slab_pad

	mut slabs := []voidptr{len: num_slabs, init: unsafe { nil }}
	mut evs := []cuda.Event{len: num_slabs, init: cuda.Event(unsafe { nil })}
	defer {
		for ev in evs {
			if ev != unsafe { nil } {
				cuda.event_destroy(ev)
			}
		}
		for sptr in slabs {
			if sptr != unsafe { nil } {
				cuda.free_host_pinned(sptr)
			}
		}
	}
	for i := 0; i < num_slabs; i++ {
		slabs[i] = cuda.malloc_host_pinned(slab_bytes)!
		evs[i] = cuda.event_create()
	}

	free_ch := chan int{cap: num_slabs}
	work_ch := chan int{cap: plan.chunks.len}
	done_ch := chan PreloadDoneMsg{cap: num_slabs}
	for i := 0; i < num_slabs; i++ {
		free_ch <- i
	}
	for ci := 0; ci < plan.chunks.len; ci++ {
		work_ch <- ci
	}
	work_ch.close()

	chunks_ref := plan.chunks
	slabs_ref := slabs
	mut threads := []thread{cap: num_workers}
	for _ in 0 .. num_workers {
		threads << spawn fn [chunks_ref, slabs_ref, free_ch, work_ch, done_ch] () {
			mut fds := map[string]int{}
			mut raw_buf := []u8{}
			defer {
				for _, fd in fds {
					if fd >= 0 {
						C.close(fd)
					}
				}
			}
			for {
				cidx := <-work_ch or { break }
				slab_idx := <-free_ch or { break }
				ch := chunks_ref[cidx]
				mut err_msg := ''
				mut fd := fds[ch.shard_path] or { -1 }
				if fd < 0 {
					fd = C.open(ch.shard_path.str, C.O_RDONLY, 0)
					if fd < 0 {
						err_msg = 'open failed for ${ch.shard_path}'
					} else {
						C.posix_fadvise(fd, 0, 0, preload_fadv_sequential)
						fds[ch.shard_path] = fd
					}
				}
				if err_msg.len == 0 && ch.file_len > 0 {
					direct_ok := ch.slices.len == 1 && !ch.slices[0].is_bf16
						&& ch.slices[0].rel_dst_off == 0 && ch.slices[0].file_off == ch.file_start
						&& ch.slices[0].length == ch.file_len && ch.file_len == ch.gpu_len
					if direct_ok {
						pread_exact(fd, slabs_ref[slab_idx], ch.file_len, ch.file_start) or {
							err_msg = err.msg()
						}
					} else {
						if u64(raw_buf.len) < ch.file_len {
							raw_buf = []u8{len: int(ch.file_len)}
						}
						pread_exact(fd, raw_buf.data, ch.file_len, ch.file_start) or {
							err_msg = err.msg()
						}
						if err_msg.len == 0 {
							pack_preload_chunk(raw_buf.data, ch, unsafe { &u8(slabs_ref[slab_idx]) })
						}
					}
					C.posix_fadvise(fd, i64(ch.file_start), i64(ch.file_len), preload_fadv_dontneed)
				}
				done_ch <- PreloadDoneMsg{
					slab_idx:  slab_idx
					chunk_idx: cidx
					err_msg:   err_msg
				}
			}
		}()
	}

	mut in_flight := []int{cap: num_slabs}
	mut first_err := ''
	for _ in 0 .. plan.chunks.len {
		msg := <-done_ch
		if msg.err_msg.len > 0 {
			if first_err.len == 0 {
				first_err = msg.err_msg
			}
			free_ch <- msg.slab_idx
			continue
		}
		if first_err.len > 0 {
			free_ch <- msg.slab_idx
			continue
		}
		ch := plan.chunks[msg.chunk_idx]
		if ch.gpu_len > 0 {
			rc := cuda.memcpy_async(ch.gpu_dst, slabs[msg.slab_idx], ch.gpu_len, cuda.cuda_memcpy_host_to_device, sp.dma)
			if rc != 0 {
				first_err = 'cuda.memcpy_async(preload) failed: rc=${rc}'
				free_ch <- msg.slab_idx
				continue
			}
			_ = cuda.event_record(evs[msg.slab_idx], sp.dma)
			in_flight << msg.slab_idx
			if in_flight.len >= num_workers {
				old := in_flight[0]
				in_flight.delete(0)
				_ = cuda.event_synchronize(evs[old])
				free_ch <- old
			}
		} else {
			free_ch <- msg.slab_idx
		}
	}
	for old in in_flight {
		_ = cuda.event_synchronize(evs[old])
		free_ch <- old
	}
	free_ch.close()
	for t in threads {
		t.wait()
	}
	_ = cuda.stream_synchronize(sp.dma)
	if first_err.len > 0 {
		return error('preload_shards_parallel failed: ${first_err}')
	}

	for name, ptr in plan.tensor_ptrs {
		l.device_ptrs[name] = ptr
	}
	l.weight_cursor += plan.total_aligned
	l.loaded_bytes += plan.total_bytes
	l.loaded_count += plan.tensor_count

	elapsed_ms := f64(time.sys_mono_now() - t0) / 1_000_000.0
	gib := f64(plan.total_bytes) / (1024.0 * 1024.0 * 1024.0)
	gb_s := if elapsed_ms > 0.0 { f64(plan.total_bytes) / (elapsed_ms * 1e6) } else { 0.0 }
	println('[loader] parallel preload: ${plan.tensor_count} tensors (${gib:.2f} GiB) in ${elapsed_ms:.0f} ms (${gb_s:.2f} GB/s, workers=${num_workers}, chunks=${plan.chunks.len})')
	return plan.tensor_count
}
