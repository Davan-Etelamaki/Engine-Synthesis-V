module loader

import cuda
import encoding.binary
import math
import os

pub const arena_align = u64(2 * 1024 * 1024)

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
	cursor  u64
	regions []ArenaRegion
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

pub fn plan_model_arenas(manifest ModelManifest, max_batch int, max_seq int, kv_bytes_per_tok u64, card_gib f64) !ArenaAllocator {
	budget := u64(card_gib * f64(u64(1) << 30))
	mut a := new_arena_allocator(budget)
	// Exclude streamed NVMe PLE table from GPU weight arena
	mut gpu_weights := u64(0)
	for s in manifest.shards {
		if s.path != manifest.ple_path {
			mut shard_sum := u64(0)
			for _, tm in s.tensors {
				shard_sum += align_up(tm.length, 256)
			}
			gpu_weights += shard_sum
		}
	}
	if gpu_weights > 0 {
		gpu_weights += 4 * 1024 * 1024
	}
	a.reserve('weights', gpu_weights)!
	a.reserve('kv_pool_nvfp4', u64(max_batch) * u64(max_seq) * kv_bytes_per_tok)!
	kv_h := if manifest.cfg.num_key_value_heads > 0 { manifest.cfg.num_key_value_heads } else { 1 }
	hd := if manifest.cfg.head_dim > 0 { manifest.cfg.head_dim } else { 128 }
	// Per-layer FP16 open tails: each paged-KV layer needs its own slot planes.
	// Previously one shared region aliased every layer's tail (Phase-1 item 1).
	kv_layers := manifest.cfg.kv_layer_count()
	a.reserve('sealkv_fp16_sink_tail', u64(max_batch) * 2 * 256 * u64(kv_h) * u64(hd) * 4 * u64(kv_layers))!
	has_gdn := manifest.cfg.linear_num_value_heads > 0 || manifest.cfg.model_type !in ['qwen3', 'qwen2', 'llama']
	if has_gdn {
		// GDN ABI v2 (Phase-1 item 4): per-(layer, slot) state planes, formula
		// driven off the manifest geometry via the shared ModelConfig helpers —
		// formerly one 648 MiB/slot band whose single pointer quad aliased every
		// GDN layer's state (root cause of registry row 1.2).
		n_gdn := u64(manifest.cfg.gdn_layer_count())
		cs, ss := manifest.cfg.gdn_state_strides()
		plane := n_gdn * u64(max_batch) * (cs + ss)
		a.reserve('gdn_base_and_stage', plane * 2)!
	}
	if manifest.cfg.num_experts > 0 {
		n_moe_layers := manifest.cfg.num_hidden_layers + manifest.cfg.mtp_num_hidden_layers + 1
		ptr_bytes := u64(n_moe_layers) * 9 * align_up(u64(manifest.cfg.num_experts) * 8, 256) + 1024 * 1024
		a.reserve('moe_ptr_tables', ptr_bytes)!
	}
	// 456 MiB: buffers up to +396 MiB, +416/+432 sixteen-MiB GDN ABI v2 gate
	// planes (rows x num_v_heads f16, widened for 64 v-heads under R-8 item-2),
	// +448/+452 four-MiB GDN f32 param bands. Carved in qwen4_exp.v
	// init_device_arenas; act_region_len + memset there stay in sync with this.
	a.reserve('act_scratch_and_graph_desc', 456 * 1024 * 1024)!
	return a
}

pub struct DeviceArena {
pub:
	plan      ArenaAllocator
	dry_run   bool
pub mut:
	base_ptr    voidptr
	region_ptrs map[string]voidptr
	allocated   bool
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
			region_ptrs: reg_ptrs
			allocated: false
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
	base := cuda.malloc_device(plan.cursor)!
	for r in plan.regions {
		reg_ptrs[r.name] = unsafe { voidptr(u64(base) + r.offset) }
	}
	return DeviceArena{
		plan: plan
		dry_run: false
		base_ptr: base
		region_ptrs: reg_ptrs
		allocated: true
	}
}

pub fn (a &DeviceArena) region_ptr(name string) ?voidptr {
	return a.region_ptrs[name] or { return none }
}

pub fn (mut a DeviceArena) free() {
	if a.allocated && a.base_ptr != unsafe { nil } {
		cuda.free_device(a.base_ptr)
		a.base_ptr = unsafe { nil }
		a.allocated = false
	}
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
	device_ptrs   map[string]voidptr
	open_files    map[string]os.File
	staging_ptr   voidptr
	staging_cap   u64
	loaded_bytes  u64
	loaded_count  int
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
	return ShardLoader{
		manifest: manifest
		index: manifest.build_tensor_index()
		dry_run: dry_run || arena.dry_run
		weight_base: arena.region_ptr('weights') or { unsafe { nil } }
		weight_limit: limit
		ptr_base: arena.region_ptr('moe_ptr_tables') or { unsafe { nil } }
		ptr_limit: ptr_lim
		device_ptrs: map[string]voidptr{}
		open_files: map[string]os.File{}
	}
}

pub fn (mut l ShardLoader) cleanup() {
	if l.staging_ptr != unsafe { nil } {
		cuda.free_host_pinned(l.staging_ptr)
		l.staging_ptr = unsafe { nil }
		l.staging_cap = 0
	}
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

fn (mut l ShardLoader) read_loc_bytes_cached(loc TensorLoc) ![]u8 {
	if loc.meta.length == 0 {
		return []u8{}
	}
	if loc.shard_path !in l.open_files {
		l.open_files[loc.shard_path] = os.open(loc.shard_path)!
	}
	mut f := l.open_files[loc.shard_path]
	buf := f.read_bytes_at(int(loc.meta.length), loc.data_offset + loc.meta.offset)
	if u64(buf.len) < loc.meta.length {
		return error('short read on ${loc.shard_path} for ${loc.meta.name}: ${buf.len}/${loc.meta.length}')
	}
	return buf
}

fn (mut l ShardLoader) ensure_staging(bytes u64) !voidptr {
	if l.staging_cap >= bytes && l.staging_ptr != unsafe { nil } {
		return l.staging_ptr
	}
	if l.staging_ptr != unsafe { nil } {
		cuda.free_host_pinned(l.staging_ptr)
		l.staging_ptr = unsafe { nil }
		l.staging_cap = 0
	}
	alloc_sz := align_up(bytes, 4096)
	l.staging_ptr = cuda.malloc_host_pinned(alloc_sz)!
	l.staging_cap = alloc_sz
	return l.staging_ptr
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
		raw := l.read_loc_bytes_cached(loc)!
		host_pinned := l.ensure_staging(loc.meta.length)!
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
		rc := sp.dma_h2d_sync(dst, host_pinned, loc.meta.length)
		if rc != 0 {
			return error('dma_h2d_sync failed for ${loc.meta.name}: rc=${rc}')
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
		host_pinned := l.ensure_staging(bytes)!
		unsafe { C.memcpy(host_pinned, ptrs.data, bytes) }
		rc := sp.dma_h2d_sync(voidptr(dst), host_pinned, bytes)
		if rc != 0 {
			return error('dma_h2d_sync failed for moe_ptr_table: rc=${rc}')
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
	qdesc := l.manifest.resolve_quant_tensor(base_name) or {
		return error('quantized or fp16 tensor not found: ${base_name}')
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
		global_sc: qdesc.global_scale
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

pub fn (l &ShardLoader) map_layer_weights(layer_idx int) LayerWeightMap {
	lm := 'model.language_model.layers.${layer_idx}'
	ml := 'model.layers.${layer_idx}'
	return LayerWeightMap{
		layer_idx: layer_idx
		input_norm: l.manifest.resolve_first_quant(['${lm}.input_layernorm', '${lm}.attn_hyper_connection.hc_norm', '${ml}.input_layernorm', '${ml}.attn_hyper_connection.hc_norm'])
		post_norm: l.manifest.resolve_first_quant(['${lm}.post_attention_layernorm', '${lm}.mlp_hyper_connection.hc_norm', '${ml}.post_attention_layernorm', '${ml}.mlp_hyper_connection.hc_norm'])
		q_proj: l.manifest.resolve_first_quant(['${lm}.self_attn.q_proj', '${ml}.self_attn.q_proj'])
		k_proj: l.manifest.resolve_first_quant(['${lm}.self_attn.k_proj', '${ml}.self_attn.k_proj'])
		v_proj: l.manifest.resolve_first_quant(['${lm}.self_attn.v_proj', '${ml}.self_attn.v_proj'])
		o_proj: l.manifest.resolve_first_quant(['${lm}.self_attn.o_proj', '${ml}.self_attn.o_proj'])
		q_norm: l.manifest.resolve_first_quant(['${lm}.self_attn.q_norm', '${ml}.self_attn.q_norm'])
		k_norm: l.manifest.resolve_first_quant(['${lm}.self_attn.k_norm', '${ml}.self_attn.k_norm'])
		idx_q_proj: l.manifest.resolve_first_quant(['${lm}.self_attn.indexer.index_qk_proj', '${lm}.self_attn.indexer.wq_b', '${ml}.self_attn.indexer.wq_b'])
		idx_k_proj: l.manifest.resolve_first_quant(['${lm}.self_attn.indexer.k_layernorm', '${lm}.self_attn.indexer.wk', '${ml}.self_attn.indexer.wk'])
		idx_qk_proj: l.manifest.resolve_first_quant(['${lm}.self_attn.indexer.index_qk_proj', '${ml}.self_attn.indexer.index_qk_proj'])
		idx_q_norm: l.manifest.resolve_first_quant(['${lm}.self_attn.indexer.q_layernorm', '${ml}.self_attn.indexer.q_layernorm'])
		idx_k_norm: l.manifest.resolve_first_quant(['${lm}.self_attn.indexer.k_layernorm', '${ml}.self_attn.indexer.k_layernorm'])
		gdn_qkvz: l.manifest.resolve_first_quant(['${lm}.linear_attn.in_proj_qkv', '${lm}.linear_attn.in_proj_qkvz', '${ml}.linear_attn.in_proj_qkvz'])
		gdn_qkv: l.manifest.resolve_first_quant(['${lm}.linear_attn.in_proj_qkv', '${ml}.linear_attn.in_proj_qkv'])
		gdn_z: l.manifest.resolve_first_quant(['${lm}.linear_attn.in_proj_z', '${ml}.linear_attn.in_proj_z'])
		gdn_a: l.manifest.resolve_first_quant(['${lm}.linear_attn.in_proj_a', '${ml}.linear_attn.in_proj_a'])
		gdn_b: l.manifest.resolve_first_quant(['${lm}.linear_attn.in_proj_b', '${ml}.linear_attn.in_proj_b'])
		gdn_conv_w: l.manifest.resolve_first_quant(['${lm}.linear_attn.conv1d', '${ml}.linear_attn.conv1d'])
		gdn_conv_b: l.manifest.resolve_first_quant(['${lm}.linear_attn.dt_bias', '${lm}.linear_attn.conv1d_bias', '${ml}.linear_attn.conv1d_bias'])
		gdn_dt_bias: l.manifest.resolve_first_quant(['${lm}.linear_attn.dt_bias', '${ml}.linear_attn.dt_bias'])
		gdn_a_log: l.manifest.resolve_first_quant(['${lm}.linear_attn.A_log', '${ml}.linear_attn.A_log'])
		gdn_norm: l.manifest.resolve_first_quant(['${lm}.linear_attn.norm', '${ml}.linear_attn.norm'])
		gdn_out: l.manifest.resolve_first_quant(['${lm}.linear_attn.out_proj', '${ml}.linear_attn.out_proj'])
		moe_gate: l.manifest.resolve_first_quant(['${lm}.mlp.gate', '${ml}.mlp.gate'])
		moe_experts: l.manifest.resolve_first_quant(['${lm}.mlp.experts.0.gate_proj', '${lm}.mlp.experts', '${ml}.mlp.experts'])
		shared_gate: l.manifest.resolve_first_quant(['${lm}.mlp.shared_expert.gate_proj', '${lm}.mlp.gate_proj', '${ml}.mlp.shared_expert.gate_proj', '${ml}.mlp.gate_proj'])
		shared_up: l.manifest.resolve_first_quant(['${lm}.mlp.shared_expert.up_proj', '${lm}.mlp.up_proj', '${ml}.mlp.shared_expert.up_proj', '${ml}.mlp.up_proj'])
		shared_down: l.manifest.resolve_first_quant(['${lm}.mlp.shared_expert.down_proj', '${lm}.mlp.down_proj', '${ml}.mlp.shared_expert.down_proj', '${ml}.mlp.down_proj'])
		shared_expert_gate: l.manifest.resolve_first_quant(['${lm}.mlp.shared_expert_gate', '${ml}.mlp.shared_expert_gate'])
		hc_proj_h: l.manifest.resolve_first_quant(['${lm}.attn_hyper_connection.block_inject_weight', '${lm}.hc.proj_h', '${ml}.hc.proj_h'])
		hc_upx_h: l.manifest.resolve_first_quant(['${lm}.attn_hyper_connection.input_mix_weight_up', '${lm}.hc.upx_h', '${ml}.hc.upx_h'])
		hc_w_h: l.manifest.resolve_first_quant(['${lm}.attn_hyper_connection.input_mix_weight_down', '${lm}.hc.w_h', '${ml}.hc.w_h'])
		attn_hc_norm: l.manifest.resolve_quant_tensor('${lm}.attn_hyper_connection.hc_norm')
		attn_hc_down: l.manifest.resolve_quant_tensor('${lm}.attn_hyper_connection.input_mix_weight_down')
		attn_hc_up: l.manifest.resolve_quant_tensor('${lm}.attn_hyper_connection.input_mix_weight_up')
		attn_hc_inject: l.manifest.resolve_quant_tensor('${lm}.attn_hyper_connection.block_inject_weight')
		mlp_hc_norm: l.manifest.resolve_quant_tensor('${lm}.mlp_hyper_connection.hc_norm')
		mlp_hc_down: l.manifest.resolve_quant_tensor('${lm}.mlp_hyper_connection.input_mix_weight_down')
		mlp_hc_up: l.manifest.resolve_quant_tensor('${lm}.mlp_hyper_connection.input_mix_weight_up')
		mlp_hc_inject: l.manifest.resolve_quant_tensor('${lm}.mlp_hyper_connection.block_inject_weight')
		ple_key_proj: l.manifest.resolve_quant_tensor('${lm}.ple.key_proj')
		ple_value_proj: l.manifest.resolve_quant_tensor('${lm}.ple.value_proj')
		ple_norm_key: l.manifest.resolve_quant_tensor('${lm}.ple.norm_key')
		ple_norm_query: l.manifest.resolve_quant_tensor('${lm}.ple.norm_query')
		ple_norm_conv: l.manifest.resolve_quant_tensor('${lm}.ple.norm_conv')
		ple_conv1d: l.manifest.resolve_quant_tensor('${lm}.ple.conv1d')
	}
}
