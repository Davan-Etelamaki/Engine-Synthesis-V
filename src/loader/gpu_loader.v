module loader

import cuda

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
				shard_sum += tm.length
			}
			gpu_weights += shard_sum
		}
	}
	a.reserve('weights', gpu_weights)!
	a.reserve('kv_pool_nvfp4', u64(max_batch) * u64(max_seq) * kv_bytes_per_tok)!
	a.reserve('sealkv_fp16_sink_tail', u64(max_batch) * 2 * 256 * u64(manifest.cfg.num_key_value_heads) * u64(manifest.cfg.head_dim) * 4)!
	has_gdn := manifest.cfg.linear_num_value_heads > 0 || manifest.cfg.model_type !in ['qwen3', 'qwen2', 'llama']
	if has_gdn {
		a.reserve('gdn_base_and_stage', u64(max_batch) * 6 * 108 * 1024 * 1024)!
	}
	a.reserve('act_scratch_and_graph_desc', 320 * 1024 * 1024)!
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
	layer_idx   int
	input_norm  ?QuantTensorDesc
	post_norm   ?QuantTensorDesc
	q_proj      ?QuantTensorDesc
	k_proj      ?QuantTensorDesc
	v_proj      ?QuantTensorDesc
	o_proj      ?QuantTensorDesc
	q_norm      ?QuantTensorDesc
	k_norm      ?QuantTensorDesc
	idx_q_proj  ?QuantTensorDesc
	idx_k_proj  ?QuantTensorDesc
	gdn_qkvz    ?QuantTensorDesc
	gdn_conv_w  ?QuantTensorDesc
	gdn_conv_b  ?QuantTensorDesc
	gdn_out     ?QuantTensorDesc
	moe_gate    ?QuantTensorDesc
	moe_experts ?QuantTensorDesc
	shared_gate ?QuantTensorDesc
	shared_up   ?QuantTensorDesc
	shared_down ?QuantTensorDesc
	hc_proj_h   ?QuantTensorDesc
	hc_upx_h    ?QuantTensorDesc
	hc_w_h      ?QuantTensorDesc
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
	device_ptrs   map[string]voidptr
	loaded_bytes  u64
	loaded_count  int
}

pub fn new_shard_loader(manifest ModelManifest, arena &DeviceArena, dry_run bool) ShardLoader {
	mut limit := u64(0)
	for r in arena.plan.regions {
		if r.name == 'weights' {
			limit = r.size
			break
		}
	}
	return ShardLoader{
		manifest: manifest
		index: manifest.build_tensor_index()
		dry_run: dry_run || arena.dry_run
		weight_base: arena.region_ptr('weights') or { unsafe { nil } }
		weight_limit: limit
		device_ptrs: map[string]voidptr{}
	}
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
		raw := read_tensor_loc_bytes(loc)!
		host_pinned := cuda.malloc_host_pinned(loc.meta.length)!
		defer {
			cuda.free_host_pinned(host_pinned)
		}
		unsafe { C.memcpy(host_pinned, raw.data, loc.meta.length) }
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

pub fn (l &ShardLoader) map_layer_weights(layer_idx int) LayerWeightMap {
	p := 'model.layers.${layer_idx}'
	return LayerWeightMap{
		layer_idx: layer_idx
		input_norm: l.manifest.resolve_quant_tensor('${p}.input_layernorm')
		post_norm: l.manifest.resolve_quant_tensor('${p}.post_attention_layernorm')
		q_proj: l.manifest.resolve_quant_tensor('${p}.self_attn.q_proj')
		k_proj: l.manifest.resolve_quant_tensor('${p}.self_attn.k_proj')
		v_proj: l.manifest.resolve_quant_tensor('${p}.self_attn.v_proj')
		o_proj: l.manifest.resolve_quant_tensor('${p}.self_attn.o_proj')
		q_norm: l.manifest.resolve_quant_tensor('${p}.self_attn.q_norm')
		k_norm: l.manifest.resolve_quant_tensor('${p}.self_attn.k_norm')
		idx_q_proj: l.manifest.resolve_quant_tensor('${p}.self_attn.indexer.wq_b')
		idx_k_proj: l.manifest.resolve_quant_tensor('${p}.self_attn.indexer.wk')
		gdn_qkvz: l.manifest.resolve_quant_tensor('${p}.linear_attn.in_proj_qkvz')
		gdn_conv_w: l.manifest.resolve_quant_tensor('${p}.linear_attn.conv1d')
		gdn_conv_b: l.manifest.resolve_quant_tensor('${p}.linear_attn.conv1d_bias')
		gdn_out: l.manifest.resolve_quant_tensor('${p}.linear_attn.out_proj')
		moe_gate: l.manifest.resolve_quant_tensor('${p}.mlp.gate')
		moe_experts: l.manifest.resolve_quant_tensor('${p}.mlp.experts')
		shared_gate: l.manifest.resolve_quant_tensor('${p}.mlp.shared_expert.gate_proj')
		shared_up: l.manifest.resolve_quant_tensor('${p}.mlp.shared_expert.up_proj')
		shared_down: l.manifest.resolve_quant_tensor('${p}.mlp.shared_expert.down_proj')
		hc_proj_h: l.manifest.resolve_quant_tensor('${p}.hc.proj_h')
		hc_upx_h: l.manifest.resolve_quant_tensor('${p}.hc.upx_h')
		hc_w_h: l.manifest.resolve_quant_tensor('${p}.hc.w_h')
	}
}
