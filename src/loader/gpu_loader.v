module loader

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
	a.reserve('gdn_base_and_stage', u64(max_batch) * 6 * 108 * 1024 * 1024)!
	a.reserve('act_scratch_and_graph_desc', 320 * 1024 * 1024)!
	return a
}
