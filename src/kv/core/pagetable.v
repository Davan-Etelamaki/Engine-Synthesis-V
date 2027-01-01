module core

import contracts
import kv.alloc
import kv.codecs
import kv.gdn
import math
import storage

pub enum PageTierState {
	free_page
	fp16_sink
	fp16_tail
	nvfp4_sealed
}

pub enum PageLocation {
	vram
	ram
	disk
}

pub struct PageMeta {
pub:
	page_id int
pub mut:
	state            PageTierState = .free_page
	tier             PageLocation  = .vram
	ref_count        int
	owner_count      int
	phash            u64
	disk_synced      bool
	offloaded_to_ram bool
	seq_id           int = -1
	tok_count        int
	last_access      u64
	access_count     u32
	fence_epoch      u64
	gdsf_base_l      f64
	stamp_cookie     u64
	stamp_version    u64
	data             []u8
}

pub struct ArchivedPage {
pub mut:
	phash         u64
	tier          PageLocation = .ram
	was_sink      bool
	tok_count     int
	last_access   u64
	stamp_cookie  u64
	stamp_version u64
	byte_len      int
	data          []u8
}

pub struct Snapshot {
pub:
	id               int
	page_ids         []int
	num_toks         int
	gdn_slot         int
	gdn_milestone_id int = -1
	seq_id           int = -1
	phash            u64
}

pub struct DuoAttnConfig {
pub mut:
	enabled              bool
	retrieval_head_ratio f32 = 0.25
	sink_tokens          int = 4
	window_tokens        int = 512
}

pub struct SnapKvConfig {
pub mut:
	enabled    bool
	obs_window int = 32
	keep_ratio f32 = 0.5
}

pub struct PyramidKvConfig {
pub mut:
	enabled     bool
	num_layers  int = 48
	base_budget int = 4096
	top_ratio   f32 = 0.25
}

pub fn (cfg &PyramidKvConfig) layer_budget(layer_idx int) int {
	if !cfg.enabled || cfg.num_layers <= 1 {
		return cfg.base_budget
	}
	mut idx := layer_idx
	if idx < 0 {
		idx = 0
	} else if idx >= cfg.num_layers {
		idx = cfg.num_layers - 1
	}
	mut top := cfg.top_ratio
	if top < 0.0 {
		top = 0.0
	} else if top > 1.0 {
		top = 1.0
	}
	frac := f64(idx) / f64(cfg.num_layers - 1)
	ratio := 1.0 - frac * (1.0 - f64(top))
	budget := int(f64(cfg.base_budget) * ratio + 0.5)
	if budget < 1 {
		return 1
	}
	return budget
}

pub struct QuestPageBounds {
pub mut:
	k_min []f32
	k_max []f32
}

pub fn (mut qb QuestPageBounds) update_bounds(k_vec []f32) {
	if k_vec.len == 0 {
		return
	}
	if qb.k_min.len != k_vec.len || qb.k_max.len != k_vec.len {
		qb.k_min = k_vec.clone()
		qb.k_max = k_vec.clone()
		return
	}
	for i, v in k_vec {
		if v < qb.k_min[i] {
			qb.k_min[i] = v
		}
		if v > qb.k_max[i] {
			qb.k_max[i] = v
		}
	}
}

pub fn (qb &QuestPageBounds) upper_bound_score(q_vec []f32) f32 {
	mut n := q_vec.len
	if qb.k_min.len < n {
		n = qb.k_min.len
	}
	if qb.k_max.len < n {
		n = qb.k_max.len
	}
	mut score := f32(0.0)
	for i := 0; i < n; i++ {
		q := q_vec[i]
		a := q * qb.k_min[i]
		b := q * qb.k_max[i]
		score += if a > b { a } else { b }
	}
	return score
}

pub struct FasKvScorer {
pub mut:
	direction []f32
}

pub fn (s &FasKvScorer) score_key(k_vec []f32) f32 {
	mut n := k_vec.len
	if s.direction.len < n {
		n = s.direction.len
	}
	mut dot := f32(0.0)
	for i := 0; i < n; i++ {
		dot += k_vec[i] * s.direction[i]
	}
	return dot
}

pub struct AsymCacheConfig {
pub mut:
	enabled          bool
	tile_align_pages int = 4
}

pub struct MetastabilityGuard {
pub mut:
	max_resident_ratio f32 = 0.85
	min_hit_rate_floor f32 = 0.25
}

pub fn (g &MetastabilityGuard) should_throttle_admission(used_pages int, total_pages int, recent_hit_rate f32) bool {
	if total_pages <= 0 {
		return false
	}
	ratio := f32(used_pages) / f32(total_pages)
	return ratio >= g.max_resident_ratio && recent_hit_rate < g.min_hit_rate_floor
}

pub fn (cfg &AsymCacheConfig) align_evict_count(raw_pages int) int {
	if raw_pages <= 0 {
		return 0
	}
	if !cfg.enabled || cfg.tile_align_pages <= 1 {
		return raw_pages
	}
	align := cfg.tile_align_pages
	return ((raw_pages + align - 1) / align) * align
}

struct HostKvOwnerLoc {
	seq_id   int
	page_idx int
	pid      int
}

@[heap]
pub struct PageTable {
pub:
	page_size int = 256
pub mut:
	kv_codec              codecs.KvCodec = .nvfp4
	vmm_num_kv_layers     int            = 12
	vmm_num_kv_heads      int            = 4
	vmm_head_dim          int            = 256
	dual_stream_dma       bool           = true
	kva_split_layer       int            = -1
	prefill_head_alias    bool
	duo_attn              DuoAttnConfig
	snap_kv               SnapKvConfig
	pyramid_kv            PyramidKvConfig
	asym_cache            AsymCacheConfig
	metastability         MetastabilityGuard
	photon_hier           codecs.PhotonHierarchy
	host_kv_pool          alloc.HostKvStreamPool
	host_chats_pool       alloc.HostChatsPool
	vmm_pool              alloc.ElasticVmmPool
	page_bounds           map[int]QuestPageBounds
	fas_scorer            FasKvScorer
	pages                 []PageMeta
	free_list             []int
	snapshots             map[int]Snapshot
	next_snap_id          int = 1
	sealkv_enabled        bool
	sealkv_tail_pages     int = 1
	xpool_reclaim         bool
	cow_snapshots         bool = true
	seq_pages             map[int][]int
	seq_lens              map[int]int
	seq_hashes            map[int]u64
	ram_pages             map[u64]ArchivedPage
	ram_tier_limit_pages  int = 4096
	max_ram_bytes         u64
	ram_bytes_used        u64
	ram_lru_prev          map[u64]u64
	ram_lru_next          map[u64]u64
	ram_lru_head          u64
	ram_lru_tail          u64
	ram_lru_len           int
	prefix_ram_hits       u64
	prefix_disk_hits      u64
	disk_pages            map[u64]ArchivedPage
	disk_tier             &storage.DiskTier = unsafe { nil }
	on_demote_ram_to_disk fn (phash u64)    = unsafe { nil }
	on_evict_offloaded    fn (phash u64)    = unsafe { nil }
	on_free_page          fn (pid int)      = unsafe { nil }
	access_tick           u64
	evictions_to_ram      u64
	demotions_to_disk     u64
	restores              u64
	sys_stash             map[string]PinnedSysEntry
	pinned_sys_pages      map[int]int
	// page_token_keys stores the real prompt token slice for each live page at
	// insert/restore time; retrieval bounds are derived only from this key.
	page_token_keys       map[int][]u32
	prefix_store_failures u64
	user_branch_pages     map[int]bool
	provenance            PageProvenanceTable
	prefix_ring           DoubleBufferedPrefixRing
	branch_wb             BranchWriteBehindQueue
	mixed_prec_policy     codecs.MixedPrecisionKvPolicy
	typed_history         gdn.TypedKvHistory
	recurrent_tape        gdn.UnifiedRecurrentTape
	response_cache        ResponseCache
	gdsf_clock            f64
	completed_fence_epoch u64
	disk_synced_queue     []int
	disk_synced_head      int
	host_kv_owners        map[u64]HostKvOwnerLoc
	host_kv_pid_owners    map[int][]u64
	pending_ram_demotions []u64
	// vmm_tx_pools holds one VmmAtomicTxPool per KV layer, sized from the live
	// PageTable page geometry and bounded by the live ElasticVmmPool capacity.
	// Multi-layer page allocation runs through vmm_multipool_allocate_atomic so
	// a failed layer transaction never commits partial layer state.
	vmm_tx_pools        []alloc.VmmAtomicTxPool
	vmm_tx_page_bytes   u64
	vmm_tx_layers       int
	vmm_tx_geometry_key u64
	// retrieval_query is the live prompt query vector projected into the same
	// token-feature space as PageTable.page_bounds; eviction consults it through
	// score_page_quest.
	retrieval_query []f32
}

fn compute_vmm_pool_bytes(codec codecs.KvCodec, num_pages int, page_size int, kv_layers int, kv_heads int, head_dim int) u64 {
	if num_pages <= 0 || page_size <= 0 {
		return 0
	}
	layers := if kv_layers > 0 { kv_layers } else { 12 }
	heads := if kv_heads > 0 { kv_heads } else { 4 }
	dim := if head_dim > 0 { head_dim } else { 256 }
	full_flags := []bool{len: layers, init: true}
	dims := []int{len: layers, init: dim}
	budget := codecs.compute_hybrid_kv_pool_budget(full_flags, heads, dims, codec, 0)
	return u64(num_pages) * u64(page_size) * budget.bytes_per_token
}

pub fn new_page_table(num_pages int, page_size int, sealkv_enabled bool, xpool_reclaim bool) PageTable {
	eff_ps := if page_size > 0 { page_size } else { 256 }
	mut pages := []PageMeta{len: num_pages}
	mut free_list := []int{cap: num_pages}
	for i := 0; i < num_pages; i++ {
		pages[i] = PageMeta{
			page_id: i
		}
		free_list << (num_pages - 1 - i)
	}
	vmm_bytes := compute_vmm_pool_bytes(.nvfp4, num_pages, eff_ps, 12, 4, 256)
	mut pt := PageTable{
		page_size:          eff_ps
		kv_codec:           .nvfp4
		photon_hier:        codecs.new_photon_hierarchy(codecs.PhotonConfig{})
		host_kv_pool:       alloc.new_host_kv_stream_pool(0, 0)
		host_chats_pool:    alloc.new_host_chats_pool(0)
		vmm_pool:           alloc.new_elastic_vmm_pool(vmm_bytes)
		page_bounds:        map[int]QuestPageBounds{}
		pages:              pages
		free_list:          free_list
		snapshots:          map[int]Snapshot{}
		sealkv_enabled:     sealkv_enabled
		xpool_reclaim:      xpool_reclaim
		seq_pages:          map[int][]int{}
		seq_lens:           map[int]int{}
		seq_hashes:         map[int]u64{}
		ram_pages:          map[u64]ArchivedPage{}
		ram_lru_prev:       map[u64]u64{}
		ram_lru_next:       map[u64]u64{}
		disk_pages:         map[u64]ArchivedPage{}
		sys_stash:          map[string]PinnedSysEntry{}
		pinned_sys_pages:   map[int]int{}
		page_token_keys:    map[int][]u32{}
		user_branch_pages:  map[int]bool{}
		provenance:         new_page_provenance_table()
		prefix_ring:        new_double_buffered_prefix_ring(prefix_ring_slot_bytes)
		branch_wb:          new_branch_write_behind_queue()
		mixed_prec_policy:  codecs.new_mixed_precision_kv_policy(48, .nvfp4, [0, 47])
		typed_history:      gdn.new_typed_kv_history()
		recurrent_tape:     gdn.new_unified_recurrent_tape(128)
		response_cache:     new_response_cache(256)
		host_kv_owners:     map[u64]HostKvOwnerLoc{}
		host_kv_pid_owners: map[int][]u64{}
	}
	pt.apply_kv_policy_config(contracts.KvPolicyConfig{
		sealkv_enabled: sealkv_enabled
		xpool_reclaim:  xpool_reclaim
	})
	return pt
}

pub fn (mut pt PageTable) set_kv_codec(raw string) {
	pt.kv_codec = codecs.parse_kv_codec_strict(raw) or { panic(err.msg()) }
}

pub fn (pt &PageTable) bytes_per_token(num_kv_layers int, num_kv_heads int, head_dim int) f64 {
	return codecs.kv_codec_bytes_per_token(pt.kv_codec, num_kv_layers, num_kv_heads, head_dim)
}

pub fn (mut pt PageTable) configure_host_kv(resident_tokens int, sysmem_kv_mb int) {
	ps := if pt.page_size > 0 { pt.page_size } else { 256 }
	res_pages := if resident_tokens > 0 { (resident_tokens + ps - 1) / ps } else { 0 }
	new_pool := alloc.new_host_kv_stream_pool(res_pages, sysmem_kv_mb)
	if pt.on_evict_offloaded != unsafe { nil } {
		mut ev_keys := []u64{}
		for ph, _ in pt.ram_pages {
			if ph !in pt.disk_pages {
				ev_keys << ph
			}
		}
		for ph in ev_keys {
			pt.notify_offloaded_evicted(ph)
		}
	}
	_ = pt.clear_ram_and_host_kv()
	pt.host_kv_pool = new_pool
	pt.max_ram_bytes = pt.host_kv_pool.max_host_bytes
}

pub fn (mut pt PageTable) configure_host_chats(sysmem_recurrent_mb int) {
	pt.host_chats_pool = alloc.new_host_chats_pool(sysmem_recurrent_mb)
}

// apply_kv_policy_config copies the RuntimeConfig KV policy knobs onto the
// live PageTable so server boot and hot knob updates share one mapping.
pub fn (mut pt PageTable) apply_kv_policy_config(src contracts.KvPolicyConfigSource) {
	cfg := src.kv_policy_config()
	pt.sealkv_enabled = cfg.sealkv_enabled
	pt.set_sealkv_tail_pages(cfg.sealkv_tail_pages)
	pt.xpool_reclaim = cfg.xpool_reclaim
	pt.set_cow_snapshots(cfg.cow_snapshots)
	pt.dual_stream_dma = cfg.dual_stream_dma
	pt.photon_hier.cfg.enabled = cfg.photon_enabled
	pt.duo_attn = DuoAttnConfig{
		enabled:              cfg.duo_attn_enabled
		retrieval_head_ratio: cfg.duo_attn_retrieval_head_ratio
		sink_tokens:          cfg.duo_attn_sink_tokens
		window_tokens:        cfg.duo_attn_window_tokens
	}
	pt.snap_kv = SnapKvConfig{
		enabled:    cfg.snap_kv_enabled
		obs_window: cfg.snap_kv_obs_window
		keep_ratio: cfg.snap_kv_keep_ratio
	}
	pt.pyramid_kv = PyramidKvConfig{
		enabled:     cfg.pyramid_kv_enabled
		num_layers:  cfg.pyramid_kv_num_layers
		base_budget: cfg.pyramid_kv_base_budget
		top_ratio:   cfg.pyramid_kv_top_ratio
	}
	pt.asym_cache = AsymCacheConfig{
		enabled:          cfg.asym_cache_enabled
		tile_align_pages: cfg.asym_cache_tile_align_pages
	}
	n_layers := if cfg.pyramid_kv_num_layers > 0 { cfg.pyramid_kv_num_layers } else { 48 }
	mut anchor_layers := []int{}
	for l := 0; l < n_layers; l++ {
		if codecs.select_layerwise_kv_precision(l, n_layers, false, false) == .fp16 {
			anchor_layers << l
		}
	}
	pt.mixed_prec_policy = codecs.new_mixed_precision_kv_policy(n_layers, pt.kv_codec, anchor_layers)
}

pub fn (mut pt PageTable) configure_runtime_knobs(kv_codec_raw string, dual_stream_dma bool, kva_split_layer int, prefill_head_alias bool, photon_enabled bool) {
	pt.set_kv_codec(kv_codec_raw)
	pt.dual_stream_dma = dual_stream_dma
	pt.kva_split_layer = kva_split_layer
	pt.prefill_head_alias = prefill_head_alias
	pt.photon_hier.cfg.enabled = photon_enabled
}

pub fn (mut pt PageTable) close_pools() {
	pt.host_kv_pool.free_all()
	cleared_chats, freed_chat_bytes := pt.host_chats_pool.clear_for_pressure()
	if cleared_chats > 0 {
		eprintln('[pagetable] close_pools: cleared ${cleared_chats} host_chats entries (${freed_chat_bytes}B)')
	}
	for mut tx_pool in pt.vmm_tx_pools {
		tx_pool.close()
	}
	pt.vmm_tx_pools = []alloc.VmmAtomicTxPool{}
	pt.vmm_tx_layers = 0
	pt.vmm_tx_page_bytes = 0
	pt.vmm_tx_geometry_key = 0
	pt.vmm_pool.close()
}

// vmm_tx_layer_page_bytes computes the physical byte footprint of one model
// KV layer for one logical PageTable page from the live codec/head geometry.
pub fn (pt &PageTable) vmm_tx_layer_page_bytes() u64 {
	ps := if pt.page_size > 0 { pt.page_size } else { 256 }
	heads := pt.vmm_num_kv_heads
	dim := if pt.vmm_head_dim > 0 { pt.vmm_head_dim } else { 256 }
	bpt := codecs.kv_codec_bytes_per_token(pt.kv_codec, 1, heads, dim)
	per_page := math.ceil(bpt * f64(ps))
	if per_page <= 0.0 {
		return u64(0)
	}
	return u64(per_page)
}

fn (pt &PageTable) vmm_tx_geometry_key(layers int, page_bytes u64) u64 {
	return (u64(layers) * 0x9e3779b97f4a7c15) ^ (page_bytes * 0xbf58476d1ce4e5b9) ^
		u64(pt.pages.len)
}

fn (pt &PageTable) vmm_tx_layer_budget(page_bytes u64) u64 {
	layers := if pt.vmm_num_kv_layers > 0 { pt.vmm_num_kv_layers } else { 1 }
	ps := if pt.page_size > 0 { pt.page_size } else { 256 }
	mut total := compute_vmm_pool_bytes(pt.kv_codec, pt.pages.len, ps, pt.vmm_num_kv_layers,
		pt.vmm_num_kv_heads, pt.vmm_head_dim)
	if pt.vmm_pool.max_slabs > 0 && pt.vmm_pool.slab_bytes > 0 {
		cap_bytes := u64(pt.vmm_pool.max_slabs) * pt.vmm_pool.slab_bytes
		if total == 0 {
			total = cap_bytes
		} else {
			total = if cap_bytes < total { cap_bytes } else { total }
		}
	}
	mut per_layer := total / u64(layers)
	min_budget := page_bytes * u64(layers)
	per_layer = if per_layer < min_budget { min_budget } else { per_layer }
	return per_layer
}

// ensure_vmm_tx_pools builds one VmmAtomicTxPool per live KV layer from the
// PageTable page geometry and ElasticVmmPool capacity. Every pool is configured
// with an explicit clean VmmFaultInjection so a rebuilt geometry never inherits
// stale fault state.
pub fn (mut pt PageTable) ensure_vmm_tx_pools() ! {
	page_bytes := pt.vmm_tx_layer_page_bytes()
	layers := if pt.vmm_num_kv_layers > 0 { pt.vmm_num_kv_layers } else { 1 }
	key := pt.vmm_tx_geometry_key(layers, page_bytes)
	// A latched failure or quarantine is permanent for the lifetime of the
	// PageTable: never clear it or rebuild pools over quarantined pages.
	for p in pt.vmm_tx_pools {
		if p.transaction_failed || p.quarantined_page_ids.len > 0 {
			return error('vmm transaction pool is latched or quarantined; refusing reinitialization')
		}
	}
	if pt.vmm_tx_pools.len == layers && pt.vmm_tx_layers == layers && pt.vmm_tx_page_bytes == page_bytes
		&& pt.vmm_tx_geometry_key == key {
		return
	}
	for mut old in pt.vmm_tx_pools {
		old.close()
	}
	pt.vmm_tx_pools = []alloc.VmmAtomicTxPool{}
	pt.vmm_tx_layers = layers
	pt.vmm_tx_page_bytes = page_bytes
	pt.vmm_tx_geometry_key = key
	if pt.pages.len == 0 || page_bytes == 0 {
		return error('invalid vmm transaction geometry: pages=${pt.pages.len} page_bytes=${page_bytes}')
	}
	per_layer_budget := pt.vmm_tx_layer_budget(page_bytes)
	// Bind each layer transaction pool to real VMM slabs only when the live
	// ElasticVmmPool can back one slab per layer transaction. Pools sized below
	// that granularity (e.g. a tiny logical PageTable whose byte capacity rounds
	// to a single slab) still execute the real all-or-nothing multi-layer
	// transaction but cannot claim per-layer slab ownership; binding them would
	// fail every allocation after the first slab is consumed.
	mut bind_backing := false
	if pt.vmm_pool.max_slabs > 0 && pt.vmm_pool.slab_bytes > 0 {
		layer_slabs := (page_bytes + pt.vmm_pool.slab_bytes - 1) / pt.vmm_pool.slab_bytes
		if layer_slabs > 0 && u64(pt.vmm_pool.max_slabs) >= u64(layers) * layer_slabs {
			bind_backing = true
		}
	}
	mut pools := []alloc.VmmAtomicTxPool{cap: layers}
	for _ in 0 .. layers {
		mut p := alloc.new_vmm_atomic_tx_pool(1, pt.pages.len, page_bytes, per_layer_budget, 0, 0)!
		p.set_fault_injection(alloc.VmmFaultInjection{})
		if bind_backing {
			p.backing_pool = &pt.vmm_pool
			p.require_vmm_backing = true
		}
		p.free_page_ids = pt.free_list.clone()
		pools << p
	}
	pt.vmm_tx_pools = pools
}

// sync_vmm_tx_pools reconciles each layer transaction pool against live
// PageTable page state before a multi-layer allocation.
fn (mut pt PageTable) sync_vmm_tx_pools() ! {
	for mut pool in pt.vmm_tx_pools {
		if pool.transaction_failed || pool.quarantined_page_ids.len > 0 {
			return error('vmm transaction pool is latched or quarantined')
		}
		// Reconcile only pages that PageTable actually returned to free_list.
		// Reserved entries and quarantined pages are never cleared or reissued.
		mut kept_n := 0
		for pid in pool.reserved_page_ids {
			if pid < 0 || pid >= pt.pages.len || pt.pages[pid].state == .free_page {
				if pool.is_page_quarantined(pid) {
					pool.reserved_page_ids[kept_n] = pid
					kept_n++
					continue
				}
				pool.reserved_set.delete(pid)
				pool.fast_free_page(pid) or {
					eprintln('[pagetable] WARN vmm tx reconcile reserved free failed pid=${pid}: ${err}')
				}
			} else {
				pool.reserved_page_ids[kept_n] = pid
				kept_n++
			}
		}
		pool.reserved_page_ids.trim(kept_n)
		mut live_pids := pool.live_page_handles.keys()
		for pid in live_pids {
			if pid < 0 || pid >= pt.pages.len || pt.pages[pid].state == .free_page {
				if pool.is_page_quarantined(pid) || pool.reserved_set[pid] {
					continue
				}
				pool.fast_free_page(pid) or {
					eprintln('[pagetable] WARN vmm tx reconcile free failed pid=${pid}: ${err}')
				}
			}
		}
		pool.free_page_ids = []int{cap: pt.free_list.len}
		for pid in pt.free_list {
			if !pool.is_page_quarantined(pid) {
				pool.free_page_ids << pid
			}
		}
	}
}

// alloc_page_atomic allocates one logical PageTable page through a real
// all-or-nothing multi-layer VmmAtomicTxPool transaction. The returned page is
// committed by the canonical PageTable alloc_page after every layer allocation
// matches the selected free slot; any layer failure rolls back all layers.
pub fn (mut pt PageTable) alloc_page_atomic(is_sink bool) !int {
	if pt.free_list.len == 0 {
		return error('no free KV pages')
	}
	pt.ensure_vmm_tx_pools()!
	if pt.vmm_tx_pools.len == 0 {
		return error('vmm transaction pools unavailable; refusing non-atomic allocation')
	}
	pt.sync_vmm_tx_pools()!
	expect_pid := pt.free_list[pt.free_list.len - 1]
	mut pages_per_pool := []int{len: pt.vmm_tx_pools.len, init: 1}
	res := alloc.vmm_multipool_allocate_atomic(mut pt.vmm_tx_pools, pages_per_pool)
	if !res.committed {
		return error('vmm multipool page allocation failed: ${res.err_msg}')
	}
	mut matched := true
	for entry in res.allocated_pages {
		if entry.page_id != expect_pid {
			matched = false
		}
	}
	if !matched {
		for entry in res.allocated_pages {
			pt.vmm_tx_pools[entry.pool_idx].fast_free_page(entry.page_id) or {
				eprintln('[pagetable] vmm tx rollback free failed pool=${entry.pool_idx} pid=${entry.page_id}: ${err}')
			}
		}
		return error('vmm multipool allocated unexpected page id for free slot ${expect_pid}')
	}
	pid := pt.alloc_page(is_sink) or {
		for entry in res.allocated_pages {
			pt.vmm_tx_pools[entry.pool_idx].fast_free_page(entry.page_id) or {
				eprintln('[pagetable] vmm tx commit rollback failed pool=${entry.pool_idx} pid=${entry.page_id}: ${err}')
			}
		}
		return err
	}
	if pid != expect_pid {
		pt.free_page(pid)
		for entry in res.allocated_pages {
			pt.vmm_tx_pools[entry.pool_idx].fast_free_page(entry.page_id) or {
				eprintln('[pagetable] vmm tx mismatch rollback failed pool=${entry.pool_idx} pid=${entry.page_id}: ${err}')
			}
		}
		return error('PageTable allocation committed page ${pid}, expected ${expect_pid}')
	}
	return pid
}

// reclaim_free_vmm_slabs releases ElasticVmmPool physical slab pages whose
// exact logical block interval is entirely free in the PageTable. It uses the
// canonical block-range and reclaimability helpers so a slab straddling active
// blocks is never reclaimed.
pub fn (mut pt PageTable) reclaim_free_vmm_slabs() int {
	if pt.vmm_pool.slab_bytes == 0 {
		return 0
	}
	active_before := pt.vmm_pool.active_slabs
	// Reconcile transaction pools first so handles/slabs for pages the
	// PageTable freed are actually released before reclaimability is judged.
	if pt.vmm_tx_pools.len > 0 {
		pt.sync_vmm_tx_pools() or {
			eprintln('[pagetable] WARN vmm tx sync before slab reclaim failed: ${err}')
		}
	}
	if pt.vmm_pool.active_slabs <= 0 {
		return active_before - pt.vmm_pool.active_slabs
	}
	// Build the exact page->slab ownership map from the live transaction pools.
	// A slab owned by any live page is protected; a slab whose every owning page
	// is free is reclaimed by exact slab ID. Untracked slabs are only reclaimed
	// when the pool's actual slab_bytes-derived block range is fully free.
	mut live_slabs := map[int]bool{}
	mut slab_owners := map[int][]int{}
	for pool in pt.vmm_tx_pools {
		// Damaged slabs retain live mappings until close(); reclaim must never
		// release them early (close() releases them exactly once).
		for sid in pool.damaged_slab_ids {
			live_slabs[sid] = true
		}
		for pid, slab_ids in pool.page_slab_ids {
			for sid in slab_ids {
				slab_owners[sid] << pid
				if pid >= 0 && pid < pt.pages.len && pt.pages[pid].state != .free_page {
					live_slabs[sid] = true
				}
			}
		}
	}
	layers := if pt.vmm_num_kv_layers > 0 { pt.vmm_num_kv_layers } else { 1 }
	layer_page_bytes := pt.vmm_tx_layer_page_bytes()
	if layer_page_bytes == 0 {
		return active_before - pt.vmm_pool.active_slabs
	}
	full_page_bytes := u64(layers) * layer_page_bytes
	slab_bytes := pt.vmm_pool.slab_bytes
	if slab_bytes == 0 {
		return active_before - pt.vmm_pool.active_slabs
	}
	// Derive the page capacity of one real slab from the pool's actual slab_bytes;
	// never assume a hardcoded 64-page slab.
	pages_per_slab := if full_page_bytes > 0 && slab_bytes % full_page_bytes == 0 {
		int(slab_bytes / full_page_bytes)
	} else {
		0
	}
	mut free_blocks := map[u64]bool{}
	for i, pg in pt.pages {
		if pg.state == .free_page {
			free_blocks[u64(i)] = true
		}
	}
	mut slab_ids := []int{cap: pt.vmm_pool.active_slab_ids.len}
	for sid, _ in pt.vmm_pool.active_slab_ids {
		slab_ids << sid
	}
	slab_ids.sort()
	for sid in slab_ids {
		if live_slabs[sid] {
			continue
		}
		if sid in slab_owners {
			if !pt.vmm_pool.release_slab(sid) {
				eprintln('[pagetable] WARN release_slab failed sid=${sid}')
			}
			continue
		}
		if pages_per_slab <= 0 {
			continue
		}
		rng := alloc.vmm_page_block_range(sid, slab_bytes, full_page_bytes) or {
			eprintln('[pagetable] WARN vmm slab range failed sid=${sid}: ${err}')
			continue
		}
		if alloc.vmm_page_is_reclaimable(rng, free_blocks) {
			if !pt.vmm_pool.release_slab(sid) {
				eprintln('[pagetable] WARN release_slab failed sid=${sid}')
			}
		}
	}
	if pt.vmm_pool.active_slabs != active_before {
		pt.vmm_pool.reclaim_to_budget(0)
	}
	return active_before - pt.vmm_pool.active_slabs
}

// retrieval_vector_dim bounds the token-feature projection to the model head
// dimension exposed by PageTable geometry.
pub fn (pt &PageTable) retrieval_vector_dim() int {
	dim := pt.vmm_head_dim
	if dim <= 0 {
		return 256
	}
	if dim > 256 {
		return 256
	}
	return dim
}

// build_kv_retrieval_vector projects live token IDs into a deterministic
// signed feature vector over [0, dim); the same projection is used for page key
// bounds and for the active prompt query vector.
pub fn build_kv_retrieval_vector(tokens []u32, dim int) []f32 {
	if dim <= 0 || tokens.len == 0 {
		return []f32{}
	}
	mut vec := []f32{len: dim}
	dim_u64 := u64(dim)
	for i, t in tokens {
		mix := (u64(t) * 2654435761) + u64(i * 131) + (u64(t) >> 7)
		bin := int(mix % dim_u64)
		sign := if ((mix >> 11) & 1) == 0 { f32(1.0) } else { f32(-1.0) }
		mag := f32(1.0) + f32((t >> 8) & 7) * f32(0.125)
		vec[bin] += sign * mag
	}
	scale := f32(1.0) / f32(tokens.len)
	for i in 0 .. dim {
		vec[i] *= scale
	}
	return vec
}

// set_page_token_key records the real prompt token slice for a live page.
// Retrieval bounds are derived exclusively from this explicit key, never from
// KV payload bytes.
pub fn (mut pt PageTable) set_page_token_key(pid int, tokens []u32) ! {
	if pid < 0 || pid >= pt.pages.len || pt.pages[pid].state == .free_page {
		return error('cannot set token key for invalid or free page ${pid}')
	}
	if tokens.len == 0 {
		return error('page token key must be non-empty for page ${pid}')
	}
	pt.page_token_keys[pid] = tokens.clone()
}

// index_page_retrieval_bounds rebuilds page_bounds[pid] from the real prompt
// token key stored at insert/restore time; unavailable keys fail closed.
pub fn (mut pt PageTable) index_page_retrieval_bounds(pid int) ! {
	if pid < 0 || pid >= pt.pages.len || pt.pages[pid].state == .free_page {
		return error('cannot index retrieval bounds for invalid or free page ${pid}')
	}
	toks := pt.page_token_keys[pid] or {
		return error('missing retrieval token key for page ${pid}')
	}
	if toks.len == 0 {
		return error('empty retrieval token key for page ${pid}')
	}
	vec := build_kv_retrieval_vector(toks, pt.retrieval_vector_dim())
	if vec.len == 0 {
		return error('retrieval vector unavailable for page ${pid}')
	}
	pt.update_page_key_bounds(pid, vec)
}

// set_retrieval_query installs the live prompt query vector used by eviction
// scoring through score_page_quest.
pub fn (mut pt PageTable) set_retrieval_query(tokens []u32) {
	pt.retrieval_query = build_kv_retrieval_vector(tokens, pt.retrieval_vector_dim())
}

// retrieval_score returns the current query's upper-bound score for a page.
pub fn (pt &PageTable) retrieval_score(pid int) f32 {
	if pt.retrieval_query.len == 0 {
		return 0.0
	}
	return pt.score_page_quest(pid, pt.retrieval_query)
}

// retrieval_head_count counts retrieval heads for one layer from live DuoAttn
// config through is_retrieval_head.
pub fn (pt &PageTable) retrieval_head_count(layer_idx int, num_heads int) int {
	mut count := 0
	for head in 0 .. num_heads {
		if pt.is_retrieval_head(layer_idx, head, num_heads) {
			count++
		}
	}
	return count
}

// clear_ram_and_host_kv clears all RAM-archived prefix pages, LRU links,
// pending demotions, owner mappings, and HostKvStreamPool entries/trackers.
// Returns the number of RAM archive entries that were cleared.
pub fn (mut pt PageTable) clear_ram_and_host_kv() int {
	ram_cnt := pt.ram_pages.len
	pt.ram_pages = map[u64]ArchivedPage{}
	pt.ram_lru_prev = map[u64]u64{}
	pt.ram_lru_next = map[u64]u64{}
	pt.ram_lru_head = 0
	pt.ram_lru_tail = 0
	pt.ram_lru_len = 0
	pt.ram_bytes_used = 0
	pt.pending_ram_demotions = []u64{}
	pt.host_kv_owners = map[u64]HostKvOwnerLoc{}
	pt.host_kv_pid_owners = map[int][]u64{}
	pt.host_kv_pool.free_all()
	pt.host_kv_pool.alloc_slabs_count = 0
	return ram_cnt
}

pub fn (mut pt PageTable) update_page_key_bounds(pid int, k_vec []f32) {
	if pid < 0 || pid >= pt.pages.len || k_vec.len == 0 {
		return
	}
	mut qb := pt.page_bounds[pid] or { QuestPageBounds{} }
	qb.update_bounds(k_vec)
	pt.page_bounds[pid] = qb
}

pub fn (pt &PageTable) score_page_quest(pid int, q_vec []f32) f32 {
	if qb := pt.page_bounds[pid] {
		return qb.upper_bound_score(q_vec)
	}
	if pt.fas_scorer.direction.len > 0 {
		return pt.fas_scorer.score_key(q_vec)
	}
	return 0.0
}

pub fn (pt &PageTable) layer_kv_budget(layer_idx int, seq_len int) int {
	base := pt.effective_kv_budget(seq_len)
	if pt.pyramid_kv.enabled {
		pb := pt.pyramid_kv.layer_budget(layer_idx)
		return if pb < base { pb } else { base }
	}
	return base
}

// layer_kv_precision_for returns the active KV precision codec for layer_idx
// from PageTable.mixed_prec_policy: anchor layers stay FP16/BF16 while interior
// layers respect the active precision policy and step down to Mid-Q4 under high
// VRAM pressure (>= metastability.max_resident_ratio).
pub fn (pt &PageTable) layer_kv_precision_for(layer_idx int) codecs.KvCodec {
	if ov := pt.mixed_prec_policy.layer_overrides[layer_idx] {
		return ov
	}
	n_layers := if pt.mixed_prec_policy.num_layers > 0 {
		pt.mixed_prec_policy.num_layers
	} else if pt.vmm_num_kv_layers > 0 {
		pt.vmm_num_kv_layers
	} else {
		1
	}
	high_pressure := pt.pages.len > 0
		&& f32(pt.pages.len - pt.free_list.len) / f32(pt.pages.len) >= pt.metastability.max_resident_ratio
	base := codecs.select_layerwise_kv_precision(layer_idx, n_layers, false, high_pressure)
	if base == .fp16 {
		return .fp16
	}
	if high_pressure {
		return base
	}
	return pt.mixed_prec_policy.default_codec
}

fn finite_page_bytes(per_page f64) u64 {
	// IEEE-754: NaN >= 1.0 is false, so checking >= 1.0 && !is_inf handles NaN/Inf/<=0.
	return if per_page >= 1.0 && !math.is_inf(per_page, 0) {
		u64(per_page)
	} else {
		u64(0)
	}
}

// mixed_precision_page_bytes computes the physical byte size of one logical
// PageTable page summed across all layers under layer_kv_precision_for.
pub fn (pt &PageTable) mixed_precision_page_bytes() u64 {
	ps := if pt.page_size > 0 { pt.page_size } else { 256 }
	layers := if pt.mixed_prec_policy.num_layers > 0 {
		pt.mixed_prec_policy.num_layers
	} else if pt.vmm_num_kv_layers > 0 {
		pt.vmm_num_kv_layers
	} else {
		12
	}
	heads := pt.vmm_num_kv_heads
	dim := if pt.vmm_head_dim > 0 { pt.vmm_head_dim } else { 256 }
	mut total_bpt := f64(0.0)
	for l := 0; l < layers; l++ {
		codec := pt.layer_kv_precision_for(l)
		total_bpt += codecs.kv_codec_bytes_per_token(codec, 1, heads, dim)
	}
	per_page := math.ceil(total_bpt * f64(ps))
	return finite_page_bytes(per_page)
}

pub fn (pt &PageTable) aligned_evict_pages(raw_pages int) int {
	return pt.asym_cache.align_evict_count(raw_pages)
}

pub fn (pt &PageTable) photon_effective_tokens() int {
	return pt.photon_hier.effective_decode_kv_tokens()
}

pub fn (pt &PageTable) photon_bandwidth_savings() f32 {
	return pt.photon_hier.bandwidth_savings_ratio()
}

pub fn (mut pt PageTable) attach_disk_tier(dt &storage.DiskTier) {
	pt.disk_tier = dt
}

pub fn (mut pt PageTable) set_ram_budget_mb(mb int) {
	pt.max_ram_bytes = if mb > 0 { u64(mb) * 1024 * 1024 } else { 0 }
}

// Page-aligned S + W + delta sink+ring KV map (matches nemochonk_mtp.v:30-40; phys_slot % 4 == logical_pos % 4).
pub fn kv_sink_ring_phys_slot(logical_pos int, sink_slots int, window_slots int, rollback_slack int) !int {
	if logical_pos < 0 || sink_slots < 0 || window_slots <= 0 || rollback_slack <= 0 || (sink_slots & 3) != 0 || (window_slots & 3) != 0 || (rollback_slack & 3) != 0 {
		return error('kv_sink_ring_phys_slot: invalid/unaligned args (pos=${logical_pos}, S=${sink_slots}, W=${window_slots}, delta=${rollback_slack})')
	}
	ring_i64 := i64(window_slots) + i64(rollback_slack)
	cap_i64 := i64(sink_slots) + ring_i64
	if cap_i64 > i64(max_int) { return error('kv_sink_ring_phys_slot: capacity overflow') }
	if logical_pos < int(cap_i64) { return logical_pos }
	return sink_slots + ((logical_pos - sink_slots) % int(ring_i64))
}
