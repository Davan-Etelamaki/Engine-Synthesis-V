module kv

import cuda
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
	phash            u64
	disk_synced      bool
	offloaded_to_ram bool
	fp16_slot        int = -1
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
	phash       u64
	tier        PageLocation = .ram
	was_sink    bool
	tok_count     int
	last_access   u64
	stamp_cookie  u64
	stamp_version u64
	data          []u8
}

pub struct Snapshot {
pub:
	id        int
	page_ids  []int
	num_toks  int
	gdn_slot  int
	seq_id    int = -1
	phash     u64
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

@[heap]
pub struct PageTable {
pub:
	page_size int = 256
pub mut:
	kv_codec             KvCodec = .nvfp4
	nvfp4_fast_q         bool = true
	nvfp4_fast_dq        bool = true
	dual_stream_dma      bool = true
	kva_split_layer      int  = -1
	prefill_head_alias   bool
	duo_attn             DuoAttnConfig
	snap_kv              SnapKvConfig
	pyramid_kv           PyramidKvConfig
	asym_cache           AsymCacheConfig
	metastability        MetastabilityGuard
	photon_hier          PhotonHierarchy
	host_kv_pool         HostKvStreamPool
	host_chats_pool      HostChatsPool
	vmm_pool             ElasticVmmPool
	page_bounds          map[int]QuestPageBounds
	fas_scorer           FasKvScorer
	pages                []PageMeta
	free_list            []int
	snapshots            map[int]Snapshot
	next_snap_id         int  = 1
	sealkv_enabled       bool
	sealkv_tail_pages    int  = 1
	xpool_reclaim        bool
	cow_snapshots        bool = true
	seq_pages            map[int][]int
	seq_lens             map[int]int
	seq_hashes           map[int]u64
	ram_pages            map[u64]ArchivedPage
	ram_tier_limit_pages int = 4096
	max_ram_bytes        u64
	ram_bytes_used       u64
	ram_lru              []u64
	prefix_ram_hits      u64
	prefix_disk_hits     u64
	disk_pages           map[u64]ArchivedPage
	disk_tier            &storage.DiskTier = unsafe { nil }
	access_tick          u64
	evictions_to_ram     u64
	demotions_to_disk    u64
	restores             u64
	sys_stash            map[string]PinnedSysEntry
	pinned_sys_pages     map[int]int
	user_branch_pages    map[int]bool
	provenance           PageProvenanceTable
	prefix_ring          DoubleBufferedPrefixRing
	branch_wb            BranchWriteBehindQueue
	mixed_prec_policy    MixedPrecisionKvPolicy
	typed_history         TypedKvHistory
	recurrent_tape        UnifiedRecurrentTape
	response_cache        ResponseCache
	gdsf_clock            f64
	completed_fence_epoch u64
}

pub fn new_page_table(num_pages int, page_size int, sealkv_enabled bool, xpool_reclaim bool) PageTable {
	mut pages := []PageMeta{len: num_pages}
	mut free_list := []int{cap: num_pages}
	for i := 0; i < num_pages; i++ {
		pages[i] = PageMeta{
			page_id: i
		}
		free_list << (num_pages - 1 - i)
	}
	vmm_bytes := u64(num_pages) * u64(if page_size > 0 { page_size } else { 256 }) * u64(12480)
	return PageTable{
		page_size: page_size
		kv_codec: .nvfp4
		photon_hier: new_photon_hierarchy(PhotonConfig{})
		host_kv_pool: new_host_kv_stream_pool(0, 0)
		host_chats_pool: new_host_chats_pool(0)
		vmm_pool: new_elastic_vmm_pool(vmm_bytes)
		page_bounds: map[int]QuestPageBounds{}
		pages: pages
		free_list: free_list
		snapshots: map[int]Snapshot{}
		sealkv_enabled: sealkv_enabled
		xpool_reclaim: xpool_reclaim
		seq_pages: map[int][]int{}
		seq_lens: map[int]int{}
		seq_hashes: map[int]u64{}
		ram_pages: map[u64]ArchivedPage{}
		disk_pages: map[u64]ArchivedPage{}
		sys_stash: map[string]PinnedSysEntry{}
		pinned_sys_pages: map[int]int{}
		user_branch_pages: map[int]bool{}
		provenance: new_page_provenance_table()
		prefix_ring: new_double_buffered_prefix_ring(prefix_ring_slot_bytes)
		branch_wb: new_branch_write_behind_queue()
		mixed_prec_policy: new_mixed_precision_kv_policy(48, .nvfp4, [0, 47])
		typed_history: new_typed_kv_history()
		recurrent_tape: new_unified_recurrent_tape(128)
		response_cache: new_response_cache(256)
	}
}

pub fn (mut pt PageTable) set_kv_codec(raw string) {
	pt.kv_codec = parse_kv_codec(raw)
}

pub fn (pt &PageTable) bytes_per_token(num_kv_layers int, num_kv_heads int, head_dim int) f64 {
	return kv_codec_bytes_per_token(pt.kv_codec, num_kv_layers, num_kv_heads, head_dim)
}

pub fn (mut pt PageTable) configure_host_kv(resident_tokens int, sysmem_kv_mb int) {
	ps := if pt.page_size > 0 { pt.page_size } else { 256 }
	res_pages := if resident_tokens > 0 { (resident_tokens + ps - 1) / ps } else { 0 }
	pt.host_kv_pool.free_all()
	pt.host_kv_pool = new_host_kv_stream_pool(res_pages, sysmem_kv_mb)
	if sysmem_kv_mb > 0 {
		pt.max_ram_bytes = u64(sysmem_kv_mb) * 1024 * 1024
	}
}

pub fn (mut pt PageTable) configure_host_chats(sysmem_recurrent_mb int) {
	pt.host_chats_pool = new_host_chats_pool(sysmem_recurrent_mb)
}

pub fn (mut pt PageTable) configure_runtime_knobs(kv_codec_raw string, nvfp4_fast_q bool, nvfp4_fast_dq bool, dual_stream_dma bool, kva_split_layer int, prefill_head_alias bool, photon_enabled bool) {
	pt.set_kv_codec(kv_codec_raw)
	pt.nvfp4_fast_q = nvfp4_fast_q
	pt.nvfp4_fast_dq = nvfp4_fast_dq
	pt.dual_stream_dma = dual_stream_dma
	pt.kva_split_layer = kva_split_layer
	pt.prefill_head_alias = prefill_head_alias
	pt.photon_hier.cfg.enabled = photon_enabled
}

pub fn (mut pt PageTable) close_pools() {
	pt.host_kv_pool.free_all()
	pt.vmm_pool.close()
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
		if pb < base {
			return pb
		}
	}
	return base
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

pub fn (mut pt PageTable) store_offloaded_prefix_page(phash u64, data []u8) ! {
	if phash == 0 {
		return error('store_offloaded_prefix_page requires non-zero phash')
	}
	if old_rp := pt.ram_pages[phash] {
		old_len := u64(old_rp.data.len)
		pt.ram_bytes_used = if pt.ram_bytes_used >= old_len { pt.ram_bytes_used - old_len } else { 0 }
	}
	pt.access_tick++
	pt.ram_pages[phash] = ArchivedPage{
		phash: phash
		tier: .ram
		data: data.clone()
		tok_count: pt.page_size
		last_access: pt.access_tick
	}
	if (pt.host_kv_pool.max_host_bytes > 0 || pt.host_kv_pool.resident_budget_pages > 0)
		&& data.len > 0 {
		pt.host_kv_pool.put_page(phash, 0, data) or {}
	}
	pt.ram_bytes_used += u64(data.len)
	pt.ram_lru << phash
	for pt.max_ram_bytes > 0 && pt.ram_bytes_used > pt.max_ram_bytes && pt.ram_lru.len > 1 {
		old_h := pt.ram_lru[0]
		pt.ram_lru.delete(0)
		if old_h == phash || old_h !in pt.ram_pages {
			continue
		}
		old_sz := u64(pt.ram_pages[old_h].data.len)
		if pt.disk_tier != unsafe { nil } {
			pt.demote_ram_to_disk(old_h) or {
				pt.ram_pages.delete(old_h)
				pt.host_kv_pool.remove_page(old_h, 0)
				u64(0)
			}
		} else {
			pt.ram_pages.delete(old_h)
			pt.host_kv_pool.remove_page(old_h, 0)
		}
		pt.ram_bytes_used = if pt.ram_bytes_used >= old_sz { pt.ram_bytes_used - old_sz } else { 0 }
	}
}

pub fn (pt &PageTable) has_offloaded_prefix_page(phash u64) bool {
	if phash == 0 {
		return false
	}
	if pt.host_kv_pool.has_page(phash, 0) || phash in pt.ram_pages {
		return true
	}
	return pt.disk_tier != unsafe { nil } && (phash in pt.disk_pages || pt.disk_tier.has_page(phash))
}

pub fn (mut pt PageTable) load_offloaded_prefix_page(phash u64) !([]u8, bool) {
	if pt.host_kv_pool.has_page(phash, 0) {
		bytes := pt.host_kv_pool.get_page_tracked(phash, 0)!
		pt.prefix_ram_hits++
		return bytes, false
	}
	if rp := pt.ram_pages[phash] {
		pt.prefix_ram_hits++
		return rp.data.clone(), false
	}
	if pt.disk_tier != unsafe { nil } && (phash in pt.disk_pages || pt.disk_tier.has_page(phash)) {
		mut dt := unsafe { pt.disk_tier }
		bytes := dt.get_page(phash)!
		pt.prefix_disk_hits++
		return bytes, true
	}
	return error('offloaded prefix page ${phash} not found in RAM or Disk')
}

pub fn (mut pt PageTable) load_offloaded_prefix_pages_batch(phashes []u64) ([][]u8, int, int) {
	mut results := [][]u8{len: phashes.len}
	if phashes.len == 0 {
		return results, 0, 0
	}
	if phashes.len == 1 && phashes[0] != 0 {
		phash := phashes[0]
		if bytes, from_disk := pt.load_offloaded_prefix_page(phash) {
			results[0] = bytes
			pt.restores++
			if from_disk {
				pt.store_offloaded_prefix_page(phash, bytes) or {}
				return results, 0, 1
			}
			pt.access_tick++
			if phash in pt.ram_pages {
				pt.ram_pages[phash].last_access = pt.access_tick
			}
			pt.ram_lru << phash
			return results, 1, 0
		}
		return results, 0, 0
	}
	mut ram_hits := 0
	mut disk_hits := 0
	mut disk_indices := []int{}
	mut disk_hashes := []u64{}
	for i, phash in phashes {
		if phash == 0 {
			continue
		}
		if pt.host_kv_pool.has_page(phash, 0) {
			if bytes := pt.host_kv_pool.get_page_tracked(phash, 0) {
				pt.access_tick++
				if phash in pt.ram_pages {
					pt.ram_pages[phash].last_access = pt.access_tick
				}
				pt.ram_lru << phash
				results[i] = bytes
				pt.prefix_ram_hits++
				pt.restores++
				ram_hits++
				continue
			}
		}
		if rp := pt.ram_pages[phash] {
			pt.access_tick++
			pt.ram_pages[phash].last_access = pt.access_tick
			pt.ram_lru << phash
			results[i] = rp.data.clone()
			pt.prefix_ram_hits++
			pt.restores++
			ram_hits++
		} else {
			disk_indices << i
			disk_hashes << phash
		}
	}
	if pt.disk_tier != unsafe { nil } && disk_hashes.len > 0 {
		mut dt := unsafe { pt.disk_tier }
		if pt.dual_stream_dma && disk_hashes.len > 1 {
			_ = dt.prefetch_sparse_pages(disk_hashes)
		}
		ticket := dt.issue_prefetch(disk_hashes)
		fetched := dt.finish_prefetch(ticket)
		for j, orig_idx in disk_indices {
			if j < fetched.len && fetched[j].len > 0 {
				phash := disk_hashes[j]
				data := fetched[j]
				pt.store_offloaded_prefix_page(phash, data) or {}
				pt.prefix_disk_hits++
				pt.restores++
				disk_hits++
				results[orig_idx] = data
			}
		}
	}
	return results, ram_hits, disk_hits
}

pub fn (mut pt PageTable) flush_ram_to_disk() int {
	if pt.branch_wb.pending.len > 0 {
		ready := pt.branch_wb.drain_valid(&pt.provenance)
		for t in ready {
			if t.payload.len > 0 && t.branch_id != 0 {
				pt.store_offloaded_prefix_page(t.branch_id, t.payload) or {}
			}
		}
	}
	if pt.disk_tier == unsafe { nil } {
		return 0
	}
	mut dt := unsafe { pt.disk_tier }
	mut flushed := 0
	for phash, rp in pt.ram_pages {
		dt.put_page(phash, rp.data) or { continue }
		flushed++
	}
	return flushed
}

pub fn (pt &PageTable) ram_prefix_pages_count() int {
	return pt.ram_page_count()
}

pub fn (pt &PageTable) disk_prefix_pages_count() int {
	return if pt.disk_tier != unsafe { nil } && pt.disk_tier.stats().total_pages > pt.disk_pages.len { pt.disk_tier.stats().total_pages } else { pt.disk_pages.len }
}

// reset re-initializes the page table in-place to num_pages free pages,
// clearing active sequence/snapshot mappings while preserving config and
// tier attachments. Callers must hold the server lock with 0 active jobs.
pub fn (mut pt PageTable) reset(num_pages int) {
	n := if num_pages > 0 { num_pages } else { 1 }
	mut pages := []PageMeta{len: n}
	mut free_list := []int{cap: n}
	for i := 0; i < n; i++ {
		pages[i] = PageMeta{
			page_id: i
		}
		free_list << (n - 1 - i)
	}
	pt.pages = pages
	pt.free_list = free_list
	pt.snapshots = map[int]Snapshot{}
	pt.next_snap_id = 1
	pt.seq_pages = map[int][]int{}
	pt.seq_lens = map[int]int{}
	pt.seq_hashes = map[int]u64{}
	pt.page_bounds = map[int]QuestPageBounds{}
	pt.photon_hier.reset()
	pt.vmm_pool.close()
	vmm_bytes := u64(n) * u64(if pt.page_size > 0 { pt.page_size } else { 256 }) * u64(12480)
	pt.vmm_pool = new_elastic_vmm_pool(vmm_bytes)
}

pub fn (mut pt PageTable) set_sealkv_tail_pages(n int) {
	if n >= 1 {
		pt.sealkv_tail_pages = n
	}
}

pub fn (mut pt PageTable) set_cow_snapshots(enabled bool) {
	pt.cow_snapshots = enabled
}

@[inline]
fn splitmix64(x u64) u64 {
	mut z := x ^ 0x9e3779b97f4a7c15
	z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9
	z = (z ^ (z >> 27)) * 0x94d049bb133111eb
	return z ^ (z >> 31)
}

@[inline]
fn chain_token_hash(prev_h u64, tok u32) u64 {
	return splitmix64(prev_h ^ (u64(tok) + 0x517cc1b727220a95))
}

pub fn (mut pt PageTable) alloc_page(is_sink bool) !int {
	if pt.vram_free_count() == 0 {
		return error('no free KV pages')
	}
	pid := pt.free_list.pop()
	_ = pt.provenance.issue_stamp(pid)
	pt.access_tick++
	pt.pages[pid].ref_count = 1
	pt.pages[pid].tier = .vram
	pt.pages[pid].disk_synced = false
	pt.pages[pid].offloaded_to_ram = false
	pt.pages[pid].phash = 0
	pt.pages[pid].seq_id = -1
	pt.pages[pid].tok_count = 0
	pt.pages[pid].last_access = pt.access_tick
	pt.pages[pid].access_count = 0
	pt.pages[pid].fence_epoch = 0
	pt.pages[pid].gdsf_base_l = pt.gdsf_clock
	pt.pages[pid].data = []u8{}
	pt.pages[pid].state = if pt.sealkv_enabled && is_sink {
		.fp16_sink
	} else if pt.sealkv_enabled {
		.fp16_tail
	} else {
		.nvfp4_sealed
	}
	if pt.vmm_pool.max_slabs > 0 {
		used_pages := pt.vram_used_count()
		want_slabs := (used_pages + 63) / 64
		if want_slabs > pt.vmm_pool.active_slabs {
			_ = pt.vmm_pool.reserve_slabs(want_slabs - pt.vmm_pool.active_slabs) or { pt.vmm_pool.active_slabs }
		}
	}
	return pid
}

pub fn (mut pt PageTable) pin_pages(pids []int) {
	for pid in pids {
		if pid >= 0 && pid < pt.pages.len && pt.pages[pid].state != .free_page {
			pt.pages[pid].ref_count++
		}
	}
}

fn (pt &PageTable) is_page_owned_by_active_seq(pid int) bool {
	for _, seq_pids in pt.seq_pages {
		for sp in seq_pids {
			if sp == pid {
				return true
			}
		}
	}
	return false
}

pub fn (mut pt PageTable) unpin_pages(pids []int) {
	for pid in pids {
		if pid < 0 || pid >= pt.pages.len {
			continue
		}
		if pt.pages[pid].ref_count > 0 {
			pt.pages[pid].ref_count--
		}
		if pt.pages[pid].ref_count == 0 && pt.pages[pid].state != .free_page
			&& !pt.is_page_owned_by_active_seq(pid) {
			pt.reset_page_to_free(pid)
		}
	}
}

pub fn (mut pt PageTable) attach_prefix_pages(seq_id int, pids []int, seq_len int) ! {
	if seq_len < 0 {
		return error('attach_prefix_pages seq_len must be >= 0, got ${seq_len}')
	}
	for pid in pids {
		if pid < 0 || pid >= pt.pages.len || pt.pages[pid].state == .free_page {
			return error('cannot attach invalid or free prefix page ${pid}')
		}
	}
	for pid in pids {
		pt.pages[pid].ref_count++
	}
	pt.seq_pages[seq_id] = pids.clone()
	pt.seq_lens[seq_id] = seq_len
	pt.seq_hashes[seq_id] = if pids.len > 0 { pt.pages[pids[pids.len - 1]].phash } else { u64(0) }
}

pub fn (mut pt PageTable) free_page(pid int) {
	if pid < 0 || pid >= pt.pages.len {
		return
	}
	if pt.pages[pid].ref_count > 0 {
		pt.pages[pid].ref_count--
	}
	if pt.pages[pid].ref_count == 0 && pt.pages[pid].state != .free_page {
		pt.reset_page_to_free(pid)
	}
}

fn (mut pt PageTable) reset_page_to_free(pid int) {
	if pid < 0 || pid >= pt.pages.len || pt.pages[pid].state == .free_page {
		return
	}
	pt.pages[pid].state = .free_page
	pt.pages[pid].tier = .vram
	pt.pages[pid].ref_count = 0
	pt.pages[pid].phash = 0
	pt.pages[pid].disk_synced = false
	pt.pages[pid].offloaded_to_ram = false
	pt.pages[pid].fp16_slot = -1
	pt.pages[pid].seq_id = -1
	pt.pages[pid].tok_count = 0
	pt.pages[pid].access_count = 0
	pt.pages[pid].fence_epoch = 0
	pt.pages[pid].gdsf_base_l = 0.0
	pt.pages[pid].data = []u8{}
	pt.page_bounds.delete(pid)
	pt.provenance.invalidate_page(pid)
	pt.free_list << pid
	if pt.vmm_pool.active_slabs > 0 {
		used_pages := pt.vram_used_count()
		want_slabs := (used_pages + 63) / 64
		if pt.vmm_pool.active_slabs > want_slabs {
			_ = pt.vmm_pool.release_slabs(pt.vmm_pool.active_slabs - want_slabs)
			_ = pt.vmm_pool.reclaim_to_budget(want_slabs + 2)
		}
	}
}

pub fn (mut pt PageTable) seal_page(pid int) bool {
	if pid < 0 || pid >= pt.pages.len {
		return false
	}
	if !pt.sealkv_enabled {
		return false
	}
	if pt.pages[pid].state == .fp16_tail {
		pt.pages[pid].state = .nvfp4_sealed
		return true
	}
	return false
}

pub fn (mut pt PageTable) unseal_page(pid int) bool {
	if pid < 0 || pid >= pt.pages.len {
		return false
	}
	if pt.pages[pid].state == .nvfp4_sealed {
		pt.pages[pid].state = .fp16_tail
		return true
	}
	return false
}

pub fn (mut pt PageTable) create_snapshot(page_ids []int, num_toks int, gdn_slot int) int {
	id := pt.next_snap_id
	pt.next_snap_id++
	mut snap_h := u64(0)
	for pid in page_ids {
		if pid >= 0 && pid < pt.pages.len {
			pt.pages[pid].ref_count++
			snap_h = pt.pages[pid].phash
		}
	}
	pt.snapshots[id] = Snapshot{
		id: id
		page_ids: page_ids.clone()
		num_toks: num_toks
		gdn_slot: gdn_slot
		phash: snap_h
	}
	return id
}

pub fn (mut pt PageTable) attach_snapshot(snap_id int) ![]int {
	snap := pt.snapshots[snap_id] or { return error('unknown snapshot ${snap_id}') }
	for pid in snap.page_ids {
		if pid >= 0 && pid < pt.pages.len {
			pt.pages[pid].ref_count++
		}
	}
	return snap.page_ids.clone()
}

pub fn (mut pt PageTable) fork_sequence(snap_id int, new_seq_id int) ![]int {
	snap := pt.snapshots[snap_id] or { return error('unknown snapshot ${snap_id}') }
	// Transactional pre-validation: verify all referenced pages before mutating any state.
	for pid in snap.page_ids {
		if pid < 0 || pid >= pt.pages.len || pt.pages[pid].state == .free_page {
			return error('snapshot ${snap_id} references invalid or free page ${pid}')
		}
	}
	if !pt.cow_snapshots && pt.free_list.len < snap.page_ids.len {
		return error('no free KV pages for non-CoW fork of snapshot ${snap_id} (need ${snap.page_ids.len}, have ${pt.free_list.len})')
	}
	mut out := []int{cap: snap.page_ids.len}
	if pt.cow_snapshots {
		for pid in snap.page_ids {
			pt.pages[pid].ref_count++
			out << pid
		}
	} else {
		for i, src_pid in snap.page_ids {
			new_pid := pt.alloc_page(i == 0) or {
				for allocated in out {
					pt.free_page(allocated)
				}
				return err
			}
			pt.pages[new_pid].state = pt.pages[src_pid].state
			pt.pages[new_pid].phash = pt.pages[src_pid].phash
			pt.pages[new_pid].tok_count = pt.pages[src_pid].tok_count
			pt.pages[new_pid].data = pt.pages[src_pid].data.clone()
			pt.pages[new_pid].seq_id = new_seq_id
			out << new_pid
		}
	}
	pt.seq_pages[new_seq_id] = out.clone()
	pt.seq_lens[new_seq_id] = snap.num_toks
	pt.seq_hashes[new_seq_id] = snap.phash
	return out
}

pub fn (mut pt PageTable) mark_disk_synced(pid int) {
	if pid >= 0 && pid < pt.pages.len {
		pt.pages[pid].disk_synced = true
	}
}

pub fn (mut pt PageTable) reclaim_disk_synced() ?int {
	if !pt.xpool_reclaim {
		return none
	}
	for mut p in pt.pages {
		if p.disk_synced && p.ref_count == 0 && p.state != .free_page {
			pid := p.page_id
			pt.reset_page_to_free(pid)
			return pid
		}
	}
	return none
}

pub fn (mut pt PageTable) extend_cow_tail(seq_pages []int, is_sink bool) ![]int {
	mut out := seq_pages.clone()
	if out.len > 0 {
		last := out[out.len - 1]
		if pt.pages[last].ref_count > 1 && pt.pages[last].tok_count < pt.page_size {
			// Copy-on-write split for shared partial tail page
			new_pid := pt.alloc_page(is_sink)!
			pt.pages[last].ref_count--
			pt.pages[new_pid].phash = pt.pages[last].phash
			pt.pages[new_pid].tok_count = pt.pages[last].tok_count
			pt.pages[new_pid].data = pt.pages[last].data.clone()
			out[out.len - 1] = new_pid
			return out
		}
	}
	out << pt.alloc_page(is_sink)!
	return out
}

pub fn (mut pt PageTable) release_snapshot(snap_id int) {
	snap := pt.snapshots[snap_id] or { return }
	for pid in snap.page_ids {
		if pid >= 0 && pid < pt.pages.len && pt.pages[pid].ref_count > 0 {
			pt.pages[pid].ref_count--
			if pt.pages[pid].ref_count == 0 {
				pt.reset_page_to_free(pid)
			}
		}
	}
	pt.snapshots.delete(snap_id)
}

pub fn (mut pt PageTable) free_sequence(seq_id int) {
	pids := pt.seq_pages[seq_id] or { return }
	for pid in pids {
		pt.free_page(pid)
	}
	pt.seq_pages.delete(seq_id)
	pt.seq_lens.delete(seq_id)
	pt.seq_hashes.delete(seq_id)
}

pub fn (mut pt PageTable) append_tokens_kv(seq_id int, tokens []u32) ![]int {
	if tokens.len == 0 {
		return pt.seq_pages[seq_id] or { []int{} }
	}
	mut pids := (pt.seq_pages[seq_id] or { []int{} }).clone()
	mut seq_len := pt.seq_lens[seq_id] or { 0 }
	mut h := pt.seq_hashes[seq_id] or { u64(0) }

	// Transactional pre-check: compute exact page allocations required before mutating state.
	mut cur_tail_free := 0
	mut need_cow := 0
	if pids.len > 0 {
		last := pids[pids.len - 1]
		rem := pt.page_size - pt.pages[last].tok_count
		if rem > 0 {
			cur_tail_free = rem
			if pt.pages[last].ref_count > 1 {
				need_cow = 1
			}
		}
	}
	extra_toks := if tokens.len > cur_tail_free { tokens.len - cur_tail_free } else { 0 }
	new_pages := if extra_toks > 0 { (extra_toks + pt.page_size - 1) / pt.page_size } else { 0 }
	total_allocs := need_cow + new_pages
	if total_allocs > pt.free_list.len {
		return error('no free KV pages (need ${total_allocs}, have ${pt.free_list.len})')
	}

	for tok in tokens {
		h = chain_token_hash(h, tok)
		need_new_page := pids.len == 0 || pt.pages[pids[pids.len - 1]].tok_count >= pt.page_size
		if need_new_page {
			is_sink := pids.len == 0
			pids = pt.extend_cow_tail(pids, is_sink)!
			tail_pid := pids[pids.len - 1]
			pt.pages[tail_pid].seq_id = seq_id
		} else {
			last := pids[pids.len - 1]
			if pt.pages[last].ref_count > 1 {
				// CoW split before mutating shared tail page
				new_pid := pt.alloc_page(pids.len == 1)!
				pt.pages[last].ref_count--
				pt.pages[new_pid].phash = pt.pages[last].phash
				pt.pages[new_pid].tok_count = pt.pages[last].tok_count
				pt.pages[new_pid].data = pt.pages[last].data.clone()
				pt.pages[new_pid].seq_id = seq_id
				pids[pids.len - 1] = new_pid
			}
		}
		tail_pid := pids[pids.len - 1]
		pt.access_tick++
		pt.pages[tail_pid].tok_count++
		pt.pages[tail_pid].phash = h
		pt.pages[tail_pid].last_access = pt.access_tick
		// Record deterministic 4-byte token footprint in CPU payload for XPool/DiskTier roundtrips
		pt.pages[tail_pid].data << u8(tok & 0xff)
		pt.pages[tail_pid].data << u8((tok >> 8) & 0xff)
		pt.pages[tail_pid].data << u8((tok >> 16) & 0xff)
		pt.pages[tail_pid].data << u8((tok >> 24) & 0xff)
		seq_len++
	}
	pt.apply_sealkv_window(pids)
	pt.seq_pages[seq_id] = pids.clone()
	pt.seq_lens[seq_id] = seq_len
	pt.seq_hashes[seq_id] = h
	pt.photon_hier.advance(tokens.len)
	if pt.host_kv_pool.resident_budget_pages > 0 {
		for pi, pid in pids {
			_, evicted := pt.host_kv_pool.touch_hot_slot(u64(seq_id), pi)
			if _ := evicted {
				if pid >= 0 && pid < pt.pages.len && pt.pages[pid].data.len > 0 {
					pt.host_kv_pool.put_page(u64(seq_id), pi, pt.pages[pid].data) or {}
				}
			}
		}
	}
	return pids
}

fn (mut pt PageTable) apply_sealkv_window(pids []int) {
	if !pt.sealkv_enabled || pids.len == 0 {
		return
	}
	tail_start := if pids.len > pt.sealkv_tail_pages { pids.len - pt.sealkv_tail_pages } else { 0 }
	for i, pid in pids {
		if pid < 0 || pid >= pt.pages.len {
			continue
		}
		if i == 0 {
			pt.pages[pid].state = .fp16_sink
		} else if i >= tail_start {
			pt.unseal_page(pid)
		} else if pt.pages[pid].tok_count >= pt.page_size {
			pt.seal_page(pid)
		}
	}
}

pub fn (mut pt PageTable) rewind(seq_id int, num_tokens int) !int {
	if num_tokens < 0 {
		return error('rewind num_tokens must be >= 0, got ${num_tokens}')
	}
	cur_len := pt.seq_lens[seq_id] or { return error('unknown sequence ${seq_id}') }
	if num_tokens > cur_len {
		return error('cannot rewind ${num_tokens} tokens from seq_len ${cur_len}')
	}
	if num_tokens == 0 {
		return cur_len
	}
	mut pids := (pt.seq_pages[seq_id] or { []int{} }).clone()
	new_len := cur_len - num_tokens
	new_num_pages := if new_len == 0 { 0 } else { (new_len + pt.page_size - 1) / pt.page_size }

	// Transactional CoW: allocate replacement tail page BEFORE freeing trailing pages.
	mut cow_new_pid := -1
	mut cow_tail_idx := -1
	if new_num_pages > 0 {
		tail_idx := new_num_pages - 1
		tail_pid := pids[tail_idx]
		if pt.pages[tail_pid].ref_count > 1 {
			cow_new_pid = pt.alloc_page(tail_idx == 0)!
			cow_tail_idx = tail_idx
		}
	}

	for pids.len > new_num_pages {
		drop_pid := pids.pop()
		pt.free_page(drop_pid)
	}
	if new_num_pages > 0 {
		tail_idx := new_num_pages - 1
		mut tail_pid := pids[tail_idx]
		rem := new_len % pt.page_size
		tail_toks := if rem == 0 { pt.page_size } else { rem }
		if cow_new_pid >= 0 && cow_tail_idx == tail_idx {
			pt.pages[tail_pid].ref_count--
			need_bytes := tail_toks * 4
			src_data := pt.pages[tail_pid].data
			pt.pages[cow_new_pid].data = if src_data.len >= need_bytes {
				src_data[..need_bytes].clone()
			} else {
				src_data.clone()
			}
			pt.pages[cow_new_pid].seq_id = seq_id
			pt.pages[cow_new_pid].phash = pt.pages[tail_pid].phash
			pids[tail_idx] = cow_new_pid
			tail_pid = cow_new_pid
		} else {
			need_bytes := tail_toks * 4
			if pt.pages[tail_pid].data.len > need_bytes {
				pt.pages[tail_pid].data = pt.pages[tail_pid].data[..need_bytes].clone()
			}
		}
		pt.pages[tail_pid].tok_count = tail_toks
		if tail_idx > 0 {
			pt.unseal_page(tail_pid)
		}
		pt.seq_hashes[seq_id] = pt.pages[tail_pid].phash
	} else {
		pt.seq_hashes[seq_id] = 0
	}
	pt.apply_sealkv_window(pids)
	pt.seq_pages[seq_id] = pids
	pt.seq_lens[seq_id] = new_len
	if seq_id >= 0 {
		pt.branch_wb.cancel_fence(u64(seq_id))
	}
	pt.photon_hier.rewind(num_tokens)
	return new_len
}

pub fn (pt &PageTable) find_cold_vram_page() ?int {
	mut best_pid := -1
	mut best_tick := u64(0xffffffffffffffff)
	for pass := 0; pass < 2; pass++ {
		for p in pt.pages {
			if p.state == .free_page || p.tier != .vram || p.ref_count != 1 {
				continue
			}
			if pt.is_page_pinned_sys(p.page_id) {
				continue
			}
			if pass == 0 && p.state != .nvfp4_sealed {
				continue
			}
			if pass == 1 && p.state == .fp16_sink {
				continue
			}
			if p.last_access < best_tick {
				best_tick = p.last_access
				best_pid = p.page_id
			}
		}
		if best_pid >= 0 {
			return best_pid
		}
	}
	return none
}

fn (mut pt PageTable) evict_ram_lru_if_needed(incoming_phash u64) {
	if pt.ram_tier_limit_pages <= 0 || pt.ram_pages.len < pt.ram_tier_limit_pages
		|| incoming_phash in pt.ram_pages {
		return
	}
	mut oldest_k := u64(0)
	mut oldest_tick := u64(0xffffffffffffffff)
	mut found := false
	for k, rp in pt.ram_pages {
		if rp.last_access < oldest_tick {
			oldest_tick = rp.last_access
			oldest_k = k
			found = true
		}
	}
	if found {
		if pt.disk_tier != unsafe { nil } {
			pt.demote_ram_to_disk(oldest_k) or {}
		}
		pt.ram_pages.delete(oldest_k)
		pt.host_kv_pool.remove_page(oldest_k, 0)
	}
}

pub fn (mut pt PageTable) demote_to_ram(phys_id int) !u64 {
	if phys_id < 0 || phys_id >= pt.pages.len || pt.pages[phys_id].state == .free_page {
		return error('cannot demote invalid or free page ${phys_id}')
	}
	mut p := pt.pages[phys_id]
	mut phash := p.phash
	if phash == 0 {
		pt.access_tick++
		phash = splitmix64((pt.access_tick << 32) | u64(u32(phys_id + 1)))
		if phash == 0 {
			phash = 1
		}
		pt.pages[phys_id].phash = phash
	}
	pt.access_tick++
	pt.evict_ram_lru_if_needed(phash)
	pt.ram_pages[phash] = ArchivedPage{
		phash: phash
		tier: .ram
		was_sink: p.state == .fp16_sink
		tok_count: p.tok_count
		last_access: pt.access_tick
		data: p.data.clone()
	}
	if (pt.host_kv_pool.max_host_bytes > 0 || pt.host_kv_pool.resident_budget_pages > 0) && p.data.len > 0 {
		pt.host_kv_pool.put_page(phash, 0, p.data) or {}
	}
	_ = pt.mark_page_offloaded_copy(phys_id, true)
	pt.evictions_to_ram++
	if pt.xpool_reclaim && pt.pages[phys_id].ref_count == 0 {
		pt.reset_page_to_free(phys_id)
	} else {
		pt.pages[phys_id].tier = .ram
		pt.pages[phys_id].data = []u8{}
	}
	return phash
}

pub fn (mut pt PageTable) promote_from_ram(phash u64) !int {
	mut was_sink := false
	mut tok_count := 0
	mut data := []u8{}
	mut found := false
	if rp := pt.ram_pages[phash] {
		was_sink = rp.was_sink
		tok_count = rp.tok_count
		data = rp.data.clone()
		found = true
	}
	if pt.host_kv_pool.has_page(phash, 0) {
		host_bytes := pt.host_kv_pool.get_page_tracked(phash, 0)!
		data = host_bytes.clone()
		if tok_count <= 0 {
			tok_count = if host_bytes.len / 4 <= pt.page_size {
				host_bytes.len / 4
			} else {
				pt.page_size
			}
		}
		found = true
	}
	if !found {
		return error('page ${phash} not in RAM tier')
	}
	pid := pt.alloc_page(was_sink)!
	pt.pages[pid].phash = phash
	pt.pages[pid].tok_count = tok_count
	pt.pages[pid].data = data
	pt.pages[pid].tier = .vram
	pt.pages[pid].disk_synced = false
	pt.ram_pages.delete(phash)
	pt.host_kv_pool.remove_page(phash, 0)
	pt.prefix_ram_hits++
	pt.restores++
	return pid
}

// restore_page_from_host restores an evicted page stored in HostKvStreamPool
// back into VRAM, updating hit/restore counters and hot-slot tracking.
pub fn (mut pt PageTable) restore_page_from_host(seq_id u64, page_idx int, is_sink bool) !int {
	data := pt.host_kv_pool.get_page_tracked(seq_id, page_idx)!
	pid := pt.alloc_page(is_sink)!
	tok_count := if data.len / 4 <= pt.page_size { data.len / 4 } else { pt.page_size }
	pt.pages[pid].phash = seq_id
	pt.pages[pid].tok_count = tok_count
	pt.pages[pid].data = data
	pt.pages[pid].tier = .vram
	pt.pages[pid].disk_synced = false
	_, _ = pt.host_kv_pool.touch_hot_slot(seq_id, page_idx)
	pt.prefix_ram_hits++
	pt.restores++
	return pid
}

// restore_page_from_host_h2d restores a pinned host RAM page to VRAM, issuing an
// async H2D copy when CUDA is enabled and dst_dev is non-nil, plus CPU buffer restore.
pub fn (mut pt PageTable) restore_page_from_host_h2d(seq_id u64, page_idx int, is_sink bool, dst_dev voidptr, stream cuda.Stream) !int {
	if cuda.is_cuda_enabled() && dst_dev != unsafe { nil } {
		nbytes := pt.host_kv_pool.get_page_h2d_async(seq_id, page_idx, dst_dev, stream)!
		pid := pt.alloc_page(is_sink)!
		tok_count := if nbytes / 4 <= pt.page_size { nbytes / 4 } else { pt.page_size }
		pt.pages[pid].phash = seq_id
		pt.pages[pid].tok_count = tok_count
		pt.pages[pid].tier = .vram
		pt.pages[pid].disk_synced = false
		_, _ = pt.host_kv_pool.touch_hot_slot(seq_id, page_idx)
		pt.prefix_ram_hits++
		pt.restores++
		return pid
	}
	return pt.restore_page_from_host(seq_id, page_idx, is_sink)
}

// restore_prefix_from_host restores an offloaded prefix page keyed by phash from
// HostKvStreamPool back into VRAM.
pub fn (mut pt PageTable) restore_prefix_from_host(phash u64, is_sink bool) !int {
	data := pt.host_kv_pool.get_page_tracked(phash, 0)!
	mut was_sink := is_sink
	mut tok_count := if data.len / 4 <= pt.page_size { data.len / 4 } else { pt.page_size }
	if rp := pt.ram_pages[phash] {
		was_sink = rp.was_sink || is_sink
		if rp.tok_count > 0 {
			tok_count = rp.tok_count
		}
		pt.ram_pages.delete(phash)
	}
	pid := pt.alloc_page(was_sink)!
	pt.pages[pid].phash = phash
	pt.pages[pid].tok_count = tok_count
	pt.pages[pid].data = data
	pt.pages[pid].tier = .vram
	pt.pages[pid].disk_synced = false
	pt.prefix_ram_hits++
	pt.restores++
	return pid
}

pub fn (pt &PageTable) host_kv_pool_stats() HostKvPoolStats {
	return pt.host_kv_pool.stats()
}

pub fn (mut pt PageTable) evict_lru_to_ram() !int {
	mut best_pid := -1
	mut best_tick := u64(0xffffffffffffffff)
	// First check unreferenced (ref_count == 0) pages that can be reclaimed to free_list immediately,
	// then fall back to sealed interior / tail pages with ref_count == 1 via find_cold_vram_page.
	for p in pt.pages {
		if p.state == .free_page || p.tier != .vram || p.ref_count != 0 {
			continue
		}
		if pt.is_page_pinned_sys(p.page_id) {
			continue
		}
		if p.last_access < best_tick {
			best_tick = p.last_access
			best_pid = p.page_id
		}
	}
	if best_pid < 0 {
		if cold := pt.find_cold_vram_page() {
			best_pid = cold
		}
	}
	if best_pid < 0 {
		return error('no evictable VRAM page available')
	}
	pt.demote_to_ram(best_pid)!
	return best_pid
}

// ---- PageTable Fence Retirement & Offload-Aware GDSF VRAM Eviction ----

pub fn (mut pt PageTable) tag_page_fence_epoch(pid int, fence_epoch u64) bool {
	if pid < 0 || pid >= pt.pages.len || pt.pages[pid].state == .free_page {
		return false
	}
	pt.pages[pid].fence_epoch = fence_epoch
	return true
}

pub fn (mut pt PageTable) advance_page_fence_epoch(completed_epoch u64) u64 {
	if completed_epoch > pt.completed_fence_epoch {
		pt.completed_fence_epoch = completed_epoch
	}
	return pt.completed_fence_epoch
}

pub fn (pt &PageTable) is_page_fence_retired(pid int) bool {
	if pid < 0 || pid >= pt.pages.len || pt.pages[pid].state == .free_page {
		return false
	}
	fe := pt.pages[pid].fence_epoch
	return fe == 0 || fe <= pt.completed_fence_epoch
}

pub fn (mut pt PageTable) mark_page_offloaded_copy(pid int, in_ram bool) bool {
	if pid < 0 || pid >= pt.pages.len || pt.pages[pid].state == .free_page {
		return false
	}
	pt.pages[pid].offloaded_to_ram = in_ram
	return true
}

// evict_vram_gdsf_to_ram selects the lowest GDSF-priority VRAM page whose async
// DMA/offload fence has retired, advances the monotonic GDSF clock L, and demotes
// the victim to host RAM.
pub fn (mut pt PageTable) evict_vram_gdsf_to_ram(cfg GdsfEvictConfig) !int {
	mut best_pid := -1
	mut best_h := f64(1e300)
	mut best_tick := u64(0xffffffffffffffff)
	for pass := 0; pass < 3; pass++ {
		for p in pt.pages {
			if p.state == .free_page || p.tier != .vram {
				continue
			}
			if pt.is_page_pinned_sys(p.page_id) {
				continue
			}
			if !pt.is_page_fence_retired(p.page_id) {
				continue
			}
			if pass == 0 {
				if p.ref_count != 0 {
					continue
				}
			} else if pass == 1 {
				if p.ref_count != 1 || p.state != .nvfp4_sealed {
					continue
				}
			} else {
				if p.ref_count != 1 || p.state == .fp16_sink {
					continue
				}
			}
			has_ram_copy := p.offloaded_to_ram || (p.phash != 0 && p.phash in pt.ram_pages)
			cost_p := if has_ram_copy {
				cfg.ram_reload_cost_ns
			} else if p.disk_synced {
				cfg.disk_reload_cost_ns
			} else {
				cfg.recompute_cost_ns
			}
			freq := u32(1) + p.access_count
			h_p := compute_gdsf_priority(p.gdsf_base_l, freq, cost_p, 1)
			if h_p < best_h || (h_p == best_h && p.last_access < best_tick) {
				best_h = h_p
				best_tick = p.last_access
				best_pid = p.page_id
			}
		}
		if best_pid >= 0 {
			break
		}
	}
	if best_pid < 0 {
		return error('no fence-retired evictable VRAM page available')
	}
	if best_h > pt.gdsf_clock {
		pt.gdsf_clock = best_h
	}
	pt.demote_to_ram(best_pid)!
	return best_pid
}

pub fn (mut pt PageTable) demote_to_disk(pid int) !u64 {
	return pt.demote_to_disk_with_payload(pid, []u8{})
}

pub fn (mut pt PageTable) demote_to_disk_with_payload(pid int, payload_override []u8) !u64 {
	if pt.disk_tier == unsafe { nil } {
		return error('no DiskTier attached to PageTable')
	}
	if pid < 0 || pid >= pt.pages.len || pt.pages[pid].state == .free_page {
		return error('cannot demote invalid or free page ${pid}')
	}
	mut p := pt.pages[pid]
	mut phash := p.phash
	if phash == 0 {
		pt.access_tick++
		phash = splitmix64((pt.access_tick << 32) | u64(u32(pid + 1)))
		if phash == 0 {
			phash = 1
		}
		pt.pages[pid].phash = phash
	}
	mut payload := []u8{}
	if payload_override.len > 0 {
		payload = payload_override.clone()
	} else if p.data.len > 0 {
		payload = p.data.clone()
	} else if rp := pt.ram_pages[phash] {
		if rp.data.len > 0 {
			payload = rp.data.clone()
		}
	} else if dp := pt.disk_pages[phash] {
		if dp.data.len > 0 {
			payload = dp.data.clone()
		}
	}
	if payload.len == 0 {
		return error('cannot demote page ${pid} (phash=${phash}) to disk without payload bytes')
	}
	mut dt := unsafe { pt.disk_tier }
	dt.put_page(phash, payload)!
	// Zero-redundancy: remove RAM copy once persisted to L3 disk tier
	pt.ram_pages.delete(phash)
	pt.host_kv_pool.remove_page(phash, 0)
	pt.disk_pages[phash] = ArchivedPage{
		phash: phash
		tier: .disk
		was_sink: p.state == .fp16_sink
		tok_count: p.tok_count
	}
	pt.pages[pid].disk_synced = true
	pt.pages[pid].tier = .disk
	pt.pages[pid].data = []u8{}
	pt.demotions_to_disk++
	if pt.xpool_reclaim && pt.pages[pid].ref_count == 0 {
		pt.reset_page_to_free(pid)
	}
	return phash
}

pub fn (mut pt PageTable) demote_ram_to_disk(phash u64) !u64 {
	if pt.disk_tier == unsafe { nil } {
		return error('no DiskTier attached to PageTable')
	}
	rp := pt.ram_pages[phash] or { return error('page ${phash} not in RAM tier') }
	mut dt := unsafe { pt.disk_tier }
	dt.put_page(phash, rp.data)!
	pt.ram_pages.delete(phash)
	pt.host_kv_pool.remove_page(phash, 0)
	pt.disk_pages[phash] = ArchivedPage{
		phash: phash
		tier: .disk
		was_sink: rp.was_sink
		tok_count: rp.tok_count
	}
	pt.demotions_to_disk++
	return phash
}

pub fn (mut pt PageTable) restore_page(phash u64, is_sink bool) !int {
	mut data := []u8{}
	mut tok_count := 0
	mut was_sink := is_sink
	mut from_disk := false
	if pt.host_kv_pool.has_page(phash, 0) {
		data = pt.host_kv_pool.get_page_tracked(phash, 0)!
		if rp := pt.ram_pages[phash] {
			tok_count = rp.tok_count
			was_sink = rp.was_sink || is_sink
			pt.ram_pages.delete(phash)
		} else {
			tok_count = if data.len / 4 <= pt.page_size { data.len / 4 } else { pt.page_size }
		}
		pt.host_kv_pool.remove_page(phash, 0)
		pt.prefix_ram_hits++
	} else if rp := pt.ram_pages[phash] {
		data = rp.data.clone()
		tok_count = rp.tok_count
		was_sink = rp.was_sink || is_sink
		pt.ram_pages.delete(phash)
		pt.prefix_ram_hits++
	} else {
		if pt.disk_tier == unsafe { nil } {
			return error('page ${phash} not in RAM and no DiskTier attached')
		}
		mut dt := unsafe { pt.disk_tier }
		data = dt.get_page(phash)!
		if dp := pt.disk_pages[phash] {
			tok_count = dp.tok_count
			was_sink = dp.was_sink || is_sink
		}
		from_disk = true
	}
	pid := pt.alloc_page(was_sink)!
	pt.pages[pid].phash = phash
	pt.pages[pid].tok_count = tok_count
	pt.pages[pid].data = data
	pt.pages[pid].tier = .vram
	pt.pages[pid].disk_synced = from_disk
	pt.restores++
	return pid
}

pub fn (pt &PageTable) vram_free_count() int {
	return pt.free_list.len
}

pub fn (pt &PageTable) vram_used_count() int {
	return pt.pages.len - pt.free_list.len
}

pub fn (pt &PageTable) ram_page_count() int {
	return pt.ram_pages.len
}

pub fn (pt &PageTable) is_retrieval_head(layer_idx int, head_idx int, num_heads int) bool {
	if !pt.duo_attn.enabled || num_heads <= 0 {
		return true
	}
	if pt.duo_attn.retrieval_head_ratio <= 0.0 {
		return false
	}
	if pt.duo_attn.retrieval_head_ratio >= 1.0 {
		return true
	}
	mut num_ret := int(f32(num_heads) * pt.duo_attn.retrieval_head_ratio)
	if num_ret < 1 {
		num_ret = 1
	}
	if num_ret >= num_heads {
		return true
	}
	rot := ((head_idx + layer_idx) % num_heads + num_heads) % num_heads
	return rot < num_ret
}

pub fn (pt &PageTable) effective_kv_budget(seq_len int) int {
	if seq_len <= 0 {
		return 0
	}
	mut budget := seq_len
	if pt.duo_attn.enabled {
		r := if pt.duo_attn.retrieval_head_ratio < 0.0 {
			f32(0.0)
		} else if pt.duo_attn.retrieval_head_ratio > 1.0 {
			f32(1.0)
		} else {
			pt.duo_attn.retrieval_head_ratio
		}
		stream_cap := pt.duo_attn.sink_tokens + pt.duo_attn.window_tokens
		stream_budget := if stream_cap < seq_len { stream_cap } else { seq_len }
		duo_budget := int(f32(seq_len) * r + f32(stream_budget) * (1.0 - r))
		if duo_budget < budget {
			budget = duo_budget
		}
	}
	if pt.snap_kv.enabled && seq_len > pt.snap_kv.obs_window {
		keep := if pt.snap_kv.keep_ratio < 0.0 {
			f32(0.0)
		} else if pt.snap_kv.keep_ratio > 1.0 {
			f32(1.0)
		} else {
			pt.snap_kv.keep_ratio
		}
		kept_prefix := int(f32(seq_len - pt.snap_kv.obs_window) * keep)
		snap_budget := pt.snap_kv.obs_window + if kept_prefix > 0 { kept_prefix } else { 0 }
		if snap_budget < budget {
			budget = snap_budget
		}
	}
	if budget < 1 {
		return 1
	}
	return budget
}

// ---- D7-06: Automatic Guest-Mode / 4K Side-Request Shield & Pinned Sys Stash ----

pub const guest_mode_side_request_max_tokens = 4096

pub struct GuestModeTriggerInput {
pub:
	prompt_tokens             int
	active_resident_tokens    int
	max_context_tokens        int
	side_request_max_tokens   int = guest_mode_side_request_max_tokens
	is_utility_route          bool
	has_explicit_guest_header bool
}

// should_run_as_guest automatically shields a resident long-context session from
// being thrashed by a short (<= 4K) side-request or utility call.
pub fn should_run_as_guest(inp GuestModeTriggerInput) bool {
	if inp.has_explicit_guest_header {
		return true
	}
	cap := if inp.side_request_max_tokens > 0 {
		inp.side_request_max_tokens
	} else {
		guest_mode_side_request_max_tokens
	}
	if inp.is_utility_route && inp.prompt_tokens <= cap {
		return true
	}
	if inp.prompt_tokens > 0 && inp.prompt_tokens <= cap && inp.active_resident_tokens > cap {
		return true
	}
	return false
}

pub struct PinnedSysEntry {
pub:
	key        string
	page_ids   []int
	tokens     []u32
	gdn_slot   int
	phash      u64
	pinned_at  u64
}

pub fn (pt &PageTable) is_page_pinned_sys(pid int) bool {
	return (pt.pinned_sys_pages[pid] or { 0 }) > 0
}

pub fn (mut pt PageTable) stash_pinned_sys(key string, page_ids []int, tokens []u32, gdn_slot int) !PinnedSysEntry {
	k := if key.trim_space().len > 0 { key.trim_space() } else { 'sys' }
	if page_ids.len == 0 {
		return error('stash_pinned_sys requires at least one page_id')
	}
	for pid in page_ids {
		if pid < 0 || pid >= pt.pages.len || pt.pages[pid].state == .free_page {
			return error('cannot pin invalid or free page ${pid} in sys stash')
		}
	}
	if k in pt.sys_stash {
		_ = pt.release_pinned_sys(k)
	}
	mut last_h := u64(0)
	for pid in page_ids {
		pt.pages[pid].ref_count++
		pt.pinned_sys_pages[pid] = (pt.pinned_sys_pages[pid] or { 0 }) + 1
		last_h = pt.pages[pid].phash
	}
	pt.access_tick++
	entry := PinnedSysEntry{
		key:       k
		page_ids:  page_ids.clone()
		tokens:    tokens.clone()
		gdn_slot:  gdn_slot
		phash:     last_h
		pinned_at: pt.access_tick
	}
	pt.sys_stash[k] = entry
	return entry
}

pub fn (pt &PageTable) get_pinned_sys(key string) ?PinnedSysEntry {
	k := if key.trim_space().len > 0 { key.trim_space() } else { 'sys' }
	return pt.sys_stash[k] or { return none }
}

pub fn (mut pt PageTable) release_pinned_sys(key string) bool {
	k := if key.trim_space().len > 0 { key.trim_space() } else { 'sys' }
	entry := pt.sys_stash[k] or { return false }
	for pid in entry.page_ids {
		cur := pt.pinned_sys_pages[pid] or { 0 }
		if cur <= 1 {
			pt.pinned_sys_pages.delete(pid)
		} else {
			pt.pinned_sys_pages[pid] = cur - 1
		}
		pt.free_page(pid)
	}
	pt.sys_stash.delete(k)
	return true
}

pub fn (pt &PageTable) pinned_sys_count() int {
	return pt.sys_stash.len
}

// ---- D7-08: Value-per-Byte Prefix Eviction + user_branch Sparing + OS RAM-Floor Guard ----

pub struct PrefixEvictPolicy {
pub mut:
	bytes_per_page          u64 = 262144 // 256 KiB default KV page footprint
	break_even_min_tokens   int = 64
	spare_user_branch_depth int = 1      // shallowest root depth spared on pass 0
	os_ram_floor_bytes      u64 = 1024 * 1024 * 1024 // 1 GiB OS RAM floor
}

pub fn compute_prefix_value_per_byte(hit_count u32, tok_count int, byte_size u64, depth int, is_user_branch bool) f64 {
	if byte_size == 0 || tok_count <= 0 {
		return 0.0
	}
	mut weight := f64(1 + hit_count) * f64(tok_count)
	if is_user_branch {
		weight *= 4.0
	}
	if depth <= 1 {
		weight *= 2.0
	} else {
		weight /= f64(depth)
	}
	return weight / f64(byte_size)
}

pub fn (pt &PageTable) check_break_even_prefix(matched_tokens int, page_bytes u64, policy PrefixEvictPolicy) bool {
	min_toks := if policy.break_even_min_tokens > 0 { policy.break_even_min_tokens } else { 1 }
	return matched_tokens >= min_toks && page_bytes > 0
}

pub fn (mut pt PageTable) mark_user_branch_pages(pids []int, is_user_branch bool) {
	for pid in pids {
		if is_user_branch {
			pt.user_branch_pages[pid] = true
		} else {
			pt.user_branch_pages.delete(pid)
		}
	}
}

pub fn (pt &PageTable) is_user_branch_page(pid int) bool {
	return pt.user_branch_pages[pid] or { false }
}

// enforce_os_ram_floor evicts RAM-tier pages by lowest value-per-byte when available
// host OS RAM falls below floor_bytes, sparing sink pages until no non-sink pages remain.
pub fn (mut pt PageTable) enforce_os_ram_floor(avail_os_ram_bytes u64, floor_bytes u64) int {
	if floor_bytes == 0 || avail_os_ram_bytes >= floor_bytes || pt.ram_pages.len == 0 {
		return 0
	}
	mut deficit := floor_bytes - avail_os_ram_bytes
	mut evicted := 0
	for deficit > 0 && pt.ram_pages.len > 0 {
		mut best_k := u64(0)
		mut best_val := f64(1e300)
		mut best_tick := u64(0xffffffffffffffff)
		mut found := false
		for pass := 0; pass < 2; pass++ {
			for k, rp in pt.ram_pages {
				if pass == 0 && rp.was_sink {
					continue
				}
				sz := if rp.data.len > 0 { u64(rp.data.len) } else { u64(1) }
				toks := if rp.tok_count > 0 { rp.tok_count } else { pt.page_size }
				vpb := compute_prefix_value_per_byte(0, toks, sz, if rp.was_sink { 1 } else { 2 }, rp.was_sink)
				if vpb < best_val || (vpb == best_val && rp.last_access < best_tick) {
					best_val = vpb
					best_tick = rp.last_access
					best_k = k
					found = true
				}
			}
			if found {
				break
			}
		}
		if !found {
			break
		}
		rp := pt.ram_pages[best_k] or { break }
		sz := u64(rp.data.len)
		if pt.disk_tier != unsafe { nil } {
			pt.demote_ram_to_disk(best_k) or {
				pt.ram_pages.delete(best_k)
				u64(0)
			}
		} else {
			pt.ram_pages.delete(best_k)
		}
		pt.ram_bytes_used = if pt.ram_bytes_used >= sz { pt.ram_bytes_used - sz } else { 0 }
		evicted++
		reclaimed := if sz > 0 { sz } else { u64(1) }
		deficit = if deficit <= reclaimed { 0 } else { deficit - reclaimed }
	}
	return evicted
}

fn (rt &RadixTree) node_depth(node_idx int) int {
	mut d := 0
	mut cur := node_idx
	mut guard := 0
	for cur > 0 && cur < rt.nodes.len && guard < rt.nodes.len {
		d++
		cur = rt.nodes[cur].parent
		guard++
	}
	return d
}

// evict_value_per_byte evicts leaf pages from RadixTree by lowest value-per-byte,
// sparing user_branch nodes and shallowest roots (depth <= spare_user_branch_depth)
// on pass 0 before falling back to pass 1 if additional pages are strictly required.
pub fn (mut rt RadixTree) evict_value_per_byte(need_pages int, policy PrefixEvictPolicy, user_branch_nodes map[int]bool) []int {
	if need_pages <= 0 || rt.total_pages <= 0 {
		return []int{}
	}
	bytes_per_page := if policy.bytes_per_page > 0 { policy.bytes_per_page } else { u64(262144) }
	spare_depth := if policy.spare_user_branch_depth >= 0 { policy.spare_user_branch_depth } else { 1 }
	mut evicted := []int{cap: need_pages}
	for evicted.len < need_pages {
		mut best_idx := -1
		mut best_vpb := f64(1e300)
		mut best_tick := u64(0xffffffffffffffff)
		for pass := 0; pass < 2; pass++ {
			for i := 1; i < rt.nodes.len; i++ {
				n := rt.nodes[i]
				if !n.alive || n.page_id < 0 || n.children.len > 0 || n.ref_count > 0 {
					continue
				}
				depth := rt.node_depth(i)
				is_ub := user_branch_nodes[i] or { false }
				if pass == 0 && (is_ub || depth <= spare_depth) {
					continue
				}
				toks := if n.tokens.len > 0 { n.tokens.len } else { 1 }
				vpb := compute_prefix_value_per_byte(n.access_count, toks, bytes_per_page, depth, is_ub)
				if vpb < best_vpb || (vpb == best_vpb && n.last_access < best_tick) {
					best_vpb = vpb
					best_tick = n.last_access
					best_idx = i
				}
			}
			if best_idx >= 0 {
				break
			}
		}
		if best_idx < 0 {
			break
		}
		pid := rt.nodes[best_idx].page_id
		parent_idx := rt.nodes[best_idx].parent
		h := rt.nodes[best_idx].block_hash
		if parent_idx >= 0 && parent_idx < rt.nodes.len {
			rt.nodes[parent_idx].children.delete(h)
		}
		rt.nodes[best_idx].alive = false
		rt.nodes[best_idx].chained_hash = 0
		rt.nodes[best_idx].page_id = -1
		rt.nodes[best_idx].offloaded_phash = 0
		rt.nodes[best_idx].tokens = []u32{}
		rt.nodes[best_idx].gdn_checkpoint_id = -1
		rt.nodes[best_idx].photon_coarse_len = 0
		rt.nodes[best_idx].access_count = 0
		rt.nodes[best_idx].reuse_hits = 0
		rt.nodes[best_idx].disk_persisted = false
		rt.free_nodes << best_idx
		if rt.total_pages > 0 {
			rt.total_pages--
		}
		evicted << pid
	}
	return evicted
}

// ---- D7-10: Double-Buffered PCIe 22.5 MiB Prefix Ring, Scatter-Gather, Branch Write-Behind & PageStamp ----

pub const prefix_ring_slot_bytes = u64(225 * 1024 * 1024 / 10) // 22.5 MiB per double-buffer slot

pub struct PageStamp {
pub:
	page    int
	cookie  u64
	version u64
}

pub struct PageProvenanceTable {
pub mut:
	next_cookie u64 = 1
	stamps      map[int]PageStamp
}

pub fn new_page_provenance_table() PageProvenanceTable {
	return PageProvenanceTable{
		next_cookie: 1
		stamps:      map[int]PageStamp{}
	}
}

pub fn (mut t PageProvenanceTable) issue_stamp(page_id int) PageStamp {
	prev := t.stamps[page_id] or { PageStamp{ page: page_id } }
	t.next_cookie++
	st := PageStamp{
		page:    page_id
		cookie:  t.next_cookie
		version: prev.version + 1
	}
	t.stamps[page_id] = st
	return st
}

pub fn (t &PageProvenanceTable) verify_stamp(st PageStamp) bool {
	cur := t.stamps[st.page] or { return false }
	return cur.cookie == st.cookie && cur.version == st.version && cur.cookie != 0
}

pub fn (mut t PageProvenanceTable) invalidate_page(page_id int) {
	if prev := t.stamps[page_id] {
		t.stamps[page_id] = PageStamp{
			page:    page_id
			cookie:  0
			version: prev.version + 1
		}
	}
}

// 128-bit domain-separated prefix digest (two independent 64-bit mixing lanes).
pub fn prefix_ring_digest128(tokens []u32, salt u64) (u64, u64) {
	mut h0 := u64(0x6a09e667f3bcc908) ^ salt
	mut h1 := u64(0xbb67ae8584caa73b) ^ (salt * 0x9e3779b97f4a7c15)
	for tok in tokens {
		h0 = splitmix64(h0 ^ u64(tok) ^ 0x517cc1b727220a95)
		h1 = splitmix64(h1 ^ (u64(tok) * 0xbf58476d1ce4e5b9) ^ h0)
	}
	return h0, h1
}

pub struct AllLayerScatterDesc {
pub:
	layer_idx   int
	offset_in_ring u64
	length      u64
	is_ssm      bool
}

pub struct PrefixRingSlot {
pub mut:
	slot_id     int
	digest_hi   u64
	digest_lo   u64
	used_bytes  u64
	in_flight   bool
	descriptors []AllLayerScatterDesc
	buf         []u8
}

// Double-buffered 22.5 MiB PCIe multi-layer pack/unpack prefix ring (slots A=0, B=1).
pub struct DoubleBufferedPrefixRing {
pub:
	slot_cap_bytes u64 = prefix_ring_slot_bytes
pub mut:
	slots       [2]PrefixRingSlot
	active_slot int
	packs       u64
	unpacks     u64
}

pub fn new_double_buffered_prefix_ring(slot_cap_bytes u64) DoubleBufferedPrefixRing {
	cap_b := if slot_cap_bytes > 0 { slot_cap_bytes } else { prefix_ring_slot_bytes }
	return DoubleBufferedPrefixRing{
		slot_cap_bytes: cap_b
		slots:          [
			PrefixRingSlot{
				slot_id: 0
				descriptors: []AllLayerScatterDesc{}
				buf: []u8{}
			},
			PrefixRingSlot{
				slot_id: 1
				descriptors: []AllLayerScatterDesc{}
				buf: []u8{}
			},
		]!
	}
}

// Single-launch all-layer KV + SSM gather into the active double-buffer ring slot.
pub fn (mut r DoubleBufferedPrefixRing) pack_all_layers(tokens []u32, salt u64, kv_layers [][]u8, ssm_layers [][]u8) !(int, u64, u64) {
	mut total := u64(0)
	for b in kv_layers {
		total += u64(b.len)
	}
	for b in ssm_layers {
		total += u64(b.len)
	}
	if total > r.slot_cap_bytes {
		return error('all-layer pack (${total} B) exceeds prefix ring slot capacity (${r.slot_cap_bytes} B)')
	}
	sid := r.active_slot
	dhi, dlo := prefix_ring_digest128(tokens, salt)
	mut descs := []AllLayerScatterDesc{cap: kv_layers.len + ssm_layers.len}
	mut packed := []u8{len: int(total)}
	mut off := u64(0)
	for i, b in kv_layers {
		for k := 0; k < b.len; k++ {
			packed[int(off) + k] = b[k]
		}
		descs << AllLayerScatterDesc{
			layer_idx:      i
			offset_in_ring: off
			length:         u64(b.len)
			is_ssm:         false
		}
		off += u64(b.len)
	}
	for i, b in ssm_layers {
		for k := 0; k < b.len; k++ {
			packed[int(off) + k] = b[k]
		}
		descs << AllLayerScatterDesc{
			layer_idx:      i
			offset_in_ring: off
			length:         u64(b.len)
			is_ssm:         true
		}
		off += u64(b.len)
	}
	r.slots[sid] = PrefixRingSlot{
		slot_id:     sid
		digest_hi:   dhi
		digest_lo:   dlo
		used_bytes:  total
		in_flight:   true
		descriptors: descs
		buf:         packed
	}
	r.active_slot = 1 - sid
	r.packs++
	return sid, dhi, dlo
}

pub fn (mut r DoubleBufferedPrefixRing) unpack_all_layers(slot_id int, expected_hi u64, expected_lo u64) !([][]u8, [][]u8) {
	if slot_id < 0 || slot_id > 1 {
		return error('invalid prefix ring slot_id: ${slot_id}')
	}
	sl := r.slots[slot_id]
	if sl.digest_hi != expected_hi || sl.digest_lo != expected_lo {
		return error('prefix ring digest mismatch on slot ${slot_id}')
	}
	mut kv_out := [][]u8{}
	mut ssm_out := [][]u8{}
	for d in sl.descriptors {
		start := int(d.offset_in_ring)
		end := start + int(d.length)
		if end > sl.buf.len {
			return error('corrupt ring descriptor bounds: ${end} > ${sl.buf.len}')
		}
		chunk := sl.buf[start..end].clone()
		if d.is_ssm {
			ssm_out << chunk
		} else {
			kv_out << chunk
		}
	}
	r.slots[slot_id].in_flight = false
	r.unpacks++
	return kv_out, ssm_out
}

pub struct BranchWriteTask {
pub:
	task_id   u64
	fence_id  u64
	branch_id u64
	stamp     PageStamp
	payload   []u8
}

// Branch-point write-behind queue with fence cancellation so superseded branches never write stale pages.
pub struct BranchWriteBehindQueue {
pub mut:
	next_task_id    u64 = 1
	pending         []BranchWriteTask
	cancelled_fence map[u64]bool
	committed_count u64
	cancelled_count u64
}

pub fn new_branch_write_behind_queue() BranchWriteBehindQueue {
	return BranchWriteBehindQueue{
		pending:         []BranchWriteTask{}
		cancelled_fence: map[u64]bool{}
	}
}

pub fn (mut q BranchWriteBehindQueue) enqueue(fence_id u64, branch_id u64, stamp PageStamp, payload []u8) u64 {
	tid := q.next_task_id
	q.next_task_id++
	q.pending << BranchWriteTask{
		task_id:   tid
		fence_id:  fence_id
		branch_id: branch_id
		stamp:     stamp
		payload:   payload.clone()
	}
	return tid
}

pub fn (mut q BranchWriteBehindQueue) cancel_fence(fence_id u64) {
	q.cancelled_fence[fence_id] = true
}

pub fn (mut q BranchWriteBehindQueue) drain_valid(prov &PageProvenanceTable) []BranchWriteTask {
	mut ready := []BranchWriteTask{}
	for t in q.pending {
		if q.cancelled_fence[t.fence_id] or { false } {
			q.cancelled_count++
			continue
		}
		if !prov.verify_stamp(t.stamp) {
			q.cancelled_count++
			continue
		}
		ready << t
		q.committed_count++
	}
	q.pending.clear()
	return ready
}
