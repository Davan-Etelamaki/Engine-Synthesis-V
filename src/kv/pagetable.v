module kv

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
	id       int
	page_ids []int
	num_toks int
	gdn_slot int
	seq_id   int = -1
	phash    u64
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
	kv_codec              KvCodec = .nvfp4
	vmm_num_kv_layers     int     = 12
	vmm_num_kv_heads      int     = 4
	vmm_head_dim          int     = 256
	dual_stream_dma       bool    = true
	kva_split_layer       int     = -1
	prefill_head_alias    bool
	duo_attn              DuoAttnConfig
	snap_kv               SnapKvConfig
	pyramid_kv            PyramidKvConfig
	asym_cache            AsymCacheConfig
	metastability         MetastabilityGuard
	photon_hier           PhotonHierarchy
	host_kv_pool          HostKvStreamPool
	host_chats_pool       HostChatsPool
	vmm_pool              ElasticVmmPool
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
	on_free_page          fn (pid int)      = unsafe { nil }
	access_tick           u64
	evictions_to_ram      u64
	demotions_to_disk     u64
	restores              u64
	sys_stash             map[string]PinnedSysEntry
	pinned_sys_pages      map[int]int
	user_branch_pages     map[int]bool
	provenance            PageProvenanceTable
	prefix_ring           DoubleBufferedPrefixRing
	branch_wb             BranchWriteBehindQueue
	mixed_prec_policy     MixedPrecisionKvPolicy
	typed_history         TypedKvHistory
	recurrent_tape        UnifiedRecurrentTape
	response_cache        ResponseCache
	gdsf_clock            f64
	completed_fence_epoch u64
	disk_synced_queue     []int
	disk_synced_head      int
	host_kv_owners        map[u64]HostKvOwnerLoc
	pending_ram_demotions []u64
}

fn compute_vmm_pool_bytes(codec KvCodec, num_pages int, page_size int, kv_layers int, kv_heads int, head_dim int) u64 {
	if num_pages <= 0 || page_size <= 0 {
		return 0
	}
	bpt := kv_codec_bytes_per_token(codec, kv_layers, kv_heads, head_dim)
	bpt_u64 := u64(math.ceil(bpt))
	return u64(num_pages) * u64(page_size) * bpt_u64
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
	return PageTable{
		page_size:         eff_ps
		kv_codec:          .nvfp4
		photon_hier:       new_photon_hierarchy(PhotonConfig{})
		host_kv_pool:      new_host_kv_stream_pool(0, 0)
		host_chats_pool:   new_host_chats_pool(0)
		vmm_pool:          new_elastic_vmm_pool(vmm_bytes)
		page_bounds:       map[int]QuestPageBounds{}
		pages:             pages
		free_list:         free_list
		snapshots:         map[int]Snapshot{}
		sealkv_enabled:    sealkv_enabled
		xpool_reclaim:     xpool_reclaim
		seq_pages:         map[int][]int{}
		seq_lens:          map[int]int{}
		seq_hashes:        map[int]u64{}
		ram_pages:         map[u64]ArchivedPage{}
		ram_lru_prev:      map[u64]u64{}
		ram_lru_next:      map[u64]u64{}
		disk_pages:        map[u64]ArchivedPage{}
		sys_stash:         map[string]PinnedSysEntry{}
		pinned_sys_pages:  map[int]int{}
		user_branch_pages: map[int]bool{}
		provenance:        new_page_provenance_table()
		prefix_ring:       new_double_buffered_prefix_ring(prefix_ring_slot_bytes)
		branch_wb:         new_branch_write_behind_queue()
		mixed_prec_policy: new_mixed_precision_kv_policy(48, .nvfp4, [0, 47])
		typed_history:     new_typed_kv_history()
		recurrent_tape:    new_unified_recurrent_tape(128)
		response_cache:    new_response_cache(256)
		host_kv_owners:    map[u64]HostKvOwnerLoc{}
	}
}

pub fn (mut pt PageTable) set_kv_codec(raw string) {
	pt.kv_codec = parse_kv_codec_strict(raw) or { panic(err.msg()) }
}

pub fn (pt &PageTable) bytes_per_token(num_kv_layers int, num_kv_heads int, head_dim int) f64 {
	return kv_codec_bytes_per_token(pt.kv_codec, num_kv_layers, num_kv_heads, head_dim)
}

pub fn (mut pt PageTable) configure_host_kv(resident_tokens int, sysmem_kv_mb int) {
	ps := if pt.page_size > 0 { pt.page_size } else { 256 }
	res_pages := if resident_tokens > 0 { (resident_tokens + ps - 1) / ps } else { 0 }
	new_pool := new_host_kv_stream_pool(res_pages, sysmem_kv_mb)
	pt.host_kv_pool.free_all()
	pt.host_kv_pool = new_pool
	if sysmem_kv_mb > 0 {
		pt.max_ram_bytes = u64(sysmem_kv_mb) * 1024 * 1024
	}
}

pub fn (mut pt PageTable) configure_host_chats(sysmem_recurrent_mb int) {
	pt.host_chats_pool = new_host_chats_pool(sysmem_recurrent_mb)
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
	pt.vmm_pool.close()
}

// clear_ram_and_host_kv clears all RAM-archived prefix pages, LRU links,
// pending demotions, owner mappings, and HostKvStreamPool entries/trackers.
// Returns the number of RAM archive entries that were cleared.
pub fn (mut pt PageTable) clear_ram_and_host_kv() int {
	ram_cnt := pt.ram_pages.len
	pt.ram_pages.clear()
	pt.ram_lru_prev.clear()
	pt.ram_lru_next.clear()
	pt.ram_lru_head = 0
	pt.ram_lru_tail = 0
	pt.ram_lru_len = 0
	pt.ram_bytes_used = 0
	pt.pending_ram_demotions.clear()
	pt.host_kv_owners = map[u64]HostKvOwnerLoc{}
	pt.host_kv_pool.free_all()
	pt.host_kv_pool.hot_tracker = new_hot_slot_tracker(pt.host_kv_pool.resident_budget_pages)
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

fn (mut pt PageTable) ram_lru_remove(phash u64) {
	if phash == 0 {
		return
	}
	in_list := phash == pt.ram_lru_head || phash == pt.ram_lru_tail || phash in pt.ram_lru_prev
		|| phash in pt.ram_lru_next
	if !in_list {
		return
	}
	prev := pt.ram_lru_prev[phash] or { u64(0) }
	next := pt.ram_lru_next[phash] or { u64(0) }
	if prev != 0 {
		if next != 0 {
			pt.ram_lru_next[prev] = next
		} else {
			pt.ram_lru_next.delete(prev)
		}
	} else if pt.ram_lru_head == phash {
		pt.ram_lru_head = next
	}
	if next != 0 {
		if prev != 0 {
			pt.ram_lru_prev[next] = prev
		} else {
			pt.ram_lru_prev.delete(next)
		}
	} else if pt.ram_lru_tail == phash {
		pt.ram_lru_tail = prev
	}
	pt.ram_lru_prev.delete(phash)
	pt.ram_lru_next.delete(phash)
	if pt.ram_lru_len > 0 {
		pt.ram_lru_len--
	}
}

fn (mut pt PageTable) ram_lru_touch(phash u64) {
	if phash == 0 {
		return
	}
	if pt.ram_lru_tail == phash && pt.ram_lru_len > 0 {
		return
	}
	pt.ram_lru_remove(phash)
	if pt.ram_lru_tail == 0 {
		pt.ram_lru_head = phash
		pt.ram_lru_tail = phash
	} else {
		pt.ram_lru_next[pt.ram_lru_tail] = phash
		pt.ram_lru_prev[phash] = pt.ram_lru_tail
		pt.ram_lru_tail = phash
	}
	pt.ram_lru_len++
}

fn (mut pt PageTable) ram_lru_pop_head() u64 {
	h := pt.ram_lru_head
	if h == 0 {
		return 0
	}
	pt.ram_lru_remove(h)
	return h
}

fn (mut pt PageTable) ram_insert_page(phash u64, ap ArchivedPage) {
	if old_rp := pt.ram_pages[phash] {
		old_sz := u64(if old_rp.byte_len > 0 { old_rp.byte_len } else { old_rp.data.len })
		pt.ram_bytes_used = if pt.ram_bytes_used >= old_sz { pt.ram_bytes_used - old_sz } else { 0 }
	}
	new_sz := u64(if ap.byte_len > 0 { ap.byte_len } else { ap.data.len })
	pt.ram_pages[phash] = ap
	pt.ram_bytes_used += new_sz
}

fn (mut pt PageTable) ram_delete_page(phash u64) {
	if old_rp := pt.ram_pages[phash] {
		old_sz := u64(if old_rp.byte_len > 0 { old_rp.byte_len } else { old_rp.data.len })
		pt.ram_bytes_used = if pt.ram_bytes_used >= old_sz { pt.ram_bytes_used - old_sz } else { 0 }
		pt.ram_pages.delete(phash)
	}
	pt.ram_lru_remove(phash)
}

fn (pt &PageTable) ram_lru_contains(phash u64) bool {
	if phash == 0 {
		return false
	}
	return phash == pt.ram_lru_head || phash == pt.ram_lru_tail || phash in pt.ram_lru_prev
		|| phash in pt.ram_lru_next
}

pub fn (mut pt PageTable) drain_pending_ram_demotions(max_items int) int {
	if pt.pending_ram_demotions.len == 0 {
		return 0
	}
	lim := if max_items <= 0 || max_items > pt.pending_ram_demotions.len {
		pt.pending_ram_demotions.len
	} else {
		max_items
	}
	mut drained := 0
	for drained < lim {
		old_h := pt.pending_ram_demotions[drained]
		drained++
		if old_h == 0 || old_h !in pt.ram_pages || pt.ram_lru_contains(old_h) {
			continue
		}
		if pt.disk_tier != unsafe { nil } {
			pt.demote_ram_to_disk(old_h) or {
				eprintln('[pagetable] demote_ram_to_disk failed for page ${old_h}: ${err}; retaining in RAM')
				pt.ram_lru_touch(old_h)
				u64(0)
			}
		} else {
			pt.ram_delete_page(old_h)
			pt.host_kv_pool.remove_page(old_h, 0)
		}
	}
	if drained >= pt.pending_ram_demotions.len {
		pt.pending_ram_demotions.clear()
	} else {
		pt.pending_ram_demotions = pt.pending_ram_demotions[drained..].clone()
	}
	return drained
}

fn (pt &PageTable) pending_ram_demotion_bytes() u64 {
	mut total := u64(0)
	for h in pt.pending_ram_demotions {
		if h == 0 || pt.ram_lru_contains(h) {
			continue
		}
		if rp := pt.ram_pages[h] {
			total += u64(if rp.byte_len > 0 { rp.byte_len } else { rp.data.len })
		}
	}
	return total
}

fn (mut pt PageTable) store_offloaded_prefix_page_inner(phash u64, data []u8, defer_disk_demote bool) ! {
	if phash == 0 {
		return error('store_offloaded_prefix_page requires non-zero phash')
	}
	pt.access_tick++
	mut stored_in_pool := false
	if (pt.host_kv_pool.max_host_bytes > 0 || pt.host_kv_pool.resident_budget_pages > 0)
		&& data.len > 0 {
		mut put_ok := true
		pt.host_kv_pool.put_page(phash, 0, data) or {
			if ev_seq, ev_pi := pt.host_kv_pool.evict_lowest_gdsf() {
				if ev_pi == 0 && ev_seq in pt.ram_pages {
					pt.ram_delete_page(ev_seq)
				}
				pt.host_kv_pool.put_page(phash, 0, data) or { put_ok = false }
			} else {
				put_ok = false
			}
		}
		if put_ok {
			pt.host_kv_pool.set_page_phash(phash, 0, phash)
		}
		stored_in_pool = put_ok
	}
	pt.ram_insert_page(phash, ArchivedPage{
		phash:       phash
		tier:        .ram
		data:        if stored_in_pool { []u8{} } else { data.clone() }
		byte_len:    data.len
		tok_count:   pt.page_size
		last_access: pt.access_tick
	})
	pt.ram_lru_touch(phash)
	mut pending_bytes := if defer_disk_demote && pt.pending_ram_demotions.len > 0 {
		pt.pending_ram_demotion_bytes()
	} else {
		u64(0)
	}
	for pt.max_ram_bytes > 0 && pt.ram_bytes_used > pending_bytes
		&& pt.ram_bytes_used - pending_bytes > pt.max_ram_bytes && pt.ram_lru_len > 1 {
		old_h := pt.ram_lru_pop_head()
		if old_h == 0 {
			break
		}
		if old_h == phash || old_h !in pt.ram_pages {
			continue
		}
		if pt.disk_tier != unsafe { nil } {
			if defer_disk_demote {
				if rp := pt.ram_pages[old_h] {
					pending_bytes += u64(if rp.byte_len > 0 { rp.byte_len } else { rp.data.len })
				}
				pt.pending_ram_demotions << old_h
			} else {
				pt.demote_ram_to_disk(old_h) or {
					eprintln('[pagetable] demote_ram_to_disk failed for page ${old_h}: ${err}; retaining in RAM')
					pt.ram_lru_touch(old_h)
					break
				}
			}
		} else {
			pt.ram_delete_page(old_h)
			pt.host_kv_pool.remove_page(old_h, 0)
		}
	}
}

pub fn (mut pt PageTable) store_offloaded_prefix_page(phash u64, data []u8) ! {
	pt.store_offloaded_prefix_page_inner(phash, data, false)!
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
		pt.access_tick++
		if phash in pt.ram_pages {
			pt.ram_pages[phash].last_access = pt.access_tick
		}
		pt.ram_lru_touch(phash)
		pt.prefix_ram_hits++
		pt.restores++
		return bytes, false
	}
	if rp := pt.ram_pages[phash] {
		mut bytes := []u8{}
		if rp.data.len == 0 && rp.byte_len > 0 {
			bytes = pt.host_kv_pool.get_page_tracked(phash, 0) or {
				pt.ram_delete_page(phash)
				[]u8{}
			}
		} else {
			bytes = rp.data.clone()
		}
		if bytes.len > 0 {
			pt.access_tick++
			pt.ram_pages[phash].last_access = pt.access_tick
			pt.ram_lru_touch(phash)
			pt.prefix_ram_hits++
			pt.restores++
			return bytes, false
		}
		pt.ram_delete_page(phash)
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
			if from_disk {
				pt.restores++
				pt.store_offloaded_prefix_page(phash, bytes) or {}
				return results, 0, 1
			}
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
				pt.ram_lru_touch(phash)
				results[i] = bytes
				pt.prefix_ram_hits++
				pt.restores++
				ram_hits++
				continue
			}
		}
		if rp := pt.ram_pages[phash] {
			bytes := if rp.data.len == 0 && rp.byte_len > 0 {
				pt.host_kv_pool.get_page_tracked(phash, 0) or { []u8{} }
			} else {
				rp.data.clone()
			}
			if bytes.len > 0 {
				pt.access_tick++
				pt.ram_pages[phash].last_access = pt.access_tick
				pt.ram_lru_touch(phash)
				results[i] = bytes
				pt.prefix_ram_hits++
				pt.restores++
				ram_hits++
			} else {
				pt.ram_delete_page(phash)
				disk_indices << i
				disk_hashes << phash
			}
		} else {
			disk_indices << i
			disk_hashes << phash
		}
	}
	if pt.disk_tier != unsafe { nil } && disk_hashes.len > 0 {
		mut dt := unsafe { pt.disk_tier }
		ticket := dt.issue_prefetch(disk_hashes)
		fetched := dt.finish_prefetch(ticket)
		for j, orig_idx in disk_indices {
			if j < fetched.len && fetched[j].len > 0 {
				phash := disk_hashes[j]
				data := fetched[j]
				pt.store_offloaded_prefix_page_inner(phash, data, true) or {}
				pt.prefix_disk_hits++
				pt.restores++
				disk_hits++
				results[orig_idx] = data
			}
		}
		_ = pt.drain_pending_ram_demotions(0)
	}
	return results, ram_hits, disk_hits
}

pub fn (mut pt PageTable) flush_ram_to_disk() int {
	mut flushed := pt.drain_pending_ram_demotions(0)
	if pt.branch_wb.pending.len > 0 {
		ready := pt.branch_wb.drain_valid(&pt.provenance)
		for t in ready {
			if t.payload.len > 0 && t.branch_id != 0 {
				pt.store_offloaded_prefix_page(t.branch_id, t.payload) or {}
			}
		}
	}
	if pt.disk_tier == unsafe { nil } {
		return flushed
	}
	mut dt := unsafe { pt.disk_tier }
	for phash, rp in pt.ram_pages {
		payload := if rp.data.len == 0 && rp.byte_len > 0 {
			pt.host_kv_pool.get_page(phash, 0) or { continue }
		} else {
			rp.data
		}
		dt.put_page(phash, payload) or {
			_ = dt.evict_lru(u64(payload.len))
			dt.put_page(phash, payload) or { continue }
		}
		flushed++
	}
	return flushed
}

pub fn (pt &PageTable) ram_prefix_pages_count() int {
	return pt.ram_page_count()
}

pub fn (pt &PageTable) disk_prefix_pages_count() int {
	return if pt.disk_tier != unsafe { nil } && pt.disk_tier.stats().total_pages > pt.disk_pages.len {
		pt.disk_tier.stats().total_pages
	} else {
		pt.disk_pages.len
	}
}
