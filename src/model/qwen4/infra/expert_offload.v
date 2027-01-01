module infra

import cuda
import loader.manifest as loader_manifest
import math
import model.adapters
import sys

@[inline]
pub fn expert_cache_key(layer int, expert int) u64 {
	return (u64(u32(layer)) << 32) | u64(u32(expert))
}

pub struct ExpertHeatEntry {
pub mut:
	layer     int
	expert    int
	fast_heat f64
	slow_heat f64
	last_step u64
	resident  bool
	vram_slot int = -1
}

// ExpertCacheTracker implements an adaptive dual-decay (fast + slow EMA) VRAM expert
// cache with LRU-heat eviction for oversized MoE models on 24 GB GPUs.
pub struct ExpertCacheTracker {
pub:
	max_vram_slots int
	fast_decay     f64 = 0.85
	slow_decay     f64 = 0.985
	fast_weight    f64 = 0.65
	slow_weight    f64 = 0.35
pub mut:
	step        u64
	entries     map[u64]ExpertHeatEntry
	slot_to_key map[int]u64
	free_slots  []int
	hits        u64
	misses      u64
	evictions   u64
}

pub fn new_expert_cache_tracker(max_vram_slots int) ExpertCacheTracker {
	cap_n := if max_vram_slots > 0 { max_vram_slots } else { 1 }
	mut free_list := []int{cap: cap_n}
	for i := cap_n - 1; i >= 0; i-- {
		free_list << i
	}
	return ExpertCacheTracker{
		max_vram_slots: cap_n
		entries:        map[u64]ExpertHeatEntry{}
		slot_to_key:    map[int]u64{}
		free_slots:     free_list
	}
}

pub fn (mut c ExpertCacheTracker) advance_step() {
	c.step++
}

fn (c &ExpertCacheTracker) decayed_score_for_entry(e &ExpertHeatEntry) f64 {
	dt := if c.step > e.last_step { f64(c.step - e.last_step) } else { 0.0 }
	fast := e.fast_heat * math.pow(c.fast_decay, dt)
	slow := e.slow_heat * math.pow(c.slow_decay, dt)
	return c.fast_weight * fast + c.slow_weight * slow
}

pub fn (c &ExpertCacheTracker) effective_score(layer int, expert int) f64 {
	key := expert_cache_key(layer, expert)
	e := c.entries[key] or { return 0.0 }
	return c.decayed_score_for_entry(&e)
}

pub fn (c &ExpertCacheTracker) is_resident(layer int, expert int) bool {
	key := expert_cache_key(layer, expert)
	e := c.entries[key] or { return false }
	return e.resident
}

pub fn (c &ExpertCacheTracker) resident_count() int {
	return c.slot_to_key.len
}

// record_and_ensure_resident records an activation of (layer, expert), updates its
// fast+slow exponential decay heat scores, and ensures it has a resident VRAM slot,
// returning (vram_slot, cache_hit, evicted_key).
pub fn (mut c ExpertCacheTracker) record_and_ensure_resident(layer int, expert int) (int, bool, ?u64) {
	key := expert_cache_key(layer, expert)
	mut e := c.entries[key] or {
		ExpertHeatEntry{
			layer:     layer
			expert:    expert
			last_step: c.step
			vram_slot: -1
		}
	}
	dt := if c.step > e.last_step { f64(c.step - e.last_step) } else { 0.0 }
	e.fast_heat = e.fast_heat * math.pow(c.fast_decay, dt) + 1.0
	e.slow_heat = e.slow_heat * math.pow(c.slow_decay, dt) + 1.0
	e.last_step = c.step

	if e.resident && e.vram_slot >= 0 {
		c.entries[key] = e
		c.hits++
		return e.vram_slot, true, none
	}

	c.misses++
	mut slot := -1
	mut evicted := ?u64(none)
	if c.free_slots.len > 0 {
		slot = c.free_slots.pop()
	} else {
		// Evict resident expert with lowest (decayed_score, last_step).
		mut victim_slot := -1
		mut victim_key := u64(0)
		mut victim_score := 1.0e300
		mut victim_step := u64(0xffffffffffffffff)
		for s, rkey in c.slot_to_key {
			re := c.entries[rkey] or { continue }
			sc := c.effective_score(re.layer, re.expert)
			if sc < victim_score || (sc == victim_score && re.last_step < victim_step) {
				victim_score = sc
				victim_step = re.last_step
				victim_slot = s
				victim_key = rkey
			}
		}
		if victim_slot >= 0 {
			if mut ve := c.entries[victim_key] {
				ve.resident = false
				ve.vram_slot = -1
				c.entries[victim_key] = ve
			}
			c.slot_to_key.delete(victim_slot)
			slot = victim_slot
			evicted = victim_key
			c.evictions++
		} else {
			slot = 0
		}
	}

	e.resident = true
	e.vram_slot = slot
	c.entries[key] = e
	c.slot_to_key[slot] = key
	max_tracked := if c.max_vram_slots * 8 > 4096 { c.max_vram_slots * 8 } else { 4096 }
	if c.entries.len > max_tracked {
		mut prune_key := u64(0)
		mut prune_found := false
		mut prune_step := u64(0xffffffffffffffff)
		for k, ce in c.entries {
			if !ce.resident && (!prune_found || ce.last_step < prune_step) {
				prune_step = ce.last_step
				prune_key = k
				prune_found = true
			}
		}
		if prune_found {
			c.entries.delete(prune_key)
		}
	}
	return slot, false, evicted
}

// HostEmbedTable implements the --embed-host pinned-host embedding table helper
// with CUDA UVA zero-copy mapped host memory (D4-08, freeing ~0.86-1.25 GiB VRAM for KV).
pub struct HostEmbedTable {
pub:
	vocab_size       int
	hidden_size      int
	elem_bytes       int
	enabled          bool
	uva_mapped       bool
	total_bytes      u64
	vram_freed_bytes u64
pub mut:
	data    voidptr
	dev_ptr voidptr
	lookups u64
}

pub struct UvaEmbedOffloadPlan {
pub:
	use_uva          bool
	embed_bytes      u64
	vram_freed_bytes u64
	reason           string
}

pub fn plan_uva_embed_offload(vocab_size int, hidden_size int, elem_bytes int, free_vram_bytes u64, min_kv_headroom_bytes u64) UvaEmbedOffloadPlan {
	if vocab_size <= 0 || hidden_size <= 0 || elem_bytes <= 0 {
		return UvaEmbedOffloadPlan{
			use_uva: false
			reason:  'invalid embed_tokens dimensions'
		}
	}
	eb := u64(vocab_size) * u64(hidden_size) * u64(elem_bytes)
	if free_vram_bytes < eb + min_kv_headroom_bytes {
		return UvaEmbedOffloadPlan{
			use_uva:          true
			embed_bytes:      eb
			vram_freed_bytes: eb
			reason:           'UVA pinned host-RAM embed_tokens enabled to preserve KV headroom'
		}
	}
	return UvaEmbedOffloadPlan{
		use_uva:          false
		embed_bytes:      eb
		vram_freed_bytes: 0
		reason:           'sufficient VRAM headroom; keeping embed_tokens VRAM-resident'
	}
}

pub fn new_host_embed_table(vocab_size int, hidden_size int, elem_bytes int, enabled bool) !HostEmbedTable {
	return new_host_embed_table_uva(vocab_size, hidden_size, elem_bytes, enabled, false)
}

pub fn new_host_embed_table_uva(vocab_size int, hidden_size int, elem_bytes int, enabled bool, use_uva bool) !HostEmbedTable {
	if vocab_size <= 0 || hidden_size <= 0 || elem_bytes <= 0 {
		return error('invalid HostEmbedTable dimensions')
	}
	total := u64(vocab_size) * u64(hidden_size) * u64(elem_bytes)
	if !enabled {
		return HostEmbedTable{
			vocab_size:  vocab_size
			hidden_size: hidden_size
			elem_bytes:  elem_bytes
			enabled:     false
			total_bytes: total
			data:        unsafe { nil }
			dev_ptr:     unsafe { nil }
		}
	}
	if use_uva && cuda.is_cuda_enabled() {
		mut h_ptr := unsafe { nil }
		mut d_ptr := unsafe { nil }
		rc := cuda.host_alloc_mapped(&h_ptr, &d_ptr, total)
		if rc == 0 && h_ptr != unsafe { nil } && d_ptr != unsafe { nil } {
			return HostEmbedTable{
				vocab_size:       vocab_size
				hidden_size:      hidden_size
				elem_bytes:       elem_bytes
				enabled:          true
				uva_mapped:       true
				total_bytes:      total
				vram_freed_bytes: total
				data:             h_ptr
				dev_ptr:          d_ptr
			}
		}
	}
	rc, ptr := sys.posix_memalign(u64(4096), total)
	if rc != 0 || ptr == unsafe { nil } {
		return error('posix_memalign failed for HostEmbedTable (${total} bytes, rc=${rc})')
	}
	return HostEmbedTable{
		vocab_size:       vocab_size
		hidden_size:      hidden_size
		elem_bytes:       elem_bytes
		enabled:          true
		uva_mapped:       false
		total_bytes:      total
		vram_freed_bytes: total
		data:             ptr
		dev_ptr:          unsafe { nil }
	}
}

pub fn (mut t HostEmbedTable) write_row(token_id int, row_bytes []u8) ! {
	if !t.enabled || t.data == unsafe { nil } {
		return error('HostEmbedTable is not enabled')
	}
	if token_id < 0 || token_id >= t.vocab_size {
		return error('token_id ${token_id} out of range [0, ${t.vocab_size})')
	}
	row_sz := t.hidden_size * t.elem_bytes
	if row_bytes.len != row_sz {
		return error('row_bytes len ${row_bytes.len} != expected ${row_sz}')
	}
	dst := unsafe { voidptr(u64(t.data) + u64(token_id) * u64(row_sz)) }
	unsafe { sys.c_memcpy(dst, row_bytes.data, u64(row_sz)) }
}

pub fn (mut t HostEmbedTable) gather_rows(token_ids []int) ![]u8 {
	if !t.enabled || t.data == unsafe { nil } {
		return error('HostEmbedTable is not enabled')
	}
	row_sz := t.hidden_size * t.elem_bytes
	mut out := []u8{len: token_ids.len * row_sz}
	for i, tid in token_ids {
		if tid < 0 || tid >= t.vocab_size {
			return error('token_id ${tid} out of range [0, ${t.vocab_size})')
		}
		src := unsafe { voidptr(u64(t.data) + u64(tid) * u64(row_sz)) }
		dst := unsafe { voidptr(u64(out.data) + u64(i) * u64(row_sz)) }
		unsafe { sys.c_memcpy(dst, src, u64(row_sz)) }
	}
	t.lookups += u64(token_ids.len)
	return out
}

fn (t &HostEmbedTable) has_lookups() bool {
	return t.lookups > 0
}

pub fn (mut t HostEmbedTable) free() {
	if t.data != unsafe { nil } {
		if t.has_lookups() {
			eprintln('[expert_offload] INFO: freed HostEmbedTable vocab=${t.vocab_size} uva=${t.uva_mapped} lookups=${t.lookups}')
		}
		if t.uva_mapped {
			rc_fm := cuda.host_free_mapped(t.data)
			if rc_fm != 0 {
				eprintln('expert_offload.v: host_free_mapped failed: rc=${rc_fm}')
			}
		} else {
			sys.c_free(t.data)
		}
		t.data = unsafe { nil }
		t.dev_ptr = unsafe { nil }
	}
}

// PleGatherConfig plans VRAM-resident device-side PLE gather on 48-96 GB GPUs
// vs host-staged PLE gather on smaller cards.
pub struct PleGatherConfig {
pub:
	device_resident         bool
	gpu_vram_gib            int
	ple_table_bytes         u64
	min_vram_gib_for_device int = 48
	reason                  string
}

pub fn plan_ple_gather(gpu_vram_gib int, ple_table_bytes u64, free_vram_bytes u64) PleGatherConfig {
	min_gib := 48
	headroom := u64(2) * 1024 * 1024 * 1024
	if gpu_vram_gib >= min_gib && free_vram_bytes >= ple_table_bytes + headroom {
		return PleGatherConfig{
			device_resident:         true
			gpu_vram_gib:            gpu_vram_gib
			ple_table_bytes:         ple_table_bytes
			min_vram_gib_for_device: min_gib
			reason:                  'device-side VRAM-resident PLE gather enabled'
		}
	}
	reason := if gpu_vram_gib < min_gib {
		'GPU VRAM below 48 GiB threshold; using host-staged PLE gather'
	} else {
		'insufficient free VRAM headroom for resident PLE table'
	}
	return PleGatherConfig{
		device_resident:         false
		gpu_vram_gib:            gpu_vram_gib
		ple_table_bytes:         ple_table_bytes
		min_vram_gib_for_device: min_gib
		reason:                  reason
	}
}

// PrefillHeadAliasPlan plans aliasing the prefill LM-head logits buffer onto
// the prefill scratch workspace (--prefill-head-alias).
pub struct PrefillHeadAliasPlan {
pub:
	enabled           bool
	aliased           bool
	scratch_bytes     u64
	head_logits_bytes u64
	vram_saved_bytes  u64
	reason            string
}

pub fn plan_prefill_head_alias(enabled bool, prefill_tokens int, vocab_size int, logit_elem_bytes int, scratch_bytes u64, return_all_logits bool) PrefillHeadAliasPlan {
	toks := if prefill_tokens > 0 { prefill_tokens } else { 0 }
	vsz := if vocab_size > 0 { vocab_size } else { 0 }
	eb := if logit_elem_bytes > 0 { logit_elem_bytes } else { 2 }
	head_bytes := u64(toks) * u64(vsz) * u64(eb)
	if !enabled {
		return PrefillHeadAliasPlan{
			enabled:           false
			aliased:           false
			scratch_bytes:     scratch_bytes
			head_logits_bytes: head_bytes
			vram_saved_bytes:  0
			reason:            'prefill head aliasing disabled'
		}
	}
	if return_all_logits {
		return PrefillHeadAliasPlan{
			enabled:           true
			aliased:           false
			scratch_bytes:     scratch_bytes
			head_logits_bytes: head_bytes
			vram_saved_bytes:  0
			reason:            'all-token logits requested; cannot alias prefill scratch'
		}
	}
	if scratch_bytes == 0 || head_bytes == 0 {
		return PrefillHeadAliasPlan{
			enabled:           true
			aliased:           false
			scratch_bytes:     scratch_bytes
			head_logits_bytes: head_bytes
			vram_saved_bytes:  0
			reason:            'zero scratch or logits footprint'
		}
	}
	if scratch_bytes < head_bytes {
		// The requested prefill logits do not fit in the scratch bands; the
		// forward path must chunk with per-chunk staging instead of aliasing the
		// complete prefill logits buffer, so no dedicated-buffer saving is claimed.
		return PrefillHeadAliasPlan{
			enabled:           true
			aliased:           false
			scratch_bytes:     scratch_bytes
			head_logits_bytes: head_bytes
			vram_saved_bytes:  0
			reason:            'prefill logits exceed scratch capacity; chunked staging required'
		}
	}
	return PrefillHeadAliasPlan{
		enabled:           true
		aliased:           true
		scratch_bytes:     scratch_bytes
		head_logits_bytes: head_bytes
		vram_saved_bytes:  head_bytes
		reason:            'LM-head logits aliased onto prefill scratch workspace'
	}
}

// ---- D4-11: HQ_MOE_MANAGED Read-Mostly Paging & Physical NVFP4 Expert Reordering ----

pub enum ManagedExpertLocation {
	host_paged
	gpu_pinned
	read_mostly_replicated
}

pub struct MoeManagedConfig {
pub:
	enabled           bool
	read_mostly       bool = true
	hot_pin_budget    int  = 32
	promote_threshold u64  = 4
	demote_idle_steps u64  = 64
}

pub struct ManagedExpertEntry {
pub mut:
	layer       int
	expert      int
	location    ManagedExpertLocation = .host_paged
	hits        u64
	page_faults u64
	last_step   u64
}

pub struct MoeManagedExpertBank {
pub:
	cfg MoeManagedConfig
pub mut:
	step         u64
	entries      map[u64]ManagedExpertEntry
	pinned_count int
	total_faults u64
	total_hits   u64
}

pub fn new_moe_managed_bank(cfg MoeManagedConfig) MoeManagedExpertBank {
	return MoeManagedExpertBank{
		cfg:     cfg
		entries: map[u64]ManagedExpertEntry{}
	}
}

pub fn (mut b MoeManagedExpertBank) access_expert(layer int, expert int) ManagedExpertLocation {
	b.step++
	key := expert_cache_key(layer, expert)
	mut e := b.entries[key] or {
		ManagedExpertEntry{
			layer:    layer
			expert:   expert
			location: if b.cfg.read_mostly { .read_mostly_replicated } else { .host_paged }
		}
	}
	e.hits++
	e.last_step = b.step
	b.total_hits++
	if e.location == .host_paged {
		e.page_faults++
		b.total_faults++
	}
	if b.cfg.enabled && e.location != .gpu_pinned && e.hits >= b.cfg.promote_threshold {
		if b.pinned_count < b.cfg.hot_pin_budget {
			e.location = .gpu_pinned
			b.pinned_count++
		} else {
			// Demote coldest pinned expert if idle past demote_idle_steps.
			mut victim_key := u64(0)
			mut found := false
			mut oldest := b.step
			for k, ve in b.entries {
				if ve.location == .gpu_pinned && b.step - ve.last_step >= b.cfg.demote_idle_steps {
					if !found || ve.last_step < oldest {
						oldest = ve.last_step
						victim_key = k
						found = true
					}
				}
			}
			if found {
				if mut ve := b.entries[victim_key] {
					ve.location = if b.cfg.read_mostly {
						.read_mostly_replicated
					} else {
						.host_paged
					}
					b.entries[victim_key] = ve
				}
				e.location = .gpu_pinned
			}
		}
	}
	b.entries[key] = e
	max_tracked := if b.cfg.hot_pin_budget * 8 > 4096 { b.cfg.hot_pin_budget * 8 } else { 4096 }
	if b.entries.len > max_tracked {
		mut prune_key := u64(0)
		mut prune_found := false
		mut prune_step := u64(0xffffffffffffffff)
		for k, be in b.entries {
			if be.location != .gpu_pinned && (!prune_found || be.last_step < prune_step) {
				prune_step = be.last_step
				prune_key = k
				prune_found = true
			}
		}
		if prune_found {
			b.entries.delete(prune_key)
		}
	}
	return e.location
}

// ReorderedNvfp4Experts packs hot routed experts contiguously at physical indices [0..hot_k)
// based on observed activation frequency while maintaining a strict bijection.
pub struct ReorderedNvfp4Experts {
pub:
	num_experts     int
	hot_prefix_len  int
	logical_to_phys []int
	phys_to_logical []int
}

pub fn build_reordered_nvfp4_experts(counts []u64, hot_prefix_len int) !ReorderedNvfp4Experts {
	n := counts.len
	if n <= 0 {
		return error('build_reordered_nvfp4_experts requires non-empty counts')
	}
	mut order := []int{len: n}
	for i := 0; i < n; i++ {
		order[i] = i
	}
	// Deterministic descending frequency sort (tie-break by ascending logical id).
	for i := 1; i < n; i++ {
		key_id := order[i]
		key_cnt := counts[key_id]
		mut j := i - 1
		for j >= 0 && (counts[order[j]] < key_cnt
			|| (counts[order[j]] == key_cnt && order[j] > key_id)) {
			order[j + 1] = order[j]
			j--
		}
		order[j + 1] = key_id
	}
	mut l2p := []int{len: n}
	for phys, log_id in order {
		l2p[log_id] = phys
	}
	eff_hot := if hot_prefix_len < 0 {
		0
	} else if hot_prefix_len > n {
		n
	} else {
		hot_prefix_len
	}
	return ReorderedNvfp4Experts{
		num_experts:     n
		hot_prefix_len:  eff_hot
		logical_to_phys: l2p
		phys_to_logical: order
	}
}

pub fn (r &ReorderedNvfp4Experts) remap_topk_ids(logical_ids []int) ![]int {
	mut out := []int{len: logical_ids.len}
	for i, lid in logical_ids {
		if lid < 0 || lid >= r.num_experts {
			return error('logical expert id ${lid} out of range [0, ${r.num_experts})')
		}
		out[i] = r.logical_to_phys[lid]
	}
	return out
}

pub fn (r &ReorderedNvfp4Experts) reorder_expert_payload(src []u8, expert_stride int) ![]u8 {
	if expert_stride <= 0 {
		return error('invalid expert_stride: ${expert_stride}')
	}
	need := r.num_experts * expert_stride
	if src.len < need {
		return error('expert payload too short: got ${src.len}, need ${need}')
	}
	mut dst := []u8{len: need}
	for phys := 0; phys < r.num_experts; phys++ {
		lid := r.phys_to_logical[phys]
		src_off := lid * expert_stride
		dst_off := phys * expert_stride
		for k := 0; k < expert_stride; k++ {
			dst[dst_off + k] = src[src_off + k]
		}
	}
	return dst
}

// ---- D5-17: Lock-Free GPU<->CPU Mailbox & Contended-Link MoE Miss Optimizer ----

pub enum GpuCpuMailboxOp {
	nop
	moe_route
	moe_combine
	shutdown
}

pub struct GpuCpuMailboxSlot {
pub mut:
	seq         u64
	op          GpuCpuMailboxOp = .nop
	layer       int
	token_count int
	expert_ids  []int
	status      int
	completed   bool
}

// Lock-free SPSC pinned-memory ring mailbox (CUDA-graph safe: fixed ring slots, monotonic seq).
pub struct GpuCpuMailbox {
pub:
	capacity int
pub mut:
	ring      []GpuCpuMailboxSlot
	post_seq  u64
	ack_seq   u64
	posted    u64
	completed u64
	overruns  u64
}

pub fn new_gpu_cpu_mailbox(capacity int) GpuCpuMailbox {
	mut cap_n := if capacity > 0 { capacity } else { 16 }
	// Round up to power of two for fast masking.
	mut pow2 := 1
	for pow2 < cap_n && pow2 < 4096 {
		pow2 <<= 1
	}
	return GpuCpuMailbox{
		capacity: pow2
		ring:     []GpuCpuMailboxSlot{len: pow2}
	}
}

pub fn (mut mb GpuCpuMailbox) ha_post(op GpuCpuMailboxOp, layer int, expert_ids []int, token_count int) !u64 {
	if mb.post_seq - mb.ack_seq >= u64(mb.capacity) {
		mb.overruns++
		return error('GpuCpuMailbox ring full (capacity=${mb.capacity}, pending=${mb.post_seq - mb.ack_seq})')
	}
	seq := mb.post_seq + 1
	idx := int((seq - 1) & u64(mb.capacity - 1))
	mb.ring[idx] = GpuCpuMailboxSlot{
		seq:         seq
		op:          op
		layer:       layer
		token_count: token_count
		expert_ids:  expert_ids.clone()
		status:      0
		completed:   false
	}
	mb.post_seq = seq
	mb.posted++
	return seq
}

pub fn (mb &GpuCpuMailbox) ha_poll_next() ?GpuCpuMailboxSlot {
	if mb.ack_seq >= mb.post_seq {
		return none
	}
	next_seq := mb.ack_seq + 1
	idx := int((next_seq - 1) & u64(mb.capacity - 1))
	return mb.ring[idx]
}

pub fn (mut mb GpuCpuMailbox) ha_complete(seq u64, status int) ! {
	if seq == 0 || seq > mb.post_seq || seq <= mb.ack_seq {
		return error('invalid mailbox completion seq=${seq} (ack=${mb.ack_seq}, post=${mb.post_seq})')
	}
	if seq != mb.ack_seq + 1 {
		return error('out-of-order mailbox completion: got seq=${seq}, expected ${mb.ack_seq + 1}')
	}
	idx := int((seq - 1) & u64(mb.capacity - 1))
	mb.ring[idx].status = status
	mb.ring[idx].completed = true
	mb.ack_seq = seq
	mb.completed++
}

pub fn (mb &GpuCpuMailbox) ha_wait(seq u64, max_spins int) !int {
	if seq == 0 || seq > mb.post_seq {
		return error('ha_wait on unknown seq=${seq}')
	}
	spins := if max_spins > 0 { max_spins } else { 1 }
	for _ in 0 .. spins {
		if mb.ack_seq >= seq {
			idx := int((seq - 1) & u64(mb.capacity - 1))
			return mb.ring[idx].status
		}
	}
	return error('ha_wait timed out waiting for seq=${seq} (ack=${mb.ack_seq})')
}

pub struct ContendedLinkParams {
pub:
	pcie_bw_gbps         f64 = 32.0 // PCIe Gen4 x16 unidirectional
	cpu_bw_gbps          f64 = 60.0 // Host DDR5 bandwidth
	gpu_bw_gbps          f64 = 1000.0
	expert_bytes         u64 = 16 * 1024 * 1024
	cpu_launch_us        f64 = 15.0
	pcie_latency_us      f64 = 8.0
	active_pcie_streams  int = 1
	cpu_flops_per_tok_us f64 = 12.0
	gpu_flops_per_tok_us f64 = 0.8
}

pub enum MoEMissTarget {
	gpu_fetch
	cpu_execute
}

pub struct MoEMissDecision {
pub:
	expert_id   int
	token_count int
	target      MoEMissTarget
	gpu_est_us  f64
	cpu_est_us  f64
}

// Contended-link CPU-vs-GPU MoE miss optimizer (D5-17):
// Compares effective PCIe transfer + GPU compute time under link contention
// against local CPU execution time; routes light-token misses to CPU when PCIe is congested.
pub fn optimize_contended_moe_miss(params ContendedLinkParams, miss_experts []int, token_counts []int) []MoEMissDecision {
	n := if miss_experts.len < token_counts.len { miss_experts.len } else { token_counts.len }
	if n == 0 {
		return []MoEMissDecision{}
	}
	pcie_bw := if params.pcie_bw_gbps > 0.1 { params.pcie_bw_gbps } else { 0.1 }
	cpu_bw := if params.cpu_bw_gbps > 0.1 { params.cpu_bw_gbps } else { 0.1 }
	streams := if params.active_pcie_streams > 0 { params.active_pcie_streams } else { 1 }
	eff_pcie_bw := pcie_bw / f64(streams)
	// Bytes / (GB/s) = nanoseconds; divide by 1000 for microseconds.
	pcie_xfer_us := (f64(params.expert_bytes) / (eff_pcie_bw * 1e9)) * 1e6 + params.pcie_latency_us
	cpu_mem_us := (f64(params.expert_bytes) / (cpu_bw * 1e9)) * 1e6 + params.cpu_launch_us

	mut out := []MoEMissDecision{cap: n}
	for i := 0; i < n; i++ {
		toks := if token_counts[i] > 0 { token_counts[i] } else { 1 }
		gpu_us := pcie_xfer_us + f64(toks) * params.gpu_flops_per_tok_us
		cpu_us := cpu_mem_us + f64(toks) * params.cpu_flops_per_tok_us
		target := if cpu_us < gpu_us { MoEMissTarget.cpu_execute } else { MoEMissTarget.gpu_fetch }
		out << MoEMissDecision{
			expert_id:   miss_experts[i]
			token_count: toks
			target:      target
			gpu_est_us:  gpu_us
			cpu_est_us:  cpu_us
		}
	}
	return out
}

// ---- Real CPU expert offload store / worker wired into MoE execution ----

pub struct HostExpertWeights {
pub mut:
	gate [][]f32 // [moe_inter_dim][hidden_dim]
	up   [][]f32 // [moe_inter_dim][hidden_dim]
	down [][]f32 // [hidden_dim][moe_inter_dim]
}

pub struct HostExpertStore {
pub mut:
	loaded      bool
	layer_idx   int
	hidden_dim  int
	inter_dim   int
	num_experts int
	experts     []HostExpertWeights
}

fn host_expert_tensor_candidates(layer_idx int, expert int, suffix string) []string {
	return [
		'model.language_model.layers.${layer_idx}.mlp.experts.${expert}.${suffix}',
		'model.layers.${layer_idx}.mlp.experts.${expert}.${suffix}',
	]
}

fn load_host_expert_matrix(manifest loader_manifest.ModelManifest, layer_idx int, expert int, suffix string, rows int, cols int) ![][]f32 {
	mut found := false
	mut tensor_name := ''
	mut loc := loader_manifest.TensorLoc{}
	for name in host_expert_tensor_candidates(layer_idx, expert, suffix) {
		if l := manifest.find_tensor(name) {
			found = true
			tensor_name = name
			loc = l
			break
		}
	}
	if !found {
		return error('host expert tensor missing: layer ${layer_idx} expert ${expert} ${suffix}')
	}
	if loc.meta.shape.len != 2 || int(loc.meta.shape[0]) != rows || int(loc.meta.shape[1]) != cols {
		return error('host expert tensor ${tensor_name} shape mismatch: got ${loc.meta.shape}, expected [${rows}, ${cols}]')
	}
	raw := loader_manifest.read_tensor_loc_bytes(loc)!
	return adapters.raw_tensor_to_f32_rows(tensor_name, loc.meta.dtype, rows, cols, raw)!
}

// load_host_expert_store materializes real checkpoint expert weights on the host
// for CPU offload. Fails closed when the checkpoint stores quantized experts.
pub fn load_host_expert_store(manifest loader_manifest.ModelManifest, layer_idx int, hidden_dim int, inter_dim int, num_experts int) !HostExpertStore {
	if layer_idx < 0 || hidden_dim <= 0 || inter_dim <= 0 || num_experts <= 0 {
		return error('load_host_expert_store invalid geometry layer=${layer_idx} hidden=${hidden_dim} inter=${inter_dim} experts=${num_experts}')
	}
	mut experts := []HostExpertWeights{cap: num_experts}
	for e := 0; e < num_experts; e++ {
		g := load_host_expert_matrix(manifest, layer_idx, e, 'gate_proj.weight', inter_dim, hidden_dim)!
		u := load_host_expert_matrix(manifest, layer_idx, e, 'up_proj.weight', inter_dim, hidden_dim)!
		d := load_host_expert_matrix(manifest, layer_idx, e, 'down_proj.weight', hidden_dim, inter_dim)!
		experts << HostExpertWeights{
			gate: g
			up:   u
			down: d
		}
	}
	return HostExpertStore{
		loaded:      true
		layer_idx:   layer_idx
		hidden_dim:  hidden_dim
		inter_dim:   inter_dim
		num_experts: num_experts
		experts:     experts
	}
}

fn host_matvec_f32(w [][]f32, x []f32) ![]f32 {
	out_dim := w.len
	if out_dim == 0 {
		return error('host_matvec_f32: empty weight matrix')
	}
	in_dim := w[0].len
	if x.len != in_dim {
		return error('host_matvec_f32: x len ${x.len} != in_dim ${in_dim}')
	}
	mut y := []f32{len: out_dim}
	for o, row in w {
		if row.len != in_dim {
			return error('host_matvec_f32: row ${o} len ${row.len} != ${in_dim}')
		}
		mut acc := f64(0.0)
		for i, xv in x {
			acc += f64(row[i]) * f64(xv)
		}
		y[o] = f32(acc)
	}
	return y
}

// execute_expert computes one routed SwiGLU expert MLP on host weights.
pub fn (st &HostExpertStore) execute_expert(expert int, x []f32) ![]f32 {
	if !st.loaded {
		return error('HostExpertStore is not loaded')
	}
	if expert < 0 || expert >= st.experts.len {
		return error('host expert id ${expert} out of range [0, ${st.experts.len})')
	}
	if x.len != st.hidden_dim {
		return error('host expert input dim ${x.len} != hidden_dim ${st.hidden_dim}')
	}
	if st.inter_dim <= 0 {
		return error('host expert store has non-positive inter_dim ${st.inter_dim}')
	}
	for i := 0; i < x.len; i++ {
		if math.is_nan(x[i]) || math.is_inf(x[i], 0) {
			return error('host expert input has non-finite value at dim ${i}')
		}
	}
	we := st.experts[expert]
	if we.gate.len != st.inter_dim || we.up.len != st.inter_dim || we.down.len != st.hidden_dim {
		return error('host expert ${expert} weight matrix shapes mismatch expected gate/up rows=${st.inter_dim} down rows=${st.hidden_dim}')
	}
	g := host_matvec_f32(we.gate, x)!
	u := host_matvec_f32(we.up, x)!
	mut act := []f32{len: st.inter_dim}
	for i := 0; i < st.inter_dim; i++ {
		gv := f64(g[i])
		cv := gv / (1.0 + math.exp(-gv))
		act[i] = f32(cv * f64(u[i]))
	}
	y := host_matvec_f32(we.down, act)!
	for i := 0; i < y.len; i++ {
		if math.is_nan(y[i]) || math.is_inf(y[i], 0) {
			return error('host expert ${expert} produced non-finite output at dim ${i}')
		}
	}
	return y
}

pub fn (st &HostExpertStore) expert_weight_bytes() u64 {
	if st.hidden_dim <= 0 || st.inter_dim <= 0 {
		return u64(0)
	}
	return u64(st.hidden_dim) * u64(st.inter_dim) * u64(3) * u64(4)
}

fn f16_dev_to_f32_rows(dev_ptr voidptr, rows int, dim int, streams cuda.StreamPair, label string) ![][]f32 {
	elems := rows * dim
	mut h := []u16{len: elems}
	rc := streams.dma_d2h_sync(h.data, dev_ptr, u64(elems) * 2)
	if rc != 0 {
		return error('${label}: D2H(f16) failed: rc=${rc}')
	}
	mut out := [][]f32{len: rows}
	for r := 0; r < rows; r++ {
		mut row := []f32{len: dim}
		for d := 0; d < dim; d++ {
			row[d] = adapters.f16_bits_to_f32(h[r * dim + d])
		}
		out[r] = row
	}
	return out
}

@[heap]
pub struct ExpertOffloadRuntime {
pub mut:
	enabled                bool
	host_expert_store      HostExpertStore
	offload_pending_active bool
	offload_pending_out    [][]f32
	moe_reorder_enabled    bool
	moe_reorder_hot_prefix int = 8
	moe_reorder_min_steps  int = 1
	moe_reorder_counts     map[int][]u64
	moe_reorder_steps      map[int]u64
	moe_reorder_applied    map[int]bool
	reordered_experts      []ReorderedNvfp4Experts
	cpu_mailbox            GpuCpuMailbox
	expert_cache           ExpertCacheTracker
	moe_managed            MoeManagedExpertBank
	last_routed_experts    []int
}

pub fn (mut rt ExpertOffloadRuntime) clear_reorder_state() {
	rt.reordered_experts.clear()
	rt.moe_reorder_counts.clear()
	rt.moe_reorder_steps.clear()
	rt.moe_reorder_applied.clear()
}

pub fn new_expert_offload_runtime(num_experts int, num_hidden_layers int, offload_enabled bool, reorder_enabled bool, hot_prefix int, min_steps int) ExpertOffloadRuntime {
	return ExpertOffloadRuntime{
		enabled:                offload_enabled
		moe_reorder_enabled:    reorder_enabled
		moe_reorder_hot_prefix: hot_prefix
		moe_reorder_min_steps:  min_steps
		moe_reorder_counts:     map[int][]u64{}
		moe_reorder_steps:      map[int]u64{}
		moe_reorder_applied:    map[int]bool{}
		cpu_mailbox:            new_gpu_cpu_mailbox(32)
		expert_cache:           new_expert_cache_tracker(if num_experts > 0 {
			num_experts * num_hidden_layers
		} else {
			1024
		})
		moe_managed:            new_moe_managed_bank(MoeManagedConfig{ enabled: num_experts > 0 })
	}
}

pub fn (rt &ExpertOffloadRuntime) core_count_for_expert(decisions []MoEMissDecision, expert int) int {
	for dec in decisions {
		if dec.expert_id == expert && dec.target == .cpu_execute {
			return dec.token_count
		}
	}
	return 0
}

pub fn (mut rt ExpertOffloadRuntime) moe_offload_partition(manifest &loader_manifest.ModelManifest, streams cuda.StreamPair, act &ActivationScratch, lw &LayerRuntimeWeights, layer_label string, rows int, hidden_dim int, moe_inter_dim int, num_experts int, ids_per_row int) !int {
	if !rt.enabled {
		return 0
	}
	if rows <= 0 || ids_per_row <= 0 || num_experts <= 0 {
		return 0
	}
	if act.normed == unsafe { nil } || act.d_expert_ids == unsafe { nil } || act.d_expert_weights == unsafe { nil }
		|| act.moe_out == unsafe { nil } {
		return error('${layer_label}: expert offload requires live normed/expert ids/weights/moe_out buffers')
	}
	if !rt.host_expert_store.loaded || rt.host_expert_store.layer_idx != lw.idx
		|| rt.host_expert_store.hidden_dim != hidden_dim || rt.host_expert_store.inter_dim != moe_inter_dim
		|| rt.host_expert_store.num_experts != num_experts {
		rt.host_expert_store = load_host_expert_store(*manifest, lw.idx, hidden_dim, moe_inter_dim, num_experts)!
	}
	slot_elems := rows * ids_per_row
	mut ids_host := []i32{len: slot_elems}
	rc_i := streams.dma_d2h_sync(ids_host.data, voidptr(act.d_expert_ids), u64(slot_elems) * 4)
	if rc_i != 0 {
		return error('${layer_label}: expert offload D2H expert ids failed: rc=${rc_i}')
	}
	mut w_host := []f32{len: slot_elems}
	rc_w := streams.dma_d2h_sync(w_host.data, voidptr(act.d_expert_weights), u64(slot_elems) * 4)
	if rc_w != 0 {
		return error('${layer_label}: expert offload D2H expert weights failed: rc=${rc_w}')
	}
	hidden_rows := f16_dev_to_f32_rows(act.normed, rows, hidden_dim, streams, '${layer_label} expert offload hidden')!
	mut miss_idx := map[int]int{}
	mut miss_experts := []int{}
	mut token_counts := []int{}
	for r := 0; r < rows; r++ {
		for k := 0; k < ids_per_row; k++ {
			eid := int(ids_host[r * ids_per_row + k])
			if eid < 0 || eid >= num_experts {
				continue
			}
			if rt.expert_cache.is_resident(lw.idx, eid) {
				continue
			}
			if idx := miss_idx[eid] {
				token_counts[idx]++
			} else {
				miss_idx[eid] = miss_experts.len
				miss_experts << eid
				token_counts << 1
			}
		}
	}
	if miss_experts.len == 0 {
		rt.offload_pending_active = false
		rt.offload_pending_out = [][]f32{}
		return 0
	}
	params := ContendedLinkParams{
		expert_bytes: rt.host_expert_store.expert_weight_bytes()
	}
	decisions := optimize_contended_moe_miss(params, miss_experts, token_counts)
	mut cpu_out := [][]f32{len: rows}
	for r := 0; r < rows; r++ {
		cpu_out[r] = []f32{len: hidden_dim}
	}
	mut cpu_execs := 0
	mut gpu_targets := []int{}
	for dec in decisions {
		if dec.target == .cpu_execute {
			worker_cores := rt.core_count_for_expert(decisions, dec.expert_id)
			if worker_cores <= 0 {
				return error('${layer_label}: expert offload CPU expert ${dec.expert_id} has no assigned worker cores')
			}
			mut occurrences := []int{}
			for r := 0; r < rows; r++ {
				for k := 0; k < ids_per_row; k++ {
					idx := r * ids_per_row + k
					if int(ids_host[idx]) == dec.expert_id && w_host[idx] != 0.0 {
						occurrences << idx
					}
				}
			}
			if occurrences.len == 0 {
				return error('${layer_label}: expert offload CPU expert ${dec.expert_id} has no live routed tokens')
			}
			shards := if worker_cores < occurrences.len { worker_cores } else { occurrences.len }
			seq := rt.cpu_mailbox.ha_post(.moe_route, lw.idx, [dec.expert_id], shards)!
			polled := rt.cpu_mailbox.ha_poll_next() or {
				return error('${layer_label}: expert offload mailbox empty after ha_post seq=${seq}')
			}
			if polled.seq != seq || polled.op != .moe_route || polled.layer != lw.idx
				|| polled.token_count != shards {
				return error('${layer_label}: expert offload mailbox slot mismatch seq=${polled.seq}/${seq} op=${polled.op} layer=${polled.layer} tokens=${polled.token_count}/${shards}')
			}
			mut status := 0
			for shard := 0; shard < shards; shard++ {
				for oi := shard; oi < occurrences.len; oi += shards {
					idx := occurrences[oi]
					r := idx / ids_per_row
					y := rt.host_expert_store.execute_expert(dec.expert_id, hidden_rows[r])!
					w := f64(w_host[idx])
					for d := 0; d < hidden_dim; d++ {
						cpu_out[r][d] = f32(f64(cpu_out[r][d]) + w * f64(y[d]))
					}
					w_host[idx] = 0.0
					cpu_execs++
				}
			}
			rt.cpu_mailbox.ha_complete(seq, status)!
			waited := rt.cpu_mailbox.ha_wait(seq, 1)!
			status = waited
			if status != 0 {
				return error('${layer_label}: expert offload mailbox completion status=${status} for seq=${seq}')
			}
		} else {
			gpu_targets << dec.expert_id
		}
	}
	for eid in gpu_targets {
		slot_e, resident_e, evicted_e := rt.expert_cache.record_and_ensure_resident(lw.idx, eid)
		if slot_e < 0 || !resident_e {
			return error('${layer_label}: expert offload could not make GPU expert ${eid} resident (slot=${slot_e})')
		}
		if ev := evicted_e {
			if ev == expert_cache_key(lw.idx, eid) && slot_e < 0 {
				return error('${layer_label}: expert offload evicted target expert ${eid}')
			}
		}
	}
	if cpu_execs > 0 {
		rc_wi := streams.dma_h2d_sync(voidptr(act.d_expert_weights), w_host.data, u64(slot_elems) * 4)
		if rc_wi != 0 {
			return error('${layer_label}: expert offload H2D remapped weights failed: rc=${rc_wi}')
		}
	}
	rt.offload_pending_active = cpu_execs > 0
	rt.offload_pending_out = cpu_out
	return cpu_execs
}

pub fn (mut rt ExpertOffloadRuntime) moe_offload_finish(streams cuda.StreamPair, act &ActivationScratch, layer_label string, rows int, hidden_dim int) ! {
	if !rt.offload_pending_active || rt.offload_pending_out.len == 0 || act.moe_out == unsafe { nil } {
		rt.offload_pending_active = false
		rt.offload_pending_out = [][]f32{}
		return
	}
	if rt.offload_pending_out.len != rows {
		return error('${layer_label}: expert offload pending rows ${rt.offload_pending_out.len} != ${rows}')
	}
	elems := rows * hidden_dim
	mut out_h := []u16{len: elems}
	rc_d := streams.dma_d2h_sync(out_h.data, act.moe_out, u64(elems) * 2)
	if rc_d != 0 {
		return error('${layer_label}: expert offload D2H moe_out failed: rc=${rc_d}')
	}
	for r := 0; r < rows; r++ {
		for d := 0; d < hidden_dim; d++ {
			cur := adapters.f16_bits_to_f32(out_h[r * hidden_dim + d])
			v := f32(f64(cur) + f64(rt.offload_pending_out[r][d]))
			if math.is_nan(v) || math.is_inf(v, 0) {
				return error('${layer_label}: expert offload produced non-finite moe_out at row=${r} dim=${d}')
			}
			out_h[r * hidden_dim + d] = adapters.f32_to_f16_bits(v)
		}
	}
	rc_u := streams.dma_h2d_sync(act.moe_out, out_h.data, u64(elems) * 2)
	if rc_u != 0 {
		return error('${layer_label}: expert offload H2D moe_out failed: rc=${rc_u}')
	}
	rt.offload_pending_active = false
	rt.offload_pending_out = [][]f32{}
}

struct StagedExpertTable {
	dev_ptr   voidptr
	orig      []u8
	reordered []u8
	label     string
}

fn (rt &ExpertOffloadRuntime) stage_expert_ptr_table(streams cuda.StreamPair, mut staged []StagedExpertTable, dev_tbl &voidptr, re ReorderedNvfp4Experts, num_experts int, table_len int, label string) ! {
	if dev_tbl == unsafe { nil } {
		return
	}
	table_bytes := u64(table_len) * 8
	mut orig := []u8{len: int(table_bytes)}
	rc_d := streams.dma_d2h_sync(orig.data, voidptr(dev_tbl), table_bytes)
	if rc_d != 0 {
		return error('${label}: D2H pointer table failed: rc=${rc_d}')
	}
	mut payload := []u8{len: num_experts * 8}
	for i := 0; i < num_experts * 8; i++ {
		payload[i] = orig[i]
	}
	reordered_payload := re.reorder_expert_payload(payload, 8)!
	mut reordered := orig.clone()
	for i := 0; i < num_experts * 8; i++ {
		reordered[i] = reordered_payload[i]
	}
	staged << StagedExpertTable{
		dev_ptr:   voidptr(dev_tbl)
		orig:      orig
		reordered: reordered
		label:     label
	}
}

fn (rt &ExpertOffloadRuntime) stage_expert_bpw_table(streams cuda.StreamPair, mut staged []StagedExpertTable, dev_tbl &u8, re ReorderedNvfp4Experts, num_experts int, table_len int, label string) ! {
	if dev_tbl == unsafe { nil } {
		return
	}
	mut orig := []u8{len: table_len}
	rc_d := streams.dma_d2h_sync(orig.data, voidptr(dev_tbl), u64(table_len))
	if rc_d != 0 {
		return error('${label}: D2H bpw table failed: rc=${rc_d}')
	}
	mut payload := []u8{len: num_experts}
	for i := 0; i < num_experts; i++ {
		payload[i] = orig[i]
	}
	reordered_payload := re.reorder_expert_payload(payload, 1)!
	mut reordered := orig.clone()
	for i := 0; i < num_experts; i++ {
		reordered[i] = reordered_payload[i]
	}
	staged << StagedExpertTable{
		dev_ptr:   voidptr(dev_tbl)
		orig:      orig
		reordered: reordered
		label:     label
	}
}

fn (rt &ExpertOffloadRuntime) rollback_expert_tables(streams cuda.StreamPair, staged []StagedExpertTable, committed int) {
	for i := 0; i < committed && i < staged.len; i++ {
		t := staged[i]
		rc := streams.dma_h2d_sync(t.dev_ptr, t.orig.data, u64(t.orig.len))
		if rc != 0 {
			eprintln('[moe_reorder] WARN: rollback H2D failed for ${t.label}: rc=${rc}')
		}
	}
}

pub fn (mut rt ExpertOffloadRuntime) moe_reorder_observe_and_apply(streams cuda.StreamPair, act &ActivationScratch, lw &LayerRuntimeWeights, layer_label string, rows int, num_experts int, ids_per_row int, invalidate_graphs fn ()) !bool {
	if !rt.moe_reorder_enabled || rows <= 0 || ids_per_row <= 0 || num_experts <= 0 {
		return false
	}
	if act.d_expert_ids == unsafe { nil } {
		return error('${layer_label}: expert reorder requires live d_expert_ids')
	}
	slot_elems := rows * ids_per_row
	mut ids_host := []i32{len: slot_elems}
	rc_i := streams.dma_d2h_sync(ids_host.data, voidptr(act.d_expert_ids), u64(slot_elems) * 4)
	if rc_i != 0 {
		return error('${layer_label}: expert reorder D2H ids failed: rc=${rc_i}')
	}
	mut counts := rt.moe_reorder_counts[lw.idx] or { []u64{len: num_experts} }
	if counts.len != num_experts {
		counts = []u64{len: num_experts}
	}
	mut any_in_range := false
	for id_v in ids_host {
		eid := int(id_v)
		if eid >= 0 && eid < num_experts {
			counts[eid]++
			any_in_range = true
		}
	}
	rt.moe_reorder_counts[lw.idx] = counts
	rt.moe_reorder_steps[lw.idx] = (rt.moe_reorder_steps[lw.idx] or { u64(0) }) + 1
	if rt.moe_reorder_applied[lw.idx] {
		re := rt.reordered_experts[lw.idx]
		mut logical_ids := []int{}
		mut positions := []int{}
		for i in 0 .. slot_elems {
			eid := int(ids_host[i])
			if eid >= 0 && eid < num_experts {
				logical_ids << eid
				positions << i
			}
		}
		physical := re.remap_topk_ids(logical_ids)!
		for pi, pos in positions {
			ids_host[pos] = i32(physical[pi])
		}
		rc := streams.dma_h2d_sync(voidptr(act.d_expert_ids), ids_host.data, u64(slot_elems) * 4)
		if rc != 0 {
			return error('${layer_label}: expert reorder H2D remapped ids failed: rc=${rc}')
		}
		return true
	}
	if !any_in_range || rt.moe_reorder_steps[lw.idx] < u64(rt.moe_reorder_min_steps) {
		return false
	}
	has_any_table := lw.d_gate_trellis != unsafe { nil } || lw.d_gate_suh != unsafe { nil }
		|| lw.d_gate_svh != unsafe { nil } || lw.d_up_trellis != unsafe { nil }
		|| lw.d_up_suh != unsafe { nil } || lw.d_up_svh != unsafe { nil }
		|| lw.d_down_trellis != unsafe { nil } || lw.d_down_suh != unsafe { nil }
		|| lw.d_down_svh != unsafe { nil } || lw.d_gate_bpw != unsafe { nil }
		|| lw.d_up_bpw != unsafe { nil } || lw.d_down_bpw != unsafe { nil }
	if !has_any_table {
		return false
	}
	re := build_reordered_nvfp4_experts(counts, rt.moe_reorder_hot_prefix)!
	table_len := if lw.shared_expert_folded { num_experts + 1 } else { num_experts }
	mut staged := []StagedExpertTable{cap: 12}
	rt.stage_expert_ptr_table(streams, mut staged, lw.d_gate_trellis, re, num_experts, table_len, '${layer_label} gate_trellis')!
	rt.stage_expert_ptr_table(streams, mut staged, lw.d_gate_suh, re, num_experts, table_len, '${layer_label} gate_suh')!
	rt.stage_expert_ptr_table(streams, mut staged, lw.d_gate_svh, re, num_experts, table_len, '${layer_label} gate_svh')!
	rt.stage_expert_ptr_table(streams, mut staged, lw.d_up_trellis, re, num_experts, table_len, '${layer_label} up_trellis')!
	rt.stage_expert_ptr_table(streams, mut staged, lw.d_up_suh, re, num_experts, table_len, '${layer_label} up_suh')!
	rt.stage_expert_ptr_table(streams, mut staged, lw.d_up_svh, re, num_experts, table_len, '${layer_label} up_svh')!
	rt.stage_expert_ptr_table(streams, mut staged, lw.d_down_trellis, re, num_experts, table_len, '${layer_label} down_trellis')!
	rt.stage_expert_ptr_table(streams, mut staged, lw.d_down_suh, re, num_experts, table_len, '${layer_label} down_suh')!
	rt.stage_expert_ptr_table(streams, mut staged, lw.d_down_svh, re, num_experts, table_len, '${layer_label} down_svh')!
	rt.stage_expert_bpw_table(streams, mut staged, lw.d_gate_bpw, re, num_experts, table_len, '${layer_label} gate_bpw')!
	rt.stage_expert_bpw_table(streams, mut staged, lw.d_up_bpw, re, num_experts, table_len, '${layer_label} up_bpw')!
	rt.stage_expert_bpw_table(streams, mut staged, lw.d_down_bpw, re, num_experts, table_len, '${layer_label} down_bpw')!
	mut logical0 := []int{}
	mut pos0 := []int{}
	for i := 0; i < slot_elems; i++ {
		eid := int(ids_host[i])
		if eid >= 0 && eid < num_experts {
			logical0 << eid
			pos0 << i
		}
	}
	physical0 := re.remap_topk_ids(logical0)!
	for pi, pos in pos0 {
		ids_host[pos] = i32(physical0[pi])
	}
	if invalidate_graphs != unsafe { nil } {
		invalidate_graphs()
	}
	if cuda.is_cuda_enabled() {
		rc_sync := cuda.stream_synchronize(streams.compute)
		if rc_sync != 0 {
			return error('${layer_label}: expert reorder stream_synchronize failed: rc=${rc_sync}')
		}
	}
	mut committed := 0
	for t in staged {
		rc_u := streams.dma_h2d_sync(t.dev_ptr, t.reordered.data, u64(t.reordered.len))
		if rc_u != 0 {
			rt.rollback_expert_tables(streams, staged, committed)
			return error('${t.label}: H2D table commit failed: rc=${rc_u}')
		}
		committed++
	}
	rc_ids := streams.dma_h2d_sync(voidptr(act.d_expert_ids), ids_host.data, u64(slot_elems) * 4)
	if rc_ids != 0 {
		rt.rollback_expert_tables(streams, staged, committed)
		return error('${layer_label}: expert reorder H2D initial remap failed: rc=${rc_ids}')
	}
	for rt.reordered_experts.len <= lw.idx {
		rt.reordered_experts << ReorderedNvfp4Experts{}
	}
	rt.reordered_experts[lw.idx] = re
	rt.moe_reorder_applied[lw.idx] = true
	return true
}
