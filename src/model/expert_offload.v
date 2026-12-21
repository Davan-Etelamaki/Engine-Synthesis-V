module model

import cuda
import math

#include <stdlib.h>
#include <string.h>

fn C.posix_memalign(memptr &voidptr, alignment u64, size u64) int
fn C.free(ptr voidptr)
fn C.memcpy(dst voidptr, src voidptr, n u64) voidptr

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
	step           u64
	entries        map[u64]ExpertHeatEntry
	slot_to_key    map[int]u64
	free_slots     []int
	hits           u64
	misses         u64
	evictions      u64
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

fn (c &ExpertCacheTracker) decayed_score_for_entry(e ExpertHeatEntry) f64 {
	dt := if c.step > e.last_step { f64(c.step - e.last_step) } else { 0.0 }
	fast := e.fast_heat * math.pow(c.fast_decay, dt)
	slow := e.slow_heat * math.pow(c.slow_decay, dt)
	return c.fast_weight * fast + c.slow_weight * slow
}

pub fn (c &ExpertCacheTracker) effective_score(layer int, expert int) f64 {
	key := expert_cache_key(layer, expert)
	e := c.entries[key] or { return 0.0 }
	return c.decayed_score_for_entry(e)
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
	mut ptr := unsafe { nil }
	rc := C.posix_memalign(&ptr, u64(4096), total)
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
	unsafe { C.memcpy(dst, row_bytes.data, u64(row_sz)) }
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
		unsafe { C.memcpy(dst, src, u64(row_sz)) }
	}
	t.lookups += u64(token_ids.len)
	return out
}

pub fn (mut t HostEmbedTable) free() {
	if t.data != unsafe { nil } {
		if t.uva_mapped {
			rc_fm := cuda.host_free_mapped(t.data)
			if rc_fm != 0 {
				eprintln('expert_offload.v: host_free_mapped failed: rc=${rc_fm}')
			}
		} else {
			C.free(t.data)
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
	saved := if scratch_bytes < head_bytes { scratch_bytes } else { head_bytes }
	return PrefillHeadAliasPlan{
		enabled:           true
		aliased:           true
		scratch_bytes:     scratch_bytes
		head_logits_bytes: head_bytes
		vram_saved_bytes:  saved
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
	step          u64
	entries       map[u64]ManagedExpertEntry
	pinned_count  int
	total_faults  u64
	total_hits    u64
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
					ve.location = if b.cfg.read_mostly { .read_mostly_replicated } else { .host_paged }
					b.entries[victim_key] = ve
				}
				e.location = .gpu_pinned
			}
		}
	}
	b.entries[key] = e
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
	ring       []GpuCpuMailboxSlot
	post_seq   u64
	ack_seq    u64
	posted     u64
	completed  u64
	overruns   u64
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
	pcie_bw_gbps        f64 = 32.0 // PCIe Gen4 x16 unidirectional
	cpu_bw_gbps         f64 = 60.0 // Host DDR5 bandwidth
	gpu_bw_gbps         f64 = 1000.0
	expert_bytes        u64 = 16 * 1024 * 1024
	cpu_launch_us       f64 = 15.0
	pcie_latency_us     f64 = 8.0
	active_pcie_streams int = 1
	cpu_flops_per_tok_us f64 = 12.0
	gpu_flops_per_tok_us f64 = 0.8
}

pub enum MoEMissTarget {
	gpu_fetch
	cpu_execute
}

pub struct MoEMissDecision {
pub:
	expert_id       int
	token_count     int
	target          MoEMissTarget
	gpu_est_us      f64
	cpu_est_us      f64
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
