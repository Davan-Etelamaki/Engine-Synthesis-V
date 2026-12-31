module infra

import config
import cuda
import model.adapters
import model.qwen4
import sync

pub const draft_window_prefix_lru_cap = 64

pub enum DraftWindowRestoreMissReason {
	none
	disabled
	invalid_args
	unaligned_prefix
	missing_snapshot
	page_size_mismatch
	missing_page_prefix
	prefix_hash_mismatch
	invalid_shape
	context_failed
	max_pos_too_small
	stamp_mismatch
	pool_restore_failed
	verify_failed
}

pub fn (r DraftWindowRestoreMissReason) is_expected_cold_miss() bool {
	return r in [.missing_snapshot, .missing_page_prefix]
}

pub struct DraftWindowRestoreResult {
pub:
	ok          bool
	reason      DraftWindowRestoreMissReason
	from_prefix bool
	detail      string
}

pub struct DraftWindowSnapshot {
pub:
	snap        DraftWindowRingSlot
	prefix_hash u64
	prefix_len  int
	page_size   int
	page_hashes map[int]u64
}

fn draft_prefix_lru_key(prefix_hash u64, prefix_len int, page_size int) string {
	return '${prefix_hash:016x}:${prefix_len}:${page_size}'
}

fn draft_page_size_normalized(page_size int) int {
	return if page_size > 0 { page_size } else { 1 }
}

fn draft_prefix_hash(tokens []u32) u64 {
	mut h := u64(0xCBF29CE484222325)
	for t in tokens {
		h ^= u64(t)
		h *= u64(0x100000001B3)
	}
	h ^= u64(tokens.len)
	h *= u64(0x100000001B3)
	return h
}

// draft_prefix_page_hashes maps every page-rounded prefix length k (a positive multiple of
// page_size <= tokens.len) to draft_prefix_hash(tokens[..k]), so a snapshot captured for a
// prompt can be validated against any page-rounded cached prefix it actually shares.
fn draft_prefix_page_hashes(tokens []u32, page_size int) map[int]u64 {
	mut out := map[int]u64{}
	if tokens.len == 0 || page_size <= 0 {
		return out
	}
	mut h := u64(0xCBF29CE484222325)
	for i, t in tokens {
		h ^= u64(t)
		h *= u64(0x100000001B3)
		k := i + 1
		if k % page_size == 0 {
			mut ph := h ^ u64(k)
			ph *= u64(0x100000001B3)
			out[k] = ph
		}
	}
	return out
}

// DraftWindowRuntime owns the live co-resident GDN draft-window rings for the served
// model: slots equal the scheduler GDN slot capacity, hidden_dim comes from the loaded
// checkpoint config, and the co-located KV layout is derived from the model geometry.
// Snapshots are keyed by slot and carry the prefix identity (hash + token count) that
// produced the ring so a restore cannot apply a different request's draft context.
pub struct DraftWindowRuntime {
pub mut:
	mu                    &sync.Mutex
	pool                  GdnDraftWindowPool
	layout                CoLocatedKvLayout
	enabled               bool
	cuda_enabled          bool
	snapshots             map[int]DraftWindowSnapshot
	snapshot_gen          map[int]u64
	prefix_snapshots      map[string]DraftWindowSnapshot
	prefix_lru_order      []string
	prefix_lru_cap        int = draft_window_prefix_lru_cap
	snapshot_budget_bytes u64 = draft_window_host_budget_bytes / 2
	windows               map[int][]f32
	tap_bits_scratch      []u16
	tap_row_scratch       []f32
	taps                  u64
	tap_depth             int
	tap_next              int
	tap_host              []voidptr
	tap_dev               []voidptr
	tap_ready_ev          []cuda.Event
	tap_done_ev           []cuda.Event
	tap_pending           []bool
	tap_slot              []int
	tap_pos               []i64
	tap_seq               []u64
	tap_seq_next          u64
	tap_unresolved        []bool
	tap_dropped           u64
	cold_misses           u64
	capture_failures      u64
	restore_failures      u64
}

fn free_draft_tap_staging(host []voidptr, dev []voidptr, ready_ev []cuda.Event, done_ev []cuda.Event) {
	for h in host {
		if h != unsafe { nil } {
			cuda.free_host_pinned(h)
		}
	}
	for dv in dev {
		if dv != unsafe { nil } {
			cuda.free_device(dv)
		}
	}
	for ev in ready_ev {
		if ev != unsafe { nil } {
			cuda.event_destroy(ev)
		}
	}
	for ev in done_ev {
		if ev != unsafe { nil } {
			cuda.event_destroy(ev)
		}
	}
}

pub fn (mut d DraftWindowRuntime) close() {
	d.mu.lock()
	defer {
		d.mu.unlock()
	}
	d.enabled = false
	if d.cuda_enabled {
		for i in 0 .. d.tap_pending.len {
			if d.tap_pending[i] {
				if i < d.tap_done_ev.len && d.tap_done_ev[i] != unsafe { nil } {
					rc := cuda.event_synchronize(d.tap_done_ev[i])
					if rc != 0 {
						eprintln('[engine-synthesis] warning: draft window close event_synchronize failed idx=${i} rc=${rc}')
					}
				}
				d.tap_pending[i] = false
				if i < d.tap_slot.len {
					d.tap_slot[i] = -1
				}
				if i < d.tap_pos.len {
					d.tap_pos[i] = i64(-1)
				}
				if i < d.tap_seq.len {
					d.tap_seq[i] = u64(0)
				}
			}
		}
		free_draft_tap_staging(d.tap_host, d.tap_dev, d.tap_ready_ev, d.tap_done_ev)
	}
	d.tap_depth = 0
	d.tap_next = 0
	d.tap_host = []voidptr{}
	d.tap_dev = []voidptr{}
	d.tap_ready_ev = []cuda.Event{}
	d.tap_done_ev = []cuda.Event{}
	d.tap_pending = []bool{}
	d.tap_slot = []int{}
	d.tap_pos = []i64{}
	d.tap_seq = []u64{}
	d.tap_unresolved = []bool{}
	d.tap_bits_scratch = []u16{}
	d.tap_row_scratch = []f32{}
	d.windows.clear()
	d.snapshots.clear()
	d.snapshot_gen.clear()
	d.prefix_snapshots.clear()
	d.prefix_lru_order.clear()
	no_busy_slots := map[int]bool{}
	released_slots := d.release_idle_pool_slots_locked(no_busy_slots)
	if d.pool.resident_slots != 0 {
		eprintln('[engine-synthesis] warning: draft window close left ${d.pool.resident_slots} resident slots after releasing ${released_slots}')
		d.pool.resident_slots = 0
	}
}

fn (mut d DraftWindowRuntime) release_idle_pool_slots_locked(busy_slots map[int]bool) int {
	mut freed := 0
	for sid in 0 .. d.pool.slots.len {
		if sid in busy_slots {
			continue
		}
		if d.pool.slots[sid].data.len > 0 || d.pool.slots[sid].written_pos.len > 0
			|| d.pool.slots[sid].max_pos >= 0 {
			d.pool.slots[sid] = DraftWindowRingSlot{
				ring_rows:    d.pool.ring_rows
				hidden_dim:   d.pool.hidden_dim
				draft_window: d.pool.draft_window
				data:         []f32{}
				written_pos:  []i64{}
				max_pos:      -1
			}
			if sid < d.pool.last_used.len {
				d.pool.last_used[sid] = 0
			}
			if sid < d.pool.slot_gen.len {
				d.pool.slot_gen[sid]++
			}
			d.snapshot_gen.delete(sid)
			if d.pool.resident_slots > 0 {
				d.pool.resident_slots--
			}
			freed++
		}
	}
	return freed
}

fn (mut d DraftWindowRuntime) clear_evicted_slot_cache_locked() {
	for ev in d.pool.drain_evicted_slots() {
		cur_gen := if ev >= 0 && ev < d.pool.slot_gen.len { d.pool.slot_gen[ev] } else { u64(0) }
		snap_gen := d.snapshot_gen[ev] or { u64(0) }
		if ev !in d.snapshot_gen || snap_gen != cur_gen {
			d.snapshots.delete(ev)
			d.snapshot_gen.delete(ev)
			d.windows.delete(ev)
		}
	}
}

fn draft_snapshot_bytes(meta DraftWindowSnapshot) u64 {
	return u64(meta.snap.data.len) * 4 + u64(meta.snap.written_pos.len) * 8 +
		u64(meta.page_hashes.len) * 16
}

fn (mut d DraftWindowRuntime) ensure_tap_scratch(dim int) {
	if d.tap_bits_scratch.len < dim {
		d.tap_bits_scratch = []u16{len: dim}
	}
	if d.tap_row_scratch.len < dim {
		d.tap_row_scratch = []f32{len: dim}
	}
}

fn (mut d DraftWindowRuntime) touch_prefix_lru_locked(key string) {
	mut idx := -1
	for i, k in d.prefix_lru_order {
		if k == key {
			idx = i
			break
		}
	}
	if idx >= 0 {
		d.prefix_lru_order.delete(idx)
	}
	d.prefix_lru_order << key
}

fn resolve_snapshot_budget_bytes(configured u64) u64 {
	if configured > 0 {
		return configured
	}
	return draft_window_host_budget_bytes / 2
}

fn (mut d DraftWindowRuntime) insert_prefix_snapshot_locked(key string, meta DraftWindowSnapshot) {
	eff_cap := if d.prefix_lru_cap > 0 { d.prefix_lru_cap } else { draft_window_prefix_lru_cap }
	eff_budget := resolve_snapshot_budget_bytes(d.snapshot_budget_bytes)
	new_bytes := draft_snapshot_bytes(meta)
	if new_bytes > eff_budget {
		d.prefix_snapshots.delete(key)
		mut rm_idx := -1
		for i, k in d.prefix_lru_order {
			if k == key {
				rm_idx = i
				break
			}
		}
		if rm_idx >= 0 {
			d.prefix_lru_order.delete(rm_idx)
		}
		return
	}
	mut prefix_bytes := u64(0)
	for k, v in d.prefix_snapshots {
		if k != key {
			prefix_bytes += draft_snapshot_bytes(v)
		}
	}
	if key !in d.prefix_snapshots {
		for d.prefix_lru_order.len >= eff_cap {
			oldest := d.prefix_lru_order[0]
			d.prefix_lru_order.delete(0)
			if old := d.prefix_snapshots[oldest] {
				old_b := draft_snapshot_bytes(old)
				prefix_bytes = if prefix_bytes >= old_b { prefix_bytes - old_b } else { u64(0) }
			}
			d.prefix_snapshots.delete(oldest)
		}
	}
	for d.prefix_lru_order.len > 0 && prefix_bytes > eff_budget - new_bytes {
		oldest := d.prefix_lru_order[0]
		d.prefix_lru_order.delete(0)
		if oldest == key {
			continue
		}
		if old := d.prefix_snapshots[oldest] {
			old_b := draft_snapshot_bytes(old)
			prefix_bytes = if prefix_bytes >= old_b { prefix_bytes - old_b } else { u64(0) }
		}
		d.prefix_snapshots.delete(oldest)
	}
	d.prefix_snapshots[key] = meta
	d.touch_prefix_lru_locked(key)
}

// evict_idle_for_pressure drops cached draft-window snapshots with no pending DMA taps
// while keeping the runtime enabled and pinned staging buffers intact.
pub fn (mut d DraftWindowRuntime) evict_idle_for_pressure() int {
	d.mu.lock()
	defer {
		d.mu.unlock()
	}
	mut busy_slots := map[int]bool{}
	for i in 0 .. d.tap_pending.len {
		if d.tap_pending[i] && i < d.tap_slot.len && d.tap_slot[i] >= 0 {
			busy_slots[d.tap_slot[i]] = true
		}
	}
	mut evicted := 0
	for k in d.windows.keys() {
		if k !in busy_slots {
			d.windows.delete(k)
			evicted++
		}
	}
	for k in d.snapshots.keys() {
		if k !in busy_slots {
			d.snapshots.delete(k)
			d.snapshot_gen.delete(k)
		}
	}
	evicted += d.release_idle_pool_slots_locked(busy_slots)
	evicted += d.prefix_snapshots.len
	d.prefix_snapshots.clear()
	d.prefix_lru_order.clear()
	return evicted
}

// ensure_slot_capacity grows the lazy slot metadata arrays so dynamic slot expansion
// never drops taps or prefix restores for slots >= boot lean_cap. Existing resident
// rings and prefix snapshots are preserved intact.
pub fn (mut d DraftWindowRuntime) ensure_slot_capacity(slot_cap int) ! {
	if slot_cap <= 0 {
		return error('draft window slot_cap must be > 0')
	}
	d.mu.lock()
	defer {
		d.mu.unlock()
	}
	if slot_cap <= d.pool.slots.len {
		return
	}
	for _ in d.pool.slots.len .. slot_cap {
		d.pool.slots << DraftWindowRingSlot{
			ring_rows:    d.pool.ring_rows
			hidden_dim:   d.pool.hidden_dim
			draft_window: d.pool.draft_window
			max_pos:      -1
		}
		d.pool.last_used << u64(0)
		d.pool.slot_gen << u64(0)
	}
}

// slot_capacity returns the live draft-window pool slot count under d.mu so
// concurrent dynamic-slot resizes never observe an unlocked slice header.
pub fn (d &DraftWindowRuntime) slot_capacity() int {
	if d == unsafe { nil } {
		return 0
	}
	mut md := unsafe { &DraftWindowRuntime(d) }
	if md.mu == unsafe { nil } {
		return md.pool.slots.len
	}
	md.mu.lock()
	defer {
		md.mu.unlock()
	}
	return md.pool.slots.len
}

pub fn new_draft_window_runtime_with_cuda(mdl &qwen4.Qwen4ExpModel, cfg &config.RuntimeConfig, slot_cap int, cuda_enabled bool) !&DraftWindowRuntime {
	mcfg := mdl.manifest.cfg
	hidden_dim := mcfg.hidden_size
	if hidden_dim <= 0 {
		return error('draft window runtime requires positive hidden_size')
	}
	kv_heads := if mcfg.num_key_value_heads > 0 {
		mcfg.num_key_value_heads
	} else {
		mcfg.num_attention_heads
	}
	head_dim := mcfg.head_dim
	if kv_heads <= 0 || head_dim <= 0 {
		return error('draft window runtime requires positive KV head geometry')
	}
	full_layers := if mdl.kv_bufs.kv_num_layers > 0 {
		mdl.kv_bufs.kv_num_layers
	} else {
		mcfg.num_hidden_layers
	}
	draft_window := if cfg.mtp_draft_tokens > cfg.draft_tokens {
		cfg.mtp_draft_tokens
	} else {
		cfg.draft_tokens
	}
	if draft_window <= 0 {
		return error('draft window runtime requires positive draft_tokens/mtp_draft_tokens')
	}
	block_size := if cfg.page_size > 0 { cfg.page_size } else { 256 }
	chunk_size := if cfg.chunk_size > 0 { cfg.chunk_size } else { 4096 }
	slots := if slot_cap > 0 { slot_cap } else { 1 }
	pool := new_gdn_draft_window_pool(slots, draft_window, block_size, chunk_size, hidden_dim)!
	layout := attach_draft_kv_layers(TargetKvGroupSpec{
		full_layers:  full_layers
		swa_layers:   0
		swa_window:   0
		num_kv_heads: kv_heads
		head_dim:     head_dim
	}, DraftKvAppendSpec{
		draft_full_layers: if cfg.draft_mode.len > 0 && cfg.draft_mode != 'off' { 1 } else { 0 }
		draft_swa_layers:  0
		draft_window:      draft_window
		num_kv_heads:      kv_heads
		head_dim:          head_dim
	})!
	mut rt := &DraftWindowRuntime{
		mu:               sync.new_mutex()
		pool:             pool
		layout:           layout
		enabled:          true
		cuda_enabled:     cuda_enabled
		snapshots:        map[int]DraftWindowSnapshot{}
		snapshot_gen:     map[int]u64{}
		prefix_snapshots: map[string]DraftWindowSnapshot{}
		prefix_lru_order: []string{}
		prefix_lru_cap:   draft_window_prefix_lru_cap
		windows:          map[int][]f32{}
	}
	if rt.cuda_enabled {
		depth := 16
		bytes := u64(hidden_dim) * 2
		mut host := []voidptr{cap: depth}
		mut dev := []voidptr{cap: depth}
		mut ready_ev := []cuda.Event{cap: depth}
		mut done_ev := []cuda.Event{cap: depth}
		for _ in 0 .. depth {
			h := cuda.malloc_host_pinned(bytes) or {
				free_draft_tap_staging(host, dev, ready_ev, done_ev)
				return error('draft window pinned staging alloc failed: ${err.msg()}')
			}
			dv := cuda.malloc_device(bytes) or {
				cuda.free_host_pinned(h)
				free_draft_tap_staging(host, dev, ready_ev, done_ev)
				return error('draft window device staging alloc failed: ${err.msg()}')
			}
			er := cuda.event_create()
			ed := cuda.event_create()
			if er == unsafe { nil } || ed == unsafe { nil } {
				cuda.free_host_pinned(h)
				cuda.free_device(dv)
				if er != unsafe { nil } {
					cuda.event_destroy(er)
				}
				if ed != unsafe { nil } {
					cuda.event_destroy(ed)
				}
				free_draft_tap_staging(host, dev, ready_ev, done_ev)
				return error('draft window tap event create failed')
			}
			host << h
			dev << dv
			ready_ev << er
			done_ev << ed
		}
		rt.tap_depth = depth
		rt.tap_host = host
		rt.tap_dev = dev
		rt.tap_ready_ev = ready_ev
		rt.tap_done_ev = done_ev
		rt.tap_pending = []bool{len: depth, init: false}
		rt.tap_slot = []int{len: depth, init: -1}
		rt.tap_pos = []i64{len: depth, init: i64(-1)}
		rt.tap_seq = []u64{len: depth, init: u64(0)}
		rt.tap_unresolved = []bool{len: depth, init: false}
	}
	return rt
}

fn (mut d DraftWindowRuntime) mark_tap_unresolved(idx int) {
	if idx >= 0 && idx < d.tap_unresolved.len {
		d.tap_unresolved[idx] = true
	}
}

// commit_host_staging_tap converts the already-completed pinned FP16 row in staging entry
// idx and writes it into the draft ring at its logical position.
fn (mut d DraftWindowRuntime) commit_host_staging_tap(idx int, slot int, pos i64) ! {
	dim := d.pool.hidden_dim
	if dim <= 0 {
		return error('tap staging hidden_dim invalid')
	}
	d.ensure_tap_scratch(dim)
	unsafe {
		vmemcpy(d.tap_bits_scratch.data, d.tap_host[idx], dim * 2)
	}
	for i in 0 .. dim {
		d.tap_row_scratch[i] = adapters.f16_bits_to_f32(d.tap_bits_scratch[i])
	}
	d.pool.write_tap(slot, pos, d.tap_row_scratch[..dim])!
	d.clear_evicted_slot_cache_locked()
	d.taps++
}

// handle_failed_done_event resolves the rare path where the D2H DMA was queued but its
// completion event could not be recorded. The caller has synchronized the DMA stream and
// passes the result as rc_sync. On a successful sync the staged row is committed directly
// so it is neither lost nor left pending; on a failed sync the slot is counted dropped and
// quarantined (tap_unresolved) so an unproven in-flight DMA is never overwritten.
pub fn (mut d DraftWindowRuntime) handle_failed_done_event(idx int, slot int, pos i64, rc_done int, rc_sync int) {
	if rc_sync != 0 {
		d.tap_dropped++
		d.mark_tap_unresolved(idx)
		eprintln('[engine-synthesis] warning: draft window tap completion event failed slot=${slot} rc_done=${rc_done} and DMA sync failed rc=${rc_sync}; staging idx=${idx} quarantined')
		return
	}
	if idx < d.tap_unresolved.len {
		d.tap_unresolved[idx] = false
	}
	d.commit_host_staging_tap(idx, slot, pos) or {
		d.tap_dropped++
		eprintln('[engine-synthesis] warning: draft window tap completion event failed slot=${slot} rc_done=${rc_done}; synchronized tap rejected: ${err.msg()}')
	}
}

// claim_staging_index returns the next reusable staging ring index, draining a pending
// entry first. Indices whose DMA completion could not be proven (tap_unresolved) are
// skipped so an in-flight staging buffer is never overwritten; -1 means no safe index exists.
pub fn (mut d DraftWindowRuntime) claim_staging_index() int {
	if d.tap_depth <= 0 {
		return -1
	}
	for _ in 0 .. d.tap_depth {
		cand := d.tap_next % d.tap_depth
		d.tap_next = (cand + 1) % d.tap_depth
		if cand < d.tap_unresolved.len && d.tap_unresolved[cand] {
			continue
		}
		if d.tap_pending[cand] {
			d.drain_tap_slot(cand) or {
				eprintln('[engine-synthesis] warning: draft window tap staging drain failed idx=${cand}: ${err.msg()}')
			}
			if cand < d.tap_unresolved.len && d.tap_unresolved[cand] {
				continue
			}
			if d.tap_pending[cand] {
				continue
			}
		}
		return cand
	}
	return -1
}

// drain_tap_slot completes one deferred tap: waits only on that staging entry's DMA
// completion event (never the compute stream), converts the pinned FP16 row and writes
// it into the draft ring at its recorded logical position. The pending entry is consumed
// before any fallible step, so a failed event wait or ring write drops only that one tap
// and never wedges the shared staging ring or blocks other slots.
pub fn (mut d DraftWindowRuntime) drain_tap_slot(idx int) ! {
	if idx < 0 || idx >= d.tap_pending.len || !d.tap_pending[idx] {
		return
	}
	slot := d.tap_slot[idx]
	pos := d.tap_pos[idx]
	d.tap_pending[idx] = false
	d.tap_slot[idx] = -1
	d.tap_pos[idx] = -1
	if idx < d.tap_seq.len {
		d.tap_seq[idx] = 0
	}
	rc := cuda.event_synchronize(d.tap_done_ev[idx])
	if rc != 0 {
		d.tap_dropped++
		d.mark_tap_unresolved(idx)
		return error('tap staging event_synchronize failed rc=${rc}')
	}
	if idx < d.tap_unresolved.len {
		d.tap_unresolved[idx] = false
	}
	d.commit_host_staging_tap(idx, slot, pos) or {
		d.tap_dropped++
		return error(err.msg())
	}
}

// drain_pending_taps_for_slot drains every pending tap for one slot in chronological
// (tap sequence) order so ring rows overwritten within the staging window are written in
// the correct order. A failing tap is still cleared and isolated; all remaining pending
// taps are attempted before the first failure is reported.
pub fn (mut d DraftWindowRuntime) drain_pending_taps_for_slot(slot int) ! {
	mut indices := []int{}
	for i in 0 .. d.tap_pending.len {
		if d.tap_pending[i] && d.tap_slot[i] == slot {
			indices << i
		}
	}
	for a in 1 .. indices.len {
		key := indices[a]
		key_seq := if key < d.tap_seq.len { d.tap_seq[key] } else { u64(0) }
		mut b := a - 1
		for b >= 0 {
			b_seq := if indices[b] < d.tap_seq.len { d.tap_seq[indices[b]] } else { u64(0) }
			if b_seq <= key_seq {
				break
			}
			indices[b + 1] = indices[b]
			b--
		}
		indices[b + 1] = key
	}
	mut failed := false
	mut first_err := ''
	for i in indices {
		d.drain_tap_slot(i) or {
			if !failed {
				first_err = err.msg()
				failed = true
			}
		}
	}
	if failed {
		return error(first_err)
	}
}

// record_hidden_tap queues a non-blocking tap copy: the hidden row is copied on the
// compute stream into a dedicated device staging slot, then a DMA stream copies that
// snapshot to pinned host memory after waiting on a compute-stream event. Completion is
// drained only when a staging slot is recycled or when capture_for_slot snapshots.
// When the model has no live CUDA compute stream (CPU-only model/test mirror), the row is
// read synchronously from the FP16 hidden mirror instead so the exact same position-stamp
// recording contract applies without GPU staging.
pub fn (mut d DraftWindowRuntime) record_hidden_tap(mdl &qwen4.Qwen4ExpModel, slot int, pos i64, row_idx int) {
	d.mu.lock()
	defer {
		d.mu.unlock()
	}
	if !d.enabled || slot < 0 || slot >= d.pool.slots.len || pos < 0 || row_idx < 0 {
		return
	}
	if mdl.act.hidden == unsafe { nil } {
		return
	}
	dim := d.pool.hidden_dim
	if dim <= 0 {
		return
	}
	if !d.cuda_enabled || mdl.streams.compute == unsafe { nil } {
		d.ensure_tap_scratch(dim)
		unsafe {
			src := voidptr(u64(mdl.act.hidden) + u64(row_idx) * u64(dim) * 2)
			vmemcpy(d.tap_bits_scratch.data, src, dim * 2)
		}
		for i in 0 .. dim {
			d.tap_row_scratch[i] = adapters.f16_bits_to_f32(d.tap_bits_scratch[i])
		}
		d.pool.write_tap(slot, pos, d.tap_row_scratch[..dim]) or {
			eprintln('[engine-synthesis] warning: draft window host tap rejected slot=${slot} pos=${pos}: ${err.msg()}')
			d.tap_dropped++
			return
		}
		d.clear_evicted_slot_cache_locked()
		d.taps++
		return
	}
	if d.tap_depth <= 0 || d.tap_host.len != d.tap_depth {
		return
	}
	if mdl.streams.dma == unsafe { nil } {
		eprintln('[engine-synthesis] warning: draft window tap skipped slot=${slot}: dma stream is nil')
		d.tap_dropped++
		return
	}
	idx := d.claim_staging_index()
	if idx < 0 || idx >= d.tap_depth {
		eprintln('[engine-synthesis] warning: draft window tap staging unavailable slot=${slot}: all staging entries unresolved')
		d.tap_dropped++
		return
	}
	bytes := u64(dim) * 2
	src := voidptr(u64(mdl.act.hidden) + u64(row_idx) * bytes)
	rc_copy := cuda.memcpy_async(d.tap_dev[idx], src, bytes, cuda.cuda_memcpy_device_to_device, mdl.streams.compute)
	if rc_copy != 0 {
		eprintln('[engine-synthesis] warning: draft window tap D2D stage failed slot=${slot}: rc=${rc_copy}')
		d.tap_dropped++
		return
	}
	rc_ready := cuda.event_record(d.tap_ready_ev[idx], mdl.streams.compute)
	if rc_ready != 0 {
		eprintln('[engine-synthesis] warning: draft window tap ready event failed slot=${slot}: rc=${rc_ready}')
		d.tap_dropped++
		return
	}
	rc_wait := cuda.stream_wait_event(mdl.streams.dma, d.tap_ready_ev[idx])
	if rc_wait != 0 {
		eprintln('[engine-synthesis] warning: draft window tap dma wait failed slot=${slot}: rc=${rc_wait}')
		d.tap_dropped++
		return
	}
	rc_d2h := cuda.memcpy_async(d.tap_host[idx], d.tap_dev[idx], bytes, cuda.cuda_memcpy_device_to_host, mdl.streams.dma)
	if rc_d2h != 0 {
		eprintln('[engine-synthesis] warning: draft window tap D2H failed slot=${slot}: rc=${rc_d2h}')
		d.tap_dropped++
		return
	}
	rc_done := cuda.event_record(d.tap_done_ev[idx], mdl.streams.dma)
	if rc_done != 0 {
		// The D2H DMA is already queued on the DMA stream even though its completion
		// event could not be recorded. Synchronize that stream right now so the staging
		// buffers are safe to reuse before returning; either commit the completed tap or
		// quarantine the index when the stream cannot be proven quiescent.
		rc_sync := cuda.stream_synchronize(mdl.streams.dma)
		d.handle_failed_done_event(idx, slot, pos, rc_done, rc_sync)
		return
	}
	d.tap_pending[idx] = true
	d.tap_slot[idx] = slot
	d.tap_pos[idx] = pos
	if idx < d.tap_seq.len {
		d.tap_seq_next++
		d.tap_seq[idx] = d.tap_seq_next
	}
}

fn (d &DraftWindowRuntime) snapshot_window_stamped(snap &DraftWindowRingSlot, cached_prefix int) bool {
	if cached_prefix <= 0 || snap.ring_rows <= 0 || snap.hidden_dim <= 0
		|| snap.written_pos.len != snap.ring_rows || snap.data.len != snap.ring_rows * snap.hidden_dim {
		return false
	}
	ctx := build_fixed_window_context([cached_prefix], d.pool.draft_window) or {
		eprintln('[draft_window] snapshot_window_stamped context failed cached_prefix=${cached_prefix}: ${err}')
		return false
	}
	valid_len := ctx.window - ctx.indptr[0]
	if valid_len <= 0 {
		return false
	}
	first_pos := ctx.positions[ctx.indptr[0]]
	if first_pos < 0 || snap.max_pos < i64(first_pos + valid_len - 1) {
		return false
	}
	for i in 0 .. valid_len {
		logical_pos := i64(first_pos + i)
		row := int(logical_pos % i64(snap.ring_rows))
		if row < 0 || row >= snap.ring_rows || snap.written_pos[row] != logical_pos {
			return false
		}
	}
	return true
}

// capture_for_slot snapshots the slot's live draft ring for radix-cache persistence after
// validating the current window can be read back with exact position stamps and binding
// the page-rounded prefix identities (page_size + per-page prefix hashes) that produced
// this ring. Callers pass the same page size used by radix-prefix matching so restore can
// match the actual page-rounded cached prefix rather than the full prompt length.
pub fn (mut d DraftWindowRuntime) capture_for_slot(slot int, prefix_tokens []u32, page_size int) bool {
	d.mu.lock()
	defer {
		d.mu.unlock()
	}
	ps := draft_page_size_normalized(page_size)
	if !d.enabled || slot < 0 || slot >= d.pool.slots.len || prefix_tokens.len == 0 {
		d.capture_failures++
		return false
	}
	d.drain_pending_taps_for_slot(slot) or {
		d.capture_failures++
		eprintln('[engine-synthesis] warning: draft window pending tap drain failed slot=${slot}: ${err.msg()}')
		return false
	}
	if d.pool.slots[slot].max_pos < 0 || d.pool.slots[slot].max_pos < i64(prefix_tokens.len) - 1 {
		d.capture_failures++
		return false
	}
	page_hashes := draft_prefix_page_hashes(prefix_tokens, ps)
	mut p_lens := page_hashes.keys()
	p_lens.sort()
	mut best_k_len := 0
	for pi := p_lens.len - 1; pi >= 0; pi-- {
		k_len := p_lens[pi]
		if d.snapshot_window_stamped(&d.pool.slots[slot], k_len) {
			best_k_len = k_len
			break
		}
	}
	snap := if best_k_len > 0 {
		d.pool.snapshot_slot_window(slot, i64(best_k_len)) or {
			d.capture_failures++
			eprintln('[engine-synthesis] warning: draft window snapshot failed slot=${slot}: ${err.msg()}')
			return false
		}
	} else {
		d.pool.snapshot_slot(slot) or {
			d.capture_failures++
			eprintln('[engine-synthesis] warning: draft window snapshot failed slot=${slot}: ${err.msg()}')
			return false
		}
	}
	w := d.pool.draft_window
	cnt := if snap.max_pos + 1 < i64(w) { int(snap.max_pos + 1) } else { w }
	start := snap.max_pos - i64(cnt) + 1
	rows := d.pool.read_window(slot, start, cnt) or {
		d.capture_failures++
		eprintln('[engine-synthesis] warning: draft window read_window failed slot=${slot}: ${err.msg()}')
		return false
	}
	if rows.len != cnt * d.pool.hidden_dim {
		d.capture_failures++
		eprintln('[engine-synthesis] warning: draft window snapshot row length mismatch slot=${slot}')
		return false
	}
	if slot !in d.snapshots && d.pool.slots.len > 0 && d.snapshots.len >= d.pool.slots.len {
		mut evict_slot := -1
		for k in d.snapshots.keys() {
			if k < 0 || k >= d.pool.slots.len {
				evict_slot = k
				break
			}
		}
		if evict_slot < 0 && d.snapshots.len > 0 {
			evict_slot = d.snapshots.keys()[0]
		}
		if evict_slot >= 0 {
			d.windows.delete(evict_slot)
			d.snapshots.delete(evict_slot)
			d.snapshot_gen.delete(evict_slot)
		}
	}
	meta := DraftWindowSnapshot{
		snap:        snap
		prefix_hash: draft_prefix_hash(prefix_tokens)
		prefix_len:  prefix_tokens.len
		page_size:   ps
		page_hashes: page_hashes
	}
	d.snapshots[slot] = meta
	if slot < d.pool.slot_gen.len {
		d.snapshot_gen[slot] = d.pool.slot_gen[slot]
	}
	if best_k_len > 0 {
		pk := draft_prefix_lru_key(page_hashes[best_k_len], best_k_len, ps)
		d.insert_prefix_snapshot_locked(pk, meta)
	}
	return true
}

// discard_pending_taps_for_slot retires any in-flight staging entries targeting slot
// without committing them into the draft ring, preventing stale async DMA taps from
// overwriting a freshly restored prefix snapshot.
fn (mut d DraftWindowRuntime) discard_pending_taps_for_slot(slot int) {
	for i in 0 .. d.tap_pending.len {
		if !d.tap_pending[i] || i >= d.tap_slot.len || d.tap_slot[i] != slot {
			continue
		}
		d.tap_pending[i] = false
		d.tap_slot[i] = -1
		if i < d.tap_pos.len {
			d.tap_pos[i] = i64(-1)
		}
		if i < d.tap_seq.len {
			d.tap_seq[i] = u64(0)
		}
		if d.cuda_enabled && i < d.tap_done_ev.len && d.tap_done_ev[i] != unsafe { nil } {
			rc := cuda.event_synchronize(d.tap_done_ev[i])
			if rc != 0 {
				d.tap_dropped++
				d.mark_tap_unresolved(i)
				eprintln('[engine-synthesis] warning: draft window discard tap event_synchronize failed slot=${slot} idx=${i} rc=${rc}')
			} else if i < d.tap_unresolved.len {
				d.tap_unresolved[i] = false
			}
		}
	}
}

// restore_for_prefix_detailed restores a snapshotted ring on a prefix-cache hit using the
// slot snapshot first (preserving corruption detection on the bound slot) and falling back
// to the bounded (prefix_hash, prefix_len, page_size) LRU for cross-slot radix hits.
// Expected cold/boot-restored misses increment cold_misses without noisy warnings.
pub fn (mut d DraftWindowRuntime) restore_for_prefix_detailed(slot int, cached_prefix int, prefix_tokens []u32, page_size int) DraftWindowRestoreResult {
	d.mu.lock()
	defer {
		d.mu.unlock()
	}
	ps := draft_page_size_normalized(page_size)
	if !d.enabled {
		d.restore_failures++
		return DraftWindowRestoreResult{
			reason: .disabled
			detail: 'draft window runtime disabled'
		}
	}
	if slot < 0 || slot >= d.pool.slots.len || cached_prefix <= 0 || prefix_tokens.len < cached_prefix {
		d.restore_failures++
		return DraftWindowRestoreResult{
			reason: .invalid_args
			detail: 'invalid slot=${slot} cached=${cached_prefix} len=${prefix_tokens.len}'
		}
	}
	if cached_prefix % ps != 0 {
		d.restore_failures++
		return DraftWindowRestoreResult{
			reason: .unaligned_prefix
			detail: 'cached=${cached_prefix} page=${ps}'
		}
	}
	want_hash := draft_prefix_hash(prefix_tokens[..cached_prefix])
	pk := draft_prefix_lru_key(want_hash, cached_prefix, ps)
	mut meta := DraftWindowSnapshot{}
	mut found := false
	mut from_prefix := false
	mut had_slot_snap := false
	mut slot_page_mismatch := false
	if slot_meta := d.snapshots[slot] {
		had_slot_snap = true
		if slot_meta.page_size != ps {
			slot_page_mismatch = true
		} else if stored_hash := slot_meta.page_hashes[cached_prefix] {
			if stored_hash == want_hash {
				meta = slot_meta
				found = true
			}
		}
	}
	if !found {
		if p_meta := d.prefix_snapshots[pk] {
			if p_meta.page_size == ps {
				if stored_hash := p_meta.page_hashes[cached_prefix] {
					if stored_hash == want_hash {
						meta = p_meta
						found = true
						from_prefix = true
						d.touch_prefix_lru_locked(pk)
					}
				}
			}
		}
	}
	if !found {
		if slot_page_mismatch {
			d.restore_failures++
			return DraftWindowRestoreResult{
				reason: .page_size_mismatch
				detail: 'page=${ps}'
			}
		}
		d.cold_misses++
		miss_reason := if had_slot_snap {
			DraftWindowRestoreMissReason.missing_page_prefix
		} else {
			DraftWindowRestoreMissReason.missing_snapshot
		}
		return DraftWindowRestoreResult{
			reason: miss_reason
			detail: 'cached=${cached_prefix}'
		}
	}
	snap := meta.snap
	if snap.ring_rows != d.pool.ring_rows || snap.hidden_dim != d.pool.hidden_dim {
		d.restore_failures++
		return DraftWindowRestoreResult{
			reason: .invalid_shape
			detail: 'ring_rows=${snap.ring_rows} hidden_dim=${snap.hidden_dim}'
		}
	}
	is_compact := snap.compact_first_pos >= 0
	mut compact_rows := 0
	if is_compact {
		if snap.hidden_dim <= 0 || snap.data.len <= 0 || snap.data.len % snap.hidden_dim != 0 {
			d.restore_failures++
			return DraftWindowRestoreResult{
				reason: .invalid_shape
				detail: 'ring_rows=${snap.ring_rows} hidden_dim=${snap.hidden_dim} data_len=${snap.data.len}'
			}
		}
		compact_rows = snap.data.len / snap.hidden_dim
		if compact_rows <= 0 || compact_rows > snap.ring_rows
			|| snap.written_pos.len != compact_rows {
			d.restore_failures++
			return DraftWindowRestoreResult{
				reason: .invalid_shape
				detail: 'compact_rows=${compact_rows} written_pos=${snap.written_pos.len} ring_rows=${snap.ring_rows}'
			}
		}
	} else if snap.data.len != snap.ring_rows * snap.hidden_dim
		|| snap.written_pos.len != snap.ring_rows {
		d.restore_failures++
		return DraftWindowRestoreResult{
			reason: .invalid_shape
			detail: 'ring_rows=${snap.ring_rows} hidden_dim=${snap.hidden_dim}'
		}
	}
	ctx := build_fixed_window_context([cached_prefix], d.pool.draft_window) or {
		d.restore_failures++
		return DraftWindowRestoreResult{
			reason: .context_failed
			detail: err.msg()
		}
	}
	valid_len := ctx.window - ctx.indptr[0]
	if valid_len <= 0 {
		d.restore_failures++
		return DraftWindowRestoreResult{
			reason: .context_failed
			detail: 'valid_len=${valid_len}'
		}
	}
	first_pos := ctx.positions[ctx.indptr[0]]
	if first_pos < 0 || snap.max_pos < i64(first_pos + valid_len - 1) {
		d.restore_failures++
		return DraftWindowRestoreResult{
			reason: .max_pos_too_small
			detail: 'max_pos=${snap.max_pos} cached=${cached_prefix}'
		}
	}
	if is_compact {
		if i64(first_pos) < snap.compact_first_pos
			|| i64(first_pos) + i64(valid_len) - snap.compact_first_pos > i64(compact_rows) {
			d.cold_misses++
			return DraftWindowRestoreResult{
				reason: .missing_page_prefix
				detail: 'compact_first=${snap.compact_first_pos} compact_rows=${compact_rows} need=${first_pos}..${first_pos + valid_len}'
			}
		}
	}
	mut rows := []f32{len: valid_len * snap.hidden_dim}
	for i in 0 .. valid_len {
		logical_pos := i64(first_pos + i)
		row := int(logical_pos % i64(snap.ring_rows))
		if row < 0 || row >= snap.ring_rows {
			d.restore_failures++
			return DraftWindowRestoreResult{
				reason: .stamp_mismatch
				detail: 'row=${row} pos=${logical_pos}'
			}
		}
		wp_idx := if is_compact { int(logical_pos - snap.compact_first_pos) } else { row }
		if wp_idx < 0 || wp_idx >= snap.written_pos.len || snap.written_pos[wp_idx] != logical_pos {
			d.restore_failures++
			return DraftWindowRestoreResult{
				reason: .stamp_mismatch
				detail: 'row=${row} pos=${logical_pos}'
			}
		}
		src_row := if is_compact { wp_idx } else { row }
		src_base := src_row * snap.hidden_dim
		dst_base := i * snap.hidden_dim
		for j in 0 .. snap.hidden_dim {
			rows[dst_base + j] = snap.data[src_base + j]
		}
	}
	d.discard_pending_taps_for_slot(slot)
	d.pool.restore_slot(slot, snap) or {
		d.restore_failures++
		return DraftWindowRestoreResult{
			reason: .pool_restore_failed
			detail: err.msg()
		}
	}
	d.clear_evicted_slot_cache_locked()
	verified := d.pool.read_window(slot, i64(first_pos), valid_len) or {
		d.restore_failures++
		return DraftWindowRestoreResult{
			reason: .verify_failed
			detail: err.msg()
		}
	}
	if verified.len != rows.len {
		d.restore_failures++
		return DraftWindowRestoreResult{
			reason: .verify_failed
			detail: 'got=${verified.len} want=${rows.len}'
		}
	}
	if from_prefix {
		d.snapshots[slot] = meta
		if slot < d.pool.slot_gen.len {
			d.snapshot_gen[slot] = d.pool.slot_gen[slot]
		}
	}
	return DraftWindowRestoreResult{
		ok:          true
		reason:      .none
		from_prefix: from_prefix
	}
}

// restore_for_prefix restores a snapshotted ring on a prefix-cache hit only after the
// snapshot's page size and page-rounded prefix hash, shape, max_pos and stamped rows are
// validated against the live cached prefix.
pub fn (mut d DraftWindowRuntime) restore_for_prefix(slot int, cached_prefix int, prefix_tokens []u32, page_size int) bool {
	res := d.restore_for_prefix_detailed(slot, cached_prefix, prefix_tokens, page_size)
	if !res.ok && !res.reason.is_expected_cold_miss() {
		eprintln('[engine-synthesis] warning: draft window prefix restore skipped slot=${slot} prefix=${cached_prefix} page=${page_size} reason=${res.reason} detail=${res.detail}')
	}
	return res.ok
}
