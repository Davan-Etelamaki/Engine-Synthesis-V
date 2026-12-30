module infra

// ============================================================================
// GDN-Co-Resident Draft Window Ring [R, H] & Target-KV-Group Co-Location
// ============================================================================

// compute_draft_ring_rows returns R = draft_window + max(block_size, chunk_size).
pub fn compute_draft_ring_rows(draft_window int, block_size int, chunk_size int) int {
	pad := if block_size > chunk_size { block_size } else { chunk_size }
	return draft_window + pad
}

pub struct DraftWindowRingSlot {
pub:
	ring_rows    int
	hidden_dim   int
	draft_window int
pub mut:
	data              []f32
	written_pos       []i64
	max_pos           i64 = -1
	compact_first_pos i64 = -1
}

// Draft window rings are host-side [R, H] f32 mirrors of the GPU tap stream. Allocate
// them lazily per slot and cap resident rings so a large scheduler slot cap (e.g. 673)
// cannot pre-allocate gigabytes of host memory before any request touches a slot.
pub const draft_window_resident_slot_limit = 16
pub const draft_window_host_budget_bytes = u64(512) * 1024 * 1024

pub struct GdnDraftWindowPool {
pub:
	ring_rows          int
	hidden_dim         int
	draft_window       int
	max_resident_slots int
pub mut:
	slots          []DraftWindowRingSlot
	resident_slots int
	last_used      []u64
	slot_gen       []u64
	lru_tick       u64
	evictions      u64
	evicted_slots  []int
}

// new_gdn_draft_window_pool allocates only slot metadata; each [R, H] ring is backed on
// first write_tap/restore_slot and bounded by max_resident_slots (host budget + hard cap).
// Logical slot ids remain 0..num_gdn_slots-1 so existing slot-indexed callers stay valid.
pub fn new_gdn_draft_window_pool(num_gdn_slots int, draft_window int, block_size int, chunk_size int, hidden_dim int) !GdnDraftWindowPool {
	if num_gdn_slots <= 0 {
		return error('num_gdn_slots must be > 0')
	}
	if draft_window <= 0 {
		return error('draft_window must be > 0')
	}
	if block_size < 0 || chunk_size < 0 {
		return error('block_size and chunk_size must be >= 0')
	}
	if hidden_dim <= 0 {
		return error('hidden_dim must be > 0')
	}
	r := compute_draft_ring_rows(draft_window, block_size, chunk_size)
	per_slot_bytes := u64(r) * u64(hidden_dim) * u64(sizeof(f32)) + u64(r) * u64(sizeof(i64))
	if per_slot_bytes > draft_window_host_budget_bytes {
		return error('draft window slot footprint ${per_slot_bytes} exceeds host budget ${draft_window_host_budget_bytes}')
	}
	mut max_resident := int(draft_window_host_budget_bytes / per_slot_bytes)
	if max_resident > draft_window_resident_slot_limit {
		max_resident = draft_window_resident_slot_limit
	}
	if max_resident > num_gdn_slots {
		max_resident = num_gdn_slots
	}
	if max_resident < 1 {
		max_resident = 1
	}
	mut slots := []DraftWindowRingSlot{cap: num_gdn_slots}
	for _ in 0 .. num_gdn_slots {
		slots << DraftWindowRingSlot{
			ring_rows:    r
			hidden_dim:   hidden_dim
			draft_window: draft_window
			max_pos:      -1
		}
	}
	return GdnDraftWindowPool{
		ring_rows:          r
		hidden_dim:         hidden_dim
		draft_window:       draft_window
		max_resident_slots: max_resident
		slots:              slots
		resident_slots:     0
		last_used:          []u64{len: num_gdn_slots, init: u64(0)}
		slot_gen:           []u64{len: num_gdn_slots, init: u64(0)}
		evicted_slots:      []int{}
	}
}

// drain_evicted_slots returns and clears all victim slot ids evicted since the last drain.
pub fn (mut p GdnDraftWindowPool) drain_evicted_slots() []int {
	if p.evicted_slots.len == 0 {
		return []int{}
	}
	out := p.evicted_slots.clone()
	p.evicted_slots.clear()
	return out
}

fn (mut p GdnDraftWindowPool) touch_slot_locked(slot_id int) {
	p.lru_tick++
	p.last_used[slot_id] = p.lru_tick
}

// ensure_slot_allocated materializes one slot's ring on demand. When the resident cap is
// reached the least-recently-used allocated slot has its host ring dropped and recycled, so
// every logical slot id remains functional instead of permanently failing above the cap.
// A slot's dropped ring is fully reset (data/written_pos cleared, max_pos=-1); its previous
// content is never observable again through read_window/snapshot_slot.
fn (mut p GdnDraftWindowPool) ensure_slot_allocated(slot_id int) ! {
	if slot_id < 0 || slot_id >= p.slots.len {
		return error('slot_id ${slot_id} out of range 0..${p.slots.len}')
	}
	expected_data := p.ring_rows * p.hidden_dim
	if p.slots[slot_id].data.len > 0 || p.slots[slot_id].written_pos.len > 0 {
		if p.slots[slot_id].data.len != expected_data || p.slots[slot_id].written_pos.len != p.ring_rows {
			return error('draft window slot ${slot_id} shape mismatch: data=${p.slots[slot_id].data.len} written_pos=${p.slots[slot_id].written_pos.len}')
		}
		p.touch_slot_locked(slot_id)
		return
	}
	if p.resident_slots >= p.max_resident_slots {
		mut victim := -1
		mut victim_tick := ~u64(0)
		for sid in 0 .. p.slots.len {
			if sid == slot_id {
				continue
			}
			if p.slots[sid].data.len == 0 && p.slots[sid].written_pos.len == 0 && p.slots[sid].max_pos < 0 {
				continue
			}
			tick := if sid < p.last_used.len { p.last_used[sid] } else { u64(0) }
			if victim < 0 || tick < victim_tick {
				victim = sid
				victim_tick = tick
			}
		}
		if victim < 0 {
			return error('draft window resident slot cap ${p.max_resident_slots} reached; no evictable slot for ${slot_id}')
		}
		p.slots[victim] = DraftWindowRingSlot{
			ring_rows:    p.ring_rows
			hidden_dim:   p.hidden_dim
			draft_window: p.draft_window
			max_pos:      -1
		}
		if victim < p.last_used.len {
			p.last_used[victim] = 0
		}
		if p.resident_slots > 0 {
			p.resident_slots--
		}
		if victim < p.slot_gen.len {
			p.slot_gen[victim]++
		}
		p.evictions++
		p.evicted_slots << victim
	}
	p.slots[slot_id] = DraftWindowRingSlot{
		ring_rows:    p.ring_rows
		hidden_dim:   p.hidden_dim
		draft_window: p.draft_window
		data:         []f32{len: expected_data, init: f32(0.0)}
		written_pos:  []i64{len: p.ring_rows, init: i64(-1)}
		max_pos:      -1
	}
	if slot_id < p.slot_gen.len {
		p.slot_gen[slot_id]++
	}
	p.resident_slots++
	p.touch_slot_locked(slot_id)
}

// write_tap writes a tapped target hidden-state row at logical position pos into ring row (pos % R).
pub fn (mut p GdnDraftWindowPool) write_tap(slot_id int, pos i64, hidden []f32) ! {
	if slot_id < 0 || slot_id >= p.slots.len {
		return error('slot_id ${slot_id} out of range 0..${p.slots.len}')
	}
	if pos < 0 {
		return error('pos must be >= 0')
	}
	if hidden.len != p.hidden_dim {
		return error('hidden dim mismatch: got ${hidden.len}, want ${p.hidden_dim}')
	}
	p.ensure_slot_allocated(slot_id)!
	row := int(pos % i64(p.ring_rows))
	base := row * p.hidden_dim
	for j := 0; j < p.hidden_dim; j++ {
		p.slots[slot_id].data[base + j] = hidden[j]
	}
	p.slots[slot_id].written_pos[row] = pos
	if pos > p.slots[slot_id].max_pos {
		p.slots[slot_id].max_pos = pos
	}
}

// read_window reads count contiguous rows starting at start_pos, verifying every row's
// logical position stamp so overwritten or unwritten ring entries are rejected.
pub fn (p &GdnDraftWindowPool) read_window(slot_id int, start_pos i64, count int) ![]f32 {
	if slot_id < 0 || slot_id >= p.slots.len {
		return error('slot_id ${slot_id} out of range 0..${p.slots.len}')
	}
	if start_pos < 0 || count < 0 || count > p.ring_rows {
		return error('invalid window range start_pos=${start_pos}, count=${count}, ring_rows=${p.ring_rows}')
	}
	if p.slots[slot_id].data.len != p.ring_rows * p.hidden_dim
		|| p.slots[slot_id].written_pos.len != p.ring_rows {
		return error('draft window slot ${slot_id} is not allocated')
	}
	mut out := []f32{len: count * p.hidden_dim, init: f32(0.0)}
	slot := p.slots[slot_id]
	for i := 0; i < count; i++ {
		logical_pos := start_pos + i64(i)
		row := int(logical_pos % i64(p.ring_rows))
		if slot.written_pos[row] != logical_pos {
			return error('ring row ${row} holds pos ${slot.written_pos[row]}, expected ${logical_pos}')
		}
		src_base := row * p.hidden_dim
		dst_base := i * p.hidden_dim
		for j := 0; j < p.hidden_dim; j++ {
			out[dst_base + j] = slot.data[src_base + j]
		}
	}
	return out
}

fn (p &GdnDraftWindowPool) extract_compact_window(s &DraftWindowRingSlot, first_pos i64, count int) !DraftWindowRingSlot {
	if first_pos < 0 || count <= 0 || count > p.ring_rows {
		return error('invalid compact window range first_pos=${first_pos}, count=${count}, ring_rows=${p.ring_rows}')
	}
	if p.hidden_dim <= 0 {
		return error('hidden_dim must be > 0')
	}
	if first_pos > i64(0x7fffffffffffffff) - i64(count - 1) {
		return error('compact window range overflows i64: first_pos=${first_pos}, count=${count}')
	}
	mut data := []f32{len: count * p.hidden_dim}
	mut wp := []i64{len: count}
	row_bytes := p.hidden_dim * int(sizeof(f32))
	for i in 0 .. count {
		logical_pos := first_pos + i64(i)
		row := int(logical_pos % i64(p.ring_rows))
		if s.written_pos[row] != logical_pos {
			return error('ring row ${row} holds pos ${s.written_pos[row]}, expected ${logical_pos}')
		}
		src_base := row * p.hidden_dim
		dst_base := i * p.hidden_dim
		unsafe {
			vmemcpy(&data[dst_base], &s.data[src_base], row_bytes)
		}
		wp[i] = logical_pos
	}
	return DraftWindowRingSlot{
		ring_rows:         s.ring_rows
		hidden_dim:        s.hidden_dim
		draft_window:      s.draft_window
		data:              data
		written_pos:       wp
		max_pos:           first_pos + i64(count) - 1
		compact_first_pos: first_pos
	}
}

// snapshot_slot_window extracts only the trailing min(end_excl, draft_window) contiguous
// stamped rows ending at end_excl - 1 into a compact DraftWindowRingSlot.
pub fn (p &GdnDraftWindowPool) snapshot_slot_window(slot_id int, end_excl i64) !DraftWindowRingSlot {
	if slot_id < 0 || slot_id >= p.slots.len {
		return error('slot_id ${slot_id} out of range 0..${p.slots.len}')
	}
	if p.slots[slot_id].data.len != p.ring_rows * p.hidden_dim
		|| p.slots[slot_id].written_pos.len != p.ring_rows {
		return error('draft window slot ${slot_id} is not allocated')
	}
	s := p.slots[slot_id]
	if end_excl <= 0 || s.max_pos < 0 || end_excl - 1 > s.max_pos {
		return error('draft window slot ${slot_id} end_excl ${end_excl} out of range 1..${s.max_pos + 1}')
	}
	count := if end_excl < i64(p.draft_window) { int(end_excl) } else { p.draft_window }
	first_pos := end_excl - i64(count)
	return p.extract_compact_window(&s, first_pos, count)
}

// snapshot_slot snapshots the trailing stamped draft window ending at max_pos for
// radix-cache persistence without cloning the full [R, H] ring.
pub fn (p &GdnDraftWindowPool) snapshot_slot(slot_id int) !DraftWindowRingSlot {
	if slot_id < 0 || slot_id >= p.slots.len {
		return error('slot_id ${slot_id} out of range 0..${p.slots.len}')
	}
	if p.slots[slot_id].data.len != p.ring_rows * p.hidden_dim
		|| p.slots[slot_id].written_pos.len != p.ring_rows {
		return error('draft window slot ${slot_id} is not allocated')
	}
	s := p.slots[slot_id]
	if s.max_pos < 0 || s.max_pos >= i64(0x7fffffffffffffff) {
		return error('draft window slot ${slot_id} has invalid max_pos ${s.max_pos}')
	}
	end_excl := s.max_pos + 1
	max_count := if end_excl < i64(p.draft_window) { int(end_excl) } else { p.draft_window }
	mut count := 0
	for count < max_count {
		logical_pos := s.max_pos - i64(count)
		row := int(logical_pos % i64(p.ring_rows))
		if s.written_pos[row] != logical_pos {
			break
		}
		count++
	}
	if count > 0 && count < max_count {
		return p.extract_compact_window(&s, end_excl - i64(count), count)
	}
	return p.snapshot_slot_window(slot_id, end_excl)
}

// restore_slot restores a previously snapshotted compact or legacy full ring into slot_id
// in-place on prefix-cache hit, reusing the slot's existing data and written_pos buffers.
pub fn (mut p GdnDraftWindowPool) restore_slot(slot_id int, snap DraftWindowRingSlot) ! {
	if slot_id < 0 || slot_id >= p.slots.len {
		return error('slot_id ${slot_id} out of range 0..${p.slots.len}')
	}
	if snap.ring_rows != p.ring_rows || snap.hidden_dim != p.hidden_dim {
		return error('snapshot shape [${snap.ring_rows}, ${snap.hidden_dim}] does not match pool [${p.ring_rows}, ${p.hidden_dim}]')
	}
	if snap.compact_first_pos >= 0 {
		if snap.hidden_dim <= 0 || snap.data.len <= 0 || snap.data.len % snap.hidden_dim != 0 {
			return error('compact snapshot data len ${snap.data.len} invalid for hidden_dim ${snap.hidden_dim}')
		}
		cnt := snap.data.len / snap.hidden_dim
		if cnt <= 0 || cnt > p.ring_rows {
			return error('compact snapshot rows ${cnt} out of range 1..${p.ring_rows}')
		}
		if snap.compact_first_pos > i64(0x7fffffffffffffff) - i64(cnt - 1) {
			return error('compact snapshot range overflows i64: first_pos=${snap.compact_first_pos}, rows=${cnt}')
		}
		p.ensure_slot_allocated(slot_id)!
		for r in 0 .. p.ring_rows {
			p.slots[slot_id].written_pos[r] = i64(-1)
		}
		row_bytes := p.hidden_dim * int(sizeof(f32))
		for i in 0 .. cnt {
			logical_pos := snap.compact_first_pos + i64(i)
			row := int(logical_pos % i64(p.ring_rows))
			src_base := i * p.hidden_dim
			dst_base := row * p.hidden_dim
			unsafe {
				vmemcpy(&p.slots[slot_id].data[dst_base], &snap.data[src_base], row_bytes)
			}
			p.slots[slot_id].written_pos[row] = logical_pos
		}
		p.slots[slot_id].max_pos = snap.compact_first_pos + i64(cnt) - 1
		return
	}
	expected_data := p.ring_rows * p.hidden_dim
	if snap.data.len != expected_data || snap.written_pos.len != p.ring_rows {
		return error('legacy snapshot shape mismatch: data=${snap.data.len} want=${expected_data}, written_pos=${snap.written_pos.len} want=${p.ring_rows}')
	}
	p.ensure_slot_allocated(slot_id)!
	unsafe {
		vmemcpy(p.slots[slot_id].data.data, snap.data.data, snap.data.len * int(sizeof(f32)))
		vmemcpy(p.slots[slot_id].written_pos.data, snap.written_pos.data, snap.written_pos.len * int(sizeof(i64)))
	}
	p.slots[slot_id].max_pos = snap.max_pos
}

pub struct TargetKvGroupSpec {
pub:
	full_layers  int
	swa_layers   int
	swa_window   int
	num_kv_heads int
	head_dim     int
}

pub struct DraftKvAppendSpec {
pub:
	draft_full_layers int
	draft_swa_layers  int
	draft_window      int
	num_kv_heads      int
	head_dim          int
}

pub struct CoLocatedKvLayout {
pub:
	total_full_layers int
	total_swa_layers  int
	draft_full_offset int
	draft_swa_offset  int
	swa_window        int
	num_kv_heads      int
	head_dim          int
}

// attach_draft_kv_layers appends draft full/SWA layers directly onto the target KV groups,
// enforcing identical (num_kv_heads, head_dim) and draft_window <= target.swa_window.
pub fn attach_draft_kv_layers(target TargetKvGroupSpec, draft DraftKvAppendSpec) !CoLocatedKvLayout {
	if target.num_kv_heads <= 0 || target.head_dim <= 0 {
		return error('target KV head geometry must be positive')
	}
	if draft.num_kv_heads != target.num_kv_heads || draft.head_dim != target.head_dim {
		return error('KV geometry mismatch: draft=(${draft.num_kv_heads}, ${draft.head_dim}) vs target=(${target.num_kv_heads}, ${target.head_dim})')
	}
	if draft.draft_full_layers < 0 || draft.draft_swa_layers < 0 {
		return error('draft layer counts must be >= 0')
	}
	if draft.draft_swa_layers > 0 {
		if target.swa_window <= 0 {
			return error('target has no SWA sliding_window for draft SWA layers')
		}
		if draft.draft_window <= 0 || draft.draft_window > target.swa_window {
			return error('draft_window ${draft.draft_window} exceeds target swa_window ${target.swa_window}')
		}
	}
	return CoLocatedKvLayout{
		total_full_layers: target.full_layers + draft.draft_full_layers
		total_swa_layers:  target.swa_layers + draft.draft_swa_layers
		draft_full_offset: target.full_layers
		draft_swa_offset:  target.swa_layers
		swa_window:        target.swa_window
		num_kv_heads:      target.num_kv_heads
		head_dim:          target.head_dim
	}
}

pub struct FixedWindowContext {
pub:
	positions []int // constant shape [batch * window]
	indptr    []int // shape [batch + 1]
	window    int
}

// build_fixed_window_context computes constant-shape gather positions and indptr offsets
// for static-graph draft attention regardless of per-request sequence length.
pub fn build_fixed_window_context(starts []int, window int) !FixedWindowContext {
	if window <= 0 {
		return error('window must be > 0')
	}
	b := starts.len
	mut positions := []int{len: b * window, init: 0}
	mut indptr := []int{len: b + 1, init: 0}
	for i, start in starts {
		if start < 0 {
			return error('starts[${i}] must be >= 0')
		}
		valid_len := if start < window { start } else { window }
		indptr[i] = i * window + (window - valid_len)
		for j := 0; j < window; j++ {
			pos := start - window + j
			positions[i * window + j] = if pos < 0 { 0 } else { pos }
		}
	}
	indptr[b] = b * window
	return FixedWindowContext{
		positions: positions
		indptr:    indptr
		window:    window
	}
}
