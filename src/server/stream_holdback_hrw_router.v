module server



import strings
import sync

// ============================================================================
// 1. GDN-Co-Resident Draft Window Ring [R, H] & Target-KV-Group Co-Location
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
	data        []f32
	written_pos []i64
	max_pos     i64 = -1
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
	lru_tick       u64
	evictions      u64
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
	}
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
		p.evictions++
	}
	p.slots[slot_id] = DraftWindowRingSlot{
		ring_rows:    p.ring_rows
		hidden_dim:   p.hidden_dim
		draft_window: p.draft_window
		data:         []f32{len: expected_data, init: f32(0.0)}
		written_pos:  []i64{len: p.ring_rows, init: i64(-1)}
		max_pos:      -1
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

// snapshot_slot clones the co-resident [R, H] ring for radix-cache persistence.
pub fn (p &GdnDraftWindowPool) snapshot_slot(slot_id int) !DraftWindowRingSlot {
	if slot_id < 0 || slot_id >= p.slots.len {
		return error('slot_id ${slot_id} out of range 0..${p.slots.len}')
	}
	if p.slots[slot_id].data.len != p.ring_rows * p.hidden_dim
		|| p.slots[slot_id].written_pos.len != p.ring_rows {
		return error('draft window slot ${slot_id} is not allocated')
	}
	s := p.slots[slot_id]
	return DraftWindowRingSlot{
		ring_rows:    s.ring_rows
		hidden_dim:   s.hidden_dim
		draft_window: s.draft_window
		data:         s.data.clone()
		written_pos:  s.written_pos.clone()
		max_pos:      s.max_pos
	}
}

// restore_slot restores a previously snapshotted [R, H] ring into slot_id on prefix-cache hit.
pub fn (mut p GdnDraftWindowPool) restore_slot(slot_id int, snap DraftWindowRingSlot) ! {
	if slot_id < 0 || slot_id >= p.slots.len {
		return error('slot_id ${slot_id} out of range 0..${p.slots.len}')
	}
	if snap.ring_rows != p.ring_rows || snap.hidden_dim != p.hidden_dim {
		return error('snapshot shape [${snap.ring_rows}, ${snap.hidden_dim}] does not match pool [${p.ring_rows}, ${p.hidden_dim}]')
	}
	p.ensure_slot_allocated(slot_id)!
	p.slots[slot_id] = DraftWindowRingSlot{
		ring_rows:    snap.ring_rows
		hidden_dim:   snap.hidden_dim
		draft_window: snap.draft_window
		data:         snap.data.clone()
		written_pos:  snap.written_pos.clone()
		max_pos:      snap.max_pos
	}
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

// ============================================================================
// 2. Bounded Stream Holdback State Machine & UTF-8 Replacement Guard
// ============================================================================

pub const stream_tool_hold_max = 512

pub struct StreamHoldbackConfig {
pub:
	think_start   string = '<think>'
	think_end     string = '</think>'
	tool_start    string = '<tool_call>'
	tool_hold_max int    = stream_tool_hold_max
	stop_strs     []string
}

pub struct StreamHoldbackDelta {
pub:
	reasoning    string
	content      string
	stopped      bool
	matched_stop string
}

pub struct BoundedStreamHoldbackParser {
pub:
	cfg StreamHoldbackConfig
pub mut:
	in_reasoning bool
	holding_tool bool
	hold_buf     string
	parse_buf    string
	stop_buf     string
	stopped      bool
	matched_stop string
mut:
	parse_sb      strings.Builder = strings.new_builder(128)
	hold_sb       strings.Builder = strings.new_builder(128)
	stop_sb       strings.Builder = strings.new_builder(128)
	stop_scan_off int
}

fn (mut p BoundedStreamHoldbackParser) sync_parse_buf_from_sb() {
	p.parse_buf = p.parse_sb.after(0)
}

fn (mut p BoundedStreamHoldbackParser) set_parse_buf(val string) {
	p.parse_sb = strings.new_builder(if val.len > 64 { val.len } else { 64 })
	if val.len > 0 {
		p.parse_sb.write_string(val)
	}
	p.parse_buf = val
}

fn (mut p BoundedStreamHoldbackParser) set_hold_buf(val string) {
	p.hold_sb = strings.new_builder(if val.len > 64 { val.len } else { 64 })
	if val.len > 0 {
		p.hold_sb.write_string(val)
	}
	p.hold_buf = val
}

fn (mut p BoundedStreamHoldbackParser) set_stop_buf(val string) {
	p.stop_sb = strings.new_builder(if val.len > 64 { val.len } else { 64 })
	if val.len > 0 {
		p.stop_sb.write_string(val)
	}
	p.stop_buf = val
	p.stop_scan_off = 0
}

// new_bounded_stream_holdback_parser creates a streaming reasoning/tool/stop holdback state machine.
pub fn new_bounded_stream_holdback_parser(cfg StreamHoldbackConfig) BoundedStreamHoldbackParser {
	eff_max := if cfg.tool_hold_max > 0 { cfg.tool_hold_max } else { stream_tool_hold_max }
	return BoundedStreamHoldbackParser{
		cfg: StreamHoldbackConfig{
			think_start:   cfg.think_start
			think_end:     cfg.think_end
			tool_start:    cfg.tool_start
			tool_hold_max: eff_max
			stop_strs:     cfg.stop_strs.clone()
		}
	}
}

// compute_trailing_prefix_holdback returns the maximum k in [1, min(|m|-1, |s|)] across all
// markers m in markers such that s ends with m[0..k]. Returns 0 if no proper prefix matches.
pub fn compute_trailing_prefix_holdback(s string, markers []string) int {
	if s.len == 0 || markers.len == 0 {
		return 0
	}
	mut best := 0
	for m in markers {
		if m.len <= 1 {
			continue
		}
		max_k := if m.len - 1 < s.len { m.len - 1 } else { s.len }
		for k := max_k; k > best; k-- {
			if s[s.len - k..] == m[..k] {
				best = k
				break
			}
		}
	}
	return best
}

fn find_earliest_marker(s string, markers []string) (int, int) {
	mut best_idx := -1
	mut best_len := 0
	for m in markers {
		if m.len == 0 {
			continue
		}
		if idx := s.index(m) {
			if best_idx < 0 || idx < best_idx {
				best_idx = idx
				best_len = m.len
			}
		}
	}
	return best_idx, best_len
}

fn (p &BoundedStreamHoldbackParser) think_start_markers() []string {
	mut out := []string{cap: 2}
	if p.cfg.think_start.len > 0 {
		out << p.cfg.think_start
		if p.cfg.think_start != '[THINK]' {
			out << '[THINK]'
		}
	}
	return out
}

fn (p &BoundedStreamHoldbackParser) think_end_markers() []string {
	mut out := []string{cap: 2}
	if p.cfg.think_end.len > 0 {
		out << p.cfg.think_end
		if p.cfg.think_end != '[/THINK]' {
			out << '[/THINK]'
		}
	}
	return out
}

fn (mut p BoundedStreamHoldbackParser) consume_ready(ready string) (string, string) {
	if ready.len == 0 {
		return '', ''
	}
	p.parse_sb.write_string(ready)
	p.sync_parse_buf_from_sb()
	mut reason_sb := strings.new_builder(ready.len)
	mut content_sb := strings.new_builder(ready.len)
	think_starts := p.think_start_markers()
	think_ends := p.think_end_markers()

	for p.parse_buf.len > 0 {
		if !p.in_reasoning {
			if think_starts.len > 0 {
				idx, mlen := find_earliest_marker(p.parse_buf, think_starts)
				if idx >= 0 {
					if idx > 0 {
						content_sb.write_string(p.parse_buf[..idx])
					}
					p.in_reasoning = true
					p.set_parse_buf(p.parse_buf[idx + mlen..])
					continue
				}
				hold := compute_trailing_prefix_holdback(p.parse_buf, think_starts)
				emit_len := p.parse_buf.len - hold
				if emit_len > 0 {
					content_sb.write_string(p.parse_buf[..emit_len])
				}
				p.set_parse_buf(p.parse_buf[emit_len..])
				break
			}
			content_sb.write_string(p.parse_buf)
			p.set_parse_buf('')
			break
		}

		if !p.holding_tool {
			te_idx, te_len := find_earliest_marker(p.parse_buf, think_ends)
			ts_idx := if p.cfg.tool_start.len > 0 {
				p.parse_buf.index(p.cfg.tool_start) or { -1 }
			} else {
				-1
			}

			if te_idx >= 0 && (ts_idx < 0 || te_idx <= ts_idx) {
				if te_idx > 0 {
					reason_sb.write_string(p.parse_buf[..te_idx])
				}
				p.in_reasoning = false
				p.set_parse_buf(p.parse_buf[te_idx + te_len..])
				continue
			}
			if ts_idx >= 0 {
				if ts_idx > 0 {
					reason_sb.write_string(p.parse_buf[..ts_idx])
				}
				p.holding_tool = true
				p.set_hold_buf('')
				p.set_parse_buf(p.parse_buf[ts_idx..])
				continue
			}

			mut markers := []string{cap: 3}
			for m in think_ends {
				markers << m
			}
			if p.cfg.tool_start.len > 0 {
				markers << p.cfg.tool_start
			}
			hold := compute_trailing_prefix_holdback(p.parse_buf, markers)
			emit_len := p.parse_buf.len - hold
			if emit_len > 0 {
				reason_sb.write_string(p.parse_buf[..emit_len])
			}
			p.set_parse_buf(p.parse_buf[emit_len..])
			break
		}

		// in_reasoning && holding_tool:
		// Reclaim as reasoning if </think> or [/THINK] arrives before hold_buf exceeds tool_hold_max;
		// once hold_buf.len > tool_hold_max, commit to live content streaming.
		p.hold_sb.write_string(p.parse_buf)
		p.hold_buf = p.hold_sb.after(0)
		p.set_parse_buf('')

		if think_ends.len > 0 {
			te_idx, te_len := find_earliest_marker(p.hold_buf, think_ends)
			if te_idx >= 0 && te_idx <= p.cfg.tool_hold_max {
				if te_idx > 0 {
					reason_sb.write_string(p.hold_buf[..te_idx])
				}
				rem := p.hold_buf[te_idx + te_len..]
				p.holding_tool = false
				p.in_reasoning = false
				p.set_hold_buf('')
				p.set_parse_buf(rem)
				continue
			}
		}

		if p.hold_buf.len > p.cfg.tool_hold_max {
			content_sb.write_string(p.hold_buf)
			p.set_hold_buf('')
			p.holding_tool = false
			p.in_reasoning = false
			break
		}
		break
	}

	return reason_sb.str(), content_sb.str()
}

fn (mut p BoundedStreamHoldbackParser) drain_parse_state() (string, string) {
	mut out_reason := ''
	mut out_content := ''
	if p.holding_tool {
		if p.hold_buf.len > 0 {
			out_content += p.hold_buf
			p.set_hold_buf('')
		}
		if p.parse_buf.len > 0 {
			out_content += p.parse_buf
			p.set_parse_buf('')
		}
		p.holding_tool = false
		p.in_reasoning = false
	} else if p.parse_buf.len > 0 {
		if p.in_reasoning {
			out_reason += p.parse_buf
		} else {
			out_content += p.parse_buf
		}
		p.set_parse_buf('')
	}
	return out_reason, out_content
}

// feed processes an incremental text chunk through stop-prefix holdback, reasoning/tool
// disambiguation (bounded at tool_hold_max), and marker-prefix holdback.
pub fn (mut p BoundedStreamHoldbackParser) feed(chunk string) StreamHoldbackDelta {
	if p.stopped || chunk.len == 0 {
		return StreamHoldbackDelta{
			stopped:      p.stopped
			matched_stop: p.matched_stop
		}
	}

	if p.cfg.stop_strs.len == 0 {
		r, c := p.consume_ready(chunk)
		return StreamHoldbackDelta{
			reasoning: r
			content:   c
		}
	}

	p.stop_sb.write_string(chunk)
	p.stop_buf = p.stop_sb.after(0)
	mut max_stop_len := 0
	for s in p.cfg.stop_strs {
		if s.len > max_stop_len {
			max_stop_len = s.len
		}
	}
	scan_from := if p.stop_scan_off > max_stop_len - 1 {
		p.stop_scan_off - (max_stop_len - 1)
	} else {
		0
	}
	mut earliest := -1
	mut best_stop := ''
	for s in p.cfg.stop_strs {
		if s.len == 0 {
			continue
		}
		if idx := p.stop_buf.index_after(s, scan_from) {
			if earliest < 0 || idx < earliest {
				earliest = idx
				best_stop = s
			}
		}
	}

	if earliest >= 0 {
		prefix := p.stop_buf[..earliest]
		p.set_stop_buf('')
		p.stopped = true
		p.matched_stop = best_stop
		r1, c1 := p.consume_ready(prefix)
		r2, c2 := p.drain_parse_state()
		return StreamHoldbackDelta{
			reasoning:    r1 + r2
			content:      c1 + c2
			stopped:      true
			matched_stop: best_stop
		}
	}

	hold := compute_trailing_prefix_holdback(p.stop_buf, p.cfg.stop_strs)
	emit_len := p.stop_buf.len - hold
	ready := if emit_len > 0 { p.stop_buf[..emit_len] } else { '' }
	p.set_stop_buf(p.stop_buf[emit_len..])
	r, c := p.consume_ready(ready)
	return StreamHoldbackDelta{
		reasoning: r
		content:   c
	}
}

// flush drains all residual held buffers at EOS according to the active parser state
// (held tool block -> content; truncated marker -> current channel).
pub fn (mut p BoundedStreamHoldbackParser) flush() StreamHoldbackDelta {
	if p.stopped {
		return StreamHoldbackDelta{
			stopped:      true
			matched_stop: p.matched_stop
		}
	}
	mut r1 := ''
	mut c1 := ''
	if p.stop_buf.len > 0 {
		rem := p.stop_buf
		p.set_stop_buf('')
		r1, c1 = p.consume_ready(rem)
	}
	r2, c2 := p.drain_parse_state()
	return StreamHoldbackDelta{
		reasoning: r1 + r2
		content:   c1 + c2
	}
}

// StreamDetokenizeSlot tracks per-request streaming detokenization offsets with UTF-8 holdback.
pub struct StreamDetokenizeSlot {
pub:
	uid string
pub mut:
	token_ids   []u32
	surr_offset int
	read_offset int
mut:
	pending_bytes []u8 = []u8{cap: 64}
}

pub struct StreamDetokenizeManager {
pub mut:
	slots map[string]StreamDetokenizeSlot
}

pub fn new_stream_detokenize_manager() StreamDetokenizeManager {
	return StreamDetokenizeManager{
		slots: map[string]StreamDetokenizeSlot{}
	}
}

fn raw_utf8_complete_len(data []u8) int {
	n := data.len
	if n == 0 {
		return 0
	}
	mut back := 1
	for back <= 3 && back <= n {
		b := data[n - back]
		if (b & 0x80) == 0 {
			return n
		}
		if (b & 0xC0) == 0xC0 {
			expected := if (b & 0xE0) == 0xC0 {
				2
			} else if (b & 0xF0) == 0xE0 {
				3
			} else if (b & 0xF8) == 0xF0 {
				4
			} else {
				1
			}
			if back < expected {
				return n - back
			}
			return n
		}
		back++
	}
	if n >= 4 && (data[n - 4] & 0xF8) == 0xF0 {
		return n
	}
	if n < 4 && (data[0] & 0xC0) == 0x80 {
		return 0
	}
	return n
}

// feed_token appends token_id for uid and emits only complete valid UTF-8 deltas in O(1)
// amortized time, holding back <=3 trailing partial multi-byte bytes so U+FFFD is never emitted.
pub fn (mut m StreamDetokenizeManager) feed_token(uid string, token_id u32, vocab []string) string {
	if uid !in m.slots {
		m.slots[uid] = StreamDetokenizeSlot{
			uid:           uid
			pending_bytes: []u8{cap: 64}
		}
	}
	mut slot := m.slots[uid]
	idx := int(token_id)
	if idx >= 0 && idx < vocab.len {
		s := vocab[idx]
		for j := 0; j < s.len; j++ {
			slot.pending_bytes << s[j]
		}
	}
	complete_len := raw_utf8_complete_len(slot.pending_bytes)
	if complete_len <= 0 {
		m.slots[uid] = slot
		return ''
	}
	// Hold back a trailing literal U+FFFD replacement character but still emit the
	// complete prefix before it instead of withholding the whole candidate.
	mut emit_len := complete_len
	if complete_len >= 3 && slot.pending_bytes[complete_len - 3] == 0xEF
		&& slot.pending_bytes[complete_len - 2] == 0xBF
		&& slot.pending_bytes[complete_len - 1] == 0xBD {
		emit_len = complete_len - 3
	}
	if emit_len <= 0 {
		m.slots[uid] = slot
		return ''
	}
	delta := slot.pending_bytes[..emit_len].bytestr()
	tail_len := slot.pending_bytes.len - emit_len
	for k := 0; k < tail_len; k++ {
		slot.pending_bytes[k] = slot.pending_bytes[emit_len + k]
	}
	unsafe {
		slot.pending_bytes.len = tail_len
	}
	slot.read_offset++
	slot.surr_offset = slot.read_offset
	m.slots[uid] = slot
	return delta
}

// flush emits all complete valid UTF-8 bytes still pending for uid at end of stream,
// dropping any trailing incomplete multi-byte sequence so EOS never loses valid text.
pub fn (mut m StreamDetokenizeManager) flush(uid string) string {
	mut slot := m.slots[uid] or { return '' }
	if slot.pending_bytes.len == 0 {
		return ''
	}
	complete_len := raw_utf8_complete_len(slot.pending_bytes)
	if complete_len <= 0 {
		unsafe {
			slot.pending_bytes.len = 0
		}
		m.slots[uid] = slot
		return ''
	}
	out := slot.pending_bytes[..complete_len].bytestr()
	unsafe {
		slot.pending_bytes.len = 0
	}
	m.slots[uid] = slot
	return out
}

// discard removes per-request detokenizer state on abort, error, or completion.
pub fn (mut m StreamDetokenizeManager) discard(uid string) bool {
	if uid in m.slots {
		m.slots.delete(uid)
		return true
	}
	return false
}

// feed_tokens advances a tracked stream with each token id and concatenates the
// completed UTF-8 deltas emitted by the bounded detokenizer.
pub fn (mut m StreamDetokenizeManager) feed_tokens(uid string, token_ids []u32, vocab []string) string {
	mut sb := strings.new_builder(32)
	for tid in token_ids {
		piece := m.feed_token(uid, tid, vocab)
		if piece.len > 0 {
			sb.write_string(piece)
		}
	}
	return sb.str()
}

// active_count returns the number of live tracked detokenization streams.
pub fn (m &StreamDetokenizeManager) active_count() int {
	return m.slots.len
}

// ============================================================================
// 3. Pressure-Aware Asymmetric HRW Router & Atomic Per-Lane Item Admission
// ============================================================================

// hrw_rotl32 rotates a 64-bit hash left by 32 bits.
@[inline]
pub fn hrw_rotl32(v u64) u64 {
	return (v << 32) | (v >> 32)
}

// xxh3_64_mix applies a deterministic 64-bit XXH3-style avalanche finalizer to a 64-bit word.
@[inline]
pub fn xxh3_64_mix(v u64) u64 {
	mut h := v ^ u64(0x9E3779B185EBCA87)
	h ^= h >> 37
	h *= u64(0x165667919E3779F9)
	h ^= h >> 32
	h *= u64(0x9FB21C651E98DF25)
	h ^= h >> 28
	return h
}

// hrw_asymmetric_combine computes xxh3_64(rotl32(h_w) ^ h_r) to break XOR symmetry
// (h_r, h_w) -> (h_r ^ x, h_w ^ x).
@[inline]
pub fn hrw_asymmetric_combine(h_r u64, h_w u64) u64 {
	return xxh3_64_mix(hrw_rotl32(h_w) ^ h_r)
}

pub struct HrwWorkerNode {
pub:
	worker_id        string
	worker_hash      u64
	ready_gpu_slots  u64
	pending_cost     u64
	queue_depth      u64
	inflight_batches u64
}

pub struct HrwPressureKey {
pub:
	norm_cost        u64
	norm_queue       u64
	norm_batches     u64
	pending_cost     u64
	queue_depth      u64
	inflight_batches u64
}

@[inline]
fn ceil_div_u64(a u64, s u64) u64 {
	if a == 0 {
		return 0
	}
	return (a - 1) / s + 1
}

// compute_hrw_pressure_key computes the 6-tuple slot-normalized pressure key for a worker.
pub fn compute_hrw_pressure_key(w HrwWorkerNode) HrwPressureKey {
	s := if w.ready_gpu_slots > 0 { w.ready_gpu_slots } else { u64(1) }
	return HrwPressureKey{
		norm_cost:        ceil_div_u64(w.pending_cost, s)
		norm_queue:       ceil_div_u64(w.queue_depth, s)
		norm_batches:     ceil_div_u64(w.inflight_batches, s)
		pending_cost:     w.pending_cost
		queue_depth:      w.queue_depth
		inflight_batches: w.inflight_batches
	}
}

fn compare_pressure_key(a HrwPressureKey, b HrwPressureKey) int {
	if a.norm_cost != b.norm_cost {
		return if a.norm_cost < b.norm_cost { -1 } else { 1 }
	}
	if a.norm_queue != b.norm_queue {
		return if a.norm_queue < b.norm_queue { -1 } else { 1 }
	}
	if a.norm_batches != b.norm_batches {
		return if a.norm_batches < b.norm_batches { -1 } else { 1 }
	}
	if a.pending_cost != b.pending_cost {
		return if a.pending_cost < b.pending_cost { -1 } else { 1 }
	}
	if a.queue_depth != b.queue_depth {
		return if a.queue_depth < b.queue_depth { -1 } else { 1 }
	}
	if a.inflight_batches != b.inflight_batches {
		return if a.inflight_batches < b.inflight_batches { -1 } else { 1 }
	}
	return 0
}

// pick_hrw_worker selects the winning worker lexicographically by:
// 1. Minimum slot-normalized HrwPressureKey
// 2. Maximum asymmetric HRW score xxh3_64(rotl32(h_w) ^ h_r)
// 3. Lexicographically smallest worker_id (order-independent across replicas)
pub fn pick_hrw_worker(workers []HrwWorkerNode, request_hash u64) !HrwWorkerNode {
	if workers.len == 0 {
		return error('no workers available')
	}
	mut best := workers[0]
	mut best_pk := compute_hrw_pressure_key(best)
	mut best_score := hrw_asymmetric_combine(request_hash, best.worker_hash)

	for i := 1; i < workers.len; i++ {
		cand := workers[i]
		cand_pk := compute_hrw_pressure_key(cand)
		cmp := compare_pressure_key(cand_pk, best_pk)
		if cmp < 0 {
			best = cand
			best_pk = cand_pk
			best_score = hrw_asymmetric_combine(request_hash, cand.worker_hash)
			continue
		}
		if cmp > 0 {
			continue
		}
		cand_score := hrw_asymmetric_combine(request_hash, cand.worker_hash)
		if cand_score > best_score || (cand_score == best_score && cand.worker_id < best.worker_id) {
			best = cand
			best_pk = cand_pk
			best_score = cand_score
		}
	}
	return best
}

pub enum LaneAdmissionOutcome {
	admitted
	shed_shadow
	shed_enforced
}

pub struct LaneAdmissionReservation {
pub:
	lane_key string
	items    u64
	outcome  LaneAdmissionOutcome
pub mut:
	released bool
}

pub struct LaneAdmissionState {
pub:
	max_in_flight_items u64
	enforce             bool
pub mut:
	in_flight_items     u64
	admitted_count      u64
	shadow_shed_count   u64
	enforced_shed_count u64
}

pub struct LaneAdmissionController {
mut:
	mu    sync.Mutex
	lanes map[string]LaneAdmissionState
}

pub fn new_lane_admission_controller() &LaneAdmissionController {
	return &LaneAdmissionController{
		lanes: map[string]LaneAdmissionState{}
	}
}

const lane_admission_max_lanes = 1024

// configure_lane registers or updates a lane's item-depth ceiling and enforce/shadow mode.
pub fn (mut c LaneAdmissionController) configure_lane(lane_key string, max_in_flight_items u64, enforce bool) {
	c.mu.@lock()
	defer {
		c.mu.unlock()
	}
	if lane_key !in c.lanes && c.lanes.len >= lane_admission_max_lanes {
		mut evict_key := ''
		for k, st in c.lanes {
			if st.in_flight_items == 0 {
				evict_key = k
				break
			}
		}
		if evict_key.len == 0 && c.lanes.len > 0 {
			evict_key = c.lanes.keys()[0]
		}
		if evict_key.len > 0 {
			c.lanes.delete(evict_key)
		}
	}
	prev := c.lanes[lane_key] or { LaneAdmissionState{} }
	c.lanes[lane_key] = LaneAdmissionState{
		max_in_flight_items: max_in_flight_items
		enforce:             enforce
		in_flight_items:     prev.in_flight_items
		admitted_count:      prev.admitted_count
		shadow_shed_count:   prev.shadow_shed_count
		enforced_shed_count: prev.enforced_shed_count
	}
}

@[inline]
fn saturating_add_u64(a u64, b u64) u64 {
	max_u64 := ~u64(0)
	if a > max_u64 - b {
		return max_u64
	}
	return a + b
}

@[inline]
fn saturating_sub_u64(a u64, b u64) u64 {
	if b >= a {
		return 0
	}
	return a - b
}

// admit executes an atomic check-and-reserve against pre-existing in_flight_items:
// - If pre-existing current > max_in_flight_items:
//   * enforce == true  -> ShedEnforced (does not reserve)
//   * enforce == false -> ShedShadow (reserves via saturating-add for telemetry validation)
// - Otherwise (current <= max_in_flight_items):
//   * Admitted (reserves via saturating-add; a single large request on an idle lane is never rejected).
pub fn (mut c LaneAdmissionController) admit(lane_key string, items u64) !LaneAdmissionReservation {
	c.mu.@lock()
	defer {
		c.mu.unlock()
	}
	mut st := c.lanes[lane_key] or { return error('unknown lane: ${lane_key}') }
	if st.in_flight_items > st.max_in_flight_items {
		if st.enforce {
			st.enforced_shed_count++
			c.lanes[lane_key] = st
			return LaneAdmissionReservation{
				lane_key: lane_key
				items:    0
				outcome:  .shed_enforced
				released: true
			}
		}
		st.shadow_shed_count++
		st.in_flight_items = saturating_add_u64(st.in_flight_items, items)
		c.lanes[lane_key] = st
		return LaneAdmissionReservation{
			lane_key: lane_key
			items:    items
			outcome:  .shed_shadow
			released: false
		}
	}
	st.admitted_count++
	st.in_flight_items = saturating_add_u64(st.in_flight_items, items)
	c.lanes[lane_key] = st
	return LaneAdmissionReservation{
		lane_key: lane_key
		items:    items
		outcome:  .admitted
		released: false
	}
}

// release frees a reservation exactly once using saturating subtraction.
pub fn (mut c LaneAdmissionController) release(mut res LaneAdmissionReservation) {
	if res.released || res.items == 0 {
		res.released = true
		return
	}
	res.released = true
	c.release_saturating(res.lane_key, res.items)
}

// release_saturating subtracts items from a lane's in_flight_items with saturation at 0,
// preventing underflow wraparound to u64::MAX on simulated double-release.
pub fn (mut c LaneAdmissionController) release_saturating(lane_key string, items u64) {
	c.mu.@lock()
	defer {
		c.mu.unlock()
	}
	if mut st := c.lanes[lane_key] {
		st.in_flight_items = saturating_sub_u64(st.in_flight_items, items)
		c.lanes[lane_key] = st
	}
}

// lane_snapshot returns a thread-safe copy of the lane's current admission state.
pub fn (mut c LaneAdmissionController) lane_snapshot(lane_key string) !LaneAdmissionState {
	c.mu.@lock()
	defer {
		c.mu.unlock()
	}
	return c.lanes[lane_key] or { return error('unknown lane: ${lane_key}') }

}
