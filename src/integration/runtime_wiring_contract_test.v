// Scope: Runtime wiring boundary contracts for draft windows, OTLP export, and stream detokenization.
// Targets: new_draft_window_runtime, record_hidden_tap, capture_for_slot, restore_for_prefix,
//          Handler.export_otlp_recent_requests, StreamDetokenizeManager.feed_tokens.
// Invariants: disabled/invalid draft windows fail closed, empty OTLP endpoint exports nothing,
//             feed_tokens emits concatenated UTF-8 deltas and tracks the live stream.
module integration

import cognition.parser
import cognition.policy
import config
import contracts
import cuda
import kv.core
import model.qwen4
import model.qwen4.infra as q4infra
import model.qwen4.runtime as q4rt
import multimodal
import scheduler.core as sched_core
import scheduler.infra as sched_infra
import server.http as srv_http
import server.infra
import sync

fn test_draft_window_runtime_rejects_invalid_geometry_and_disabled_slots() {
	mut empty_model := qwen4.Qwen4ExpModel{}
	cfg := config.RuntimeConfig{}
	sched_infra.new_draft_window_runtime_with_cuda(&empty_model, &cfg, 2, false) or {
		assert err.msg().contains('positive hidden_size')
		{
			mut d := sched_infra.DraftWindowRuntime{
				mu: sync.new_mutex()
			}
			d.record_hidden_tap(&empty_model, 0, 0, 0)
			assert d.taps == 0
			assert !d.capture_for_slot(0, [u32(7)], 1)
			assert !d.capture_for_slot(-1, [u32(7)], 1)
			assert !d.capture_for_slot(0, []u32{}, 1)
			assert !d.restore_for_prefix(0, 1, [u32(7)], 1)
			assert !d.restore_for_prefix(-1, 1, [u32(7)], 1)
			assert !d.restore_for_prefix(0, 0, [u32(7)], 1)
			assert d.snapshots.len == 0
			return
		}
	}
	assert false
}


fn test_feed_tokens_concatenates_utf8_deltas_and_tracks_stream() {
	mut m := infra.new_stream_detokenize_manager()
	out := m.feed_tokens('req-1', [u32(0), u32(1), u32(2)], ['A', 'B', 'é'])
	assert out == 'ABé'
	assert m.active_count() == 1
	assert m.flush('req-1') == ''
	assert m.discard('req-1')
	assert m.active_count() == 0
}

fn test_prefill_never_uses_cuda_graph_and_decode_uses_configured_buckets() {
	cfg_on := config.RuntimeConfig{
		graph_buckets: [1, 2, 4]
	}
	cfg_off := config.RuntimeConfig{
		graph_buckets: []int{}
	}
	// Prefill must stay eager even when graph replay is requested on a matching bucket.
	assert !q4rt.can_use_cuda_graph_for_rows(1, 1, cfg_on.graph_buckets[0], false, false, false,
		false, false, true, true, false, false, false)
	assert !q4rt.can_use_cuda_graph_for_rows(4, 2, cfg_on.graph_buckets[2], false, false, false,
		false, false, true, true, false, false, false)
	// Decode is graph-enabled only when configured buckets exist and the row set matches a bucket.
	assert q4rt.can_use_cuda_graph_for_rows(1, 1, cfg_on.graph_buckets[0], false, false, false,
		false, false, cfg_on.graph_buckets.len > 0, false, false, false, false)
	assert !q4rt.can_use_cuda_graph_for_rows(1, 1, cfg_on.graph_buckets[0], false, false, false,
		false, false, cfg_off.graph_buckets.len > 0, false, false, false, false)
	assert !q4rt.can_use_cuda_graph_for_rows(3, 3, 1, false, false, false, false, false, true,
		false, false, false, false)
	// Candidate scoring disables graph replay even on decode.
	assert !q4rt.can_use_cuda_graph_for_rows(1, 1, 1, false, false, false, false, false, true,
		false, false, false, true)
}

fn test_draft_window_pool_lazy_slot_allocation_consecutive_calls_and_growth() {
	mut p := sched_infra.new_gdn_draft_window_pool(4, 2, 2, 2, 3)!
	assert p.slots.len == 4
	assert p.max_resident_slots == 4
	assert p.resident_slots == 0
	for slot in p.slots {
		assert slot.data.len == 0
		assert slot.written_pos.len == 0
	}
	mut unallocated_failed := false
	p.read_window(0, 0, 1) or {
		unallocated_failed = true
	}
	assert unallocated_failed
	mut snapshot_failed := false
	p.snapshot_slot(0) or {
		snapshot_failed = true
	}
	assert snapshot_failed

	mut row_a := []f32{len: 3}
	row_a[0] = f32(1.0)
	row_a[1] = f32(2.0)
	row_a[2] = f32(3.0)
	mut row_b := []f32{len: 3}
	row_b[0] = f32(4.0)
	row_b[1] = f32(5.0)
	row_b[2] = f32(6.0)
	p.write_tap(0, 7, row_a)!
	assert p.resident_slots == 1
	assert p.slots[0].data.len == p.ring_rows * p.hidden_dim
	out_a := p.read_window(0, 7, 1)!
	for j in 0 .. 3 {
		assert out_a[j] == row_a[j]
	}
	// Consecutive growing write/read across the ring boundary.
	p.write_tap(0, 8, row_b)!
	out_ab := p.read_window(0, 7, 2)!
	for j in 0 .. 3 {
		assert out_ab[j] == row_a[j]
		assert out_ab[3 + j] == row_b[j]
	}
	p.write_tap(0, 9, row_a)!
	out_ba := p.read_window(0, 8, 2)!
	for j in 0 .. 3 {
		assert out_ba[j] == row_b[j]
		assert out_ba[3 + j] == row_a[j]
	}

	// Second slot allocates independently; snapshot/restore round-trip covers bsz >= 2.
	p.write_tap(1, 7, row_b)!
	assert p.resident_slots == 2
	snap0 := p.snapshot_slot(0)!
	snap1 := p.snapshot_slot(1)!
	assert snap0.max_pos == 9 && snap1.max_pos == 7
	p.write_tap(0, 10, row_b)!
	p.write_tap(1, 8, row_a)!
	p.restore_slot(0, snap0)!
	p.restore_slot(1, snap1)!
	restored0 := p.read_window(0, 8, 2)!
	restored1 := p.read_window(1, 7, 1)!
	for j in 0 .. 3 {
		assert restored0[j] == row_b[j]
		assert restored0[3 + j] == row_a[j]
		assert restored1[j] == row_b[j]
	}
	assert p.resident_slots == 2
}

fn new_test_draft_runtime(pool sched_infra.GdnDraftWindowPool) sched_infra.DraftWindowRuntime {
	return sched_infra.DraftWindowRuntime{
		mu:        sync.new_mutex()
		pool:      pool
		layout:    sched_infra.CoLocatedKvLayout{}
		enabled:   true
		snapshots: map[int]sched_infra.DraftWindowSnapshot{}
		windows:   map[int][]f32{}
	}
}

fn test_draft_window_pool_resident_cap_recycles_lru_and_stays_bounded() {
	mut p := sched_infra.new_gdn_draft_window_pool(64, 2, 2, 2, 2)!
	assert p.max_resident_slots == sched_infra.draft_window_resident_slot_limit
	assert p.max_resident_slots < p.slots.len
	mut row := []f32{len: 2}
	row[0] = f32(1.0)
	row[1] = f32(2.0)
	for slot_id in 0 .. p.max_resident_slots {
		p.write_tap(slot_id, 0, row)!
	}
	assert p.resident_slots == p.max_resident_slots
	// Touch slot 0 so slot 1 becomes the least-recently-used resident ring.
	p.write_tap(0, 3, row)!
	// A slot above the resident cap reuses the LRU ring instead of failing.
	p.write_tap(p.max_resident_slots, 0, row)!
	assert p.resident_slots == p.max_resident_slots
	assert p.evictions == 1
	assert p.slots[p.max_resident_slots].data.len == p.ring_rows * p.hidden_dim
	// The evicted slot (1) has its old ring state fully dropped and fails closed.
	assert p.slots[1].data.len == 0
	assert p.slots[1].written_pos.len == 0
	assert p.slots[1].max_pos == -1
	mut evicted_failed := false
	p.read_window(1, 0, 1) or {
		evicted_failed = true
		assert err.msg().contains('not allocated')
	}
	assert evicted_failed
	// The touched slot and other still-resident slots remain usable.
	p.write_tap(0, 4, row)!
	assert p.read_window(0, 3, 2)! == [row[0], row[1], row[0], row[1]]
	assert p.read_window(2, 0, 1)! == row
	// Re-allocating an evicted slot evicts the next LRU ring and keeps the cap bounded.
	p.write_tap(1, 0, row)!
	assert p.resident_slots == p.max_resident_slots
	assert p.evictions == 2
	// Out-of-range slot ids still fail closed.
	mut range_failed := false
	p.write_tap(p.slots.len, 0, row) or {
		range_failed = true
	}
	assert range_failed
}

fn test_draft_window_pool_growth_beyond_resident_cap_reuses_all_slots() {
	mut p := sched_infra.new_gdn_draft_window_pool(32, 2, 2, 2, 2)!
	assert p.max_resident_slots == sched_infra.draft_window_resident_slot_limit
	mut row := []f32{len: 2}
	for slot_id in 0 .. 32 {
		row[0] = f32(slot_id + 1)
		row[1] = f32(slot_id + 100)
		// Every logical slot above the resident cap must remain functional via LRU reuse.
		p.write_tap(slot_id, i64(slot_id), row)!
		assert p.resident_slots <= p.max_resident_slots
		assert p.read_window(slot_id, i64(slot_id), 1)! == row
	}
	assert p.evictions >= 32 - p.max_resident_slots
}

fn test_draft_window_forward_tap_recording_stamps_all_prompt_rows() {
	hidden := 2
	mut pool := sched_infra.new_gdn_draft_window_pool(2, 4, 2, 2, hidden)!
	mut rt := new_test_draft_runtime(pool)
	// Prefill forwards 8 prompt rows (positions 0..7) in one batch; the old code only
	// tapped the last row, leaving interior prompt positions unstamped.
	mut prefill_bits := []u16{len: 8 * hidden}
	for r in 0 .. 8 {
		for j in 0 .. hidden {
			prefill_bits[r * hidden + j] = multimodal.f32_to_f16_bits(f32(r + 1) + f32(j) * 0.25)
		}
	}
	mut mdl := qwen4.Qwen4ExpModel{}
	unsafe {
		mdl.act.hidden = voidptr(prefill_bits.data)
	}
	mut rt_tap_ptr := &rt
	srv_http.record_forward_hidden_taps(mut rt_tap_ptr, &mdl, 0, i64(0), 8)
	// Decode/verify batch of 2 draft rows at positions 8..9 (rows 0..1 of batch).
	mut decode_bits := []u16{len: 2 * hidden}
	for r in 0 .. 2 {
		for j in 0 .. hidden {
			decode_bits[r * hidden + j] = multimodal.f32_to_f16_bits(f32(100 + r) + f32(j) * 0.25)
		}
	}
	unsafe {
		mdl.act.hidden = voidptr(decode_bits.data)
	}
	srv_http.record_forward_hidden_taps(mut rt_tap_ptr, &mdl, 0, i64(8), 2)
	// Ring rows now hold logical positions 4..9 (ring_rows=6); every position must be
	// correctly stamped, including interior prompt positions tapped before batch end.
	for pos in 4 .. 10 {
		row := pos % pool.ring_rows
		assert pool.slots[0].written_pos[row] == i64(pos)
	}
	assert pool.slots[0].max_pos == 9
	prompt := [u32(1), u32(2), u32(3), u32(4), u32(5), u32(6), u32(7), u32(8)]
	assert rt.capture_for_slot(0, prompt, 4)
	// Restoring the page-rounded full-prompt prefix needs rows 4..7, all interior prompt
	// rows that the old single-last-row tap left unstamped.
	assert rt.restore_for_prefix(0, 8, prompt, 4)
	restored := rt.pool.read_window(0, i64(4), 4)!
	assert restored.len == 4 * hidden
	for i in 0 .. 4 {
		pos := 4 + i
		for j in 0 .. hidden {
			want := multimodal.f16_bits_to_f32(multimodal.f32_to_f16_bits(f32(pos + 1) + f32(j) * 0.25))
			assert restored[i * hidden + j] == want
		}
	}
	// A different cached prefix identity still fails closed.
	mut wrong := prompt.clone()
	wrong[5] = u32(99)
	assert !rt.restore_for_prefix(0, 8, wrong, 4)
}

fn test_draft_window_capture_restore_binds_page_rounded_prefix() {
	hidden := 2
	mut pool := sched_infra.new_gdn_draft_window_pool(2, 8, 4, 4, hidden)!
	mut rt := new_test_draft_runtime(pool)
	mut bits := []u16{len: 14 * hidden}
	for r in 0 .. 14 {
		for j in 0 .. hidden {
			bits[r * hidden + j] = multimodal.f32_to_f16_bits(f32(r + 1) + f32(j) * 0.5)
		}
	}
	mut mdl := qwen4.Qwen4ExpModel{}
	unsafe {
		mdl.act.hidden = voidptr(bits.data)
	}
	mut rt_tap_ptr := &rt
	srv_http.record_forward_hidden_taps(mut rt_tap_ptr, &mdl, 0, i64(0), 14)
	prefix_14 := [u32(10), u32(11), u32(12), u32(13), u32(14), u32(15), u32(16), u32(17), u32(18),
		u32(19), u32(20), u32(21), u32(22), u32(23)]
	assert rt.capture_for_slot(0, prefix_14, 4)
	// Normal radix hit rounds cached_prefix down to the terminal page multiple (12 < prompt len 14):
	// restore must match the page-rounded prefix hash inside the compact terminal snapshot.
	assert rt.restore_for_prefix(0, 12, prefix_14, 4)
	assert rt.pool.slots[0].max_pos == 11
	// A longer incoming prompt sharing the same page-rounded prefix also restores.
	mut longer_16 := prefix_14.clone()
	longer_16 << u32(24)
	longer_16 << u32(25)
	assert rt.restore_for_prefix(0, 12, longer_16, 4)
	// An earlier page boundary outside the compact terminal window returns missing_page_prefix.
	evicted_8 := rt.restore_for_prefix_detailed(0, 8, prefix_14, 4)
	assert !evicted_8.ok && evicted_8.reason == .missing_page_prefix
	// Wrong page size, non-page-aligned cached prefix, unknown page boundary, and
	// mismatched prefix tokens all fail closed.
	assert !rt.restore_for_prefix(0, 12, prefix_14, 3)
	assert !rt.restore_for_prefix(0, 6, prefix_14, 4)
	assert !rt.restore_for_prefix(0, 16, prefix_14, 4)
	mut mismatch := prefix_14.clone()
	mismatch[10] = u32(999)
	assert !rt.restore_for_prefix(0, 12, mismatch, 4)
}

fn test_draft_window_pool_capture_restore_recycles_across_many_slots() {
	hidden := 2
	mut pool := sched_infra.new_gdn_draft_window_pool(32, 4, 2, 2, hidden)!
	mut rt := new_test_draft_runtime(pool)
	// >16 logical slots: capture each slot's ring while LRU reuse cycles through the host
	// cap, then restore every snapshot after the pool has evicted earlier rings.
	for slot in 0 .. 20 {
		for pos in 0 .. 4 {
			mut row := []f32{len: hidden}
			row[0] = f32(slot * 10 + pos + 1)
			row[1] = f32(slot * 10 + pos + 2)
			rt.pool.write_tap(slot, i64(pos), row)!
		}
		prompt := [u32(slot + 1), u32(slot + 2), u32(slot + 3), u32(slot + 4)]
		assert rt.capture_for_slot(slot, prompt, 2)
	}
	assert rt.pool.resident_slots <= rt.pool.max_resident_slots
	for slot in 0 .. 20 {
		prompt := [u32(slot + 1), u32(slot + 2), u32(slot + 3), u32(slot + 4)]
		assert rt.restore_for_prefix(slot, 4, prompt, 2)
		restored := rt.pool.read_window(slot, i64(0), 4)!
		assert restored.len == 4 * hidden
		// Window ending at cached prefix 4 with draft_window 4 holds positions 0..3.
		for pos in 0 .. 4 {
			assert restored[pos * hidden] == f32(slot * 10 + pos + 1)
			assert restored[pos * hidden + 1] == f32(slot * 10 + pos + 2)
		}
	}
}

fn test_draft_window_failed_tap_drain_clears_pending_and_isolates_slots() {
	mut pool := sched_infra.new_gdn_draft_window_pool(20, 2, 2, 2, 2)!
	mut rt := new_test_draft_runtime(pool)
	depth := 4
	rt.tap_depth = depth
	rt.tap_pending = []bool{len: depth, init: false}
	rt.tap_slot = []int{len: depth, init: -1}
	rt.tap_pos = []i64{len: depth, init: i64(-1)}
	rt.tap_seq = []u64{len: depth, init: u64(0)}
	rt.tap_done_ev = []cuda.Event{len: depth, init: unsafe { nil }}
	mut good_bits := []u16{len: 2}
	good_bits[0] = multimodal.f32_to_f16_bits(f32(5.0))
	good_bits[1] = multimodal.f32_to_f16_bits(f32(6.0))
	rt.tap_host = []voidptr{len: depth, init: unsafe { nil }}
	rt.tap_host[0] = voidptr(good_bits.data)
	rt.tap_host[1] = voidptr(good_bits.data)
	// Index 0: an invalid slot makes write_tap fail; the pending entry must still clear.
	rt.tap_pending[0] = true
	rt.tap_slot[0] = 999
	rt.tap_pos[0] = 0
	rt.tap_seq[0] = 1
	mut drain_failed := false
	rt.drain_tap_slot(0) or {
		drain_failed = true
	}
	assert drain_failed
	assert !rt.tap_pending[0]
	assert rt.tap_slot[0] == -1
	assert rt.tap_pos[0] == i64(-1)
	assert rt.tap_dropped == 1
	// Same slot: a failing tap (negative pos rejected by write_tap) must not block a valid
	// sibling pending tap; both pending entries clear and the valid one lands in the ring.
	rt.tap_pending[0] = true
	rt.tap_slot[0] = 0
	rt.tap_pos[0] = i64(-1)
	rt.tap_seq[0] = 2
	rt.tap_pending[1] = true
	rt.tap_slot[1] = 0
	rt.tap_pos[1] = 5
	rt.tap_seq[1] = 3
	mut pending_failed := false
	rt.drain_pending_taps_for_slot(0) or {
		pending_failed = true
	}
	assert pending_failed
	assert !rt.tap_pending[0]
	assert !rt.tap_pending[1]
	assert rt.tap_slot[1] == -1
	// The valid tap still landed in the ring despite the sibling failure.
	assert rt.pool.slots[0].written_pos[5 % rt.pool.ring_rows] == 5
	assert rt.pool.slots[0].max_pos == 5
	assert rt.tap_dropped == 2
	// Subsequent slots remain usable (no wedged global drain state).
	mut row := []f32{len: 2}
	row[0] = f32(7.0)
	row[1] = f32(8.0)
	for slot in 0 .. 18 {
		rt.pool.write_tap(slot, 1, row)!
	}
	assert rt.pool.resident_slots <= rt.pool.max_resident_slots
}

fn test_draft_window_done_event_failure_quarantines_or_commits_without_reuse() {
	mut pool := sched_infra.new_gdn_draft_window_pool(2, 4, 2, 2, 2)!
	mut rt := new_test_draft_runtime(pool)
	depth := 1
	rt.tap_depth = depth
	rt.tap_pending = []bool{len: depth, init: false}
	rt.tap_slot = []int{len: depth, init: -1}
	rt.tap_pos = []i64{len: depth, init: i64(-1)}
	rt.tap_seq = []u64{len: depth, init: u64(0)}
	rt.tap_unresolved = []bool{len: depth, init: false}
	mut good_bits := []u16{len: 2}
	good_bits[0] = multimodal.f32_to_f16_bits(f32(9.0))
	good_bits[1] = multimodal.f32_to_f16_bits(f32(10.0))
	rt.tap_host = []voidptr{len: depth, init: unsafe { nil }}
	rt.tap_host[0] = voidptr(good_bits.data)
	// Event record failed (rc_done != 0) AND synchronizing the DMA stream failed:
	// the tap is counted dropped and the staging index is quarantined so claim never
	// reuses an in-flight buffer.
	rt.handle_failed_done_event(0, 0, 4, 1, 1)
	assert rt.tap_dropped == 1
	assert rt.tap_unresolved[0]
	assert !rt.tap_pending[0]
	assert rt.taps == 0
	assert rt.pool.slots[0].written_pos.len == 0
	assert rt.claim_staging_index() == -1
	// Reset the runtime for the recoverable path: event record failed but the DMA
	// stream synchronized successfully, so the staged tap is committed directly, no
	// drop is counted, and the index is immediately reusable.
	rt.tap_dropped = 0
	rt.tap_unresolved[0] = false
	rt.tap_next = 0
	rt.handle_failed_done_event(0, 0, 5, 1, 0)
	assert rt.tap_dropped == 0
	assert !rt.tap_unresolved[0]
	assert !rt.tap_pending[0]
	assert rt.taps == 1
	assert rt.pool.slots[0].written_pos[5 % rt.pool.ring_rows] == 5
	assert rt.pool.slots[0].max_pos == 5
	assert rt.claim_staging_index() == 0
}

fn test_prompt_logprobs_chunk_cap_and_full_row_bounds() {
	mut mdl := qwen4.Qwen4ExpModel{}
	// Zero/negative vocab fails closed.
	assert srv_http.lm_head_logits_chunk_cap(&mdl, 0) == 0
	assert srv_http.lm_head_logits_chunk_cap(&mdl, -16) == 0
	// Base 32 MiB / (vocab * 4): for vocab=1024 -> 8192 rows; for huge vocab -> floor of 1.
	assert srv_http.lm_head_logits_chunk_cap(&mdl, 1024) == 8192
	assert srv_http.lm_head_logits_chunk_cap(&mdl, 32 * 1024 * 1024) == 1
	// Aliased prefill head tightens chunk_cap when scratch_bytes yields fewer rows.
	mut arenas := &q4rt.Qwen4Arenas{}
	arenas.prefill_head_alias_plan = q4infra.PrefillHeadAliasPlan{
		enabled:       true
		aliased:       true
		scratch_bytes: u64(4 * (1024 * 2 + 1))
	}
	mdl.arenas = arenas
	assert srv_http.lm_head_logits_chunk_cap(&mdl, 1024) == 4

	mut dummy_logits := f32(0.0)
	mut dummy_stream := int(0)
	lp := voidptr(&dummy_logits)
	sp := voidptr(&dummy_stream)
	// Dry run, non-CUDA, nil logits, nil stream all fail closed.
	assert !srv_http.can_read_full_prompt_logits_row(true, true, lp, sp, 1024, 4, 4, 0, 0)
	assert !srv_http.can_read_full_prompt_logits_row(false, false, lp, sp, 1024, 4, 4, 0, 0)
	assert !srv_http.can_read_full_prompt_logits_row(false, true, unsafe { nil }, sp, 1024, 4, 4, 0, 0)
	assert !srv_http.can_read_full_prompt_logits_row(false, true, lp, unsafe { nil }, 1024, 4, 4, 0, 0)
	// Multi-chunk prefill (pre_toks.len > chunk_cap) MUST NOT index mdl.act.logits.
	assert !srv_http.can_read_full_prompt_logits_row(false, true, lp, sp, 1024, 5, 4, 0, 0)
	assert !srv_http.can_read_full_prompt_logits_row(false, true, lp, sp, 1024, 5, 4, 0, 4)
	// Single-chunk prefill (pre_toks.len <= chunk_cap) allows k == 0 at start_pos == 0.
	assert srv_http.can_read_full_prompt_logits_row(false, true, lp, sp, 1024, 4, 4, 0, 0)
	assert srv_http.can_read_full_prompt_logits_row(false, true, lp, sp, 1024, 4, 4, 0, 3)
	// Out-of-bounds k or negative position rejected.
	assert !srv_http.can_read_full_prompt_logits_row(false, true, lp, sp, 1024, 4, 4, 0, 4)
	assert !srv_http.can_read_full_prompt_logits_row(false, true, lp, sp, 1024, 4, 4, 0, -1)
	assert !srv_http.can_read_full_prompt_logits_row(false, true, lp, sp, 1024, 4, 4, -1, 0)

	// Verify start_pos == 0, k == 0 selection from gather_prompt_logprobs_from_logits:
	// index 0 is the dummy prompt_ids[0] entry; index 1 is the actual logprob for prompt_ids[1].
	prompt := [u32(0), u32(2), u32(1)]
	row0 := [f32(0.0), f32(1.0), f32(3.0)]
	g0 := srv_http.gather_prompt_logprobs_from_logits(prompt, 0, [row0], 2)
	assert g0.len == 2
	assert g0[0].token_id == u32(0)
	assert g0[1].token_id == u32(2)
	assert g0[1].rank == 1
	assert g0[1].logprob < f32(0.0)
	g1 := srv_http.gather_prompt_logprobs_from_logits(prompt, 1, [row0], 2)
	assert g1.len == 1
	assert g1[0].token_id == u32(1)
}

fn test_draft_window_restore_discards_stale_pending_taps_and_counts_failures() {
	hidden := 2
	mut pool := sched_infra.new_gdn_draft_window_pool(2, 4, 2, 2, hidden)!
	mut rt := new_test_draft_runtime(pool)
	for pos in 0 .. 4 {
		rt.pool.write_tap(0, i64(pos), [f32(pos + 1), f32(pos + 2)])!
	}
	prompt := [u32(10), u32(11), u32(12), u32(13)]
	assert rt.capture_for_slot(0, prompt, 2)

	// Queue a stale pending tap for slot 0 and an unrelated pending tap for slot 1.
	rt.tap_depth = 2
	rt.tap_pending = [true, true]
	rt.tap_slot = [0, 1]
	rt.tap_pos = [i64(0), i64(0)]
	rt.tap_seq = [u64(1), u64(2)]
	rt.tap_done_ev = [cuda.Event(unsafe { nil }), cuda.Event(unsafe { nil })]
	rt.tap_unresolved = [false, false]

	// Restoring slot 0 must discard pending taps targeting slot 0 without touching slot 1.
	assert rt.restore_for_prefix(0, 4, prompt, 2)
	assert !rt.tap_pending[0]
	assert rt.tap_slot[0] == -1
	assert rt.tap_pos[0] == i64(-1)
	assert rt.tap_seq[0] == u64(0)
	assert rt.tap_pending[1]
	assert rt.tap_slot[1] == 1

	// Post-hash failures must all increment restore_failures.
	before_fail := rt.restore_failures
	// 1. Corrupted shape (ring_rows mismatch).
	orig0 := rt.snapshots[0]
	rt.snapshots[0] = sched_infra.DraftWindowSnapshot{
		...orig0
		snap: sched_infra.DraftWindowRingSlot{
			...orig0.snap
			ring_rows: orig0.snap.ring_rows + 1
		}
	}
	assert !rt.restore_for_prefix(0, 4, prompt, 2)
	assert rt.restore_failures == before_fail + 1

	// 2. Corrupted max_pos (cannot cover cached_prefix).
	assert rt.capture_for_slot(0, prompt, 2)
	orig1 := rt.snapshots[0]
	rt.snapshots[0] = sched_infra.DraftWindowSnapshot{
		...orig1
		snap: sched_infra.DraftWindowRingSlot{
			...orig1.snap
			max_pos: i64(1)
		}
	}
	assert !rt.restore_for_prefix(0, 4, prompt, 2)
	assert rt.restore_failures == before_fail + 2

	// 3. Corrupted written_pos stamp mismatch.
	assert rt.capture_for_slot(0, prompt, 2)
	orig2 := rt.snapshots[0]
	mut bad_wp := orig2.snap.written_pos.clone()
	bad_wp[0] = i64(999)
	rt.snapshots[0] = sched_infra.DraftWindowSnapshot{
		...orig2
		snap: sched_infra.DraftWindowRingSlot{
			...orig2.snap
			written_pos: bad_wp
		}
	}
	assert !rt.restore_for_prefix(0, 4, prompt, 2)
	assert rt.restore_failures == before_fail + 3
}

fn test_draft_window_close_and_handler_close_resources() {
	mut pool := sched_infra.new_gdn_draft_window_pool(2, 4, 2, 2, 2)!
	mut rt := new_test_draft_runtime(pool)
	rt.tap_depth = 2
	rt.tap_pending = [true, false]
	rt.tap_slot = [0, -1]
	rt.tap_pos = [i64(3), i64(-1)]
	rt.tap_seq = [u64(1), u64(0)]
	rt.tap_unresolved = [false, false]

	mut cfg_store := config.new_config_store(config.RuntimeConfig{})
	mut pt := core.new_page_table(8, 4, false, false)
	mut h := srv_http.new_handler(mut cfg_store, mut pt, srv_http.ServerOptions{})
	defer {
		if h.owner != unsafe { nil } {
			h.owner.stop()
		}
	}
	h.draft_windows = &rt
	h.close_resources()
	assert h.owner == unsafe { nil }
	assert h.draft_windows == unsafe { nil }
	assert !rt.enabled
	assert rt.tap_depth == 0
	assert rt.tap_pending.len == 0
	// Idempotent second close must not panic.
	rt.close()
}

fn test_capture_draft_window_for_job_skips_reassigned_slot() {
	mut cfg_store := config.new_config_store(config.RuntimeConfig{})
	mut pt := core.new_page_table(16, 2, false, false)
	mut h := srv_http.new_handler(mut cfg_store, mut pt, srv_http.ServerOptions{})
	// Stop the background owner loop before mutating h.sched directly from the test thread
	// so OwnerLoop.run cannot race with direct submit_request/cancel_request calls.
	if h.owner != unsafe { nil } {
		h.owner.stop()
		h.owner = unsafe { nil }
	}
	defer {
		h.close_resources()
	}
	mut pool := sched_infra.new_gdn_draft_window_pool(2, 4, 2, 2, 2)!
	mut rt := new_test_draft_runtime(pool)
	h.draft_windows = &rt

	// Job 1 owns slot 0 with taps for prompt_a.
	jid1 := h.sched.submit_request(sched_core.SubmitReq{
		prompt_tokens:  [u32(10), u32(11), u32(12), u32(13)]
		max_new_tokens: 4
	})!
	mut slot1 := -1
	for j in h.sched.jobs {
		if j.id == jid1 {
			slot1 = j.gdn_slot
			break
		}
	}
	assert slot1 >= 0
	for pos in 0 .. 4 {
		rt.pool.write_tap(slot1, i64(pos), [f32(pos + 1), f32(pos + 2)])!
	}
	prompt_a := [u32(10), u32(11), u32(12), u32(13)]
	h.capture_draft_window_for_job(jid1, prompt_a, 2)
	assert rt.restore_for_prefix(slot1, 4, prompt_a, 2)

	// Cancel job 1 and reassign slot to job 2 with different taps.
	h.sched.cancel_request(jid1)
	jid2 := h.sched.submit_request(sched_core.SubmitReq{
		prompt_tokens:  [u32(20), u32(21), u32(22), u32(23)]
		max_new_tokens: 4
	})!
	assert jid2 != jid1
	for pos in 0 .. 4 {
		rt.pool.write_tap(slot1, i64(pos), [f32(100 + pos), f32(200 + pos)])!
	}
	// Late capture attempt for finished jid1 must NOT snapshot job 2's hidden states under prompt_b.
	prompt_b := [u32(90), u32(91), u32(92), u32(93)]
	h.capture_draft_window_for_job(jid1, prompt_b, 2)
	assert !rt.restore_for_prefix(slot1, 4, prompt_b, 2)
	assert rt.restore_for_prefix(slot1, 4, prompt_a, 2)
}

fn test_pin_multimodal_failure_cancels_job_and_cleans_fwd_state() {
	mut cfg_store := config.new_config_store(config.RuntimeConfig{})
	mut pt := core.new_page_table(16, 4, false, false)
	mut h := srv_http.new_handler(mut cfg_store, mut pt, srv_http.ServerOptions{})
	defer {
		if h.owner != unsafe { nil } {
			h.owner.stop()
		}
		h.close_resources()
	}
	params := policy.SamplerParams{
		max_tokens: 4
	}
	loop_dec := policy.LoopDecision{}
	extras := infra.RequestForwardExtras{
		image_spans: [
			contracts.ImageEmbedSpan{
				img_hash:   u64(0x1234)
				start_pos:  0
				num_tokens: 2
			},
		]
	}
	// Sync path: pinning fails because model/vision cache is unavailable; job must be cancelled
	// and fwd_state must have zero orphaned entries.
	_, _, _, _, _, fin_sync, _, _, _, _, _, _, _ := h.run_scheduled_request_full_meta('hello',
		&params, loop_dec, false, '', '', &extras)
	assert fin_sync == 'error'
	mut sync_jobs_len := -1
	if h.owner != unsafe { nil } {
		mut sched_ref := h.sched
		mut len_ref := &sync_jobs_len
		h.owner.run_barrier(fn [sched_ref, mut len_ref] () {
			unsafe {
				*len_ref = sched_ref.jobs.len
			}
		})
	} else {
		sync_jobs_len = h.sched.jobs.len
	}
	assert sync_jobs_len == 0
	assert h.fwd_state.jobs.len == 0

	// Stream path: same contract.
	_, _, _, _, fin_stream, _, _, _ := h.stream_scheduled_request_with_cache('hello', &params,
		loop_dec, false, '', '', &extras, fn (_ int) bool {
		return true
	}, fn (_ parser.StreamDelta) bool {
		return true
	})
	assert fin_stream == 'error'
	mut stream_jobs_len := -1
	if h.owner != unsafe { nil } {
		mut sched_ref := h.sched
		mut len_ref := &stream_jobs_len
		h.owner.run_barrier(fn [sched_ref, mut len_ref] () {
			unsafe {
				*len_ref = sched_ref.jobs.len
			}
		})
	} else {
		stream_jobs_len = h.sched.jobs.len
	}
	assert stream_jobs_len == 0
	assert h.fwd_state.jobs.len == 0
}

fn test_draft_window_runtime_ensure_slot_capacity_grows_and_preserves() {
	mut d := new_test_draft_runtime(sched_infra.GdnDraftWindowPool{
		ring_rows:    4
		hidden_dim:   8
		draft_window: 2
		slots:        [
			sched_infra.DraftWindowRingSlot{
				ring_rows:    4
				hidden_dim:   8
				draft_window: 2
				max_pos:      7
			},
		]
		last_used:    [u64(42)]
	})
	if _ := d.ensure_slot_capacity(0) {
		assert false, 'slot_cap <= 0 must fail closed'
	}
	d.ensure_slot_capacity(4) or { panic(err) }
	assert d.pool.slots.len == 4
	assert d.pool.last_used.len == 4
	assert d.pool.slots[0].max_pos == 7
	assert d.pool.last_used[0] == 42
	assert d.pool.slots[3].max_pos == -1
	assert d.pool.last_used[3] == 0
	// Calling with smaller cap is a no-op that preserves existing slots.
	d.ensure_slot_capacity(2) or { panic(err) }
	assert d.pool.slots.len == 4
}
