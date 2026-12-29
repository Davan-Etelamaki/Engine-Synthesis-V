module infra

import scheduler.policy

// Double-buffered overlap scheduler (BufferSlot A/B) and pipelined RoundRunner
// tail-split / packed multi-slot MTP / row-copy / adaptive plain lane selector.

pub enum BufferSlot {
	slot_a
	slot_b
}

pub fn (s BufferSlot) flip() BufferSlot {
	return if s == .slot_a { BufferSlot.slot_b } else { BufferSlot.slot_a }
}

pub enum RoundLaneMode {
	lane_plain
	pipe_tail_split
	mtp_pack
	rowcopy
}

pub struct OverlapBatchSlot {
pub mut:
	slot        BufferSlot = .slot_a
	step_index  int
	prefill_ids []int
	decode_ids  []int
	draft_width int
	lane_mode   RoundLaneMode = .lane_plain
	prepared    bool
	committed   bool
}

pub struct RoundTailPlan {
pub:
	head_prefill_toks int
	tail_prefill_toks int
	decode_rows       int
	total_rows        int
	split_active      bool
}

// plan_round_tail_split partitions a mixed prefill+decode round so decode rows
// always fit inside chunk_cap and any excess prefill tokens defer cleanly to
// the next buffered slot.
pub fn plan_round_tail_split(total_prefill_toks int, decode_rows int, chunk_cap int) RoundTailPlan {
	pre := if total_prefill_toks > 0 { total_prefill_toks } else { 0 }
	dec := if decode_rows > 0 { decode_rows } else { 0 }
	cap := if chunk_cap > 0 { chunk_cap } else { pre + dec }
	if pre == 0 || dec == 0 {
		head := if pre > cap { cap } else { pre }
		tail := pre - head
		return RoundTailPlan{
			head_prefill_toks: head
			tail_prefill_toks: tail
			decode_rows:       dec
			total_rows:        head + dec
			split_active:      tail > 0
		}
	}
	avail_for_pre := if cap > dec { cap - dec } else { 0 }
	head := if pre > avail_for_pre { avail_for_pre } else { pre }
	tail := pre - head
	return RoundTailPlan{
		head_prefill_toks: head
		tail_prefill_toks: tail
		decode_rows:       dec
		total_rows:        head + dec
		split_active:      tail > 0 || (head > 0 && dec > 0)
	}
}

pub struct OverlapStats {
pub:
	active_slot     BufferSlot
	total_rounds    u64
	bubbles_avoided u64
	tail_split_cnt  u64
	mtp_pack_cnt    u64
	rowcopy_cnt     u64
	plain_cnt       u64
	last_lead_ns    i64
	pacer_overruns  u64
}

pub struct OverlapScheduler {
pub mut:
	slots           [2]OverlapBatchSlot
	active          BufferSlot = .slot_a
	in_flight       bool
	total_rounds    u64
	bubbles_avoided u64
	tail_split_cnt  u64
	mtp_pack_cnt    u64
	rowcopy_cnt     u64
	plain_cnt       u64
	pacer           policy.LateCommitPacer = policy.new_late_commit_pacer()
	last_lead_ns    i64
}

pub fn new_overlap_scheduler() OverlapScheduler {
	return OverlapScheduler{
		slots:  [
			OverlapBatchSlot{ slot: .slot_a },
			OverlapBatchSlot{ slot: .slot_b },
		]!
		active: .slot_a
		pacer:  policy.new_late_commit_pacer()
	}
}

// observe_step_timing updates the embedded LateCommitPacer from measured host
// staging and step durations, shrinking lead_factor by 0.9 on overrun.
pub fn (mut o OverlapScheduler) observe_step_timing(host_launch_ns i64, step_dur_ns i64, overrun bool) i64 {
	o.last_lead_ns = o.pacer.observe_step(host_launch_ns, step_dur_ns, overrun)
	return o.last_lead_ns
}

// can_late_commit_prompt reports whether remaining_step_ns covers the current
// LateCommitPacer lead window so a newly arrived prompt can join behind step N.
pub fn (o &OverlapScheduler) can_late_commit_prompt(remaining_step_ns i64, host_launch_ns i64, step_dur_ns i64) bool {
	return o.pacer.can_late_commit(remaining_step_ns, host_launch_ns, step_dur_ns)
}

// select_round_lane chooses the execution lane for a prepared batch:
//   - mtp_pack: >=2 decode rows with MTP enabled and healthy acceptance rate
//   - pipe_tail_split: concurrent prefill + decode rows
//   - rowcopy: >=2 plain decode rows without speculation
//   - lane_plain: fallback when single row or low acceptance rate
pub fn select_round_lane(prefill_n int, decode_n int, draft_width int, has_mtp bool, accept_rate f64) RoundLaneMode {
	if decode_n >= 2 && has_mtp && draft_width > 0 && accept_rate >= 0.35 {
		return .mtp_pack
	}
	if prefill_n > 0 && decode_n > 0 {
		return .pipe_tail_split
	}
	if decode_n >= 2 && draft_width == 0 {
		return .rowcopy
	}
	return .lane_plain
}

// prepare_next stages the next batch into the inactive buffer slot (A <-> B)
// while the active slot is in flight, eliminating host-side prep bubbles.
pub fn (mut o OverlapScheduler) prepare_next(step_index int, prefill_ids []int, decode_ids []int, draft_width int, has_mtp bool, accept_rate f64) OverlapBatchSlot {
	next_slot := if o.in_flight { o.active.flip() } else { o.active }
	idx := int(next_slot)
	mode := select_round_lane(prefill_ids.len, decode_ids.len, draft_width, has_mtp, accept_rate)
	staged := OverlapBatchSlot{
		slot:        next_slot
		step_index:  step_index
		prefill_ids: prefill_ids.clone()
		decode_ids:  decode_ids.clone()
		draft_width: draft_width
		lane_mode:   mode
		prepared:    true
		committed:   false
	}
	o.slots[idx] = staged
	if o.in_flight {
		o.bubbles_avoided++
	}
	o.in_flight = true
	return staged
}

// commit_and_swap finishes the active round, accounts its lane mode, and flips
// the active buffer slot to the pre-staged partner slot.
pub fn (mut o OverlapScheduler) commit_and_swap() OverlapBatchSlot {
	cur_idx := int(o.active)
	mut cur := o.slots[cur_idx]
	if cur.prepared && !cur.committed {
		cur.committed = true
		o.slots[cur_idx] = cur
		o.total_rounds++
		match cur.lane_mode {
			.pipe_tail_split { o.tail_split_cnt++ }
			.mtp_pack { o.mtp_pack_cnt++ }
			.rowcopy { o.rowcopy_cnt++ }
			.lane_plain { o.plain_cnt++ }
		}
	}
	next_slot := o.active.flip()
	o.active = next_slot
	next_idx := int(next_slot)
	o.in_flight = o.slots[next_idx].prepared && !o.slots[next_idx].committed
	return cur
}

pub fn (o &OverlapScheduler) stats() OverlapStats {
	return OverlapStats{
		active_slot:     o.active
		total_rounds:    o.total_rounds
		bubbles_avoided: o.bubbles_avoided
		tail_split_cnt:  o.tail_split_cnt
		mtp_pack_cnt:    o.mtp_pack_cnt
		rowcopy_cnt:     o.rowcopy_cnt
		plain_cnt:       o.plain_cnt
		last_lead_ns:    o.last_lead_ns
		pacer_overruns:  o.pacer.overrun_count
	}
}
