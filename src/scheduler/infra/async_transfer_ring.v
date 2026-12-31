module infra

import contracts
import sys

// Async DMA transfer ring and CUDA Graph shared-pool capture guard:
// - 3-priority AsyncTransferRing (urgent/normal/background) + CancelEpoch
//   generation counter + bit-63 fault sentinel for lock-free DMA safety.
// - Single-capture-stream shared-pool CUDA Graph guard + graph_max_tokens=10240 cap.

pub const transfer_completion_fault_bit = u64(1) << 63
pub const transfer_cache_line_bytes = 64
pub const graph_max_tokens = contracts.graph_max_tokens
const transfer_completions_min_cap = 1024
const transfer_completions_max_half_cap = 536870911
const transfer_completions_max_cap = transfer_completions_max_half_cap * 2

fn (r &AsyncTransferRing) completions_cap() int {
	if r.per_tier_cap <= 0 {
		return transfer_completions_min_cap
	}
	if r.per_tier_cap > transfer_completions_max_half_cap {
		return transfer_completions_max_cap
	}
	scaled := r.per_tier_cap * 2
	return if scaled > transfer_completions_min_cap {
		scaled
	} else {
		transfer_completions_min_cap
	}
}

// ============================================================================
// 3-Priority AsyncTransferRing + CancelEpoch + Bit-63 Fault Sentinel
// ============================================================================

pub enum TransferPriority {
	urgent
	normal
	background
}

pub enum TransferDirection {
	disk_to_host
	host_to_dev
	disk_to_dev
	dev_to_host
}

pub enum TransferStatus {
	queued
	in_flight
	completed
	faulted
	cancelled
}

pub struct TransferCommand {
pub:
	id         u64
	priority   TransferPriority
	direction  TransferDirection
	epoch      u64
	src_addr   u64
	dst_addr   u64
	size_bytes u64
pub mut:
	bounce_slot  int
	cookie_value u64
	status       TransferStatus
}

// make_completion_cookie encodes a 63-bit completion sequence ID and reserves
// bit 63 as the hardware/DMA fault sentinel so consumers never read corrupted
// payloads after an I/O or device error.
pub fn make_completion_cookie(seq u64, faulted bool) u64 {
	masked := seq & (~transfer_completion_fault_bit)
	if faulted {
		return masked | transfer_completion_fault_bit
	}
	return masked
}

pub fn completion_cookie_is_fault(cookie u64) bool {
	return (cookie & transfer_completion_fault_bit) != 0
}

pub fn completion_cookie_seq(cookie u64) u64 {
	return cookie & (~transfer_completion_fault_bit)
}

fn next_pow2_int(n int) int {
	mut p := 1
	for p < n {
		p <<= 1
	}
	return p
}

struct TransferTierRing {
mut:
	buf  []TransferCommand
	mask u64
	head u64
	tail u64
	cap  int
}

fn new_transfer_tier_ring(cap int) TransferTierRing {
	ring_cap := next_pow2_int(if cap > 0 { cap } else { 1 })
	return TransferTierRing{
		buf:  []TransferCommand{len: ring_cap}
		mask: u64(ring_cap - 1)
		head: 0
		tail: 0
		cap:  cap
	}
}

@[inline]
pub fn (q &TransferTierRing) len() int {
	return int(q.tail - q.head)
}

@[inline]
fn (mut q TransferTierRing) push(cmd &TransferCommand) {
	q.buf[int(q.tail & q.mask)] = *cmd
	q.tail++
}

fn pop_eligible_from_tier(mut q TransferTierRing, filter_epoch bool, allow_d2d bool, cancel_epoch u64) (?TransferCommand, u64, bool) {
	mut dropped := u64(0)
	for q.head < q.tail {
		front := q.buf[int(q.head & q.mask)]
		if filter_epoch && front.epoch < cancel_epoch {
			q.head++
			dropped++
			continue
		}
		if allow_d2d || front.direction != .disk_to_dev {
			q.head++
			return front, dropped, false
		}
		// Head is a disk_to_dev command and bounce_slots_free == 0:
		// scan ahead for the first non-disk_to_dev command to avoid head-of-line blocking.
		for pos := q.head + 1; pos < q.tail; pos++ {
			cand := q.buf[int(pos & q.mask)]
			if filter_epoch && cand.epoch < cancel_epoch {
				continue
			}
			if cand.direction != .disk_to_dev {
				for p := pos; p > q.head; p-- {
					q.buf[int(p & q.mask)] = q.buf[int((p - 1) & q.mask)]
				}
				q.head++
				return cand, dropped, true
			}
		}
		return none, dropped, true
	}
	return none, dropped, false
}

pub struct AsyncTransferRing {
pub:
	per_tier_cap       int
	bounce_slots_total int
pub mut:
	bounce_slots_free         int
	free_bounce_slots         []int
	cancel_epoch              u64
	next_cmd_id               u64
	urgent_ring               TransferTierRing
	normal_ring               TransferTierRing
	background_ring           TransferTierRing
	in_flight_h2d             []TransferCommand
	in_flight_d2h             []TransferCommand
	completions               map[u64]u64
	dropped_stale_count       u64
	evicted_completions_count u64
	fault_count               u64
	completed_count           u64
}

pub fn new_async_transfer_ring(per_tier_cap int, bounce_slots int) !AsyncTransferRing {
	if per_tier_cap <= 0 {
		return error('per_tier_cap must be positive, got ${per_tier_cap}')
	}
	if bounce_slots < 0 {
		return error('bounce_slots must be non-negative, got ${bounce_slots}')
	}
	mut free_bounce_slots := []int{cap: bounce_slots}
	for i := bounce_slots - 1; i >= 0; i-- {
		free_bounce_slots << i
	}
	return AsyncTransferRing{
		per_tier_cap:       per_tier_cap
		bounce_slots_total: bounce_slots
		bounce_slots_free:  bounce_slots
		free_bounce_slots:  free_bounce_slots
		cancel_epoch:       1
		next_cmd_id:        1
		urgent_ring:        new_transfer_tier_ring(per_tier_cap)
		normal_ring:        new_transfer_tier_ring(per_tier_cap)
		background_ring:    new_transfer_tier_ring(per_tier_cap)
		completions:        map[u64]u64{}
	}
}

pub fn (mut r AsyncTransferRing) enqueue(priority TransferPriority, direction TransferDirection, src_addr u64, dst_addr u64, size_bytes u64) !u64 {
	if size_bytes == 0 {
		return error('transfer size_bytes must be positive')
	}
	match priority {
		.urgent {
			if r.urgent_ring.len() >= r.per_tier_cap {
				return error('urgent transfer ring full (cap=${r.per_tier_cap})')
			}
		}
		.normal {
			if r.normal_ring.len() >= r.per_tier_cap {
				return error('normal transfer ring full (cap=${r.per_tier_cap})')
			}
		}
		.background {
			if r.background_ring.len() >= r.per_tier_cap {
				return error('background transfer ring full (cap=${r.per_tier_cap})')
			}
		}
	}
	id := r.next_cmd_id
	r.next_cmd_id++
	cmd := TransferCommand{
		id:           id
		priority:     priority
		direction:    direction
		epoch:        r.cancel_epoch
		src_addr:     src_addr
		dst_addr:     dst_addr
		size_bytes:   size_bytes
		bounce_slot:  -1
		cookie_value: 0
		status:       .queued
	}
	match priority {
		.urgent { r.urgent_ring.push(&cmd) }
		.normal { r.normal_ring.push(&cmd) }
		.background { r.background_ring.push(&cmd) }
	}
	return id
}

// advance_cancel_epoch increments the generation counter in O(1) zero-alloc
// and invalidates all stale queued normal/background commands while strictly
// preserving urgent commands.
pub fn (mut r AsyncTransferRing) advance_cancel_epoch() u64 {
	r.cancel_epoch++
	n_stale := r.normal_ring.len()
	if n_stale > 0 {
		r.dropped_stale_count += u64(n_stale)
		r.normal_ring.head = r.normal_ring.tail
	}
	b_stale := r.background_ring.len()
	if b_stale > 0 {
		r.dropped_stale_count += u64(b_stale)
		r.background_ring.head = r.background_ring.tail
	}
	return r.cancel_epoch
}

// dispatch_next dequeues in strict priority order (urgent > normal > background),
// reserves a bounce slot for fused disk_to_dev transfers without head-of-line
// blocking non-disk_to_dev transfers when bounce_slots_free == 0, and routes
// dev_to_host onto the dedicated full-duplex D2H lane.
pub fn (mut r AsyncTransferRing) dispatch_next() !TransferCommand {
	allow_d2d := r.free_bounce_slots.len > 0
	mut saw_blocked_d2d := false
	mut cmd := TransferCommand{}
	mut found := false

	u_cmd, u_drop, u_blk := pop_eligible_from_tier(mut r.urgent_ring, false, allow_d2d,
		r.cancel_epoch)
	r.dropped_stale_count += u_drop
	if u_blk {
		saw_blocked_d2d = true
	}
	if c := u_cmd {
		cmd = c
		found = true
	}
	if !found {
		n_cmd, n_drop, n_blk := pop_eligible_from_tier(mut r.normal_ring, true, allow_d2d,
			r.cancel_epoch)
		r.dropped_stale_count += n_drop
		if n_blk {
			saw_blocked_d2d = true
		}
		if c := n_cmd {
			cmd = c
			found = true
		}
	}
	if !found {
		b_cmd, b_drop, b_blk := pop_eligible_from_tier(mut r.background_ring, true, allow_d2d,
			r.cancel_epoch)
		r.dropped_stale_count += b_drop
		if b_blk {
			saw_blocked_d2d = true
		}
		if c := b_cmd {
			cmd = c
			found = true
		}
	}
	if !found {
		if saw_blocked_d2d {
			return error('no free pinned bounce slots for disk_to_dev transfer')
		}
		return error('no eligible transfer commands queued')
	}
	if cmd.direction == .disk_to_dev {
		slot := r.free_bounce_slots.pop()
		r.bounce_slots_free = r.free_bounce_slots.len
		cmd.bounce_slot = slot
	}
	cmd.status = .in_flight
	if cmd.direction == .dev_to_host {
		r.in_flight_d2h << cmd
	} else {
		r.in_flight_h2d << cmd
	}
	return cmd
}

pub fn (mut r AsyncTransferRing) complete_transfer(cmd_id u64, faulted bool) !u64 {
	mut found_idx := -1
	mut is_d2h := false
	for i, c in r.in_flight_h2d {
		if c.id == cmd_id {
			found_idx = i
			is_d2h = false
			break
		}
	}
	if found_idx < 0 {
		for i, c in r.in_flight_d2h {
			if c.id == cmd_id {
				found_idx = i
				is_d2h = true
				break
			}
		}
	}
	if found_idx < 0 {
		return error('transfer cmd_id=${cmd_id} not in flight')
	}
	mut cmd := if is_d2h { r.in_flight_d2h[found_idx] } else { r.in_flight_h2d[found_idx] }
	if is_d2h {
		r.in_flight_d2h.delete(found_idx)
	} else {
		r.in_flight_h2d.delete(found_idx)
	}
	if cmd.direction == .disk_to_dev && cmd.bounce_slot >= 0
		&& cmd.bounce_slot < r.bounce_slots_total {
		r.free_bounce_slots << cmd.bounce_slot
		r.bounce_slots_free = r.free_bounce_slots.len
	}
	cookie := make_completion_cookie(cmd_id, faulted)
	cmd.cookie_value = cookie
	cmd.status = if faulted { TransferStatus.faulted } else { TransferStatus.completed }
	comp_cap := r.completions_cap()
	for cmd_id !in r.completions && r.completions.len >= comp_cap {
		mut oldest_id := u64(0)
		mut has_oldest := false
		for k, _ in r.completions {
			if !has_oldest || k < oldest_id {
				oldest_id = k
				has_oldest = true
			}
		}
		if !has_oldest {
			break
		}
		r.completions.delete(oldest_id)
		r.evicted_completions_count++
		if r.evicted_completions_count == 1 || r.evicted_completions_count % 1024 == 0 {
			eprintln('[async_transfer_ring] warn=completions_cap_evicted evicted_cmd_id=${oldest_id} cap=${comp_cap} new_cmd_id=${cmd_id} total_evicted=${r.evicted_completions_count}')
		}
	}
	r.completions[cmd_id] = cookie
	if faulted {
		r.fault_count++
	} else {
		r.completed_count++
	}
	return cookie
}

// read_completion_payload_safe enforces the bit-63 fault sentinel invariant:
// callers are blocked from consuming any transfer whose completion cookie has
// bit 63 set.
pub fn (mut r AsyncTransferRing) read_completion_payload_safe(cmd_id u64) !u64 {
	cookie := r.completions[cmd_id] or {
		return error('transfer cmd_id=${cmd_id} completion not found (not yet completed, already consumed, or evicted)')
	}
	r.completions.delete(cmd_id)
	if completion_cookie_is_fault(cookie) {
		return error('DMA completion fault sentinel (bit 63) set for cmd_id=${cmd_id}')
	}
	return completion_cookie_seq(cookie)
}

pub fn (r &AsyncTransferRing) pending_counts() (int, int, int) {
	return r.urgent_ring.len(), r.normal_ring.len(), r.background_ring.len()
}

// execute_transfer_lifecycle runs a full enqueue -> dispatch -> complete -> read
// cycle on the ring and returns the verified completion sequence alongside the
// remaining (urgent, normal, background) pending counts.
pub fn (mut r AsyncTransferRing) execute_transfer_lifecycle(priority TransferPriority, direction TransferDirection, src_addr u64, dst_addr u64, size_bytes u64, faulted bool) !(u64, int, int, int) {
	cmd_id := r.enqueue(priority, direction, src_addr, dst_addr, size_bytes)!
	dispatched := r.dispatch_next()!
	if dispatched.id != cmd_id {
		return error('transfer dispatch ordering mismatch: expected=${cmd_id} got=${dispatched.id}')
	}
	cookie := r.complete_transfer(cmd_id, faulted)!
	if faulted && !completion_cookie_is_fault(cookie) {
		return error('expected fault sentinel bit for cmd_id=${cmd_id}')
	}
	seq := r.read_completion_payload_safe(cmd_id)!
	// Real data movement: a non-faulted transfer copies size_bytes from src_addr
	// to dst_addr before the caller consumes the destination buffer. Faulted
	// transfers never copy and fail at the fault-sentinel read above.
	if !faulted && size_bytes > 0 {
		if src_addr == 0 || dst_addr == 0 {
			return error('transfer lifecycle requires non-zero src/dst addresses')
		}
		unsafe { sys.c_memcpy(voidptr(dst_addr), voidptr(src_addr), size_bytes) }
	}
	u, n, b := r.pending_counts()
	return seq, u, n, b
}

// ============================================================================
// Single-Capture-Stream Shared-Pool CUDA Graph Guard (max_tokens=10240)
// Canonical definition lives in L0 `src/contracts/model_vision_graph_ports.v`.
// ============================================================================

pub type SharedGraphPoolGuard = contracts.SharedGraphPoolGuard
pub type GraphCaptureDecision = contracts.GraphCaptureDecision
