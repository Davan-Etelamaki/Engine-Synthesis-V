module scheduler

// Async DMA transfer ring and CUDA Graph shared-pool capture guard:
// - 3-priority AsyncTransferRing (urgent/normal/background) + CancelEpoch
//   generation counter + bit-63 fault sentinel for lock-free DMA safety.
// - Single-capture-stream shared-pool CUDA Graph guard + graph_max_tokens=10240 cap.

pub const transfer_completion_fault_bit = u64(1) << 63
pub const transfer_cache_line_bytes = 64
pub const graph_max_tokens = 10240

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

pub struct AsyncTransferRing {
pub:
	per_tier_cap       int
	bounce_slots_total int
pub mut:
	bounce_slots_free   int
	cancel_epoch        u64
	next_cmd_id         u64
	urgent_queue        []TransferCommand
	normal_queue        []TransferCommand
	background_queue    []TransferCommand
	in_flight_h2d       []TransferCommand
	in_flight_d2h       []TransferCommand
	completions         map[u64]u64
	dropped_stale_count u64
	fault_count         u64
	completed_count     u64
}

pub fn new_async_transfer_ring(per_tier_cap int, bounce_slots int) !AsyncTransferRing {
	if per_tier_cap <= 0 {
		return error('per_tier_cap must be positive, got ${per_tier_cap}')
	}
	if bounce_slots < 0 {
		return error('bounce_slots must be non-negative, got ${bounce_slots}')
	}
	return AsyncTransferRing{
		per_tier_cap:       per_tier_cap
		bounce_slots_total: bounce_slots
		bounce_slots_free:  bounce_slots
		cancel_epoch:       1
		next_cmd_id:        1
		completions:        map[u64]u64{}
	}
}

pub fn (mut r AsyncTransferRing) enqueue(priority TransferPriority, direction TransferDirection, src_addr u64, dst_addr u64, size_bytes u64) !u64 {
	if size_bytes == 0 {
		return error('transfer size_bytes must be positive')
	}
	match priority {
		.urgent {
			if r.urgent_queue.len >= r.per_tier_cap {
				return error('urgent transfer ring full (cap=${r.per_tier_cap})')
			}
		}
		.normal {
			if r.normal_queue.len >= r.per_tier_cap {
				return error('normal transfer ring full (cap=${r.per_tier_cap})')
			}
		}
		.background {
			if r.background_queue.len >= r.per_tier_cap {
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
		.urgent { r.urgent_queue << cmd }
		.normal { r.normal_queue << cmd }
		.background { r.background_queue << cmd }
	}
	return id
}

// advance_cancel_epoch increments the generation counter and drops all stale
// queued normal/background commands while strictly preserving urgent commands.
pub fn (mut r AsyncTransferRing) advance_cancel_epoch() u64 {
	r.cancel_epoch++
	mut kept_normal := []TransferCommand{}
	for cmd in r.normal_queue {
		if cmd.epoch >= r.cancel_epoch {
			kept_normal << cmd
		} else {
			r.dropped_stale_count++
		}
	}
	r.normal_queue = kept_normal.clone()
	mut kept_bg := []TransferCommand{}
	for cmd in r.background_queue {
		if cmd.epoch >= r.cancel_epoch {
			kept_bg << cmd
		} else {
			r.dropped_stale_count++
		}
	}
	r.background_queue = kept_bg.clone()
	return r.cancel_epoch
}

fn (mut r AsyncTransferRing) pop_eligible_from_urgent() ?TransferCommand {
	if r.urgent_queue.len == 0 {
		return none
	}
	cmd := r.urgent_queue[0]
	r.urgent_queue.delete(0)
	return cmd
}

fn (mut r AsyncTransferRing) pop_eligible_from_normal() ?TransferCommand {
	for r.normal_queue.len > 0 {
		cmd := r.normal_queue[0]
		r.normal_queue.delete(0)
		if cmd.epoch < r.cancel_epoch {
			r.dropped_stale_count++
			continue
		}
		return cmd
	}
	return none
}

fn (mut r AsyncTransferRing) pop_eligible_from_background() ?TransferCommand {
	for r.background_queue.len > 0 {
		cmd := r.background_queue[0]
		r.background_queue.delete(0)
		if cmd.epoch < r.cancel_epoch {
			r.dropped_stale_count++
			continue
		}
		return cmd
	}
	return none
}

// dispatch_next dequeues in strict priority order (urgent > normal > background),
// reserves a bounce slot for fused disk_to_dev transfers, and routes dev_to_host
// onto the dedicated full-duplex D2H lane.
pub fn (mut r AsyncTransferRing) dispatch_next() !TransferCommand {
	mut cmd := TransferCommand{}
	if c := r.pop_eligible_from_urgent() {
		cmd = c
	} else if c := r.pop_eligible_from_normal() {
		cmd = c
	} else if c := r.pop_eligible_from_background() {
		cmd = c
	} else {
		return error('no eligible transfer commands queued')
	}
	if cmd.direction == .disk_to_dev {
		if r.bounce_slots_free <= 0 {
			// Re-queue at head of its priority tier so no work is lost.
			match cmd.priority {
				.urgent { r.urgent_queue.insert(0, cmd) }
				.normal { r.normal_queue.insert(0, cmd) }
				.background { r.background_queue.insert(0, cmd) }
			}
			return error('no free pinned bounce slots for disk_to_dev transfer')
		}
		r.bounce_slots_free--
		cmd.bounce_slot = r.bounce_slots_total - r.bounce_slots_free - 1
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
	if cmd.direction == .disk_to_dev && r.bounce_slots_free < r.bounce_slots_total {
		r.bounce_slots_free++
	}
	cookie := make_completion_cookie(cmd_id, faulted)
	cmd.cookie_value = cookie
	cmd.status = if faulted { TransferStatus.faulted } else { TransferStatus.completed }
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
pub fn (r &AsyncTransferRing) read_completion_payload_safe(cmd_id u64) !u64 {
	cookie := r.completions[cmd_id] or {
		return error('transfer cmd_id=${cmd_id} has not completed')
	}
	if completion_cookie_is_fault(cookie) {
		return error('DMA completion fault sentinel (bit 63) set for cmd_id=${cmd_id}')
	}
	return completion_cookie_seq(cookie)
}

pub fn (r &AsyncTransferRing) pending_counts() (int, int, int) {
	return r.urgent_queue.len, r.normal_queue.len, r.background_queue.len
}

// ============================================================================
// Single-Capture-Stream Shared-Pool CUDA Graph Guard (max_tokens=10240)
// ============================================================================

pub struct SharedGraphPoolGuard {
pub:
	device_id          int
	capture_stream_id  u64
	shared_pool_handle u64
	max_tokens         int
	full_attn_layers   []int
	static_kv_seq_cap  int
pub mut:
	captured_shapes                map[int]u64
	next_graph_id                  u64
	eager_fallback_count           u64
	rejected_stream_mismatch_count u64
}

pub struct GraphCaptureDecision {
pub:
	should_capture      bool
	cache_hit           bool
	graph_id            u64
	allocated_kv_tokens int
	reason              string
}

pub fn new_shared_graph_pool_guard(device_id int, capture_stream_id u64, shared_pool_handle u64, seq_max int, full_attn_layers []int) !SharedGraphPoolGuard {
	if device_id < 0 {
		return error('device_id must be non-negative, got ${device_id}')
	}
	if capture_stream_id == 0 {
		return error('capture_stream_id must be non-zero')
	}
	if shared_pool_handle == 0 {
		return error('shared_pool_handle must be non-zero')
	}
	if seq_max <= 0 {
		return error('seq_max must be positive, got ${seq_max}')
	}
	kv_cap := if seq_max < graph_max_tokens { seq_max } else { graph_max_tokens }
	return SharedGraphPoolGuard{
		device_id:          device_id
		capture_stream_id:  capture_stream_id
		shared_pool_handle: shared_pool_handle
		max_tokens:         graph_max_tokens
		full_attn_layers:   full_attn_layers.clone()
		static_kv_seq_cap:  kv_cap
		captured_shapes:    map[int]u64{}
		next_graph_id:      1
	}
}

pub fn (mut g SharedGraphPoolGuard) request_capture(token_count int, stream_id u64, pool_handle u64) !GraphCaptureDecision {
	if token_count <= 0 {
		return error('token_count must be positive, got ${token_count}')
	}
	if stream_id != g.capture_stream_id {
		g.rejected_stream_mismatch_count++
		return error('single-capture-stream invariant violated: got stream=${stream_id}, expected=${g.capture_stream_id}')
	}
	if pool_handle != g.shared_pool_handle {
		return error('shared-pool invariant violated: got pool=${pool_handle}, expected=${g.shared_pool_handle}')
	}
	if token_count > g.max_tokens {
		g.eager_fallback_count++
		return GraphCaptureDecision{
			should_capture:      false
			cache_hit:           false
			graph_id:            0
			allocated_kv_tokens: 0
			reason:              'exceeds_graph_max_tokens'
		}
	}
	if existing_id := g.captured_shapes[token_count] {
		return GraphCaptureDecision{
			should_capture:      true
			cache_hit:           true
			graph_id:            existing_id
			allocated_kv_tokens: g.static_kv_seq_cap
			reason:              'replay_cached_graph'
		}
	}
	gid := g.next_graph_id
	g.next_graph_id++
	g.captured_shapes[token_count] = gid
	return GraphCaptureDecision{
		should_capture:      true
		cache_hit:           false
		graph_id:            gid
		allocated_kv_tokens: g.static_kv_seq_cap
		reason:              'captured_new_shape'
	}
}

pub fn (g &SharedGraphPoolGuard) is_full_attn_layer(layer_idx int) bool {
	for l in g.full_attn_layers {
		if l == layer_idx {
			return true
		}
	}
	return false
}

pub fn (g &SharedGraphPoolGuard) validate_pool_invariants() ! {
	if g.capture_stream_id == 0 || g.shared_pool_handle == 0 {
		return error('invalid zero stream or shared pool handle')
	}
	if g.max_tokens <= 0 || g.max_tokens > graph_max_tokens {
		return error('max_tokens=${g.max_tokens} exceeds graph_max_tokens=${graph_max_tokens}')
	}
	if g.static_kv_seq_cap <= 0 || g.static_kv_seq_cap > g.max_tokens {
		return error('static_kv_seq_cap=${g.static_kv_seq_cap} out of [1..${g.max_tokens}]')
	}
	for shape_toks, gid in g.captured_shapes {
		if shape_toks <= 0 || shape_toks > g.max_tokens {
			return error('captured shape token_count=${shape_toks} violates graph_max_tokens=${g.max_tokens}')
		}
		if gid == 0 {
			return error('captured shape token_count=${shape_toks} has invalid graph_id=0')
		}
	}
}
