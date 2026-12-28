module scheduler

#include <string.h>

fn C.memcpy(dst voidptr, src voidptr, n u64) voidptr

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
	bounce_slots_free   int
	free_bounce_slots   []int
	cancel_epoch        u64
	next_cmd_id         u64
	urgent_ring         TransferTierRing
	normal_ring         TransferTierRing
	background_ring     TransferTierRing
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
		return error('transfer cmd_id=${cmd_id} has not completed')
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
		unsafe { C.memcpy(voidptr(dst_addr), voidptr(src_addr), size_bytes) }
	}
	u, n, b := r.pending_counts()
	return seq, u, n, b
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
	num_model_layers   int
	full_attn_layers   []int
	static_kv_seq_cap  int
pub mut:
	captured_shapes                map[int]u64
	captured_graph_keys            map[string]u64
	capture_key                    string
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

pub fn new_shared_graph_pool_guard(device_id int, capture_stream_id u64, shared_pool_handle u64, seq_max int, num_model_layers int, full_attn_layers []int) !SharedGraphPoolGuard {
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
		device_id:           device_id
		capture_stream_id:   capture_stream_id
		shared_pool_handle:  shared_pool_handle
		max_tokens:          graph_max_tokens
		num_model_layers:    num_model_layers
		full_attn_layers:    full_attn_layers.clone()
		static_kv_seq_cap:   kv_cap
		captured_shapes:     map[int]u64{}
		captured_graph_keys: map[string]u64{}
		next_graph_id:       1
	}
}

pub fn (mut g SharedGraphPoolGuard) request_capture(token_count int, stream_id u64, pool_handle u64) !GraphCaptureDecision {
	if token_count <= 0 {
		return error('token_count must be positive, got ${token_count}')
	}
	graph_key := if g.capture_key.len > 0 {
		'${g.capture_key}|tok=${token_count}|dev=${g.device_id}|stream=${stream_id}|pool=${pool_handle}|kv=${g.static_kv_seq_cap}'
	} else {
		'tok=${token_count}|dev=${g.device_id}|stream=${stream_id}|pool=${pool_handle}|kv=${g.static_kv_seq_cap}'
	}
	g.capture_key = ''
	if graph_key.len == 0 {
		return error('graph_key must be non-empty')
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
	if existing_id := g.captured_graph_keys[graph_key] {
		return GraphCaptureDecision{
			should_capture:      true
			cache_hit:           true
			graph_id:            existing_id
			allocated_kv_tokens: g.static_kv_seq_cap
			reason:              'replay_cached_graph'
		}
	}
	if g.captured_shapes.len >= 256 && token_count !in g.captured_shapes {
		mut oldest_shape := -1
		mut oldest_gid := u64(0xffffffffffffffff)
		for shape_k, shape_gid in g.captured_shapes {
			if shape_gid < oldest_gid {
				oldest_gid = shape_gid
				oldest_shape = shape_k
			}
		}
		if oldest_shape >= 0 {
			g.captured_shapes.delete(oldest_shape)
		}
	}
	if g.captured_graph_keys.len >= 256 && graph_key !in g.captured_graph_keys {
		mut oldest_key := ''
		mut oldest_gid := u64(0xffffffffffffffff)
		for gk, ggid in g.captured_graph_keys {
			if ggid < oldest_gid {
				oldest_gid = ggid
				oldest_key = gk
			}
		}
		if oldest_key.len > 0 {
			g.captured_graph_keys.delete(oldest_key)
		}
	}
	gid := g.next_graph_id
	g.next_graph_id++
	g.captured_graph_keys[graph_key] = gid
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
	if g.num_model_layers <= 0 {
		return error('num_model_layers=${g.num_model_layers} must be positive')
	}
	mut seen_layers := map[int]bool{}
	for layer_idx in g.full_attn_layers {
		if layer_idx < 0 || layer_idx >= g.num_model_layers {
			return error('full_attn_layer entry ${layer_idx} out of model layer range [0, ${g.num_model_layers})')
		}
		if seen_layers[layer_idx] {
			return error('duplicate full_attn_layer entry: ${layer_idx}')
		}
		if !g.is_full_attn_layer(layer_idx) {
			return error('full_attn_layer entry ${layer_idx} missing from full-attention layer set')
		}
		seen_layers[layer_idx] = true
	}
	for shape_toks, gid in g.captured_shapes {
		if shape_toks <= 0 || shape_toks > g.max_tokens {
			return error('captured shape token_count=${shape_toks} violates graph_max_tokens=${g.max_tokens}')
		}
		if gid == 0 {
			return error('captured shape token_count=${shape_toks} has invalid graph_id=0')
		}
	}
	for graph_key, gid in g.captured_graph_keys {
		if graph_key.len == 0 {
			return error('captured graph key must be non-empty')
		}
		if gid == 0 {
			return error('captured graph key=${graph_key} has invalid graph_id=0')
		}
	}
}
