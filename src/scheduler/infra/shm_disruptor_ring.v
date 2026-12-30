module infra

import sync.stdatomic

pub const shm_layout_magic = [u8(`E`), `S`, `V`, `R`, `I`, `N`, `G`, `1`]!
pub const shm_layout_version = u16(1)
pub const shm_layout_header_size = u16(64)
pub const shm_layout_kind_ring = u16(1)
pub const shm_layout_kind_cursor = u16(2)
pub const shm_min_workers = 2
pub const shm_max_workers = 8
pub const shm_default_rpc_depth = u64(1024)
pub const shm_default_resp_depth = u64(256)

// ShmLayoutHeaderV1 is a self-validating 64-byte aligned shared-memory ABI
// header verified before any attaching worker dereferences ring memory.
pub struct ShmLayoutHeaderV1 {
pub:
	magic        [8]u8
	version      u16
	kind         u16
	header_size  u16
	alignment    u16
	payload_size u64
	element_size u64
	capacity     u64
	reserved     u64
	checksum     u32
	reserved2    u32
	reserved3    u64
}

// fnv1a_32 computes the standard 32-bit FNV-1a checksum over data.
pub fn fnv1a_32(data []u8) u32 {
	mut hash := u32(0x811C9DC5)
	for b in data {
		hash ^= u32(b)
		hash *= u32(0x01000193)
	}
	return hash
}

fn is_power_of_two_u64(v u64) bool {
	return v > 0 && (v & (v - 1)) == 0
}

fn put_u16_le(mut buf []u8, off int, v u16) {
	buf[off] = u8(v & 0xff)
	buf[off + 1] = u8((v >> 8) & 0xff)
}

fn put_u32_le(mut buf []u8, off int, v u32) {
	buf[off] = u8(v & 0xff)
	buf[off + 1] = u8((v >> 8) & 0xff)
	buf[off + 2] = u8((v >> 16) & 0xff)
	buf[off + 3] = u8((v >> 24) & 0xff)
}

fn put_u64_le(mut buf []u8, off int, v u64) {
	for i in 0 .. 8 {
		buf[off + i] = u8((v >> u64(i * 8)) & 0xff)
	}
}

fn get_u16_le(buf []u8, off int) u16 {
	return u16(buf[off]) | (u16(buf[off + 1]) << 8)
}

fn get_u32_le(buf []u8, off int) u32 {
	return u32(buf[off]) | (u32(buf[off + 1]) << 8) | (u32(buf[off + 2]) << 16) | (u32(buf[off + 3]) << 24)
}

fn get_u64_le(buf []u8, off int) u64 {
	mut v := u64(0)
	for i in 0 .. 8 {
		v |= u64(buf[off + i]) << u64(i * 8)
	}
	return v
}

fn encode_header_with_checksum(h &ShmLayoutHeaderV1, checksum_val u32) []u8 {
	mut buf := []u8{len: 64}
	for i in 0 .. 8 {
		buf[i] = h.magic[i]
	}
	put_u16_le(mut buf, 8, h.version)
	put_u16_le(mut buf, 10, h.kind)
	put_u16_le(mut buf, 12, h.header_size)
	put_u16_le(mut buf, 14, h.alignment)
	put_u64_le(mut buf, 16, h.payload_size)
	put_u64_le(mut buf, 24, h.element_size)
	put_u64_le(mut buf, 32, h.capacity)
	put_u64_le(mut buf, 40, h.reserved)
	put_u32_le(mut buf, 48, checksum_val)
	put_u32_le(mut buf, 52, h.reserved2)
	put_u64_le(mut buf, 56, h.reserved3)
	return buf
}

// encode_bytes serializes the 64-byte little-endian layout header.
pub fn (h &ShmLayoutHeaderV1) encode_bytes() []u8 {
	return encode_header_with_checksum(h, h.checksum)
}

// new_shm_layout_header validates geometry and computes the FNV-1a checksum
// over the 64-byte header with the checksum field zeroed.
pub fn new_shm_layout_header(kind u16, alignment u16, element_size u64, capacity u64) !ShmLayoutHeaderV1 {
	if kind != shm_layout_kind_ring && kind != shm_layout_kind_cursor {
		return error('invalid shm layout kind: ${kind}')
	}
	if alignment < 8 || !is_power_of_two_u64(u64(alignment)) {
		return error('alignment must be a power of two >= 8')
	}
	if element_size == 0 || capacity == 0 {
		return error('element_size and capacity must be > 0')
	}
	if kind == shm_layout_kind_ring && !is_power_of_two_u64(capacity) {
		return error('ring capacity must be a power of two')
	}
	if element_size > (max_u64 / capacity) {
		return error('payload_size overflow')
	}
	payload_size := element_size * capacity
	base := ShmLayoutHeaderV1{
		magic:        shm_layout_magic
		version:      shm_layout_version
		kind:         kind
		header_size:  shm_layout_header_size
		alignment:    alignment
		payload_size: payload_size
		element_size: element_size
		capacity:     capacity
		reserved:     0
		checksum:     0
		reserved2:    0
		reserved3:    0
	}
	zeroed := encode_header_with_checksum(&base, 0)
	csum := fnv1a_32(zeroed)
	return ShmLayoutHeaderV1{
		magic:        base.magic
		version:      base.version
		kind:         base.kind
		header_size:  base.header_size
		alignment:    base.alignment
		payload_size: base.payload_size
		element_size: base.element_size
		capacity:     base.capacity
		reserved:     base.reserved
		checksum:     csum
		reserved2:    base.reserved2
		reserved3:    base.reserved3
	}
}

// decode_and_validate_shm_header parses a 64-byte raw header and validates
// magic, version, header_size, alignment, checksum, kind, element_size,
// capacity, and payload_size before any payload memory is accessed.
pub fn decode_and_validate_shm_header(raw []u8, expected_kind u16, expected_element_size u64, expected_capacity u64) !ShmLayoutHeaderV1 {
	if raw.len != int(shm_layout_header_size) {
		return error('invalid header length: expected 64, got ${raw.len}')
	}
	mut magic := [8]u8{}
	for i in 0 .. 8 {
		magic[i] = raw[i]
		if magic[i] != shm_layout_magic[i] {
			return error('invalid shm layout magic')
		}
	}
	version := get_u16_le(raw, 8)
	if version != shm_layout_version {
		return error('unsupported shm layout version: ${version}')
	}
	kind := get_u16_le(raw, 10)
	header_size := get_u16_le(raw, 12)
	if header_size != shm_layout_header_size {
		return error('invalid header_size: ${header_size}')
	}
	alignment := get_u16_le(raw, 14)
	if alignment < 8 || !is_power_of_two_u64(u64(alignment)) {
		return error('invalid alignment: ${alignment}')
	}
	payload_size := get_u64_le(raw, 16)
	element_size := get_u64_le(raw, 24)
	capacity := get_u64_le(raw, 32)
	reserved := get_u64_le(raw, 40)
	stored_checksum := get_u32_le(raw, 48)
	reserved2 := get_u32_le(raw, 52)
	reserved3 := get_u64_le(raw, 56)

	mut zeroed := raw.clone()
	put_u32_le(mut zeroed, 48, 0)
	computed_checksum := fnv1a_32(zeroed)
	if computed_checksum != stored_checksum {
		return error('checksum failed: expected 0x${computed_checksum:08x}, got 0x${stored_checksum:08x}')
	}

	if kind != expected_kind {
		return error('kind mismatch: expected ${expected_kind}, got ${kind}')
	}
	if element_size != expected_element_size {
		return error('element_size mismatch: expected ${expected_element_size}, got ${element_size}')
	}
	if capacity != expected_capacity {
		return error('capacity mismatch: expected ${expected_capacity}, got ${capacity}')
	}
	if kind == shm_layout_kind_ring && !is_power_of_two_u64(capacity) {
		return error('ring capacity must be power of two')
	}
	if element_size == 0 || capacity == 0 || element_size > (max_u64 / capacity) {
		return error('invalid element_size/capacity')
	}
	if payload_size != element_size * capacity {
		return error('payload_size mismatch')
	}

	return ShmLayoutHeaderV1{
		magic:        magic
		version:      version
		kind:         kind
		header_size:  header_size
		alignment:    alignment
		payload_size: payload_size
		element_size: element_size
		capacity:     capacity
		reserved:     reserved
		checksum:     stored_checksum
		reserved2:    reserved2
		reserved3:    reserved3
	}
}

// PaddedSeq isolates a single 64-bit sequence cursor onto its own 64-byte
// cache line to eliminate false sharing between producer and consumer cores.
// Kept at 64 bytes to preserve the validated ABI contract in
// shm_disruptor_ring_proof_test.v (sizeof(PaddedSeq) == 64); ring-level
// producer cursors use 128-byte bidirectional padding below.
pub struct PaddedSeq {
pub mut:
	seq i64
	pad [56]u8
}

// ShmRingSlot stores a single sequenced message descriptor in a Disruptor ring buffer.
// Payload bytes live in the ring's pre-allocated contiguous slab.
pub struct ShmRingSlot {
pub:
	seq     u64
	len     u32
	payload []u8
}

// ShmDisruptorRing implements a single-producer, N-consumer broadcast ring
// buffer with 128-byte bidirectionally padded producer cursors, cache-line-isolated
// consumer cursors, atomic acquire/release-ordered sequence publication, and a
// flat pre-allocated payload slab. try_consume() returns an owned heap copy
// taken strictly before releasing the consumer cursor.
pub struct ShmDisruptorRing {
pub:
	header   ShmLayoutHeaderV1
	capacity u64
	mask     u64
pub mut:
	slots                       []ShmRingSlot
	slab                        []u8
	producer_lead_pad           [128]u8
	producer_seq                i64
	producer_pad                [128]u8
	sequence_clear_of_consumers i64
	clear_pad                   [128]u8
	consumer_seqs               []PaddedSeq
	barrier_lead_pad            [128]u8
	barrier_scans               u64
	invariant_lead_pad          [128]u8
	invariant_violations        i64
	barrier_tail_pad            [128]u8
}

// new_shm_disruptor_ring allocates a validated ring buffer for num_consumers.
pub fn new_shm_disruptor_ring(capacity u64, element_size u64, num_consumers int) !ShmDisruptorRing {
	if num_consumers <= 0 {
		return error('num_consumers must be > 0')
	}
	if capacity > u64(max_i32) {
		return error('capacity exceeds max_i32: ${capacity}')
	}
	hdr := new_shm_layout_header(shm_layout_kind_ring, 64, element_size, capacity)!
	if hdr.payload_size > u64(max_i32) {
		return error('payload_size exceeds max_i32: ${hdr.payload_size}')
	}
	// Self-validate encoded header bytes before exposing ring memory.
	dec_hdr := decode_and_validate_shm_header(hdr.encode_bytes(), shm_layout_kind_ring, element_size,
		capacity)!
	if dec_hdr.version != hdr.version || dec_hdr.kind != hdr.kind
		|| dec_hdr.header_size != hdr.header_size || dec_hdr.alignment != hdr.alignment
		|| dec_hdr.payload_size != hdr.payload_size || dec_hdr.element_size != hdr.element_size
		|| dec_hdr.capacity != hdr.capacity || dec_hdr.checksum != hdr.checksum {
		return error('shm ring header encode/decode round-trip mismatch')
	}
	mut slots := []ShmRingSlot{len: int(capacity)}
	mut slab := []u8{len: int(hdr.payload_size)}
	mut cseqs := []PaddedSeq{len: num_consumers, init: PaddedSeq{
		seq: -1
	}}
	return ShmDisruptorRing{
		header:                      hdr
		capacity:                    capacity
		mask:                        capacity - 1
		slots:                       slots
		slab:                        slab
		producer_seq:                -1
		sequence_clear_of_consumers: -1
		consumer_seqs:               cseqs
		barrier_scans:               0
	}
}

// min_consumer_sequence returns the minimum sequence consumed across all
// registered consumers using acquire-ordered atomic loads (C11 seq_cst via
// sync.stdatomic for x86_64 + ARM64 and TinyCC + GCC/Clang portability).
pub fn (r &ShmDisruptorRing) min_consumer_sequence() i64 {
	if r.consumer_seqs.len == 0 {
		return stdatomic.load_i64(&r.producer_seq)
	}
	mut min_seq := stdatomic.load_i64(&r.consumer_seqs[0].seq)
	for i in 1 .. r.consumer_seqs.len {
		s := stdatomic.load_i64(&r.consumer_seqs[i].seq)
		if s < min_seq {
			min_seq = s
		}
	}
	return min_seq
}

// invariant_violation_count returns the count of slot or bounds violations
// rejected fail-closed by try_consume().
pub fn (r &ShmDisruptorRing) invariant_violation_count() i64 {
	return stdatomic.load_i64(&r.invariant_violations)
}

// try_publish writes payload directly into the pre-allocated slab for the next
// sequence slot, scanning consumer cursors only when the wrap point exceeds
// the cached sequence_clear_of_consumers, and release-publishes producer_seq.
pub fn (mut r ShmDisruptorRing) try_publish(payload []u8) !u64 {
	elem_sz_u64 := r.header.element_size
	if elem_sz_u64 == 0 || elem_sz_u64 > u64(max_i32) {
		return error('invalid element_size: ${elem_sz_u64}')
	}
	if u64(payload.len) > elem_sz_u64 {
		return error('payload exceeds element_size')
	}
	next_seq := stdatomic.load_i64(&r.producer_seq) + 1
	wrap_point := next_seq - i64(r.capacity)
	if wrap_point > r.sequence_clear_of_consumers {
		min_c := r.min_consumer_sequence()
		r.barrier_scans++
		r.sequence_clear_of_consumers = min_c
		if wrap_point > min_c {
			return error('ring full: consumer barrier at ${min_c}')
		}
	}
	idx := int(u64(next_seq) & r.mask)
	if idx < 0 || idx >= r.slots.len {
		return error('slot index out of bounds: ${idx}')
	}
	base_u64 := u64(idx) * elem_sz_u64
	if base_u64 > u64(r.slab.len) || u64(payload.len) > u64(r.slab.len) - base_u64 {
		return error('slab bounds exceeded at slot=${idx} len=${payload.len}')
	}
	base := int(base_u64)
	for i in 0 .. payload.len {
		r.slab[base + i] = payload[i]
	}
	r.slots[idx] = ShmRingSlot{
		seq: u64(next_seq)
		len: u32(payload.len)
	}
	// Release-publish after slab + slot writes so ARM64/x86_64 consumers
	// observe fully initialized slot contents upon acquire-loading producer_seq.
	stdatomic.store_i64(&r.producer_seq, next_seq)
	return u64(next_seq)
}

// try_consume reads the next unread slot for consumer_id, returns an owned heap
// copy taken strictly before releasing the slot back to the producer, and
// advances its consumer cursor.
pub fn (mut r ShmDisruptorRing) try_consume(consumer_id int) ?ShmRingSlot {
	if consumer_id < 0 || consumer_id >= r.consumer_seqs.len {
		return none
	}
	next_seq := stdatomic.load_i64(&r.consumer_seqs[consumer_id].seq) + 1
	if next_seq > stdatomic.load_i64(&r.producer_seq) {
		return none
	}
	idx := int(u64(next_seq) & r.mask)
	if idx < 0 || idx >= r.slots.len {
		stdatomic.add_i64(&r.invariant_violations, 1)
		eprintln('[shm_disruptor_ring] ERROR: slot index out of bounds consumer=${consumer_id} idx=${idx} slots=${r.slots.len}')
		return none
	}
	raw_slot := r.slots[idx]
	elem_sz_u64 := r.header.element_size
	msg_len_u64 := u64(raw_slot.len)
	if elem_sz_u64 == 0 || elem_sz_u64 > u64(max_i32) || msg_len_u64 > elem_sz_u64
		|| raw_slot.seq != u64(next_seq) {
		stdatomic.add_i64(&r.invariant_violations, 1)
		eprintln('[shm_disruptor_ring] ERROR: slot invariant violated consumer=${consumer_id} expected_seq=${next_seq} got_seq=${raw_slot.seq} len=${raw_slot.len}')
		return none
	}
	base_u64 := u64(idx) * elem_sz_u64
	if base_u64 > u64(r.slab.len) || msg_len_u64 > u64(r.slab.len) - base_u64 {
		stdatomic.add_i64(&r.invariant_violations, 1)
		eprintln('[shm_disruptor_ring] ERROR: slab bounds exceeded consumer=${consumer_id} idx=${idx} len=${raw_slot.len} slab=${r.slab.len}')
		return none
	}
	base := int(base_u64)
	msg_len := int(msg_len_u64)
	// Clone payload strictly before releasing consumer_seqs[consumer_id].seq so
	// concurrent producer wrap-around cannot overwrite bytes the caller reads.
	payload_copy := r.slab[base..base + msg_len].clone()
	slot := ShmRingSlot{
		seq:     raw_slot.seq
		len:     raw_slot.len
		payload: payload_copy
	}
	stdatomic.store_i64(&r.consumer_seqs[consumer_id].seq, next_seq)
	return slot
}

// ShmClusterTopology models the fixed 1-scheduler / N-worker shared-memory
// topology: 1 broadcast RPC ring plus N dedicated SPSC worker response rings.
pub struct ShmClusterTopology {
pub:
	worker_count int
pub mut:
	rpc_ring       ShmDisruptorRing
	response_rings []ShmDisruptorRing
}

// new_shm_cluster_topology constructs a validated 1-scheduler / N-worker
// ring topology for worker_count in [2, 8].
pub fn new_shm_cluster_topology(worker_count int, rpc_depth u64, resp_depth u64, element_size u64) !ShmClusterTopology {
	if worker_count < shm_min_workers || worker_count > shm_max_workers {
		return error('worker_count must be in [${shm_min_workers}, ${shm_max_workers}], got ${worker_count}')
	}
	rpc := new_shm_disruptor_ring(rpc_depth, element_size, worker_count)!
	mut resps := []ShmDisruptorRing{cap: worker_count}
	for _ in 0 .. worker_count {
		resps << new_shm_disruptor_ring(resp_depth, element_size, 1)!
	}
	return ShmClusterTopology{
		worker_count:   worker_count
		rpc_ring:       rpc
		response_rings: resps
	}
}

// LivenessEvalStatus classifies the producer-side required-consumer supervision
// outcome when a producer is blocked on a full ring.
pub enum LivenessEvalStatus {
	healthy
	throttled
	alert_emitted
	graceful_shutdown
}

// RequiredConsumerLivenessConfig configures check throttling, stall detection,
// and same-ID recovery grace period before deterministic graceful shutdown.
pub struct RequiredConsumerLivenessConfig {
pub:
	progress_check_interval_ms i64 = 5
	progress_timeout_ms        i64 = 250
	shutdown_grace_period_ms   i64 = 1000
}

// ConsumerLivenessTracker records progress and stall watermarks for one worker.
pub struct ConsumerLivenessTracker {
pub mut:
	consumer_id         int
	last_observed_seq   i64
	last_progress_at_ms i64
	has_stall           bool
	stall_started_at_ms i64
	alert_emitted       bool
}

// GracefulShutdownEvent identifies the stalled consumer that exhausted its
// recovery grace period and forced producer unblock.
pub struct GracefulShutdownEvent {
pub:
	triggered      bool
	consumer_id    int
	last_sequence  i64
	stalled_for_ms i64
}

// LivenessEvalResult reports alerts, same-ID recoveries, and shutdown state.
pub struct LivenessEvalResult {
pub:
	status              LivenessEvalStatus
	alerted_consumers   []int
	recovered_consumers []int
	shutdown            GracefulShutdownEvent
}

// RequiredConsumerSupervisor monitors required consumers only when the producer
// is blocked on ring backpressure, incurring zero overhead on the unblocked hot path.
pub struct RequiredConsumerSupervisor {
pub:
	config RequiredConsumerLivenessConfig
pub mut:
	trackers          []ConsumerLivenessTracker
	has_last_check    bool
	last_check_at_ms  i64
	terminal_shutdown GracefulShutdownEvent
	eval_count        u64
}

// new_required_consumer_supervisor initializes trackers for num_consumers.
pub fn new_required_consumer_supervisor(num_consumers int, initial_now_ms i64, cfg RequiredConsumerLivenessConfig) !RequiredConsumerSupervisor {
	if num_consumers <= 0 {
		return error('num_consumers must be > 0')
	}
	if cfg.progress_check_interval_ms < 0 || cfg.progress_timeout_ms <= 0
		|| cfg.shutdown_grace_period_ms <= 0 {
		return error('invalid liveness timeouts')
	}
	mut trackers := []ConsumerLivenessTracker{cap: num_consumers}
	for i in 0 .. num_consumers {
		trackers << ConsumerLivenessTracker{
			consumer_id:         i
			last_observed_seq:   -1
			last_progress_at_ms: initial_now_ms
			has_stall:           false
			stall_started_at_ms: 0
			alert_emitted:       false
		}
	}
	return RequiredConsumerSupervisor{
		config:   cfg
		trackers: trackers
	}
}

// evaluate_blocked inspects consumer progress while the producer is blocked on
// a full ring, throttling checks by progress_check_interval_ms, firing a single
// alert after progress_timeout_ms, clearing stalls on same-ID progress, and
// latching GracefulShutdownEvent after shutdown_grace_period_ms without recovery.
pub fn (mut s RequiredConsumerSupervisor) evaluate_blocked(producer_seq i64, consumer_seqs []i64, now_ms i64) !LivenessEvalResult {
	if consumer_seqs.len != s.trackers.len {
		return error('consumer_seqs length mismatch: expected ${s.trackers.len}, got ${consumer_seqs.len}')
	}
	if s.terminal_shutdown.triggered {
		return LivenessEvalResult{
			status:   .graceful_shutdown
			shutdown: s.terminal_shutdown
		}
	}
	if s.has_last_check && (now_ms - s.last_check_at_ms) < s.config.progress_check_interval_ms {
		return LivenessEvalResult{
			status: .throttled
		}
	}
	s.has_last_check = true
	s.last_check_at_ms = now_ms
	s.eval_count++

	mut alerted := []int{}
	mut recovered := []int{}

	for c in 0 .. s.trackers.len {
		obs := consumer_seqs[c]
		if obs > s.trackers[c].last_observed_seq {
			if s.trackers[c].has_stall || s.trackers[c].alert_emitted {
				recovered << c
			}
			s.trackers[c].last_observed_seq = obs
			s.trackers[c].last_progress_at_ms = now_ms
			s.trackers[c].has_stall = false
			s.trackers[c].stall_started_at_ms = 0
			s.trackers[c].alert_emitted = false
		} else if obs >= producer_seq {
			// Consumer is caught up with producer and is not gating backpressure.
			s.trackers[c].last_progress_at_ms = now_ms
			s.trackers[c].has_stall = false
			s.trackers[c].stall_started_at_ms = 0
			s.trackers[c].alert_emitted = false
		} else {
			if !s.trackers[c].has_stall {
				if (now_ms - s.trackers[c].last_progress_at_ms) >= s.config.progress_timeout_ms {
					s.trackers[c].has_stall = true
					s.trackers[c].stall_started_at_ms = now_ms
					s.trackers[c].alert_emitted = true
					alerted << c
				}
			} else {
				if (now_ms - s.trackers[c].stall_started_at_ms) >= s.config.shutdown_grace_period_ms {
					ev := GracefulShutdownEvent{
						triggered:      true
						consumer_id:    c
						last_sequence:  obs
						stalled_for_ms: now_ms - s.trackers[c].last_progress_at_ms
					}
					s.terminal_shutdown = ev
					return LivenessEvalResult{
						status:              .graceful_shutdown
						alerted_consumers:   alerted
						recovered_consumers: recovered
						shutdown:            ev
					}
				}
			}
		}
	}

	if alerted.len > 0 {
		return LivenessEvalResult{
			status:              .alert_emitted
			alerted_consumers:   alerted
			recovered_consumers: recovered
		}
	}
	return LivenessEvalResult{
		status:              .healthy
		recovered_consumers: recovered
	}
}

// is_shutdown_triggered returns true once a consumer has exceeded both
// progress_timeout_ms and shutdown_grace_period_ms.
pub fn (s &RequiredConsumerSupervisor) is_shutdown_triggered() bool {
	return s.terminal_shutdown.triggered
}

// broadcast_and_consume publishes payload to the RPC ring and drains it across
// every worker consumer cursor in the topology.
pub fn (mut t ShmClusterTopology) broadcast_and_consume(payload []u8) ![]ShmRingSlot {
	seq := t.rpc_ring.try_publish(payload)!
	mut out := []ShmRingSlot{cap: t.worker_count}
	for c in 0 .. t.worker_count {
		slot := t.rpc_ring.try_consume(c) or {
			return error('consumer ${c} missed broadcast seq=${seq}')
		}
		out << slot
	}
	return out
}

// check_backpressure evaluates consumer progress under ring backpressure and
// returns both the evaluation result and whether graceful shutdown triggered.
pub fn (mut s RequiredConsumerSupervisor) check_backpressure(producer_seq i64, consumer_seqs []i64, now_ms i64) !(LivenessEvalResult, bool) {
	res := s.evaluate_blocked(producer_seq, consumer_seqs, now_ms)!
	return res, s.is_shutdown_triggered()
}

// supervise_cluster_rpc_step creates a validated 1-scheduler/N-worker ring
// topology and consumer supervisor, broadcasts payload, and verifies liveness.
pub fn supervise_cluster_rpc_step(worker_count int, payload []u8, now_ms i64) !(LivenessEvalResult, bool) {
	mut topo := new_shm_cluster_topology(worker_count, 8, 8, u64(if payload.len > 64 { payload.len } else { 64 }))!
	slots := topo.broadcast_and_consume(payload)!
	v := topo.rpc_ring.invariant_violation_count()
	if v > 0 {
		return error('cluster RPC ring invariant violations: ${v}')
	}
	if slots.len != worker_count {
		return error('broadcast slot count mismatch: expected=${worker_count} got=${slots.len}')
	}
	mut c_seqs := []i64{cap: worker_count}
	for i in 0 .. worker_count {
		c_seqs << stdatomic.load_i64(&topo.rpc_ring.consumer_seqs[i].seq)
	}
	mut sup := new_required_consumer_supervisor(worker_count, now_ms, RequiredConsumerLivenessConfig{})!
	return sup.check_backpressure(stdatomic.load_i64(&topo.rpc_ring.producer_seq), c_seqs, now_ms)
}
