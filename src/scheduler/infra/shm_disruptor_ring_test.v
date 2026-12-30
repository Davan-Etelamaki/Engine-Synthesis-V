// Scope: Multi-threaded contended torture test and 128-byte padding/alignment checks for ShmDisruptorRing.
// Targets: ShmDisruptorRing, min_consumer_sequence, try_publish, try_consume, PaddedSeq, supervise_cluster_rpc_step.
// Invariants: 128-byte bidirectional cursor isolation, 8-byte atomic alignment, monotonic ordering, zero lost/torn payloads across wrap-arounds.
module infra

import sync.stdatomic
import sys
import time

const disruptor_torture_timeout_ns = 10 * i64(time.second)

@[heap]
struct ShmRingBox {
mut:
	ring ShmDisruptorRing
}

struct DisruptorConsumerStats {
mut:
	consumed_count i64
	mismatch_count i64
	order_errors   i64
	last_seq       i64
	timed_out      bool
}

struct DisruptorProducerResult {
mut:
	pub_errors i64
	timed_out  bool
}

fn build_disruptor_test_payload(seq u64, elem_sz int) []u8 {
	msg_len := int(seq % u64(elem_sz - 8)) + 8
	mut buf := []u8{len: msg_len}
	// First 8 bytes encode little-endian sequence number; remainder encode sequence-bound checksum pattern.
	for i in 0 .. 8 {
		buf[i] = u8((seq >> u64(i * 8)) & 0xff)
	}
	for i in 8 .. msg_len {
		buf[i] = u8(((seq * u64(31)) + u64(i * 17) + u64(0x5a)) & 0xff)
	}
	return buf
}

fn verify_disruptor_test_payload(slot &ShmRingSlot, expected_seq u64, elem_sz int) bool {
	expected_len := int(expected_seq % u64(elem_sz - 8)) + 8
	if slot.seq != expected_seq || int(slot.len) != expected_len || slot.payload.len != expected_len {
		return false
	}
	mut decoded_seq := u64(0)
	for i in 0 .. 8 {
		decoded_seq |= u64(slot.payload[i]) << u64(i * 8)
	}
	if decoded_seq != expected_seq {
		return false
	}
	for i in 8 .. expected_len {
		want := u8(((expected_seq * u64(31)) + u64(i * 17) + u64(0x5a)) & 0xff)
		if slot.payload[i] != want {
			return false
		}
	}
	return true
}

fn test_shm_disruptor_bidirectional_128b_padding_and_alignment() {
	// PaddedSeq remains 64 bytes to preserve shm_disruptor_ring_proof_test.v ABI check.
	assert sizeof(PaddedSeq) == 64

	ring := new_shm_disruptor_ring(16, 32, 4) or {
		assert false, 'new_shm_disruptor_ring failed: ${err}'
		return
	}
	slab_hdr_end := u64(&ring.slab) + u64(sizeof([]u8))
	prod_addr := u64(&ring.producer_seq)
	clear_addr := u64(&ring.sequence_clear_of_consumers)
	cseqs_hdr_addr := u64(&ring.consumer_seqs)
	cseqs_hdr_end := cseqs_hdr_addr + u64(sizeof([]PaddedSeq))
	scans_addr := u64(&ring.barrier_scans)
	inv_addr := u64(&ring.invariant_violations)
	ring_end := u64(&ring) + u64(sizeof(ShmDisruptorRing))

	// 8-byte natural alignment required for lock-free C11 64-bit atomics on x86_64 and ARM64.
	assert prod_addr % 8 == 0
	assert clear_addr % 8 == 0
	assert scans_addr % 8 == 0
	assert inv_addr % 8 == 0
	for c in 0 .. ring.consumer_seqs.len {
		assert u64(&ring.consumer_seqs[c].seq) % 8 == 0
	}

	// Bidirectional >=128-byte isolation around producer_seq, sequence_clear_of_consumers,
	// barrier_scans, and invariant_violations.
	assert prod_addr >= slab_hdr_end + 128
	assert clear_addr >= prod_addr + 8 + 128
	assert cseqs_hdr_addr >= clear_addr + 8 + 128
	assert scans_addr >= cseqs_hdr_end + 128
	assert inv_addr >= scans_addr + 8 + 128
	assert ring_end >= inv_addr + 8 + 128
}

fn run_disruptor_consumer(mut box ShmRingBox, consumer_id int, total_msgs int, elem_sz int, deadline_ns i64, done chan DisruptorConsumerStats) {
	mut next_expected := u64(0)
	mut st := DisruptorConsumerStats{
		last_seq: -1
	}
	for next_expected < u64(total_msgs) {
		if time.sys_mono_now() >= deadline_ns {
			st.timed_out = true
			break
		}
		if slot := box.ring.try_consume(consumer_id) {
			if i64(slot.seq) != st.last_seq + 1 {
				st.order_errors++
			}
			// Keep payload live across a yield so a producer wrap-around would expose any borrowed-slice torn read.
			sys.sched_yield()
			if !verify_disruptor_test_payload(&slot, next_expected, elem_sz) {
				st.mismatch_count++
			}
			st.last_seq = i64(slot.seq)
			st.consumed_count++
			next_expected++
		} else {
			sys.sched_yield()
		}
	}
	done <- st
}

fn run_disruptor_producer(mut box ShmRingBox, total_msgs int, elem_sz int, deadline_ns i64, done chan DisruptorProducerResult) {
	mut seq := u64(0)
	mut res := DisruptorProducerResult{}
	for seq < u64(total_msgs) {
		if time.sys_mono_now() >= deadline_ns {
			res.timed_out = true
			break
		}
		payload := build_disruptor_test_payload(seq, elem_sz)
		if got := box.ring.try_publish(payload) {
			if got != seq {
				res.pub_errors++
			}
			seq++
		} else {
			if !err.msg().starts_with('ring full:') {
				res.pub_errors++
				break
			}
			sys.sched_yield()
		}
	}
	done <- res
}

fn test_shm_disruptor_multithreaded_contended_torture() {
	capacity := u64(16)
	elem_sz := 32
	num_consumers := 4
	total_msgs := 4096 // 256 full ring wrap-around revolutions
	ring := new_shm_disruptor_ring(capacity, u64(elem_sz), num_consumers) or {
		assert false, 'new_shm_disruptor_ring failed: ${err}'
		return
	}
	mut box := &ShmRingBox{
		ring: ring
	}
	deadline_ns := time.sys_mono_now() + disruptor_torture_timeout_ns
	prod_done := chan DisruptorProducerResult{cap: 1}
	mut cons_done := []chan DisruptorConsumerStats{cap: num_consumers}
	for c in 0 .. num_consumers {
		ch := chan DisruptorConsumerStats{cap: 1}
		cons_done << ch
		go run_disruptor_consumer(mut box, c, total_msgs, elem_sz, deadline_ns, ch)
	}
	go run_disruptor_producer(mut box, total_msgs, elem_sz, deadline_ns, prod_done)

	pub_res := <-prod_done
	assert !pub_res.timed_out
	assert pub_res.pub_errors == 0
	mut stats := []DisruptorConsumerStats{cap: num_consumers}
	for c in 0 .. num_consumers {
		stats << <-cons_done[c]
	}

	assert stdatomic.load_i64(&box.ring.producer_seq) == i64(total_msgs - 1)
	assert box.ring.min_consumer_sequence() == i64(total_msgs - 1)
	assert box.ring.barrier_scans > 0
	assert box.ring.invariant_violation_count() == 0
	for c in 0 .. num_consumers {
		assert !stats[c].timed_out
		assert stats[c].consumed_count == i64(total_msgs)
		assert stats[c].order_errors == 0
		assert stats[c].mismatch_count == 0
		assert stats[c].last_seq == i64(total_msgs - 1)
		assert stdatomic.load_i64(&box.ring.consumer_seqs[c].seq) == i64(total_msgs - 1)
	}
	// Drained ring must return none for all valid consumers and fail closed for invalid ids.
	if _ := box.ring.try_consume(-1) {
		assert false, 'expected none for consumer_id=-1'
	}
	if _ := box.ring.try_consume(num_consumers) {
		assert false, 'expected none for consumer_id=num_consumers'
	}
	for c in 0 .. num_consumers {
		if _ := box.ring.try_consume(c) {
			assert false, 'expected empty drained ring for consumer_id=${c}'
		}
	}
}

fn test_shm_disruptor_atomic_empty_and_supervise_contracts() {
	elem_sz := 16
	mut ring := new_shm_disruptor_ring(4, u64(elem_sz), 2) or {
		assert false, 'new_shm_disruptor_ring failed: ${err}'
		return
	}
	// Oversized payload fails closed without advancing producer_seq.
	if _ := ring.try_publish([]u8{len: elem_sz + 1}) {
		assert false, 'oversized payload must be rejected'
	}
	assert stdatomic.load_i64(&ring.producer_seq) == -1
	assert ring.min_consumer_sequence() == -1
	assert ring.invariant_violation_count() == 0

	// Reject capacities and payload sizes exceeding max_i32 before int casts,
	// plus zero / non-power-of-two ring capacities.
	assert !is_power_of_two_u64(0)
	assert is_power_of_two_u64(1)
	assert is_power_of_two_u64(2)
	assert !is_power_of_two_u64(3)
	assert is_power_of_two_u64(4)
	if _ := new_shm_disruptor_ring(0, 16, 1) {
		assert false, 'capacity 0 must be rejected'
	}
	if _ := new_shm_disruptor_ring(3, 16, 1) {
		assert false, 'non-power-of-two capacity must be rejected'
	}
	if _ := new_shm_disruptor_ring(u64(max_i32) + 1, 16, 1) {
		assert false, 'capacity > max_i32 must be rejected'
	}
	if _ := new_shm_disruptor_ring(4, u64(max_i32), 1) {
		assert false, 'payload_size > max_i32 must be rejected'
	}

	// Boundary payload lengths: 0 (empty) and elem_sz (full slot) round-trips.
	s_empty := ring.try_publish([]u8{}) or {
		assert false, 'empty payload publish failed: ${err}'
		return
	}
	assert s_empty == 0
	full_payload := []u8{len: elem_sz, init: u8(0xab)}
	s_full := ring.try_publish(full_payload) or {
		assert false, 'full-slot payload publish failed: ${err}'
		return
	}
	assert s_full == 1
	c_empty := ring.try_consume(0) or {
		assert false, 'expected empty slot for consumer 0'
		return
	}
	assert c_empty.seq == 0 && c_empty.len == 0 && c_empty.payload.len == 0
	c_full := ring.try_consume(0) or {
		assert false, 'expected full slot for consumer 0'
		return
	}
	assert c_full.seq == 1 && int(c_full.len) == elem_sz && c_full.payload == full_payload

	// Corrupt slot descriptor must fail closed and increment invariant_violation_count().
	ring.slots[0] = ShmRingSlot{
		seq: 999
		len: u32(elem_sz + 4)
	}
	if _ := ring.try_consume(1) {
		assert false, 'corrupt slot must be rejected'
	}
	assert ring.invariant_violation_count() == 1

	// Calling with zero registered consumers falls back to atomic producer_seq.
	empty_ring := ShmDisruptorRing{
		capacity:     4
		mask:         3
		producer_seq: 7
	}
	assert empty_ring.min_consumer_sequence() == 7

	// Verify atomic-backed supervise_cluster_rpc_step end-to-end.
	res, shutdown := supervise_cluster_rpc_step(4, [u8(1), 2, 3, 4], 1000) or {
		assert false, 'supervise_cluster_rpc_step failed: ${err}'
		return
	}
	assert res.status == .healthy
	assert !shutdown
}
