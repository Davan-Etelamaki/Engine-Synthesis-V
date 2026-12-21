// Scope: Shared-memory disruptor ring cache-line padding, wrap-around FIFO, and slow-consumer gating.
// Targets: PaddedSeq sizing, slab/consumer initialization, 3x wrap-around, and multi-consumer backpressure.
// Invariants: 64-byte PaddedSeq isolation and publisher stalls strictly behind the slowest consumer index.
module scheduler

fn test_proof_padded_seq_cache_line_size_and_producer_isolation() {
	assert sizeof(PaddedSeq) == 64
	ring := new_shm_disruptor_ring(8, 32, 4) or {
		assert false, 'new_shm_disruptor_ring failed: ${err}'
		return
	}
	assert ring.slab.len == int(8 * 32)
	assert ring.consumer_seqs.len == 4
	for c in 0 .. 4 {
		assert ring.consumer_seqs[c].seq == -1
	}
	p_addr := u64(&ring.producer_seq)
	c_addr := u64(&ring.sequence_clear_of_consumers)
	diff := if c_addr > p_addr { c_addr - p_addr } else { p_addr - c_addr }
	assert diff >= 64
}

fn test_proof_shm_disruptor_ring_fifo_wrap_around_3x_capacity() {
	cap := u64(16)
	elem_sz := u64(16)
	mut ring := new_shm_disruptor_ring(cap, elem_sz, 2) or {
		assert false, 'new_shm_disruptor_ring failed: ${err}'
		return
	}
	total_msgs := int(cap) * 3
	mut next_consume_0 := 0
	mut next_consume_1 := 0
	for seq_i in 0 .. total_msgs {
		msg_len := (seq_i % 12) + 1
		mut payload := []u8{len: msg_len}
		for b in 0 .. msg_len {
			payload[b] = u8((seq_i * 7 + b) & 0xff)
		}
		seq := ring.try_publish(payload) or {
			assert false, 'try_publish failed at ${seq_i}: ${err}'
			return
		}
		assert seq == u64(seq_i)
		// Drain periodically so wrap-around occurs cleanly across 3x capacity.
		if (seq_i + 1) % 4 == 0 {
			for _ in 0 .. 4 {
				s0 := ring.try_consume(0) or {
					assert false, 'consumer 0 missing seq ${next_consume_0}'
					return
				}
				assert s0.seq == u64(next_consume_0)
				expected_len0 := (next_consume_0 % 12) + 1
				assert int(s0.len) == expected_len0
				assert s0.payload.len == expected_len0
				for b in 0 .. expected_len0 {
					assert s0.payload[b] == u8((next_consume_0 * 7 + b) & 0xff)
				}
				next_consume_0++

				s1 := ring.try_consume(1) or {
					assert false, 'consumer 1 missing seq ${next_consume_1}'
					return
				}
				assert s1.seq == u64(next_consume_1)
				assert s1.payload == s0.payload
				next_consume_1++
			}
		}
	}
	assert next_consume_0 == total_msgs
	assert next_consume_1 == total_msgs
	assert ring.min_consumer_sequence() == i64(total_msgs - 1)
}

fn test_proof_shm_disruptor_multi_consumer_backpressure() {
	mut ring := new_shm_disruptor_ring(4, 8, 3) or {
		assert false, 'new_shm_disruptor_ring failed: ${err}'
		return
	}
	// Fill all 4 slots.
	for i in 0 .. 4 {
		seq := ring.try_publish([u8(i), u8(i + 10)]) or {
			assert false, 'publish ${i} failed: ${err}'
			return
		}
		assert seq == u64(i)
	}
	// 5th publish must fail while all consumers are at -1.
	if _ := ring.try_publish([u8(99)]) {
		assert false, 'expected ring full backpressure'
	}
	// Consumers 0 and 1 drain all 4 slots, but consumer 2 stays stalled at -1.
	for _ in 0 .. 4 {
		_ = ring.try_consume(0) or { panic('c0') }
		_ = ring.try_consume(1) or { panic('c1') }
	}
	assert ring.min_consumer_sequence() == -1
	// Still blocked by slowest consumer (consumer 2).
	if _ := ring.try_publish([u8(99)]) {
		assert false, 'slowest consumer must still gate producer'
	}
	// Advance consumer 2 by 1 slot -> exactly 1 new publish succeeds.
	s2 := ring.try_consume(2) or { panic('c2') }
	assert s2.seq == 0 && s2.payload == [u8(0), 10]
	seq4 := ring.try_publish([u8(42), 43]) or {
		assert false, 'expected publish after slowest consumer advanced: ${err}'
		return
	}
	assert seq4 == 4
	if _ := ring.try_publish([u8(44)]) {
		assert false, 'ring should be full again after 1 freed slot is reused'
	}
}
