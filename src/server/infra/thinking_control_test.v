// Scope: Unit and eviction-order tests for AnswerNowRegistry O(1) order_head/order_pos tracking.
// Targets: new_answer_now_registry, register, signal, consume_signal, unregister, active_count, total_signals.
// Invariants: bounded FIFO eviction drops oldest active entry, tombstone unregister/re-register never aliases newer entries, and compaction resets order memory when empty.
module infra

fn test_answer_now_registry_o1_eviction_and_tombstone_compaction() {
	mut reg := new_answer_now_registry(4)
	assert !reg.register('   ')
	for i in 0 .. 4 {
		assert reg.register('r${i}')
	}
	assert reg.active_count() == 4
	// Duplicate register is a no-op and preserves active count.
	assert reg.register('r0')
	assert reg.active_count() == 4

	// Unregister middle entry, then re-register same id; old tombstone must not evict new slot.
	reg.unregister('r1')
	assert reg.active_count() == 3
	assert !reg.signal('r1')
	assert reg.register('r1')
	assert reg.active_count() == 4

	// Adding r4 evicts oldest live entry r0 (not r1 which was re-registered at tail).
	assert reg.register('r4')
	assert reg.active_count() == 4
	assert !reg.signal('r0')
	assert reg.signal('r1')
	assert reg.consume_signal('r1')
	assert !reg.consume_signal('r1')
	assert reg.total_signals() == 1

	// Stress wrap/compaction over 200 sequential inserts + evictions + interleaved middle unregisters.
	mut want_fifo := ['r2', 'r3', 'r1', 'r4']
	for i in 5 .. 205 {
		id := 'r${i}'
		assert reg.register(id)
		if id !in want_fifo {
			for want_fifo.len >= 4 {
				want_fifo.delete(0)
			}
			want_fifo << id
		}
		assert reg.active_count() == want_fifo.len
		assert reg.order_pos.len == reg.active_count(), 'order_pos drift at i=${i}'
		if i % 3 == 0 {
			mid := 'r${i - 2}'
			reg.unregister(mid)
			mid_idx := want_fifo.index(mid)
			if mid_idx >= 0 {
				want_fifo.delete(mid_idx)
			}
			assert reg.order_pos.len == reg.active_count(), 'order_pos drift after mid unregister at i=${i}'
			assert reg.register(mid)
			if mid !in want_fifo {
				for want_fifo.len >= 4 {
					want_fifo.delete(0)
				}
				want_fifo << mid
			}
			assert reg.order_pos.len == reg.active_count(), 'order_pos drift after mid re-register at i=${i}'
		}
		assert reg.order.len < 16, 'expected periodic compaction, got order.len=${reg.order.len}'
	}
	assert !reg.signal('r201')
	for id in want_fifo {
		assert reg.signal(id), 'expected live entry ${id} in fifo=${want_fifo}'
		assert reg.consume_signal(id)
	}
	assert reg.total_signals() == 5

	// Emptying registry clears backing order/order_pos immediately.
	for id in want_fifo {
		reg.unregister(id)
		assert reg.order_pos.len == reg.active_count()
	}
	assert reg.active_count() == 0
	assert reg.order.len == 0
	assert reg.order_pos.len == 0
	assert reg.order_head == 0
}
