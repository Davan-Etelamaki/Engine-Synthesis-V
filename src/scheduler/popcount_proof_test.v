// Scope: Exhaustive correctness proof for the scheduler 16-bit population count helper.
// Targets: popcount_u16 compared against a bit-loop reference.
// Invariants: exact match across all 65,536 possible u16 input values including 0x0000 and 0xffff.
module scheduler

fn ref_popcount_u16(x u16) int {
	mut count := 0
	for bit in 0 .. 16 {
		if ((x >> u16(bit)) & u16(1)) != 0 {
			count++
		}
	}
	return count
}

fn test_popcount_u16_exhaustive_all_65536() {
	assert popcount_u16(u16(0)) == 0
	assert popcount_u16(u16(0xffff)) == 16
	for x in 0 .. 65536 {
		v := u16(x)
		assert popcount_u16(v) == ref_popcount_u16(v)
	}
}
