module model

import cuda

fn test_givens_reservoir_dispatch_unarmed_noops() {
	s := cuda.Stream(unsafe { nil })
	assert dispatch_givens_reservoir(GivensReservoirArgs{}, s) == 0

	// Armed modes with null pointers safely fall through to 0 without launching.
	for mode in 1 .. 7 {
		assert dispatch_givens_reservoir(GivensReservoirArgs{ mode: mode }, s) == 0
	}

	m := Qwen4ExpModel{}
	m.givens_reservoir_step_dispatch(1, 1, false, true)
}
