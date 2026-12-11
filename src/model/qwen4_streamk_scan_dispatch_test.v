module model

import cuda

fn test_streamk_scan_dispatch_unarmed_noops() {
	s := cuda.Stream(unsafe { nil })
	assert dispatch_streamk_quant_wht(StreamKQuantWhtArgs{}, s) == 0
	assert dispatch_ranked_scan_kdtree(RankedScanKdTreeArgs{}, s) == 0

	// Armed modes with null pointers safely fall through to 0 without launching.
	for mode in 1 .. 8 {
		assert dispatch_streamk_quant_wht(StreamKQuantWhtArgs{ mode: mode }, s) == 0
		assert dispatch_ranked_scan_kdtree(RankedScanKdTreeArgs{ mode: mode }, s) == 0
	}

	m := Qwen4ExpModel{}
	m.streamk_scan_step_dispatch(1, 1, false, true)
}
