// Scope: Unarmed and null-pointer safety guards for Qwen4 Stream-K quant/WHT and ranked-scan dispatchers.
// Targets: dispatch_streamk_quant_wht, dispatch_ranked_scan_kdtree, and streamk_scan_step_dispatch.
// Invariants: mode 0 and armed modes 1..7 with null pointers return 0 without launching kernels.
module dispatch

import cuda

fn test_streamk_scan_dispatch_unarmed_noops() {
	s := cuda.Stream(unsafe { nil })
	assert dispatch_streamk_quant_wht(&StreamKQuantWhtArgs{}, s) == 0
	assert dispatch_ranked_scan_kdtree(&RankedScanKdTreeArgs{}, s) == 0

	// Armed modes with null pointers safely fall through to 0 without launching.
	for mode in 1 .. 8 {
		assert dispatch_streamk_quant_wht(&StreamKQuantWhtArgs{ mode: mode }, s) == 0
		assert dispatch_ranked_scan_kdtree(&RankedScanKdTreeArgs{ mode: mode }, s) == 0
	}

	mut ctx := DispatchCtx{}
	ctx.cfg.kv_codec = 'streamk_lora_wht'
	ctx.cfg.lora_spec = 'test_lora'
	streamk_scan_step_dispatch(&ctx, 1, 1, false, true)
	assert ctx.cfg.kv_codec == 'streamk_lora_wht'
	assert ctx.cfg.lora_spec == 'test_lora'
	assert ctx.act.normed == unsafe { nil }
	assert ctx.streams.compute == unsafe { nil }
	streamk_scan_step_dispatch(&ctx, 0, 1, false, false)
	assert ctx.act.normed == unsafe { nil }
	assert ctx.streams.compute == unsafe { nil }
}
