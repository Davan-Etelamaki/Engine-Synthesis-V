// Scope: Unarmed and null-pointer safety guards for Qwen4 block-factor GPU dispatchers.
// Targets: dispatch_block_factor_gemv_moe, dispatch_block_factor_state_qr, and dispatch_block_factor_dual_attn.
// Invariants: mode 0 and armed modes 1..4 with null pointers return 0 without launching kernels.
module dispatch

import cuda

fn test_block_factor_dispatch_unarmed_noops() {
	s := cuda.Stream(unsafe { nil })
	assert dispatch_block_factor_gemv_moe(&BlockFactorGemvMoeArgs{}, s) == 0
	assert dispatch_block_factor_state_qr(&BlockFactorStateQrArgs{}, s) == 0
	assert dispatch_block_factor_dual_attn(&BlockFactorDualAttnArgs{}, s) == 0

	// Armed modes with null pointers safely fall through to 0 without launching.
	for mode in 1 .. 5 {
		assert dispatch_block_factor_gemv_moe(&BlockFactorGemvMoeArgs{ mode: mode }, s) == 0
		assert dispatch_block_factor_state_qr(&BlockFactorStateQrArgs{ mode: mode }, s) == 0
		assert dispatch_block_factor_dual_attn(&BlockFactorDualAttnArgs{ mode: mode }, s) == 0
	}

	mut ctx := DispatchCtx{}
	ctx.cfg.kv_codec = 'block_factor_xor4'
	block_factor_step_dispatch(&ctx, 1, 1, false, true)
	assert ctx.cfg.kv_codec == 'block_factor_xor4'
	assert ctx.act.normed == unsafe { nil }
	assert ctx.act.attn_out == unsafe { nil }
	assert ctx.kv_bufs.flat_kv_k_buf == unsafe { nil }
	assert ctx.kv_bufs.flat_kv_v_buf == unsafe { nil }
	assert ctx.streams.compute == unsafe { nil }
	block_factor_step_dispatch(&ctx, 0, 1, false, false)
	assert ctx.act.attn_out == unsafe { nil }
	assert ctx.streams.compute == unsafe { nil }
}
