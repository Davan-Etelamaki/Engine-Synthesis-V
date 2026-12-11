module model

import cuda

fn test_block_factor_dispatch_unarmed_noops() {
	s := cuda.Stream(unsafe { nil })
	assert dispatch_block_factor_gemv_moe(BlockFactorGemvMoeArgs{}, s) == 0
	assert dispatch_block_factor_state_qr(BlockFactorStateQrArgs{}, s) == 0
	assert dispatch_block_factor_dual_attn(BlockFactorDualAttnArgs{}, s) == 0

	// Armed modes with null pointers safely fall through to 0 without launching.
	for mode in 1 .. 5 {
		assert dispatch_block_factor_gemv_moe(BlockFactorGemvMoeArgs{ mode: mode }, s) == 0
		assert dispatch_block_factor_state_qr(BlockFactorStateQrArgs{ mode: mode }, s) == 0
		assert dispatch_block_factor_dual_attn(BlockFactorDualAttnArgs{ mode: mode }, s) == 0
	}

	m := Qwen4ExpModel{}
	m.block_factor_step_dispatch(1, 1, false, true)
}
