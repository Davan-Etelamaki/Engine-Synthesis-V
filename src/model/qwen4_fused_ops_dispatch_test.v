module model

import cuda

fn test_fused_ops_dispatch_unarmed_noops() {
	s := cuda.Stream(unsafe { nil })
	assert dispatch_fused_quant_exl3(FusedQuantExl3Args{}, s) == 0
	assert dispatch_fused_moe_gdn_lru(FusedMoeGdnLruArgs{}, s) == 0
	assert dispatch_fused_norm_lora_gumbel(FusedNormLoraGumbelArgs{}, s) == 0
	assert dispatch_fused_cumulant_trie(FusedCumulantTrieArgs{}, s) == 0

	// Armed modes with null pointers safely fall through to 0 without launching.
	for mode in 1 .. 9 {
		assert dispatch_fused_quant_exl3(FusedQuantExl3Args{ mode: mode }, s) == 0
		assert dispatch_fused_moe_gdn_lru(FusedMoeGdnLruArgs{ mode: mode }, s) == 0
		assert dispatch_fused_norm_lora_gumbel(FusedNormLoraGumbelArgs{ mode: mode }, s) == 0
		assert dispatch_fused_cumulant_trie(FusedCumulantTrieArgs{ mode: mode }, s) == 0
	}

	m := Qwen4ExpModel{}
	m.fused_ops_step_dispatch(1, 1, false, true)
}
