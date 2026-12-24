// Scope: Unarmed and null-pointer safety guards for Qwen4 fused-op GPU dispatchers.
// Targets: dispatch_fused_quant_exl3, dispatch_fused_moe_gdn_lru, dispatch_fused_norm_lora_gumbel, and cumulant trie.
// Invariants: mode 0 and armed modes 1..8 with null pointers return 0 without launching kernels.
module model

import cuda

fn test_fused_ops_dispatch_unarmed_noops() {
	s := cuda.Stream(unsafe { nil })
	assert dispatch_fused_quant_exl3(&FusedQuantExl3Args{}, s) == 0
	assert dispatch_fused_moe_gdn_lru(&FusedMoeGdnLruArgs{}, s) == 0
	assert dispatch_fused_norm_lora_gumbel(&FusedNormLoraGumbelArgs{}, s) == 0
	assert dispatch_fused_cumulant_trie(&FusedCumulantTrieArgs{}, s) == 0

	// Armed modes with null pointers safely fall through to 0 without launching.
	for mode in 1 .. 9 {
		assert dispatch_fused_quant_exl3(&FusedQuantExl3Args{ mode: mode }, s) == 0
		assert dispatch_fused_moe_gdn_lru(&FusedMoeGdnLruArgs{ mode: mode }, s) == 0
		assert dispatch_fused_norm_lora_gumbel(&FusedNormLoraGumbelArgs{ mode: mode }, s) == 0
		assert dispatch_fused_cumulant_trie(&FusedCumulantTrieArgs{ mode: mode }, s) == 0
	}

	mut m := Qwen4ExpModel{}
	m.cfg.kv_codec = 'fused_exl3_quant'
	m.fused_ops_step_dispatch(1, 1, false, true)
	assert m.cfg.kv_codec == 'fused_exl3_quant'
	assert m.act.d_token_ids == unsafe { nil }
	assert m.act.normed == unsafe { nil }
	assert m.act.residual == unsafe { nil }
	assert m.act.hidden == unsafe { nil }
	assert m.act.d_expert_ids == unsafe { nil }
	assert m.streams.compute == unsafe { nil }
	m.fused_ops_step_dispatch(0, 1, false, false)
	assert m.act.hidden == unsafe { nil }
	assert m.streams.compute == unsafe { nil }
}
