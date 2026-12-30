// Scope: Unarmed and null-pointer safety guards for Qwen4 MXFP4, split-D, and Euler-tree dispatchers.
// Targets: dispatch_mxfp4_exl3_gemm, dispatch_splitd_attn_cert, and dispatch_euler_tree_gdn_sample.
// Invariants: mode 0 and armed modes 1..9 with null pointers return 0 without launching kernels.
module dispatch

import cuda

fn test_mxfp4_splitd_dispatch_unarmed_noops() {
	s := cuda.Stream(unsafe { nil })
	assert dispatch_mxfp4_exl3_gemm(&Mxfp4Exl3GemmArgs{}, s) == 0
	assert dispatch_splitd_attn_cert(&SplitDAttnCertArgs{}, s) == 0
	assert dispatch_euler_tree_gdn_sample(&EulerTreeGdnSampleArgs{}, s) == 0

	// Armed modes with null pointers safely fall through to 0 without launching.
	for mode in 1 .. 10 {
		assert dispatch_mxfp4_exl3_gemm(&Mxfp4Exl3GemmArgs{ mode: mode }, s) == 0
		assert dispatch_splitd_attn_cert(&SplitDAttnCertArgs{ mode: mode }, s) == 0
		assert dispatch_euler_tree_gdn_sample(&EulerTreeGdnSampleArgs{ mode: mode }, s) == 0
	}

	mut ctx := DispatchCtx{}
	ctx.cfg.kv_codec = 'mxfp4_exl3'
	mxfp4_splitd_step_dispatch(&ctx, 1, 1, false, true)
	assert ctx.cfg.kv_codec == 'mxfp4_exl3'
	assert ctx.act.normed == unsafe { nil }
	assert ctx.act.q_buf == unsafe { nil }
	assert ctx.act.attn_out == unsafe { nil }
	assert ctx.kv_bufs.flat_kv_k_buf == unsafe { nil }
	assert ctx.kv_bufs.flat_kv_v_buf == unsafe { nil }
	assert ctx.gdn_bufs.d_parent_idx == unsafe { nil }
	assert ctx.streams.compute == unsafe { nil }
	mxfp4_splitd_step_dispatch(&ctx, 0, 1, false, false)
	assert ctx.act.attn_out == unsafe { nil }
	assert ctx.streams.compute == unsafe { nil }

	// Mode 4 batch-size safety boundary (kills bsz > 1048576 mutant in CPU mode).
	mut dummy_tok := [i32(0)]
	mut dummy_logits := [f32(0.0)]
	assert dispatch_euler_tree_gdn_sample(&EulerTreeGdnSampleArgs{
		mode:       4
		out_tokens: dummy_tok.data
		logits_f32: dummy_logits.data
		bsz:        1048577
		vocab_size: 16
	}, s) == cuda.es_err_invalid_arg
	assert dispatch_euler_tree_gdn_sample(&EulerTreeGdnSampleArgs{
		mode:       4
		out_tokens: dummy_tok.data
		logits_f32: dummy_logits.data
		bsz:        1048576
		vocab_size: 16
	}, s) == cuda.es_err_unsupported
}
