// Scope: Unarmed and null-pointer safety guards for Qwen4 MXFP4, split-D, and Euler-tree dispatchers.
// Targets: dispatch_mxfp4_exl3_gemm, dispatch_splitd_attn_cert, and dispatch_euler_tree_gdn_sample.
// Invariants: mode 0 and armed modes 1..9 with null pointers return 0 without launching kernels.
module model

import cuda

fn test_mxfp4_splitd_dispatch_unarmed_noops() {
	s := cuda.Stream(unsafe { nil })
	assert dispatch_mxfp4_exl3_gemm(Mxfp4Exl3GemmArgs{}, s) == 0
	assert dispatch_splitd_attn_cert(SplitDAttnCertArgs{}, s) == 0
	assert dispatch_euler_tree_gdn_sample(EulerTreeGdnSampleArgs{}, s) == 0

	// Armed modes with null pointers safely fall through to 0 without launching.
	for mode in 1 .. 10 {
		assert dispatch_mxfp4_exl3_gemm(Mxfp4Exl3GemmArgs{ mode: mode }, s) == 0
		assert dispatch_splitd_attn_cert(SplitDAttnCertArgs{ mode: mode }, s) == 0
		assert dispatch_euler_tree_gdn_sample(EulerTreeGdnSampleArgs{ mode: mode }, s) == 0
	}

	m := Qwen4ExpModel{}
	m.mxfp4_splitd_step_dispatch(1, 1, false, true)
}
