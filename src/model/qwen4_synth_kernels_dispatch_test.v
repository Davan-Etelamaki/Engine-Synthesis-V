// Scope: Unit verification for synthesized KV, GDN/ops, and GEMV/MoE dispatch helpers.
// Targets: dispatch_synth_kv, dispatch_synth_gdn_ops, dispatch_synth_gemv_moe, synth_kernels_step_dispatch.
// Invariants: unarmed/dry-run/null-guarded modes return 0 cleanly without launching invalid pointers.
module model

import cuda

fn test_synth_kernels_dispatch_guards() {
	s := cuda.Stream(unsafe { nil })
	assert dispatch_synth_kv(SynthKvDispatchArgs{ mode: 0 }, s) == 0
	assert dispatch_synth_kv(SynthKvDispatchArgs{ mode: 1, num_heads: 2, seq_len: 16, head_dim: 32 },
		s) == 0
	assert dispatch_synth_kv(SynthKvDispatchArgs{ mode: 8, num_pages: 1, page_bytes: 64 }, s) == 0

	assert dispatch_synth_gdn_ops(SynthGdnOpsDispatchArgs{ mode: 0 }, s) == 0
	assert dispatch_synth_gdn_ops(SynthGdnOpsDispatchArgs{ mode: 1, bsz: 1, num_heads: 2 }, s) == 0
	assert dispatch_synth_gdn_ops(SynthGdnOpsDispatchArgs{ mode: 12, num_elems_i64: 16 }, s) == 0

	assert dispatch_synth_gemv_moe(SynthGemvMoeDispatchArgs{ mode: 0 }, s) == 0
	assert dispatch_synth_gemv_moe(SynthGemvMoeDispatchArgs{ mode: 1, bsz: 1, n_out: 8, n_in: 16 },
		s) == 0
	assert dispatch_synth_gemv_moe(SynthGemvMoeDispatchArgs{ mode: 15, num_elems: 16 }, s) == 0

	m := Qwen4ExpModel{}
	m.synth_kernels_step_dispatch(1, 1, false, true)
	m.synth_kernels_step_dispatch(0, 1, false, false)
}
