// Scope: Unit verification for synthesized KV, GDN/ops, and GEMV/MoE dispatch helpers.
// Targets: dispatch_synth_kv, dispatch_synth_gdn_ops, dispatch_synth_gemv_moe, synth_kernels_step_dispatch.
// Invariants: unarmed/dry-run/null-guarded modes return 0 cleanly without launching invalid pointers.
module dispatch

import cuda

fn test_synth_kernels_dispatch_guards() {
	s := cuda.Stream(unsafe { nil })
	assert dispatch_synth_kv(&SynthKvDispatchArgs{ mode: 0 }, s) == 0
	assert dispatch_synth_kv(&SynthKvDispatchArgs{ mode: 1, num_heads: 2, seq_len: 16, head_dim: 32 },
		s) == 0
	assert dispatch_synth_kv(&SynthKvDispatchArgs{ mode: 8, num_pages: 1, page_bytes: 64 }, s) == 0

	assert dispatch_synth_gdn_ops(&SynthGdnOpsDispatchArgs{ mode: 0 }, s) == 0
	assert dispatch_synth_gdn_ops(&SynthGdnOpsDispatchArgs{ mode: 1, bsz: 1, num_heads: 2 }, s) == 0
	assert dispatch_synth_gdn_ops(&SynthGdnOpsDispatchArgs{ mode: 12, num_elems_i64: 16 }, s) == 0

	assert dispatch_synth_gemv_moe(&SynthGemvMoeDispatchArgs{ mode: 0 }, s) == 0
	assert dispatch_synth_gemv_moe(&SynthGemvMoeDispatchArgs{ mode: 1, bsz: 1, n_out: 8, n_in: 16 },
		s) == 0
	assert dispatch_synth_gemv_moe(&SynthGemvMoeDispatchArgs{ mode: 15, num_elems: 16 }, s) == 0

	mut ctx := DispatchCtx{}
	synth_kernels_step_dispatch(&ctx, 1, 1, false, true)!
	synth_kernels_step_dispatch(&ctx, 0, 1, false, false)!
	// Default prod codecs take the fast skip path cleanly.
	ctx.cfg.kv_codec = 'nvfp4'
	synth_kernels_step_dispatch(&ctx, 1, 8, false, false)!
	ctx.cfg.kv_codec = 'fp16'
	synth_kernels_step_dispatch(&ctx, 4, 16, true, false)!

	// Verify SynthScratchBump alignment, non-aliasing, and capacity bounds checking.
	mut b := new_synth_scratch_bump(voidptr(0x10000), 1024)!
	p1 := b.alloc(12)!
	p2 := b.alloc(300)!
	assert u64(p1) == 0x10000
	assert u64(p2) == 0x10100
	rem_p, rem_n := b.remaining()
	assert u64(rem_p) == 0x10300
	assert rem_n == 256
	mut overflowed := false
	_ = b.alloc(257) or {
		overflowed = true
		unsafe { nil }
	}
	assert overflowed

	// Verify synth_check_src_cap enforces activation/weight buffer capacity bounds.
	synth_check_src_cap(128, 2, 256, 'exact_fit')!
	mut cap_err := false
	synth_check_src_cap(129, 2, 256, 'over_cap') or { cap_err = true }
	assert cap_err
	mut zero_err := false
	synth_check_src_cap(0, 2, 256, 'zero_elems') or { zero_err = true }
	assert zero_err
}
