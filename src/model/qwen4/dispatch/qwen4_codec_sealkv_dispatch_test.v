// Scope: Unarmed and null-pointer safety guards for Qwen4 codec, SealKV, and PHOTON/QSA dispatchers.
// Targets: dispatch_quant_sealkv, dispatch_runtime_codec, and dispatch_photon_qsa_loop.
// Invariants: mode 0 and armed modes 1..6 with null pointers return 0 without launching kernels.
module dispatch

import cuda

fn test_codec_sealkv_dispatch_unarmed_noops() {
	s := cuda.Stream(unsafe { nil })
	assert dispatch_quant_sealkv(&CodecQuantSealArgs{}, s) == 0
	assert dispatch_runtime_codec(&RuntimeCodecArgs{}, s) == 0
	assert dispatch_photon_qsa_loop(&PhotonQsaLoopArgs{}, s) == 0

	// Armed mode with null pointers safely falls through to 0 without launching.
	for mode in 1 .. 7 {
		assert dispatch_quant_sealkv(&CodecQuantSealArgs{ mode: mode }, s) == 0
		assert dispatch_runtime_codec(&RuntimeCodecArgs{ mode: mode }, s) == 0
		assert dispatch_photon_qsa_loop(&PhotonQsaLoopArgs{ mode: mode }, s) == 0
	}

	mut ctx := DispatchCtx{}
	ctx.cfg.sealkv_enabled = true
	ctx.cfg.kv_codec = 'sealkv_packed'
	codec_sealkv_step_dispatch(&ctx, 1, 1, false, true)
	assert ctx.cfg.sealkv_enabled
	assert ctx.cfg.kv_codec == 'sealkv_packed'
	assert ctx.act.normed == unsafe { nil }
	assert ctx.act.attn_out == unsafe { nil }
	assert ctx.kv_bufs.photon_fine_k_ring == unsafe { nil }
	assert ctx.streams.compute == unsafe { nil }
	codec_sealkv_step_dispatch(&ctx, 0, 1, false, false)
	assert ctx.act.attn_out == unsafe { nil }
	assert ctx.streams.compute == unsafe { nil }
}
