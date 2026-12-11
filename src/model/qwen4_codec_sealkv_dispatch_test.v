module model

import cuda

fn test_codec_sealkv_dispatch_unarmed_noops() {
	s := cuda.Stream(unsafe { nil })
	assert dispatch_quant_sealkv(CodecQuantSealArgs{}, s) == 0
	assert dispatch_runtime_codec(RuntimeCodecArgs{}, s) == 0
	assert dispatch_photon_qsa_loop(PhotonQsaLoopArgs{}, s) == 0

	// Armed mode with null pointers safely falls through to 0 without launching.
	for mode in 1 .. 7 {
		assert dispatch_quant_sealkv(CodecQuantSealArgs{ mode: mode }, s) == 0
		assert dispatch_runtime_codec(RuntimeCodecArgs{ mode: mode }, s) == 0
		assert dispatch_photon_qsa_loop(PhotonQsaLoopArgs{ mode: mode }, s) == 0
	}

	m := Qwen4ExpModel{}
	m.codec_sealkv_step_dispatch(1, 1, false, true)
}
