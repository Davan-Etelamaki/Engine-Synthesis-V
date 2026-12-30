// Scope: Live CUDA GPU verification for Euler-tree Philox Gumbel-max sampling fail-closed sentinels and capture guard.
// Targets: dispatch_euler_tree_gdn_sample, cuda.stream_is_capturing.
// Invariants: Fail-closed CUDA presence, poisoned outputs verified before launch, all-NaN writes -1/0xFFFFFFFF sentinels and returns es_err_cuda, and active graph capture fails closed without D2H sync.
module dispatch

import cuda

fn test_euler_tree_gdn_sample_fail_closed_on_nan_gpu() {
	assert cuda.is_cuda_enabled() && cuda.device_count() > 0
	s := cuda.Stream(unsafe { nil })
	vocab := i32(16)
	bytes_logits := u64(vocab) * 4
	nan_bits := u32(0x7FC00000)
	poison_u32 := u32(0x12345678)
	poison_i32 := i32(0x12345678)

	mut h_nan := []u32{len: int(vocab), init: nan_bits}
	mut h_good := []f32{len: int(vocab), init: f32(-4.0)}
	h_good[5] = f32(10.0)
	h_poison_i32 := [poison_i32]
	h_poison_u32 := [poison_u32]

	d_logits := cuda.malloc_device(bytes_logits) or { panic('malloc_device logits failed') }
	d_tok := cuda.malloc_device(4) or { panic('malloc_device tok failed') }
	d_roff := cuda.malloc_device(4) or { panic('malloc_device roff failed') }
	d_rword := cuda.malloc_device(4) or { panic('malloc_device rword failed') }
	defer {
		cuda.free_device(d_logits)
		cuda.free_device(d_tok)
		cuda.free_device(d_roff)
		cuda.free_device(d_rword)
	}

	mut got_tok := [i32(0)]
	mut got_off := [u32(0)]
	mut got_word := [u32(0)]
	mut probe_nan := [u32(0)]

	// Poison all outputs with non-sentinel 0x12345678 and verify readback before launch.
	assert cuda.memcpy_sync(d_logits, h_nan.data, bytes_logits, 1) == 0
	assert cuda.memcpy_sync(probe_nan.data, d_logits, 4, cuda.cuda_memcpy_device_to_host) == 0
	assert probe_nan[0] == nan_bits
	assert cuda.memcpy_sync(d_tok, h_poison_i32.data, 4, 1) == 0
	assert cuda.memcpy_sync(d_roff, h_poison_u32.data, 4, 1) == 0
	assert cuda.memcpy_sync(d_rword, h_poison_u32.data, 4, 1) == 0
	assert cuda.memcpy_sync(got_tok.data, d_tok, 4, cuda.cuda_memcpy_device_to_host) == 0
	assert cuda.memcpy_sync(got_off.data, d_roff, 4, cuda.cuda_memcpy_device_to_host) == 0
	assert cuda.memcpy_sync(got_word.data, d_rword, 4, cuda.cuda_memcpy_device_to_host) == 0
	assert got_tok[0] == poison_i32
	assert got_off[0] == poison_u32
	assert got_word[0] == poison_u32

	mut args := EulerTreeGdnSampleArgs{
		mode:              4
		out_tokens:        unsafe { &i32(d_tok) }
		out_revidx_offset: unsafe { &u32(d_roff) }
		out_revidx_word:   unsafe { &u32(d_rword) }
		logits_f32:        unsafe { &f32(d_logits) }
		bsz:               1
		vocab_size:        vocab
		temperature:       f32(0.0)
		seed:              u64(42)
	}

	// All-NaN row must overwrite poison with -1 / 0xFFFFFFFF sentinels and fail closed.
	assert dispatch_euler_tree_gdn_sample(&args, s) == cuda.es_err_cuda
	assert cuda.memcpy_sync(got_tok.data, d_tok, 4, cuda.cuda_memcpy_device_to_host) == 0
	assert cuda.memcpy_sync(got_off.data, d_roff, 4, cuda.cuda_memcpy_device_to_host) == 0
	assert cuda.memcpy_sync(got_word.data, d_rword, 4, cuda.cuda_memcpy_device_to_host) == 0
	assert got_tok[0] == -1
	assert got_off[0] == u32(0xFFFFFFFF)
	assert got_word[0] == u32(0xFFFFFFFF)

	// Positive control: finite dominant logit at token 5 succeeds and overwrites poison with valid revidx.
	assert cuda.memcpy_sync(d_logits, h_good.data, bytes_logits, 1) == 0
	assert cuda.memcpy_sync(d_tok, h_poison_i32.data, 4, 1) == 0
	assert cuda.memcpy_sync(d_roff, h_poison_u32.data, 4, 1) == 0
	assert cuda.memcpy_sync(d_rword, h_poison_u32.data, 4, 1) == 0
	assert dispatch_euler_tree_gdn_sample(&args, s) == cuda.es_ok
	assert cuda.memcpy_sync(got_tok.data, d_tok, 4, cuda.cuda_memcpy_device_to_host) == 0
	assert cuda.memcpy_sync(got_off.data, d_roff, 4, cuda.cuda_memcpy_device_to_host) == 0
	assert cuda.memcpy_sync(got_word.data, d_rword, 4, cuda.cuda_memcpy_device_to_host) == 0
	assert got_tok[0] == 5
	assert got_off[0] != u32(0xFFFFFFFF) && got_off[0] != poison_u32
	assert got_word[0] < 4

	// Oversized batch size fails closed with es_err_invalid_arg.
	mut bad_bsz_args := args
	bad_bsz_args.bsz = 1048577
	assert dispatch_euler_tree_gdn_sample(&bad_bsz_args, s) == cuda.es_err_invalid_arg

	// Active CUDA-graph capture fails closed without D2H sync or touching poisoned outputs.
	cap_s := cuda.stream_create_non_blocking()
	assert cap_s != unsafe { nil }
	defer {
		cuda.stream_destroy(cap_s)
	}
	assert !cuda.stream_is_capturing(cap_s)
	assert cuda.memcpy_sync(d_tok, h_poison_i32.data, 4, 1) == 0
	assert cuda.stream_begin_capture(cap_s) == 0
	assert cuda.stream_is_capturing(cap_s)
	assert dispatch_euler_tree_gdn_sample(&args, cap_s) == cuda.es_err_cuda
	mut gr := cuda.Graph(unsafe { nil })
	mut ex := cuda.GraphExec(unsafe { nil })
	end_rc := cuda.stream_end_capture_and_instantiate(cap_s, &gr, &ex)
	if end_rc == 0 {
		cuda.graph_destroy_pair(gr, ex)
	}
	assert !cuda.stream_is_capturing(cap_s)
	assert cuda.memcpy_sync(got_tok.data, d_tok, 4, cuda.cuda_memcpy_device_to_host) == 0
	assert got_tok[0] == poison_i32
}
