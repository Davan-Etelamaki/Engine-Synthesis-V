// Scope: GPU FFI CUDA graph capture/replay safety test for DFlash2 split-K kernels.
// Targets: dflash2 split-K graph captured at bsz=1 surviving subsequent bsz=8 growth.
// Invariants: graph launch succeeds cleanly with no illegal memory access or workspace aliasing.
module cuda

fn test_gpu_dflash2_splitk_graph_bsz1_survives_bsz8_growth() {
	assert is_cuda_enabled() && device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	stream := stream_create_non_blocking()
	assert stream != unsafe { nil }, 'stream_create_non_blocking returned nil'
	defer {
		stream_destroy(stream)
	}

	max_bsz := 8
	block_size := 8
	num_q_heads := 32
	num_kv_heads := 8
	head_dim := 128
	ring_cap := 2048
	rope_theta := f32(1000000.0)
	rms_eps := f32(1e-6)

	rc_pre := dflash2_prealloc_splitk_scratch(max_bsz, block_size, num_q_heads, head_dim,
		ring_cap, stream)
	assert rc_pre == 0, 'dflash2_prealloc_splitk_scratch failed: rc=${rc_pre}'

	q_bytes := u64(max_bsz * block_size * num_q_heads * head_dim) * 2
	kv_block_bytes := u64(max_bsz * block_size * num_kv_heads * head_dim) * 2
	kv_ring_bytes := u64(max_bsz * ring_cap * num_kv_heads * head_dim) * 2
	norm_bytes := u64(head_dim) * 2
	meta_bytes := u64(max_bsz) * 4

	d_q := malloc_device(q_bytes) or { assert false, '${err}'; return }
	d_kb := malloc_device(kv_block_bytes) or { assert false, '${err}'; return }
	d_vb := malloc_device(kv_block_bytes) or { assert false, '${err}'; return }
	d_kr := malloc_device(kv_ring_bytes) or { assert false, '${err}'; return }
	d_vr := malloc_device(kv_ring_bytes) or { assert false, '${err}'; return }
	d_qn := malloc_device(norm_bytes) or { assert false, '${err}'; return }
	d_kn := malloc_device(norm_bytes) or { assert false, '${err}'; return }
	d_out := malloc_device(q_bytes) or { assert false, '${err}'; return }
	d_slots := &i32(malloc_device(meta_bytes) or { assert false, '${err}'; return })
	d_ctx := &i32(malloc_device(meta_bytes) or { assert false, '${err}'; return })
	d_bpos := &i32(malloc_device(meta_bytes) or { assert false, '${err}'; return })
	defer {
		free_device(d_q)
		free_device(d_kb)
		free_device(d_vb)
		free_device(d_kr)
		free_device(d_vr)
		free_device(d_qn)
		free_device(d_kn)
		free_device(d_out)
		free_device(voidptr(d_slots))
		free_device(voidptr(d_ctx))
		free_device(voidptr(d_bpos))
	}

	_ = memset_async(d_q, 0, q_bytes, stream)
	_ = memset_async(d_kb, 0, kv_block_bytes, stream)
	_ = memset_async(d_vb, 0, kv_block_bytes, stream)
	_ = memset_async(d_kr, 0, kv_ring_bytes, stream)
	_ = memset_async(d_vr, 0, kv_ring_bytes, stream)
	_ = memset_async(d_qn, 0, norm_bytes, stream)
	_ = memset_async(d_kn, 0, norm_bytes, stream)
	_ = memset_async(d_out, 0, q_bytes, stream)

	h_slots := [i32(0), 1, 2, 3, 4, 5, 6, 7]
	h_ctx := [i32(32), 32, 32, 32, 32, 32, 32, 32]
	h_bpos := [i32(32), 32, 32, 32, 32, 32, 32, 32]
	assert memcpy_sync(voidptr(d_slots), h_slots.data, meta_bytes, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(voidptr(d_ctx), h_ctx.data, meta_bytes, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(voidptr(d_bpos), h_bpos.data, meta_bytes, cuda_memcpy_host_to_device) == 0

	// 1. Warmup bsz=1 eager
	rc_w := dflash2_bidir_sliding_attn_bf16(d_q, d_kb, d_vb, d_kr, d_vr, d_qn, d_kn, d_slots,
		d_ctx, d_bpos, d_out, 1, block_size, num_q_heads, num_kv_heads, head_dim, ring_cap,
		rope_theta, rms_eps, stream)
	assert rc_w == 0, 'bsz=1 warmup failed: rc=${rc_w}'
	assert stream_synchronize(stream) == 0

	// 2. Capture bsz=1 CUDA graph
	assert stream_begin_capture(stream) == 0
	rc_cap := dflash2_bidir_sliding_attn_bf16(d_q, d_kb, d_vb, d_kr, d_vr, d_qn, d_kn, d_slots,
		d_ctx, d_bpos, d_out, 1, block_size, num_q_heads, num_kv_heads, head_dim, ring_cap,
		rope_theta, rms_eps, stream)
	assert rc_cap == 0, 'bsz=1 capture launch failed: rc=${rc_cap}'
	mut gr := Graph(unsafe { nil })
	mut ex := GraphExec(unsafe { nil })
	assert stream_end_capture_and_instantiate(stream, &gr, &ex) == 0
	defer {
		graph_destroy_pair(gr, ex)
	}

	// 3. Run bsz=6 and bsz=8 eager (previously freed the 4M bsz=1 split-K scratch buffer)
	for bsz in [6, 8] {
		rc_b := dflash2_bidir_sliding_attn_bf16(d_q, d_kb, d_vb, d_kr, d_vr, d_qn, d_kn, d_slots,
			d_ctx, d_bpos, d_out, bsz, block_size, num_q_heads, num_kv_heads, head_dim, ring_cap,
			rope_theta, rms_eps, stream)
		assert rc_b == 0, 'bsz=${bsz} eager launch failed: rc=${rc_b}'
		rc_s := stream_synchronize(stream)
		assert rc_s == 0, 'bsz=${bsz} stream_synchronize failed: rc=${rc_s}'
	}

	// 4. Replay captured bsz=1 CUDA graph — must NOT hit rc=700 (CUDA IMA)
	rc_gl := graph_launch(ex, stream)
	assert rc_gl == 0, 'bsz=1 graph_launch failed: rc=${rc_gl}'
	rc_sync := stream_synchronize(stream)
	assert rc_sync == 0, 'bsz=1 graph replay stream_synchronize failed (UAF IMA): rc=${rc_sync}'
}
