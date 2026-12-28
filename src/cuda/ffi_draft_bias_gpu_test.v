// Scope: GPU FFI numerical parity and safety test for bounded-mixture logit bias.
// Targets: draft_bounded_mixture_bias_f32 (es_draft_bounded_mixture_bias_f32).
// Invariants: fail-closed CUDA check, NaN poison and 256B OOB canaries, mixture
//   probability parity <= 1e-5, max log-ratio <= -log(1-alpha)+1e-5, alpha>0.5
//   argmax dominance, bit-identical masked/stop skip, and sabotage checks.
module cuda

import math

fn bias_gpu_f64_softmax(z []f32, bm []u32) []f64 {
	mut m := math.inf(-1)
	for i, zf in z {
		if bm.len > 0 && ((bm[i >> 5] >> u32(i & 31)) & u32(1)) == 0 {
			continue
		}
		zd := f64(zf)
		if !math.is_nan(zd) && !math.is_inf(zd, 0) && zd > m {
			m = zd
		}
	}
	mut sum_e := 0.0
	mut p := []f64{len: z.len}
	for i, zf in z {
		if bm.len > 0 && ((bm[i >> 5] >> u32(i & 31)) & u32(1)) == 0 {
			continue
		}
		zd := f64(zf)
		if !math.is_nan(zd) && !math.is_inf(zd, 0) {
			e := math.exp(zd - m)
			p[i] = e
			sum_e += e
		}
	}
	for i := 0; i < p.len; i++ {
		p[i] /= sum_e
	}
	return p
}

fn bias_device_to_host(dst voidptr, src voidptr, bytes u64, stream Stream) {
	assert memcpy_async(dst, src, bytes, cuda_memcpy_device_to_host, stream) == 0
}

fn bias_gpu_run_case(base []f32, cand_id int, alpha f32, bm []u32, stops []i32, stream Stream) ([]f32, i32, []f32) {
	canary_bytes := u64(256)
	data_bytes := u64(base.len) * 4
	total_bytes := canary_bytes + data_bytes + canary_bytes
	d_raw := malloc_device(total_bytes) or { panic('malloc_device logits failed: ${err}') }
	d_skip := malloc_device(4) or { panic('malloc_device skip failed: ${err}') }
	d_stats := malloc_device(20) or { panic('malloc_device stats failed: ${err}') }
	mut d_bm := unsafe { nil }
	mut d_stops := unsafe { nil }
	defer {
		if d_stops != unsafe { nil } {
			free_device(d_stops)
		}
		if d_bm != unsafe { nil } {
			free_device(d_bm)
		}
		free_device(d_stats)
		free_device(d_skip)
		free_device(d_raw)
	}
	assert memset_async(d_raw, 0xA7, total_bytes, stream) == 0
	d_logits := unsafe { &f32(u64(d_raw) + canary_bytes) }
	assert memcpy_async(voidptr(d_logits), base.data, data_bytes, cuda_memcpy_host_to_device, stream) == 0
	if bm.len > 0 {
		bm_bytes := u64(bm.len) * 4
		d_bm = malloc_device(bm_bytes) or { panic('malloc_device bm failed: ${err}') }
		assert memcpy_async(d_bm, bm.data, bm_bytes, cuda_memcpy_host_to_device, stream) == 0
	}
	if stops.len > 0 {
		st_bytes := u64(stops.len) * 4
		d_stops = malloc_device(st_bytes) or { panic('malloc_device stops failed: ${err}') }
		assert memcpy_async(d_stops, stops.data, st_bytes, cuda_memcpy_host_to_device, stream) == 0
	}
	poison_skip := [i32(-999)]
	poison_stats := []f32{len: 5, init: f32(math.nan())}
	assert memcpy_async(d_skip, poison_skip.data, 4, cuda_memcpy_host_to_device, stream) == 0
	assert memcpy_async(d_stats, poison_stats.data, 20, cuda_memcpy_host_to_device, stream) == 0

	rc := draft_bounded_mixture_bias_f32(d_logits, unsafe { &u32(d_bm) }, unsafe { &i32(d_stops) },
		stops.len, base.len, cand_id, alpha, unsafe { &i32(d_skip) }, unsafe { &f32(d_stats) }, stream)
	assert rc == 0

	mut head := []u8{len: int(canary_bytes)}
	mut tail := []u8{len: int(canary_bytes)}
	mut out_logits := []f32{len: base.len}
	mut out_skip := [i32(-999)]
	mut out_stats := []f32{len: 5}
	bias_device_to_host(head.data, d_raw, canary_bytes, stream)
	bias_device_to_host(out_logits.data, voidptr(d_logits), data_bytes, stream)
	bias_device_to_host(tail.data, unsafe { voidptr(u64(d_raw) + canary_bytes + data_bytes) }, canary_bytes, stream)
	bias_device_to_host(out_skip.data, d_skip, 4, stream)
	bias_device_to_host(out_stats.data, d_stats, 20, stream)
	assert stream_synchronize(stream) == 0
	for i := 0; i < int(canary_bytes); i++ {
		assert head[i] == u8(0xA7) && tail[i] == u8(0xA7)
	}
	assert out_skip[0] == 0 || out_skip[0] == 1
	for i := 0; i < 5; i++ {
		assert !math.is_nan(f64(out_stats[i]))
	}
	return out_logits, out_skip[0], out_stats
}

fn test_draft_bounded_mixture_bias_f32_gpu() {
	assert is_cuda_enabled() && device_count() > 0, 'CUDA GPU required for ffi_draft_bias_gpu_test.v'
	stream := stream_create_non_blocking()
	assert stream != unsafe { nil }
	defer {
		stream_destroy(stream)
	}

	mut dummy := f32(0.0)
	assert draft_bounded_mixture_bias_f32(unsafe { &f32(nil) }, unsafe { &u32(nil) }, unsafe { &i32(nil) }, 0, 8, 0, f32(0.5), unsafe { &i32(nil) }, unsafe { &f32(nil) }, stream) != 0
	assert draft_bounded_mixture_bias_f32(&dummy, unsafe { &u32(nil) }, unsafe { &i32(nil) }, 0, 8, 0, f32(0.0), unsafe { &i32(nil) }, unsafe { &f32(nil) }, stream) != 0
	assert draft_bounded_mixture_bias_f32(&dummy, unsafe { &u32(nil) }, unsafe { &i32(nil) }, 0, 8, 8, f32(0.5), unsafe { &i32(nil) }, unsafe { &f32(nil) }, stream) != 0

	base := [f32(-2.0) / 0.7, 0.5 / 0.7, 3.25 / 0.7, 1.75 / 0.7, -0.4 / 0.7, 2.1 / 0.7, -3.5 / 0.7, 0.0]
	stops := [i32(2), i32(7)]
	for alpha in [f32(0.01), f32(0.51), f32(0.60), f32(0.75), f32(0.99)] {
		got, skipped, stats := bias_gpu_run_case(base, 4, alpha, []u32{}, stops, stream)
		assert skipped == 0
		for i := 0; i < base.len; i++ {
			if i != 4 {
				assert math.f32_bits(got[i]) == math.f32_bits(base[i])
			}
		}
		p0 := bias_gpu_f64_softmax(base, []u32{})
		pa := bias_gpu_f64_softmax(got, []u32{})
		mut max_p_err := 0.0
		mut max_log_ratio := math.inf(-1)
		mut argmax_i := 0
		mut argmax_v := -1.0
		for i := 0; i < base.len; i++ {
			if pa[i] > argmax_v {
				argmax_v = pa[i]
				argmax_i = i
			}
			target := (1.0 - f64(alpha)) * p0[i] + if i == 4 { f64(alpha) } else { 0.0 }
			perr := math.abs(pa[i] - target)
			if perr > max_p_err {
				max_p_err = perr
			}
			if p0[i] > 1e-18 && pa[i] > 1e-18 {
				ratio := -math.log(pa[i]) + math.log(p0[i])
				if ratio > max_log_ratio {
					max_log_ratio = ratio
				}
			}
		}
		assert max_p_err <= 1e-5
		assert max_log_ratio <= -math.log(1.0 - f64(alpha)) + 1e-5
		if alpha > 0.5 {
			assert argmax_i == 4
		}
		assert stats[1] == base[2] && stats[2] == base[5]
	}

	edge := [f32(1.0), 2.5, -1.0, 0.25, f32(math.inf(-1)), f32(math.nan())]
	bm := [u32(0b00111101)]
	got_m, sk_m, _ := bias_gpu_run_case(edge, 1, f32(0.75), bm, []i32{}, stream)
	assert sk_m == 1
	for i := 0; i < edge.len; i++ {
		assert math.f32_bits(got_m[i]) == math.f32_bits(edge[i])
	}
	got_s, sk_s, _ := bias_gpu_run_case(edge, 2, f32(0.75), bm, [i32(2)], stream)
	assert sk_s == 1
	for i := 0; i < edge.len; i++ {
		assert math.f32_bits(got_s[i]) == math.f32_bits(edge[i])
	}
	// Sabotage arm: omitting bitmask mutates masked candidate 1.
	got_sab, sk_sab, _ := bias_gpu_run_case(edge, 1, f32(0.75), []u32{}, []i32{}, stream)
	assert sk_sab == 0 && math.f32_bits(got_sab[1]) != math.f32_bits(edge[1])
}
